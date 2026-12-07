//! llama.cpp backend (via `llama-cpp-2`): Metal on macOS, CPU elsewhere.
//!
//! The model is loaded once and kept process-wide, keyed by path (loading another model evicts
//! it, so at most one GGUF occupies memory). Prompts are rendered with the GGUF's own Jinja chat
//! template (with `enable_thinking=false` for reasoning models such as Qwen3), falling back to
//! llama.cpp's built-in template matcher and finally to ChatML.

use crate::{Backend, ContextExceeded, Decoding, Sampling};
use anyhow::{Context, Result, anyhow, bail};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use notkara_core::{Cancel, cancelled};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Largest context we ever allocate (KV cache memory grows linearly with it).
pub const MAX_CONTEXT: usize = 16_384;
/// Prompt tokens decoded per `llama_decode` call.
const BATCH: usize = 1024;

fn backend() -> Result<&'static LlamaBackend> {
    static BACKEND: OnceLock<std::result::Result<LlamaBackend, String>> = OnceLock::new();
    BACKEND
        .get_or_init(|| {
            // Silence llama.cpp and ggml (Metal init chatter) unless asked for.
            if std::env::var_os("NOTKARA_LLAMA_LOG").is_none() {
                llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
            }
            LlamaBackend::init().map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow!("initializing llama.cpp: {e}"))
}

/// The loaded model, with what we need from it precomputed.
pub struct Loaded {
    path: PathBuf,
    model: LlamaModel,
    template: Option<String>,
    bos: Option<String>,
    eos: Option<String>,
}

/// Process-wide model cache (one model at a time) and generation lock (llama.cpp contexts must
/// not be created concurrently from one model).
fn slot() -> &'static Mutex<Option<Arc<Loaded>>> {
    static SLOT: OnceLock<Mutex<Option<Arc<Loaded>>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Drops the cached model (frees its Metal buffers). Must happen before the process exits:
/// ggml's Metal device is a C++ static whose destructor aborts if buffers are still alive.
pub fn release() {
    if let Ok(mut slot) = slot().try_lock() {
        *slot = None;
    }
}

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn release_at_exit() {
    release();
}

/// Returns the cached model for `path`, loading it (and dropping any other) if needed.
pub fn load(path: &Path) -> Result<Arc<Loaded>> {
    let mut slot = slot().lock().map_err(|_| anyhow!("model cache lock poisoned"))?;
    if let Some(m) = slot.as_ref().filter(|m| m.path == path) {
        return Ok(m.clone());
    }
    *slot = None; // free the previous model before loading the next one
    let backend = backend()?;
    let params = LlamaModelParams::default().with_n_gpu_layers(999);
    let model = LlamaModel::load_from_file(backend, path, &params).map_err(|e| {
        anyhow!(
            "loading {}: {e}. The bundled llama.cpp may not support this model's architecture.",
            path.display()
        )
    })?;
    // Registered after llama.cpp created its Metal device, so it runs before that device's
    // static destructor (atexit handlers and static destructors run in reverse order).
    static AT_EXIT: std::sync::Once = std::sync::Once::new();
    AT_EXIT.call_once(|| unsafe {
        atexit(release_at_exit);
    });
    let vocab = model.vocab();
    let piece = |t: LlamaToken| vocab.text(t).and_then(|c| c.to_str().ok()).map(str::to_string);
    let bos = piece(vocab.bos());
    let eos = piece(vocab.eos());
    let template = model.chat_template(None).ok().and_then(|t| t.to_string().ok());
    let loaded = Arc::new(Loaded { path: path.to_path_buf(), model, template, bos, eos });
    log::info!(
        "loaded {} (ctx_train {}, template: {})",
        path.display(),
        loaded.model.n_ctx_train(),
        if loaded.template.is_some() { "yes" } else { "no" }
    );
    *slot = Some(loaded.clone());
    Ok(loaded)
}

/// Removes `{% generation %}` / `{% endgeneration %}` (a `transformers` extension marking
/// assistant tokens for training masks; LFM3 uses it) which minijinja does not know.
fn strip_generation_tags(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else { break };
        let tag = &rest[start..start + len + 2];
        let inner = tag[2..tag.len() - 2].trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..start]);
        if inner != "generation" && inner != "endgeneration" {
            out.push_str(tag);
        }
        rest = &rest[start + len + 2..];
    }
    out.push_str(rest);
    out
}

/// Renders a Jinja chat template the way `transformers` does.
fn render_jinja(template: &str, messages: &[(&str, &str)], bos: &str, eos: &str) -> Result<String> {
    let mut env = minijinja::Environment::new();
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> std::result::Result<String, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |_fmt: String| -> String { String::new() });
    let template = strip_generation_tags(template);
    env.add_template_owned("chat", template).context("parsing the chat template")?;
    let msgs: Vec<minijinja::Value> = messages
        .iter()
        .map(|(role, content)| minijinja::context! { role => *role, content => *content })
        .collect();
    env.get_template("chat")?
        .render(minijinja::context! {
            messages => msgs,
            add_generation_prompt => true,
            enable_thinking => false,
            bos_token => bos,
            eos_token => eos,
        })
        .context("rendering the chat template")
}

impl Loaded {
    /// The full prompt for a system + user exchange, ready to tokenize (special tokens as text).
    fn prompt(&self, system: &str, user: &str) -> Result<String> {
        let bos = self.bos.as_deref().unwrap_or("");
        let eos = self.eos.as_deref().unwrap_or("");
        let merged = format!("{system}\n\n{user}");
        if let Some(t) = &self.template {
            match render_jinja(t, &[("system", system), ("user", user)], bos, eos) {
                Ok(p) => return Ok(p),
                Err(e) => log::debug!("chat template with system role failed: {e:#}"),
            }
            // Some templates reject a system message.
            match render_jinja(t, &[("user", &merged)], bos, eos) {
                Ok(p) => return Ok(p),
                Err(e) => log::warn!("chat template failed, falling back to llama.cpp's: {e:#}"),
            }
            let chat = [
                LlamaChatMessage::new("system".into(), system.into())?,
                LlamaChatMessage::new("user".into(), user.into())?,
            ];
            if let Ok(tmpl) = LlamaChatTemplate::new(t)
                && let Ok(p) = self.model.apply_chat_template(&tmpl, &chat, true)
                && !p.trim().is_empty()
            {
                return Ok(p);
            }
        }
        Ok(format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        ))
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<LlamaToken> {
        self.model.vocab().tokenize(text.as_bytes(), false, parse_special)
    }

    /// Context length the model was trained with, capped at [`MAX_CONTEXT`].
    pub fn context_cap(&self) -> usize {
        (self.model.n_ctx_train() as usize).clamp(2048, MAX_CONTEXT)
    }
}

/// [`Backend`] over a loaded GGUF model.
pub struct Gguf {
    pub loaded: Arc<Loaded>,
    pub sampling: Sampling,
}

/// The llama.cpp sampler chain for `sampling` (no repeat penalty) or plain greedy decoding.
fn sampler(sampling: Sampling, decoding: Decoding) -> LlamaSampler {
    if decoding == Decoding::Greedy {
        return LlamaSampler::greedy();
    }
    let mut chain = Vec::new();
    if let Some(k) = sampling.top_k {
        chain.push(LlamaSampler::top_k(k));
    }
    if let Some(p) = sampling.top_p {
        chain.push(LlamaSampler::top_p(p, 1));
    }
    if let Some(p) = sampling.min_p {
        chain.push(LlamaSampler::min_p(p, 1));
    }
    chain.push(LlamaSampler::temp(sampling.temperature));
    chain.push(LlamaSampler::dist(0x5EED));
    LlamaSampler::chain_simple(chain)
}

impl Backend for Gguf {
    fn context_tokens(&self) -> usize {
        self.loaded.context_cap()
    }

    fn count_tokens(&self, text: &str) -> usize {
        self.loaded.tokenize(text, false).len()
    }

    fn generate(
        &mut self,
        system: &str,
        user: &str,
        max_tokens: usize,
        decoding: Decoding,
        cancel: &Cancel,
        progress: &mut dyn FnMut(f32),
    ) -> Result<String> {
        let loaded = &self.loaded;
        let backend = backend()?;
        let prompt = loaded.prompt(system, user)?;
        log::debug!("prompt:\n{prompt}");
        let mut tokens = loaded.tokenize(&prompt, true);
        let vocab = loaded.model.vocab();
        if vocab.should_add_bos() && tokens.first() != Some(&vocab.bos()) {
            tokens.insert(0, vocab.bos());
        }
        let cap = loaded.context_cap();
        if tokens.len() + 64 >= cap {
            return Err(anyhow::Error::new(ContextExceeded).context(format!("prompt of {} tokens", tokens.len())));
        }
        let max_tokens = max_tokens.min(cap - tokens.len() - 16);
        // Size the context to this request (rounded up), so short prompts stay cheap.
        let n_ctx = (tokens.len() + max_tokens + 16).div_ceil(256) * 256;
        let n_ctx = n_ctx.min(cap);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) as i32;
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx as u32))
            .with_n_batch(BATCH as u32)
            .with_n_ubatch(512)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let mut ctx = loaded.model.new_context(backend, params).context("creating the llama.cpp context")?;

        // Prompt processing in batches; logits only for the last prompt token.
        let mut batch = LlamaBatch::new(BATCH, 1);
        let last = tokens.len() - 1;
        for (start, chunk) in tokens.chunks(BATCH).enumerate().map(|(i, c)| (i * BATCH, c)) {
            if cancelled(cancel) {
                bail!("cancelled");
            }
            batch.clear();
            for (i, t) in chunk.iter().enumerate() {
                let pos = start + i;
                batch.add(*t, pos as i32, &[0], pos == last)?;
            }
            ctx.decode(&mut batch).context("evaluating the prompt")?;
        }

        let mut sampler = sampler(self.sampling, decoding);
        let mut out: Vec<u8> = Vec::new();
        let mut logits_idx = batch.n_tokens() - 1;
        // A clean copy is about as long as its input, i.e. about 2/3 of `max_tokens`.
        let expected = (max_tokens * 2 / 3).max(1) as f32;
        for (n, pos) in (0..max_tokens).zip(tokens.len()..) {
            if cancelled(cancel) {
                bail!("cancelled");
            }
            let token = sampler.sample(&ctx, logits_idx);
            if vocab.is_eog(token) {
                break;
            }
            out.extend(vocab.token_to_piece(token, false, None));
            if n % 16 == 0 {
                progress((n as f32 / expected).min(0.97));
            }
            batch.clear();
            batch.add(token, pos as i32, &[0], true)?;
            logits_idx = 0;
            ctx.decode(&mut batch).context("generating")?;
        }
        progress(1.0);
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}
