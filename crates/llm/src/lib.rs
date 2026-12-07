//! Prettifying: turn a raw speech transcript into a short title and structured Markdown notes
//! with a small local LLM — a GGUF model run by llama.cpp (Metal on macOS) or Apple's on-device
//! Foundation Models.
//!
//! CONTRACT: the signatures of [`Prettified`], [`available`], [`cached_model`], [`ensure_model`]
//! and [`prettify`] are used by `notkara-engine` and the app. Additions are fine.
//!
//! How it works: the transcript is split on paragraph boundaries into chunks that fit the model's
//! context (input + expected output), each chunk becomes Markdown notes (map), the notes are
//! joined, and a last short call titles them (≤ 4 words, enforced in code). The result is
//! `# {title}` + blank line + notes.
//!
//! GGUF models run in this process only with the `llama` feature. Without it (the app's
//! configuration, because llama.cpp's ggml clashes with whisper.cpp's), [`prettify`] downloads
//! the model here and hands the work to the `notkara-llm-worker` process (see [`worker`]).

use anyhow::{Context, Result, anyhow, bail};
use notkara_core::{Cancel, GgufModel, LlmChoice, Progress, cancelled};
use std::path::PathBuf;
use std::time::Instant;

#[cfg(nk_apple_fm)]
mod apple;
#[cfg(feature = "llama")]
mod gguf;
mod hub;
pub mod text;
pub mod worker;

#[derive(Debug, Clone, PartialEq)]
pub struct Prettified {
    /// Up to 4 words, in the transcript's language, no trailing punctuation.
    pub title: String,
    /// Structured Markdown. Starts with `# {title}`.
    pub markdown: String,
}

/// Whether a backend can run on this machine right now (Apple Foundation Models need macOS 26+
/// with Apple Intelligence enabled; GGUF models always can).
pub fn available(choice: LlmChoice) -> bool {
    unavailable_reason(choice).is_none()
}

/// Why `choice` cannot run here (English, for logs and error messages), or `None` if it can.
pub fn unavailable_reason(choice: LlmChoice) -> Option<String> {
    match choice {
        LlmChoice::AppleFoundation => apple_unavailable_reason(),
        LlmChoice::Gguf(_) => None,
    }
}

#[cfg(nk_apple_fm)]
fn apple_unavailable_reason() -> Option<String> {
    apple::unavailable_reason().map(str::to_string)
}

#[cfg(not(nk_apple_fm))]
fn apple_unavailable_reason() -> Option<String> {
    Some("Apple Foundation Models are only available on macOS 26 or newer".to_string())
}

/// The standard Hugging Face hub cache directory models are stored in (no network).
pub fn hub_cache_dir() -> PathBuf {
    hub::cache_dir()
}

/// Path in the standard Hugging Face hub cache if fully downloaded. Never touches the network.
pub fn cached_model(model: GgufModel) -> Option<PathBuf> {
    hub::cached_model(model)
}

/// Download a GGUF model into the hub cache if needed (byte progress, cancellable).
pub fn ensure_model(model: GgufModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
    hub::ensure(model.repo(), model.file_name(), progress, cancel)
}

/// Raised by a backend when the prompt does not fit its context window; the caller then splits
/// the chunk and retries.
#[derive(Debug)]
pub(crate) struct ContextExceeded;

impl std::fmt::Display for ContextExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the text does not fit the model's context window")
    }
}

impl std::error::Error for ContextExceeded {}

/// A text generator: one system + user exchange at a time.
pub(crate) trait Backend {
    /// Context window in tokens (prompt + answer).
    fn context_tokens(&self) -> usize;
    /// Tokens `text` takes (exact or a conservative estimate).
    fn count_tokens(&self, text: &str) -> usize;
    /// One answer of at most `max_tokens`. Fails with [`ContextExceeded`] when the prompt is too
    /// long. `progress` covers this call.
    fn generate(
        &mut self,
        system: &str,
        user: &str,
        max_tokens: usize,
        cancel: &Cancel,
        progress: &mut dyn FnMut(f32),
    ) -> Result<String>;
}

/// Turn a raw transcript into a title and structured Markdown. Long transcripts are processed
/// in chunks. `language` is the transcript's ISO 639-1 code (output stays in that language).
/// Downloads the model first if needed (progress covers download, then generation).
pub fn prettify(choice: LlmChoice, transcript: &str, language: &str, progress: Progress, cancel: &Cancel) -> Result<Prettified> {
    let transcript = transcript.trim();
    if transcript.is_empty() {
        bail!("the transcript is empty");
    }
    let started = Instant::now();
    let result = match choice {
        LlmChoice::AppleFoundation => prettify_apple(transcript, language, progress, cancel),
        LlmChoice::Gguf(model) => {
            let gen_start = if cached_model(model).is_some() { 0.0 } else { 0.3 };
            let path = ensure_model(model, &mut |f| progress(f * gen_start), cancel)
                .with_context(|| format!("getting {}", model.label()))?;
            let progress = &mut |f: f32| progress(gen_start + f * (1.0 - gen_start));
            #[cfg(feature = "llama")]
            {
                prettify_gguf_file(&path, transcript, language, progress, cancel)
            }
            #[cfg(not(feature = "llama"))]
            {
                let request = worker::Request {
                    model: None,
                    path: Some(path),
                    transcript: transcript.to_string(),
                    language: language.to_string(),
                };
                worker::run_in_worker(&request, progress, cancel)
            }
        }
    };
    let result = result.with_context(|| format!("prettifying with {}", choice.label()))?;
    log::info!("prettified {} chars with {} in {:.1?}", transcript.len(), choice.label(), started.elapsed());
    Ok(result)
}

/// Prettify with the GGUF model file at `path`, in this process (llama.cpp).
#[cfg(feature = "llama")]
pub fn prettify_gguf_file(
    path: &std::path::Path,
    transcript: &str,
    language: &str,
    progress: Progress,
    cancel: &Cancel,
) -> Result<Prettified> {
    let transcript = transcript.trim();
    if transcript.is_empty() {
        bail!("the transcript is empty");
    }
    let loaded = gguf::load(path)?;
    let mut backend = gguf::Gguf { loaded };
    run(&mut backend, transcript, language, progress, cancel)
}

/// Frees the cached GGUF model. Call before exiting a process that used llama.cpp (an atexit
/// hook does it too): ggml's Metal device aborts at exit if model buffers are still alive.
#[cfg(feature = "llama")]
pub fn release_models() {
    gguf::release();
}

#[cfg(nk_apple_fm)]
fn prettify_apple(transcript: &str, language: &str, progress: Progress, cancel: &Cancel) -> Result<Prettified> {
    if let Some(reason) = apple::unavailable_reason() {
        bail!("{reason}");
    }
    if !apple::supports_language(language) {
        // Polish, for one, is not on the official list but works in practice; try anyway.
        log::warn!("Apple Foundation Models do not list language {language:?} as supported");
    }
    run(&mut apple::AppleFm, transcript, language, progress, cancel)
}

#[cfg(not(nk_apple_fm))]
fn prettify_apple(_: &str, _: &str, _: Progress, _: &Cancel) -> Result<Prettified> {
    Err(anyhow!(apple_unavailable_reason().unwrap_or_default()))
}

/// Fraction of the progress bar reserved for the title call.
const TITLE_SHARE: f32 = 0.05;

/// The backend-independent pipeline: chunk → notes per chunk → join → title → assemble.
pub(crate) fn run(
    backend: &mut dyn Backend,
    transcript: &str,
    language: &str,
    progress: &mut dyn FnMut(f32),
    cancel: &Cancel,
) -> Result<Prettified> {
    let system = text::notes_instructions(language);
    let ctx = backend.context_tokens();
    let overhead = backend.count_tokens(&system) + 96; // template + framing of the user message
    // Input + output (≈ 1.2 × input) + overhead must fit the context.
    let budget = ((ctx.saturating_sub(overhead + 256)) as f32 / 2.3) as usize;
    let budget = budget.clamp(200, 6000);
    let chunks = {
        let b: &dyn Backend = backend;
        text::chunk_text(transcript, budget, &|s| b.count_tokens(s))
    };
    if chunks.is_empty() {
        bail!("the transcript is empty");
    }
    log::info!("prettify: {} chunk(s) of at most {budget} tokens (context {ctx})", chunks.len());

    let total: f32 = chunks.iter().map(|c| c.len() as f32).sum();
    let mut done = 0.0f32;
    let mut parts = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let share = chunk.len() as f32 / total * (1.0 - TITLE_SHARE);
        let base = done;
        let notes = notes_for_chunk(backend, &system, chunk, i + 1, chunks.len(), 0, cancel, &mut |f| {
            progress(base + f.clamp(0.0, 1.0) * share)
        })?;
        done += share;
        progress(done);
        if !notes.trim().is_empty() {
            parts.push(notes);
        }
    }
    let body = parts.join("\n\n");
    if body.trim().is_empty() {
        bail!("the model returned no notes");
    }

    let title = title_for(backend, &body, transcript, language, cancel)?;
    progress(1.0);
    let markdown = text::assemble(&title, &body);
    Ok(Prettified { title, markdown })
}

/// Notes for one chunk; on a context overflow the chunk is halved and each half retried.
#[allow(clippy::too_many_arguments)]
fn notes_for_chunk(
    backend: &mut dyn Backend,
    system: &str,
    chunk: &str,
    part: usize,
    parts: usize,
    depth: u32,
    cancel: &Cancel,
    progress: &mut dyn FnMut(f32),
) -> Result<String> {
    if cancelled(cancel) {
        bail!("cancelled");
    }
    let ctx = backend.context_tokens();
    let prompt = text::notes_prompt(chunk, part, parts);
    let used = backend.count_tokens(system) + backend.count_tokens(&prompt) + 96;
    let wanted = backend.count_tokens(chunk) * 6 / 5 + 256;
    let max_tokens = wanted.min(ctx.saturating_sub(used)).max(128);
    let started = Instant::now();
    match backend.generate(system, &prompt, max_tokens, cancel, progress) {
        Ok(raw) => {
            log::info!("chunk {part}/{parts}: {} chars in {:.1?}", raw.len(), started.elapsed());
            log::debug!("chunk {part}/{parts} raw output:\n{raw}");
            Ok(text::clean_output(&raw))
        }
        Err(e) if e.downcast_ref::<ContextExceeded>().is_some() && depth < 3 => {
            log::warn!("chunk {part}/{parts} did not fit ({e:#}); splitting it");
            let b: &dyn Backend = backend;
            let half = (b.count_tokens(chunk) / 2).max(50);
            let pieces = text::chunk_text(chunk, half, &|s| b.count_tokens(s));
            if pieces.len() < 2 {
                return Err(e);
            }
            let n = pieces.len() as f32;
            let mut out = Vec::new();
            for (k, piece) in pieces.iter().enumerate() {
                let notes = notes_for_chunk(backend, system, piece, part, parts, depth + 1, cancel, &mut |f| {
                    progress((k as f32 + f) / n)
                })?;
                out.push(notes);
            }
            Ok(out.join("\n\n"))
        }
        Err(e) => Err(e),
    }
}

/// A ≤ 4-word title from the beginning of the notes (falls back to the first heading).
fn title_for(backend: &mut dyn Backend, body: &str, transcript: &str, language: &str, cancel: &Cancel) -> Result<String> {
    let excerpt = text::excerpt(body, 1500);
    let raw = backend
        .generate(&text::title_instructions(language), &text::title_prompt(&excerpt), 40, cancel, &mut |_| {})
        .map_err(|e| anyhow!("{e:#}"))
        .context("writing the title");
    let title = match raw {
        Ok(raw) => text::clean_title(&raw),
        Err(e) if cancelled(cancel) => return Err(e),
        Err(e) => {
            log::warn!("{e:#}; using a fallback title");
            None
        }
    };
    Ok(title.unwrap_or_else(|| text::fallback_title(body, transcript, language)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    /// Echoes the transcript part back as notes; counts words as tokens.
    struct Fake {
        ctx: usize,
        calls: usize,
    }

    impl Backend for Fake {
        fn context_tokens(&self) -> usize {
            self.ctx
        }
        fn count_tokens(&self, text: &str) -> usize {
            text.split_whitespace().count()
        }
        fn generate(&mut self, system: &str, user: &str, _: usize, _: &Cancel, _: &mut dyn FnMut(f32)) -> Result<String> {
            self.calls += 1;
            if system.contains("titles") {
                return Ok("<think></think>\"Notatki ze spotkania zespołu projektowego.\"".into());
            }
            let body = user.rsplit(":\n\n").next().unwrap_or("");
            if self.count_tokens(user) + self.count_tokens(system) > self.ctx {
                return Err(anyhow::Error::new(ContextExceeded));
            }
            Ok(format!("```markdown\n# Notatki\n\n## Część\n\n{body}\n```"))
        }
    }

    #[test]
    fn pipeline_chunks_titles_and_assembles() {
        let transcript = (0..120).map(|i| format!("Zdanie numer {i} jest tutaj.")).collect::<Vec<_>>().join("\n\n");
        let mut fake = Fake { ctx: 1200, calls: 0 };
        let cancel: Cancel = Arc::new(AtomicBool::new(false));
        let mut last = 0.0;
        let p = run(&mut fake, &transcript, "pl", &mut |f| last = f, &cancel).unwrap();
        assert_eq!(p.title, "Notatki ze spotkania zespołu");
        assert!(p.markdown.starts_with("# Notatki ze spotkania zespołu\n\n## Notatki\n\n## Część"), "{}", p.markdown);
        assert!(p.markdown.contains("Zdanie numer 119 jest tutaj."));
        assert!(!p.markdown.contains("```"));
        assert!(fake.calls > 2, "expected several chunks, got {} calls", fake.calls);
        assert_eq!(last, 1.0);
    }

    #[test]
    fn empty_transcript_is_an_error() {
        let cancel: Cancel = Arc::new(AtomicBool::new(false));
        assert!(prettify(LlmChoice::Gguf(GgufModel::Qwen3_4B), "  \n", "pl", &mut |_| {}, &cancel).is_err());
    }
}
