//! Prettifying: turn a raw speech transcript into a short title and a faithful, clean, structured
//! Markdown transcript ("clean verbatim", not a summary) with a small local LLM — a GGUF model
//! run by llama.cpp (Metal on macOS) or Apple's on-device Foundation Models.
//!
//! CONTRACT: the signatures of [`Prettified`], [`available`], [`cached_model`], [`ensure_model`]
//! and [`prettify`] are used by `notkara-engine` and the app. Additions are fine.
//!
//! How it works (see `docs/research/transcript-cleanup.md`):
//!
//! 1. A deterministic pre-pass ([`prepass`]) removes filler sounds, collapses stutters and turns
//!    speaker labels into `**Mówca N:**` paragraphs.
//! 2. `text-splitter` cuts the text into 500–900-token chunks on paragraph / speaker-turn, then
//!    sentence boundaries (no overlap; a tiny last chunk joins the previous one).
//! 3. Each chunk gets one clean-verbatim call (low temperature, no repeat penalty). Only the
//!    previous chunk's last heading is passed on as context, never its text.
//! 4. A faithfulness [`guard`] checks every answer against its input (word ratio, in-order
//!    recall, added words, numbers). A failing chunk is retried once greedily, then replaced by
//!    the pre-passed input.
//! 5. Headings are tidied in code, a last short call titles the text (≤ 4 words, enforced in
//!    code), and the result is `# {title}` + blank line + body.
//!
//! GGUF models run in this process only with the `llama` feature. Without it (the app's
//! configuration, because llama.cpp's ggml clashes with whisper.cpp's), [`prettify`] downloads
//! the model here and hands the work to the `notkara-llm-worker` process (see [`worker`]).

use anyhow::{Context, Result, anyhow, bail};
use notkara_core::{Cancel, GgufModel, LlmChoice, Progress, cancelled};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;
use text_splitter::{ChunkConfig, ChunkSizer, TextSplitter};

#[cfg(nk_apple_fm)]
mod apple;
#[cfg(feature = "llama")]
mod gguf;
pub mod guard;
mod hub;
pub mod prepass;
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

/// How to pick tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decoding {
    /// The backend's per-model sampling settings (see [`Sampling`]).
    Model,
    /// Always the most likely token (the guard's retry).
    Greedy,
}

/// Sampling settings for a GGUF model. Never a repeat penalty: a copy-edit must reproduce its
/// input, which is exactly what a repeat penalty punishes.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) struct Sampling {
    pub temperature: f32,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
}

#[cfg_attr(not(feature = "llama"), allow(dead_code))]
impl Sampling {
    pub fn for_model(model: GgufModel) -> Self {
        match model {
            GgufModel::Qwen3_4B => Sampling { temperature: 0.2, top_k: Some(20), top_p: Some(0.8), min_p: Some(0.0) },
            GgufModel::NemotronBoltE2B => Sampling { temperature: 0.3, top_k: None, top_p: Some(0.95), min_p: None },
            GgufModel::Lfm3_1_7B => Sampling { temperature: 0.1, top_k: Some(50), top_p: None, min_p: None },
        }
    }

    /// Settings for a GGUF file, recognised by its file name (Qwen's settings if unknown).
    pub fn for_path(path: &Path) -> Self {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
        let model = GgufModel::ALL
            .into_iter()
            .find(|m| m.file_name().to_lowercase() == name)
            .or_else(|| {
                [("nemotron", GgufModel::NemotronBoltE2B), ("lfm", GgufModel::Lfm3_1_7B), ("qwen", GgufModel::Qwen3_4B)]
                    .into_iter()
                    .find(|(k, _)| name.contains(k))
                    .map(|(_, m)| m)
            })
            .unwrap_or(GgufModel::Qwen3_4B);
        Self::for_model(model)
    }
}

/// A text generator: one system + user exchange at a time.
pub(crate) trait Backend {
    /// Context window in tokens (prompt + answer).
    fn context_tokens(&self) -> usize;
    /// Tokens `text` takes (exact or a conservative estimate).
    fn count_tokens(&self, text: &str) -> usize;
    /// Size used for chunking (called many times per transcript, so it must be cheap). Defaults
    /// to [`Backend::count_tokens`].
    fn chunk_size(&self, text: &str) -> usize {
        self.count_tokens(text)
    }
    /// One answer of at most `max_tokens`. Fails with [`ContextExceeded`] when the prompt is too
    /// long. `progress` covers this call.
    fn generate(
        &mut self,
        system: &str,
        user: &str,
        max_tokens: usize,
        decoding: Decoding,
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
    let mut backend = gguf::Gguf { loaded, sampling: Sampling::for_path(path) };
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

/// Chunk size range in tokens (as measured by [`Backend::chunk_size`]).
const CHUNK_TOKENS: Range<usize> = 500..900;
/// A last chunk smaller than this joins the previous one.
const TAIL_TOKENS: usize = 170;
/// Fraction of the progress bar reserved for the title call.
const TITLE_SHARE: f32 = 0.05;
/// The title is written from this much of the cleaned text.
const TITLE_EXCERPT_CHARS: usize = 1500;
const TITLE_MAX_TOKENS: usize = 30;

/// [`ChunkSizer`] over a backend's own token measure.
struct BackendTokens<'a>(&'a dyn Backend);

impl ChunkSizer for BackendTokens<'_> {
    fn size(&self, chunk: &str) -> usize {
        self.0.chunk_size(chunk)
    }
}

/// Splits `text` with `text-splitter` (paragraphs first, then sentences, then words), no
/// overlap; a last chunk smaller than `tail_min` is merged into the previous one. Chunks are
/// slices of `text`, so paragraphs inside a chunk keep their blank lines.
fn split(backend: &dyn Backend, text: &str, capacity: Range<usize>, tail_min: usize) -> Vec<String> {
    let splitter = TextSplitter::new(ChunkConfig::new(capacity).with_sizer(BackendTokens(backend)));
    let mut spans: Vec<(usize, usize)> = splitter.chunk_indices(text).map(|(i, c)| (i, i + c.len())).collect();
    if spans.len() >= 2 {
        let (start, end) = spans[spans.len() - 1];
        if backend.chunk_size(&text[start..end]) < tail_min {
            spans.pop();
            if let Some(last) = spans.last_mut() {
                last.1 = end;
            }
        }
    }
    spans.into_iter().map(|(s, e)| text[s..e].to_string()).collect()
}

/// What happened to the chunks (for logging and for telling a broken backend from a bad chunk).
#[derive(Default)]
struct Tally {
    chunks: usize,
    retried: usize,
    fell_back: usize,
    /// Successful generate calls.
    answers: usize,
    first_error: Option<anyhow::Error>,
}

/// The backend-independent pipeline: pre-pass → chunk → clean + guard per chunk → join → tidy
/// headings → title → assemble.
pub(crate) fn run(
    backend: &mut dyn Backend,
    transcript: &str,
    language: &str,
    progress: &mut dyn FnMut(f32),
    cancel: &Cancel,
) -> Result<Prettified> {
    let started = Instant::now();
    let clean = prepass::prepass(transcript, language);
    if clean.trim().is_empty() {
        bail!("the transcript has no words");
    }
    let chunks = split(backend, &clean, CHUNK_TOKENS, TAIL_TOKENS);
    let sizes: Vec<f32> = chunks.iter().map(|c| backend.chunk_size(c).max(1) as f32).collect();
    let total: f32 = sizes.iter().sum();
    log::info!(
        "prettify: {} words after the pre-pass, {} chunk(s) {:?} (context {})",
        guard::words(&clean).len(),
        chunks.len(),
        sizes,
        backend.context_tokens()
    );

    // Progress never goes backwards (a retried chunk restarts its own generation).
    let mut high = 0.0f32;
    let mut report = |f: f32| {
        if f > high {
            high = f;
            progress(f);
        }
    };

    let mut tally = Tally::default();
    let mut last_heading: Option<String> = None;
    let mut parts: Vec<String> = Vec::new();
    let mut done = 0.0f32;
    for (i, chunk) in chunks.iter().enumerate() {
        if cancelled(cancel) {
            bail!("cancelled");
        }
        let share = sizes[i] / total * (1.0 - TITLE_SHARE);
        let base = done;
        let label = format!("{}/{}", i + 1, chunks.len());
        let out = clean_chunk(backend, language, chunk, last_heading.as_deref(), &label, 0, &mut tally, cancel, &mut |f| {
            report(base + f.clamp(0.0, 1.0) * share)
        })?;
        done += share;
        report(done);
        if let Some(h) = text::last_heading(&out) {
            last_heading = Some(h);
        }
        parts.push(out);
    }
    if tally.answers == 0
        && let Some(e) = tally.first_error.take()
    {
        return Err(e);
    }
    if tally.fell_back * 2 > tally.chunks {
        log::warn!(
            "prettify: {} of {} chunks kept their pre-passed text; this model is not suitable for this transcript",
            tally.fell_back,
            tally.chunks
        );
    }
    let body = text::tidy_headings(&parts.join("\n\n"));
    let title = title_for(backend, &body, transcript, language, cancel)?;
    report(1.0);
    let markdown = text::assemble(&title, &body);
    log::info!(
        "prettify: {} chunk(s), {} retried, {} fell back; whole text {}; {:.1?}",
        tally.chunks,
        tally.retried,
        tally.fell_back,
        guard::measure(&clean, &body),
        started.elapsed()
    );
    Ok(Prettified { title, markdown })
}

/// Cleans one chunk: a call, the guard, one greedy retry, else the pre-passed chunk itself. On a
/// context overflow the chunk is split and each piece cleaned on its own.
#[allow(clippy::too_many_arguments)]
fn clean_chunk(
    backend: &mut dyn Backend,
    language: &str,
    chunk: &str,
    context_heading: Option<&str>,
    label: &str,
    depth: u32,
    tally: &mut Tally,
    cancel: &Cancel,
    progress: &mut dyn FnMut(f32),
) -> Result<String> {
    if cancelled(cancel) {
        bail!("cancelled");
    }
    tally.chunks += 1;
    let system = text::cleanup_instructions(language, prepass::has_speaker_labels(chunk));
    let user = text::cleanup_prompt(chunk, context_heading);
    let ctx = backend.context_tokens();
    let input_tokens = backend.count_tokens(chunk);
    let prompt_tokens = backend.count_tokens(&system) + backend.count_tokens(&user) + backend.count_tokens(text::RETRY_REMINDER) + 64;
    let room = ctx.saturating_sub(prompt_tokens);
    // A clean copy is about as long as its input; with less room than that, split right away.
    let fits = room >= input_tokens * 23 / 20 + 64;
    let max_tokens = (input_tokens * 3 / 2 + 200).min(room);

    let mut overflow: Option<anyhow::Error> = None;
    if fits {
        for attempt in 0..2 {
            let (decoding, prompt) =
                if attempt == 0 { (Decoding::Model, user.clone()) } else { (Decoding::Greedy, format!("{user}{}", text::RETRY_REMINDER)) };
            let started = Instant::now();
            match backend.generate(&system, &prompt, max_tokens, decoding, cancel, progress) {
                Ok(raw) => {
                    tally.answers += 1;
                    log::debug!("chunk {label} raw output:\n{raw}");
                    let out = text::clean_output(&raw, context_heading);
                    let m = guard::measure(chunk, &out);
                    let pass = m.passes();
                    log::info!(
                        "chunk {label}{}: {m} in {:.1?} → {}",
                        if attempt > 0 { " (greedy retry)" } else { "" },
                        started.elapsed(),
                        if pass { "accepted" } else { "rejected" }
                    );
                    if pass {
                        return Ok(out);
                    }
                }
                Err(e) if cancelled(cancel) => return Err(e),
                Err(e) if e.downcast_ref::<ContextExceeded>().is_some() => {
                    overflow = Some(e);
                    break;
                }
                Err(e) => {
                    log::warn!("chunk {label}: generation failed: {e:#}");
                    tally.first_error.get_or_insert(e);
                }
            }
            if attempt == 0 {
                tally.retried += 1;
            }
        }
    }
    if !fits || overflow.is_some() {
        if depth < 3 && input_tokens > 60 {
            log::warn!("chunk {label} ({input_tokens} tokens) does not fit the context; splitting it");
            tally.chunks -= 1;
            let half = (backend.chunk_size(chunk) / 2).max(30);
            let pieces = split(backend, chunk, (half * 2 / 3).max(1)..half, half / 3);
            if pieces.len() >= 2 {
                let n = pieces.len() as f32;
                let mut out = Vec::new();
                let mut heading = context_heading.map(str::to_string);
                for (k, piece) in pieces.iter().enumerate() {
                    let sub = format!("{label}.{}", k + 1);
                    let cleaned = clean_chunk(backend, language, piece, heading.as_deref(), &sub, depth + 1, tally, cancel, &mut |f| {
                        progress((k as f32 + f) / n)
                    })?;
                    if let Some(h) = text::last_heading(&cleaned) {
                        heading = Some(h);
                    }
                    out.push(cleaned);
                }
                return Ok(out.join("\n\n"));
            }
            tally.chunks += 1;
        }
        if let Some(e) = overflow {
            tally.first_error.get_or_insert(e);
        }
    }
    log::warn!("chunk {label}: keeping the pre-passed text (the model's answer failed the faithfulness check)");
    tally.fell_back += 1;
    Ok(chunk.to_string())
}

/// A ≤ 4-word title from the beginning of the cleaned text (falls back to the first heading).
fn title_for(backend: &mut dyn Backend, body: &str, transcript: &str, language: &str, cancel: &Cancel) -> Result<String> {
    let excerpt = text::excerpt(body, TITLE_EXCERPT_CHARS);
    let raw = backend
        .generate(
            &text::title_instructions(language),
            &text::title_prompt(&excerpt),
            TITLE_MAX_TOKENS,
            Decoding::Model,
            cancel,
            &mut |_| {},
        )
        .map_err(|e| anyhow!("{e:#}"))
        .context("writing the title");
    let title = match raw {
        Ok(raw) => {
            log::debug!("title raw output: {raw:?}");
            text::clean_title(&raw)
        }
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

    /// What the fake model does with a chunk.
    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        /// Echo the chunk with a heading (a perfect clean copy).
        Echo,
        /// Summarize on the first (sampled) attempt, echo on the greedy retry.
        SummarizeThenEcho,
        /// Always summarize.
        Summarize,
        /// Always fail.
        Fail,
    }

    /// Counts words as tokens; echoes the transcript part from the user message.
    struct Fake {
        ctx: usize,
        mode: Mode,
        calls: Vec<(Decoding, String, String)>,
    }

    impl Fake {
        fn new(ctx: usize, mode: Mode) -> Self {
            Fake { ctx, mode, calls: Vec::new() }
        }
    }

    fn chunk_of(user: &str) -> &str {
        let start = user.find("\"\"\"\n").unwrap() + 4;
        let end = user.rfind("\n\"\"\"").unwrap();
        &user[start..end]
    }

    impl Backend for Fake {
        fn context_tokens(&self) -> usize {
            self.ctx
        }
        fn count_tokens(&self, text: &str) -> usize {
            text.split_whitespace().count()
        }
        fn generate(
            &mut self,
            system: &str,
            user: &str,
            _: usize,
            decoding: Decoding,
            _: &Cancel,
            progress: &mut dyn FnMut(f32),
        ) -> Result<String> {
            self.calls.push((decoding, system.to_string(), user.to_string()));
            if system.contains("very short titles") {
                return Ok("<think></think>\"Plan wyjazdu zespołu projektowego.\"".into());
            }
            if self.count_tokens(user) + self.count_tokens(system) > self.ctx {
                return Err(anyhow::Error::new(ContextExceeded));
            }
            progress(0.5);
            let chunk = chunk_of(user);
            let summarize = match self.mode {
                Mode::Echo => false,
                Mode::SummarizeThenEcho => decoding == Decoding::Model,
                Mode::Summarize => true,
                Mode::Fail => bail!("model exploded"),
            };
            if summarize {
                return Ok("- Krótkie podsumowanie rozmowy.".into());
            }
            let n = self.calls.len();
            Ok(format!("```markdown\n# Temat {n}\n\n{chunk}\n```"))
        }
    }

    fn transcript() -> String {
        (0..300).map(|i| format!("zdanie numer {i} eee jest jest tutaj.")).collect::<Vec<_>>().join("\n\n")
    }

    fn cancel() -> Cancel {
        Arc::new(AtomicBool::new(false))
    }

    #[test]
    fn pipeline_cleans_chunks_titles_and_assembles() {
        let mut fake = Fake::new(4096, Mode::Echo);
        let mut seen = Vec::new();
        let p = run(&mut fake, &transcript(), "pl", &mut |f| seen.push(f), &cancel()).unwrap();
        assert_eq!(p.title, "Plan wyjazdu zespołu projektowego");
        assert!(p.markdown.starts_with("# Plan wyjazdu zespołu projektowego\n\n## Temat 1\n\nZdanie numer 0 jest tutaj."), "{}", p.markdown);
        // Pre-pass applied, nothing lost, no fences.
        assert!(p.markdown.contains("Zdanie numer 299 jest tutaj."));
        assert!(!p.markdown.contains("eee") && !p.markdown.contains("jest jest") && !p.markdown.contains("```"));
        let cleanups: Vec<_> = fake.calls.iter().filter(|c| c.1.contains("transcript editor")).collect();
        assert!(cleanups.len() >= 2, "expected several chunks, got {}", cleanups.len());
        // Every chunk is 500..900 words except a merged tail.
        for c in &cleanups {
            let n = chunk_of(&c.2).split_whitespace().count();
            assert!((500..=1100).contains(&n), "chunk of {n} words");
        }
        // Only the last heading is passed on, never the text; no label rule without labels.
        assert!(!cleanups[0].2.contains("next part"));
        assert!(cleanups[1].2.starts_with("This is the next part of a longer transcript. The current section heading is \"Temat 1\""));
        assert!(cleanups.iter().all(|c| !c.1.contains("speaker labels") && c.0 == Decoding::Model));
        // Headings from later chunks survive when far enough apart.
        assert!(p.markdown.contains("## Temat 2"));
        // Progress is monotonic and ends at 1.
        assert!(seen.windows(2).all(|w| w[0] < w[1]), "{seen:?}");
        assert_eq!(seen.last(), Some(&1.0));
    }

    #[test]
    fn guard_retries_greedily_then_accepts() {
        let mut fake = Fake::new(4096, Mode::SummarizeThenEcho);
        let p = run(&mut fake, &transcript(), "pl", &mut |_| {}, &cancel()).unwrap();
        assert!(!p.markdown.contains("podsumowanie"));
        assert!(p.markdown.contains("Zdanie numer 150 jest tutaj."));
        let retries: Vec<_> = fake.calls.iter().filter(|c| c.0 == Decoding::Greedy).collect();
        assert!(!retries.is_empty());
        assert!(retries.iter().all(|c| c.2.ends_with(text::RETRY_REMINDER)));
    }

    #[test]
    fn guard_falls_back_to_the_prepassed_chunk() {
        let mut fake = Fake::new(4096, Mode::Summarize);
        let p = run(&mut fake, &transcript(), "pl", &mut |_| {}, &cancel()).unwrap();
        assert!(!p.markdown.contains("podsumowanie"));
        assert!(p.markdown.contains("Zdanie numer 0 jest tutaj.\n\nZdanie numer 1 jest tutaj."));
        assert!(p.markdown.contains("Zdanie numer 299 jest tutaj."));
    }

    #[test]
    fn a_broken_backend_is_an_error() {
        let mut fake = Fake::new(4096, Mode::Fail);
        let e = run(&mut fake, &transcript(), "pl", &mut |_| {}, &cancel()).unwrap_err();
        assert!(format!("{e:#}").contains("model exploded"));
    }

    #[test]
    fn small_context_splits_chunks() {
        let mut fake = Fake::new(1400, Mode::Echo);
        let p = run(&mut fake, &transcript(), "pl", &mut |_| {}, &cancel()).unwrap();
        for i in 0..300 {
            assert!(p.markdown.contains(&format!("Zdanie numer {i} jest tutaj.")), "lost {i}");
        }
        let cleanups = fake.calls.iter().filter(|c| c.1.contains("transcript editor")).count();
        assert!(cleanups > 4, "{cleanups}");
    }

    #[test]
    fn speaker_rule_only_with_labels() {
        let mut fake = Fake::new(4096, Mode::Echo);
        let t = "Mówca 1: dzień dobry, eee, mówi Agnieszka.\n\nMówca 2: a pani dzwoni skąd?";
        let p = run(&mut fake, t, "pl", &mut |_| {}, &cancel()).unwrap();
        assert!(fake.calls[0].1.contains("Keep speaker labels such as **Mówca 1:**"));
        assert!(fake.calls[0].2.contains("**Mówca 1:** Dzień dobry, mówi Agnieszka.\n\n**Mówca 2:** A pani dzwoni skąd?"));
        assert!(p.markdown.contains("**Mówca 2:** A pani dzwoni skąd?"));
    }

    #[test]
    fn short_text_is_one_chunk() {
        let mut fake = Fake::new(4096, Mode::Echo);
        let p = run(&mut fake, "no to tak, ja ja jutro jadę.", "pl", &mut |_| {}, &cancel()).unwrap();
        assert_eq!(fake.calls.len(), 2);
        // A heading with nothing long after it is fine as the only one.
        assert!(p.markdown.ends_with("No to tak, ja jutro jadę.\n"), "{}", p.markdown);
    }

    #[test]
    fn cancel_stops_between_chunks() {
        let mut fake = Fake::new(4096, Mode::Echo);
        let c = cancel();
        c.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(run(&mut fake, &transcript(), "pl", &mut |_| {}, &c).is_err());
        assert!(fake.calls.is_empty());
    }

    #[test]
    fn sampling_per_model() {
        let q = Sampling::for_model(GgufModel::Qwen3_4B);
        assert_eq!((q.temperature, q.top_k, q.top_p, q.min_p), (0.2, Some(20), Some(0.8), Some(0.0)));
        assert_eq!(Sampling::for_model(GgufModel::NemotronBoltE2B).temperature, 0.3);
        assert_eq!(Sampling::for_model(GgufModel::Lfm3_1_7B).top_k, Some(50));
        assert_eq!(Sampling::for_path(Path::new("/x/LFM3-1.7B-Q4_K_M.gguf")), Sampling::for_model(GgufModel::Lfm3_1_7B));
        assert_eq!(Sampling::for_path(Path::new("/x/nemotron-other.gguf")), Sampling::for_model(GgufModel::NemotronBoltE2B));
        assert_eq!(Sampling::for_path(Path::new("/x/unknown.gguf")), Sampling::for_model(GgufModel::Qwen3_4B));
    }

    #[test]
    fn empty_transcript_is_an_error() {
        assert!(prettify(LlmChoice::Gguf(GgufModel::Qwen3_4B), "  \n", "pl", &mut |_| {}, &cancel()).is_err());
    }
}
