//! whisper.cpp transcription with a process-wide model cache.

use crate::{Segment, Transcript, Word};
use anyhow::{Context, Result, bail};
use notkara_core::{Cancel, Progress, cancelled};
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, Once};
use whisper_rs::whisper_rs_sys;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions {
    /// ISO 639-1 code; `None` detects.
    pub language: Option<String>,
    /// `0` = choose automatically.
    pub threads: usize,
}

/// The loaded model, reused by every recording of a job (loading large-v3-turbo takes ~1 s and
/// ~600 MB of (GPU) memory). Keyed by model path; a different path replaces it.
static CONTEXT: Mutex<Option<(PathBuf, Arc<WhisperContext>)>> = Mutex::new(None);

/// Route whisper.cpp and ggml logging into the `log` crate (target `whisper_rs::…`) instead of
/// stderr. Idempotent.
fn quiet_logs() {
    static ONCE: Once = Once::new();
    ONCE.call_once(whisper_rs::install_logging_hooks);
}

/// The cached context for `model_path`, loading it on first use.
fn context(model_path: &Path) -> Result<Arc<WhisperContext>> {
    let mut slot = CONTEXT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((path, ctx)) = slot.as_ref()
        && path == model_path
    {
        return Ok(Arc::clone(ctx));
    }
    // Free the previous model before loading another one.
    *slot = None;
    quiet_logs();
    // Metal on macOS (the `metal` feature sets the default); flash attention is faster on both
    // Metal and CPU. Word timing uses plain token timestamps (which work with it), not DTW
    // token timestamps (which it disables).
    let params = WhisperContextParameters { flash_attn: true, ..Default::default() };
    let started = std::time::Instant::now();
    let ctx = WhisperContext::new_with_params(model_path, params)
        .map_err(|e| anyhow::anyhow!("{e:?}"))
        .with_context(|| format!("loading whisper model {}", model_path.display()))?;
    log::info!("loaded {} in {:.1?}", model_path.display(), started.elapsed());
    let ctx = Arc::new(ctx);
    *slot = Some((model_path.to_path_buf(), Arc::clone(&ctx)));
    unload_at_exit();
    Ok(ctx)
}

/// Drop the cached model when the process exits.
///
/// The cache is a `static`, which Rust never drops; but ggml's Metal backend frees its device
/// in a C++ static destructor at exit and aborts if a context still holds Metal resources.
/// `atexit` handlers run in reverse registration order, and ggml registers its destructor
/// while the first model loads, so registering ours right after that load makes it run first.
fn unload_at_exit() {
    #[cfg(unix)]
    {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            extern "C" fn on_exit() {
                // `try_lock`: if a transcription is still running on another thread at exit, do
                // not deadlock; ggml may then abort, but exiting mid-transcription is abnormal.
                if let Ok(mut slot) = CONTEXT.try_lock() {
                    *slot = None;
                }
            }
            // SAFETY: registering a plain `extern "C" fn` with no captured state.
            if unsafe { libc::atexit(on_exit) } != 0 {
                log::warn!("could not register the exit-time model unload");
            }
        });
    }
}

/// Drop the cached model and free its memory (e.g. before loading an LLM). The next
/// [`transcribe`] loads it again.
pub fn unload_model() {
    *CONTEXT.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Number of CPU threads: `requested`, or all cores up to 8 when `0`.
fn thread_count(requested: usize) -> c_int {
    let n = if requested == 0 {
        std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)
    } else {
        requested
    };
    n.clamp(1, 64) as c_int
}

/// whisper.cpp progress callback: `user_data` is the caller's `Progress`.
unsafe extern "C" fn on_progress(
    _ctx: *mut whisper_rs_sys::whisper_context,
    _state: *mut whisper_rs_sys::whisper_state,
    percent: c_int,
    user_data: *mut c_void,
) {
    // SAFETY: `user_data` points at the `&mut dyn FnMut(f32)` living on `transcribe`'s stack for
    // the whole `full()` call; whisper.cpp calls this on that same thread.
    let progress = unsafe { &mut *(user_data as *mut Progress) };
    progress((percent as f32 / 100.0).clamp(0.0, 1.0));
}

/// ggml abort callback: `user_data` is the cancel flag. May run on ggml worker threads.
unsafe extern "C" fn on_abort(user_data: *mut c_void) -> bool {
    // SAFETY: points at the `AtomicBool` inside the caller's `Cancel`, kept alive by `transcribe`.
    let flag = unsafe { &*(user_data as *const AtomicBool) };
    flag.load(std::sync::atomic::Ordering::Relaxed)
}

/// Transcribe mono 16 kHz samples with the model at `model_path`.
///
/// Decoding: beam search with 5 beams (OpenAI's reference setting), whisper.cpp's temperature
/// fallback, blank and non-speech tokens suppressed, no initial prompt or cross-window context
/// (avoids repetition loops). Progress is whisper.cpp's own (in 5 % steps); `cancel` aborts the
/// running graph computation and returns an error.
pub fn transcribe(
    model_path: &Path,
    samples: &[f32],
    opts: &TranscribeOptions,
    progress: Progress,
    cancel: &Cancel,
) -> Result<Transcript> {
    if cancelled(cancel) {
        bail!("cancelled");
    }
    quiet_logs();
    let language = match opts.language.as_deref().map(str::trim).filter(|l| !l.is_empty()) {
        Some(code) => {
            let code = code.to_ascii_lowercase();
            if whisper_rs::get_lang_id(&code).is_none() {
                bail!("Whisper does not know the language code {code:?}");
            }
            code
        }
        None => "auto".to_string(),
    };
    // Whisper needs at least ~1 s; pad very short clips with silence rather than fail.
    let padded;
    let samples = if samples.len() < 16_000 {
        padded = [samples, &vec![0.0; 16_000 + 1_600 - samples.len()]].concat();
        &padded[..]
    } else {
        samples
    };

    let ctx = context(model_path)?;
    let mut state = ctx.create_state().map_err(|e| anyhow::anyhow!("{e:?}")).context("creating whisper state")?;

    let mut params = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: -1.0 });
    params.set_n_threads(thread_count(opts.threads));
    params.set_language(Some(&language));
    params.set_translate(false);
    params.set_no_context(true);
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    // Per-token t0/t1, for word timing (speaker assignment). Cheap; works with flash attention.
    params.set_token_timestamps(true);

    let mut progress: Progress = progress;
    let progress_ptr: *mut Progress = &mut progress;
    let cancel_flag: Arc<AtomicBool> = Arc::clone(cancel);
    // SAFETY: both user-data pointers outlive `state.full` below (stack local / owned Arc), and
    // the trampolines cast them back to exactly these types.
    unsafe {
        params.set_progress_callback(Some(on_progress));
        params.set_progress_callback_user_data(progress_ptr as *mut c_void);
        params.set_abort_callback(Some(on_abort));
        params.set_abort_callback_user_data(Arc::as_ptr(&cancel_flag) as *mut c_void);
    }

    let started = std::time::Instant::now();
    let result = state.full(params, samples);
    if cancelled(cancel) {
        bail!("cancelled");
    }
    result.map_err(|e| anyhow::anyhow!("{e:?}")).context("whisper transcription failed")?;
    drop(cancel_flag);

    let language = if language == "auto" {
        whisper_rs::get_lang_str(state.full_lang_id_from_state()).unwrap_or("und").to_string()
    } else {
        language
    };
    let eot = ctx.token_eot();
    let mut segments = Vec::new();
    for seg in state.as_iter() {
        let text = seg.to_str_lossy().map_err(|e| anyhow::anyhow!("{e:?}")).context("reading segment text")?;
        let (start_secs, end_secs) = (seg.start_timestamp() as f64 / 100.0, seg.end_timestamp() as f64 / 100.0);
        let tokens = (0..seg.n_tokens()).filter_map(|i| seg.get_token(i)).filter_map(|tok| {
            let d = tok.token_data();
            // Special tokens ([_BEG_], timestamps, EOT, …) have ids at or above EOT.
            if d.id >= eot {
                return None;
            }
            let bytes = tok.to_bytes().ok()?;
            Some((bytes.to_vec(), d.t0 as f64 / 100.0, d.t1 as f64 / 100.0))
        });
        let words = words_from_tokens(tokens, start_secs, end_secs);
        segments.push(Segment { start_secs, end_secs, text: text.trim().to_string(), words, speaker: None });
    }
    let audio_secs = samples.len() as f64 / 16_000.0;
    let elapsed = started.elapsed().as_secs_f64();
    log::info!(
        "transcribed {audio_secs:.1} s of {language} audio in {elapsed:.1} s (RTF {:.2}), {} segments",
        elapsed / audio_secs.max(0.001),
        segments.len()
    );
    progress(1.0);
    Ok(Transcript { language, segments })
}

/// Words from `(bytes, t0, t1)` tokens: a token whose bytes start with a space begins a new
/// word, any other token continues the current one. Bytes are joined before decoding, because
/// BPE tokens can split a UTF-8 character (Polish diacritics). Times are clamped to the
/// segment and made non-decreasing.
fn words_from_tokens(tokens: impl IntoIterator<Item = (Vec<u8>, f64, f64)>, seg_start: f64, seg_end: f64) -> Vec<Word> {
    let seg_end = seg_end.max(seg_start);
    let mut words: Vec<Word> = Vec::new();
    let mut current: Option<(Vec<u8>, f64, f64)> = None;
    let finish = |w: Option<(Vec<u8>, f64, f64)>, words: &mut Vec<Word>| {
        if let Some((bytes, start, end)) = w {
            let text = String::from_utf8_lossy(&bytes).trim().to_string();
            if !text.is_empty() {
                let floor = words.last().map_or(seg_start, |w| w.start);
                let start = start.clamp(seg_start, seg_end).max(floor);
                let end = end.clamp(start, seg_end);
                words.push(Word { start, end, text });
            }
        }
    };
    for (bytes, t0, t1) in tokens {
        if bytes.is_empty() {
            continue;
        }
        match current.as_mut() {
            Some((buf, _, end)) if bytes[0] != b' ' => {
                buf.extend_from_slice(&bytes);
                *end = end.max(t1);
            }
            _ => {
                finish(current.take(), &mut words);
                current = Some((bytes, t0, t1.max(t0)));
            }
        }
    }
    finish(current.take(), &mut words);
    reanchor_long_words(&mut words);
    words
}

/// A word longer than this has a smeared timestamp, not a slow speaker.
const MAX_WORD_SECS: f64 = 1.5;

/// whisper.cpp stretches the first token(s) of a segment over the silence (or hold music)
/// before the speech, e.g. `Dzień[0.0–13.6] dobry,[13.6–25.1] mówi[25.1–25.4]`. Re-anchor each
/// over-long word right before the word that follows it, with a length estimated from its
/// letters (a last word keeps its start instead).
fn reanchor_long_words(words: &mut [Word]) {
    let estimate = |w: &Word| (0.08 * w.text.chars().count() as f64).clamp(0.2, 1.0);
    for i in (0..words.len()).rev() {
        if words[i].end - words[i].start <= MAX_WORD_SECS {
            continue;
        }
        let len = estimate(&words[i]);
        if let Some(next_start) = words.get(i + 1).map(|n| n.start) {
            let end = next_start.max(words[i].start);
            words[i].start = (end - len).max(words[i].start);
            words[i].end = end;
        } else {
            words[i].end = words[i].start + len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_join_split_utf8_and_punctuation() {
        // "Dzień" split inside "ń" (0xC5 0x84), "," and "!" attached, a lone space ignored.
        let toks = vec![
            (b" Dzie\xC5".to_vec(), 0.0, 0.3),
            (b"\x84".to_vec(), 0.3, 0.4),
            (b",".to_vec(), 0.4, 0.4),
            (b" dobry".to_vec(), 0.5, 0.9),
            (b"!".to_vec(), 0.9, 1.0),
            (b" ".to_vec(), 1.0, 1.0),
        ];
        let words = words_from_tokens(toks, 0.0, 1.0);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Dzień,", "dobry!"]);
        assert_eq!((words[0].start, words[0].end), (0.0, 0.4));
        assert_eq!((words[1].start, words[1].end), (0.5, 1.0));
        // Smeared timestamps at a segment start are re-anchored before the next word.
        let toks = vec![
            (b" Dzie\xC5\x84".to_vec(), 0.0, 13.6),
            (b" dobry,".to_vec(), 13.6, 25.1),
            (b" m\xC3\xB3wi".to_vec(), 25.1, 25.4),
        ];
        let words = words_from_tokens(toks, 0.0, 26.0);
        let spans: Vec<(f64, f64)> = words.iter().map(|w| ((w.start * 100.0).round() / 100.0, (w.end * 100.0).round() / 100.0)).collect();
        assert_eq!(spans, [(24.22, 24.62), (24.62, 25.1), (25.1, 25.4)]);
        // Clamped into the segment.
        let words = words_from_tokens(vec![(b" a".to_vec(), 4.0, 9.0)], 5.0, 6.0);
        assert_eq!((words[0].start, words[0].end), (5.0, 6.0));
    }

    #[test]
    fn threads() {
        assert!((1..=8).contains(&thread_count(0)));
        assert_eq!(thread_count(3), 3);
    }

    #[test]
    fn rejects_unknown_language_without_loading() {
        let cancel: Cancel = Default::default();
        let err = transcribe(
            Path::new("/nonexistent"),
            &[0.0; 16_000],
            &TranscribeOptions { language: Some("xx".into()), threads: 0 },
            &mut |_| {},
            &cancel,
        )
        .unwrap_err();
        assert!(err.to_string().contains("xx"), "{err}");
    }
}
