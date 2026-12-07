//! whisper.cpp transcription with a process-wide model cache.

use crate::{Segment, Transcript};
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
    // Metal and CPU, and we do not use DTW token timestamps, which it disables.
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
    let mut segments = Vec::new();
    for seg in state.as_iter() {
        let text = seg.to_str_lossy().map_err(|e| anyhow::anyhow!("{e:?}")).context("reading segment text")?;
        segments.push(Segment {
            start_secs: seg.start_timestamp() as f64 / 100.0,
            end_secs: seg.end_timestamp() as f64 / 100.0,
            text: text.trim().to_string(),
        });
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

#[cfg(test)]
mod tests {
    use super::*;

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
