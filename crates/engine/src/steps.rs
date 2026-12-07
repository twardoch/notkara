//! The seam between the pipeline and the crates that do the real work. The pipeline only talks
//! to `dyn Steps`, so tests can swap in a fake that needs no models, codecs or recorders.

use anyhow::Result;
use chrono::NaiveDateTime;
use notkara_asr::{TranscribeOptions, Transcript};
use notkara_core::{AsrModel, Cancel, GgufModel, LlmChoice, Mp3Quality, NoteStyle, Progress, Volume};
use notkara_llm::Prettified;
use notkara_notes::NoteMeta;
use std::path::{Path, PathBuf};

pub(crate) trait Steps: Send + Sync {
    fn list_volumes(&self) -> Vec<Volume>;
    fn scan_recordings(&self, volume: &Volume) -> std::io::Result<Vec<PathBuf>>;
    fn recording_time(&self, path: &Path) -> Option<NaiveDateTime>;
    fn duration_secs(&self, path: &Path) -> Option<f64>;
    fn copy_original(&self, src: &Path, dst: &Path, progress: Progress, cancel: &Cancel) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn convert_to_mp3(&self, src: &Path, dst: &Path, quality: Mp3Quality, title: Option<&str>, recorded: Option<NaiveDateTime>, progress: Progress, cancel: &Cancel) -> Result<()>;
    fn set_title_tag(&self, path: &Path, title: &str) -> Result<()>;
    fn asr_model_cached(&self, model: AsrModel) -> bool;
    fn ensure_asr_model(&self, model: AsrModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf>;
    fn decode(&self, path: &Path, progress: Progress, cancel: &Cancel) -> Result<Vec<f32>>;
    fn transcribe(&self, model_path: &Path, samples: &[f32], opts: &TranscribeOptions, progress: Progress, cancel: &Cancel) -> Result<Transcript>;
    fn llm_available(&self, choice: LlmChoice) -> bool;
    /// The GGUF model that must be downloaded before `prettify` can run, if any.
    fn llm_missing(&self, choice: LlmChoice) -> Option<GgufModel>;
    fn ensure_llm_model(&self, model: GgufModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf>;
    fn prettify(&self, choice: LlmChoice, transcript: &str, language: &str, progress: Progress, cancel: &Cancel) -> Result<Prettified>;
    fn render_html(&self, markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> String;
    fn render_pdf(&self, markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> Result<Vec<u8>>;
}

/// The real implementation: the other workspace crates.
pub(crate) struct RealSteps;

impl Steps for RealSteps {
    fn list_volumes(&self) -> Vec<Volume> {
        notkara_core::volumes::list_volumes()
    }

    fn scan_recordings(&self, volume: &Volume) -> std::io::Result<Vec<PathBuf>> {
        notkara_core::volumes::scan_recordings(volume)
    }

    fn recording_time(&self, path: &Path) -> Option<NaiveDateTime> {
        notkara_audio::recording_time(path)
    }

    fn duration_secs(&self, path: &Path) -> Option<f64> {
        notkara_audio::probe(path).ok().map(|i| i.duration_secs).filter(|d| d.is_finite() && *d > 0.0)
    }

    fn copy_original(&self, src: &Path, dst: &Path, progress: Progress, cancel: &Cancel) -> Result<()> {
        notkara_audio::copy_original(src, dst, progress, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_to_mp3(&self, src: &Path, dst: &Path, quality: Mp3Quality, title: Option<&str>, recorded: Option<NaiveDateTime>, progress: Progress, cancel: &Cancel) -> Result<()> {
        notkara_audio::convert_to_mp3_tagged(src, dst, quality, &notkara_audio::Mp3Tags { title, recorded }, progress, cancel)
    }

    fn set_title_tag(&self, path: &Path, title: &str) -> Result<()> {
        notkara_audio::set_title_tag(path, title)
    }

    fn asr_model_cached(&self, model: AsrModel) -> bool {
        notkara_asr::cached_model(model).is_some()
    }

    fn ensure_asr_model(&self, model: AsrModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
        notkara_asr::ensure_model(model, progress, cancel)
    }

    fn decode(&self, path: &Path, progress: Progress, cancel: &Cancel) -> Result<Vec<f32>> {
        notkara_audio::load_mono_16k(path, progress, cancel)
    }

    fn transcribe(&self, model_path: &Path, samples: &[f32], opts: &TranscribeOptions, progress: Progress, cancel: &Cancel) -> Result<Transcript> {
        notkara_asr::transcribe(model_path, samples, opts, progress, cancel)
    }

    fn llm_available(&self, choice: LlmChoice) -> bool {
        notkara_llm::available(choice)
    }

    fn llm_missing(&self, choice: LlmChoice) -> Option<GgufModel> {
        match choice {
            LlmChoice::Gguf(m) if notkara_llm::cached_model(m).is_none() => Some(m),
            _ => None,
        }
    }

    fn ensure_llm_model(&self, model: GgufModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
        notkara_llm::ensure_model(model, progress, cancel)
    }

    fn prettify(&self, choice: LlmChoice, transcript: &str, language: &str, progress: Progress, cancel: &Cancel) -> Result<Prettified> {
        notkara_llm::prettify(choice, transcript, language, progress, cancel)
    }

    fn render_html(&self, markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> String {
        notkara_notes::render_html(markdown, meta, style)
    }

    fn render_pdf(&self, markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> Result<Vec<u8>> {
        notkara_notes::render_pdf(markdown, meta, style)
    }
}
