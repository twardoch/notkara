//! Transcription. CONTRACT: signatures below are used by `notkara-engine`.
//!
//! - [`cached_model`] / [`ensure_model`]: whisper.cpp ggml models from `ggerganov/whisper.cpp`,
//!   stored in the standard Hugging Face hub cache (the layout `huggingface_hub` writes), so the
//!   files are shared with every other HF-aware tool on the machine.
//! - [`transcribe`]: whisper.cpp via `whisper-rs` (Metal on macOS, CPU elsewhere), with a
//!   process-wide cache of the loaded model.
//! - [`Transcript::to_text`]: segments joined into readable paragraphs, hallucination junk removed.

mod model;
mod text;
mod whisper;

use notkara_core::AsrModel;
use serde::{Deserialize, Serialize};

pub use model::{cached_model, ensure_model, hub_cache_dir};
pub use whisper::{TranscribeOptions, transcribe, unload_model};

/// One stretch of recognised speech, with its position in the audio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    /// ISO 639-1 code detected or forced, e.g. `"pl"`.
    pub language: String,
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// The `.txt` file's contents: segments joined into paragraphs (a new paragraph after a
    /// pause of 2 s or more, or at a sentence end once a paragraph has ~6 sentences or ~120
    /// words), whitespace collapsed, one blank line between paragraphs, trailing newline.
    /// Whisper's hallucination junk (`[BLANK_AUDIO]`, `(music)`, subtitle credits, a line
    /// repeated three or more times in a row) is dropped. Empty when nothing was said.
    pub fn to_text(&self) -> String {
        text::to_text(&self.segments)
    }
}

/// Hugging Face repo id of the whisper.cpp ggml models (re-exported for convenience).
pub const MODEL_REPO: &str = AsrModel::REPO;
