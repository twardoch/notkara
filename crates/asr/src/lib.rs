//! Transcription. CONTRACT: signatures below are used by `notkara-engine`.
//!
//! - [`cached_model`] / [`ensure_model`]: whisper.cpp ggml models from `ggerganov/whisper.cpp`,
//!   stored in the standard Hugging Face hub cache (the layout `huggingface_hub` writes), so the
//!   files are shared with every other HF-aware tool on the machine.
//! - [`transcribe`]: whisper.cpp via `whisper-rs` (Metal on macOS, CPU elsewhere), with a
//!   process-wide cache of the loaded model.
//! - [`Transcript::to_text`]: segments joined into readable paragraphs, hallucination junk removed.
//! - [`assign_speakers`] + [`Transcript::to_text_with_speakers`]: speaker turns from diarization
//!   (`notkara-diarize`, which depends on this crate and re-exports [`SpeakerTurn`]) merged in
//!   at word level, rendered as `Label: text` paragraphs.
//! - [`cached_snapshot`] / [`download_snapshot`]: multi-file, revision-pinned downloads into the
//!   same hub cache (used by `notkara-diarize`).

mod model;
mod speakers;
mod text;
mod whisper;

use notkara_core::AsrModel;
use serde::{Deserialize, Serialize};

pub use model::{cached_model, cached_snapshot, download_snapshot, ensure_model, hub_cache_dir};
pub use speakers::assign_speakers;
pub use whisper::{TranscribeOptions, transcribe, unload_model};

/// One stretch of recognised speech, with its position in the audio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
    /// The segment's words with their timing (whisper.cpp token timestamps, ±0.2–0.5 s).
    /// Empty when unknown.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
    /// Who speaks, 1-based in order of first appearance; set by [`assign_speakers`] when it
    /// finds two or more speakers (each segment is then one speaker turn). `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<u32>,
}

impl Segment {
    /// A segment without word timing or speaker.
    pub fn new(start_secs: f64, end_secs: f64, text: impl Into<String>) -> Self {
        Self { start_secs, end_secs, text: text.into(), words: Vec::new(), speaker: None }
    }
}

/// One word (with any punctuation attached to it, e.g. `"dobry,"`) and its timing in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// One stretch of speech by one speaker, from diarization: seconds from the start of the
/// recording; `speaker` is 1-based, numbered in order of first appearance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeakerTurn {
    pub start: f64,
    pub end: f64,
    pub speaker: u32,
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

    /// True when [`assign_speakers`] labelled the segments (two or more speakers).
    pub fn has_speakers(&self) -> bool {
        self.segments.iter().any(|s| s.speaker.is_some())
    }

    /// The `.txt` contents with speakers: one paragraph per speaker turn, `Label: text`, where
    /// `label(n)` names speaker `n` (1-based), e.g. `|n| format!("Mówca {n}")`. A long turn
    /// continues in further paragraphs (without the label) by the same rules as
    /// [`Self::to_text`]; junk is dropped the same way. Without speaker labels this is exactly
    /// [`Self::to_text`].
    pub fn to_text_with_speakers(&self, label: impl Fn(u32) -> String) -> String {
        if !self.has_speakers() {
            return self.to_text();
        }
        text::to_text_with_speakers(&self.segments, &label)
    }
}

/// Hugging Face repo id of the whisper.cpp ggml models (re-exported for convenience).
pub const MODEL_REPO: &str = AsrModel::REPO;
