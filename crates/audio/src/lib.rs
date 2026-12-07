//! Audio handling for Notkara: probing, recording time, copying, MP3 conversion and
//! decoding to 16 kHz mono for transcription.
//!
//! Speech preparation (loudness, leveler, denoise, limiter) for transcription and
//! diarization lives in [`load_prepared`]; see `docs/research/audio-preprocessing.md`.
//!
//! CONTRACT: the signatures of [`probe`], [`recording_time`], [`copy_original`],
//! [`convert_to_mp3`], [`export_clean_mp3`], [`load_mono_16k`], [`load_prepared`] and
//! [`set_title_tag`] are used by
//! `notkara-engine`. Never writes to a source file (recorders are read-only to this app):
//! every output goes to a hidden temporary file beside the destination and is renamed into
//! place only when complete.

mod clean;
mod decode;
#[cfg(feature = "denoise")]
mod denoise;
mod fsutil;
mod metadata;
mod mp3;
mod resample;

use anyhow::{Context, Result};
use chrono::NaiveDateTime;
use notkara_core::{Cancel, Mp3Quality, Progress};
use std::path::Path;
use symphonia::core::formats::TrackType;

pub use clean::{
    AUTO_DENOISE_SNR_DB, CleanOptions, CleanStats, Denoise, LIMIT_DBFS, LISTEN_STRONG_BELOW_SNR_DB,
    LISTEN_TARGET_LUFS, MAX_GAIN_DB, Prepared, TARGET_LUFS, export_clean_mp3, load_prepared,
    write_wav_16k,
};
pub use metadata::{RiffChunk, wav_chunks};
pub use mp3::Mp3Tags;

/// Sample rate expected by Whisper-style speech recognisers.
pub const ASR_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioInfo {
    pub duration_secs: f64,
    pub sample_rate: u32,
    pub channels: u16,
    /// Lowercase codec/container name, e.g. `"pcm"`, `"mp3"`, `"aac"`.
    pub codec: String,
}

/// Read duration and format without decoding the whole file.
///
/// Uses the container headers; when they carry no length (e.g. an MP3 without a Xing
/// header), the packets are scanned (demuxed, not decoded) to sum their durations.
pub fn probe(path: &Path) -> Result<AudioInfo> {
    let mut format = decode::open_format(path)?;
    let track = format
        .default_track(TrackType::Audio)
        .with_context(|| format!("{} has no audio track", path.display()))?
        .clone();
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .with_context(|| format!("{} has no audio codec parameters", path.display()))?;
    let codec = symphonia::default::get_codecs()
        .get_audio_decoder(params.codec)
        .map(|d| d.codec.info.short_name.to_ascii_lowercase())
        .map(|n| if n.starts_with("pcm") { "pcm".to_string() } else { n })
        .unwrap_or_else(|| "unknown".to_string());
    let channels = params.channels.as_ref().map(|c| c.count()).unwrap_or(0);
    let sample_rate = params.sample_rate.unwrap_or(0);

    let duration_secs = match (sample_rate, decode::track_frames(&track, sample_rate.max(1))) {
        (r, Some(frames)) if r > 0 => frames as f64 / f64::from(r),
        _ => {
            // Sum packet durations (cheap: no decoding).
            let mut ticks: u64 = 0;
            while let Ok(Some(p)) = format.next_packet() {
                if p.track_id == track.id {
                    ticks += p.dur.get();
                }
            }
            match track.time_base {
                Some(tb) => tb
                    .calc_time(symphonia::core::units::Timestamp::new(ticks as i64))
                    .map(|t| t.as_secs_f64())
                    .unwrap_or(0.0),
                None if sample_rate > 0 => ticks as f64 / f64::from(sample_rate),
                None => 0.0,
            }
        }
    };
    Ok(AudioInfo {
        duration_secs,
        sample_rate,
        channels: u16::try_from(channels).unwrap_or(u16::MAX),
        codec,
    })
}

/// When the recording started: BWF `bext` origination date/time, iXML, or ID3/MP4 tags;
/// `None` when the file carries none (the caller then falls back to the file's mtime).
///
/// Times are local wall-clock times as the recorder wrote them (MP4 UTC times are converted
/// to local time).
pub fn recording_time(path: &Path) -> Option<NaiveDateTime> {
    metadata::recording_time(path)
}

/// Copy `src` to `dst` unchanged: to a temporary file beside `dst`, then rename. Keeps the
/// source's modification time. Reports progress by bytes.
pub fn copy_original(src: &Path, dst: &Path, progress: Progress, cancel: &Cancel) -> Result<()> {
    fsutil::copy_file(src, dst, progress, cancel)
}

/// Decode `src` and encode a LAME VBR MP3 at `dst` (temporary file, then rename). Keeps the
/// channel count (mono stays mono) and sample rate when MP3 supports it. Writes an ID3v2 tag
/// with `title` when given.
pub fn convert_to_mp3(
    src: &Path,
    dst: &Path,
    quality: Mp3Quality,
    title: Option<&str>,
    progress: Progress,
    cancel: &Cancel,
) -> Result<()> {
    convert_to_mp3_tagged(src, dst, quality, &Mp3Tags { title, recorded: None }, progress, cancel)
}

/// Like [`convert_to_mp3`], with full tag control (title and recording time, `TDRC`).
///
/// More than two channels are downmixed to stereo; sample rates MP3 cannot carry are
/// resampled to the nearest legal rate (preferring 48 kHz / 44.1 kHz).
pub fn convert_to_mp3_tagged(
    src: &Path,
    dst: &Path,
    quality: Mp3Quality,
    tags: &Mp3Tags<'_>,
    progress: Progress,
    cancel: &Cancel,
) -> Result<()> {
    mp3::convert(src, dst, quality, tags, progress, cancel)
}

/// Decode any supported file to mono 16 kHz `f32` (for Whisper), with a good resampler.
///
/// Channels are averaged; samples are in `-1.0..=1.0`. No cleanup ([`CleanOptions::OFF`]):
/// the level is unchanged unless the file peaks above −1 dBFS (float recordings can exceed
/// full scale), in which case it is turned down to fit instead of being clipped; a −1 dBFS
/// look-ahead limiter catches the rest. The file is streamed; only the output is held.
pub fn load_mono_16k(path: &Path, progress: Progress, cancel: &Cancel) -> Result<Vec<f32>> {
    Ok(load_prepared(path, &CleanOptions::OFF, progress, cancel)?.whisper)
}

/// Write/replace the ID3 title (MP3 only; other formats are left alone).
pub fn set_title_tag(path: &Path, title: &str) -> Result<()> {
    let is_mp3 = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mp3"));
    if !is_mp3 {
        return Ok(());
    }
    mp3::set_title(path, title)
}
