//! Streaming decoder on top of symphonia: open any supported file and pull interleaved `f32`
//! blocks one packet at a time, so memory stays bounded however long the recording is.

use anyhow::{Context, Result, anyhow, bail};
use std::fs::File;
use std::path::Path;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, Track, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::Timestamp;

/// Open `path` with symphonia's probe, using the extension as a hint.
pub(crate) fn open_format(path: &Path) -> Result<Box<dyn FormatReader>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .with_context(|| format!("unsupported or unreadable audio file {}", path.display()))
}

/// Number of frames of `track`, from the container (`num_frames`, or `duration` × time base).
pub(crate) fn track_frames(track: &Track, sample_rate: u32) -> Option<u64> {
    if let Some(n) = track.num_frames.filter(|&n| n > 0) {
        return Some(n);
    }
    let dur = track.duration?.get();
    let tb = track.time_base?;
    let secs = tb.calc_time(Timestamp::new(i64::try_from(dur).ok()?))?.as_secs_f64();
    (secs > 0.0).then(|| (secs * f64::from(sample_rate)).round() as u64)
}

/// A decoder that yields interleaved `f32` samples in `-1.0..=1.0`.
pub(crate) struct Source {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track_id: u32,
    /// Sample rate of the decoded audio, in Hz.
    pub sample_rate: u32,
    /// Channel count of every block returned by [`Source::next_block`].
    pub channels: usize,
    /// Total frames when the container knows it (used for progress).
    pub total_frames: Option<u64>,
    buf: Vec<f32>,
    remix: Vec<f32>,
    /// First block, decoded early to learn the format when the container did not say.
    pending: bool,
}

impl Source {
    /// Open `path` and prepare the default audio track for decoding.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let format = open_format(path)?;
        let track = format
            .default_track(TrackType::Audio)
            .with_context(|| format!("{} has no audio track", path.display()))?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .with_context(|| format!("{} has no audio codec parameters", path.display()))?
            .clone();
        let track_id = track.id;
        let sample_rate = params.sample_rate.unwrap_or(0);
        let channels = params.channels.as_ref().map(|c| c.count()).unwrap_or(0);
        let total_frames = if sample_rate > 0 { track_frames(track, sample_rate) } else { None };
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .with_context(|| format!("no decoder for the audio in {}", path.display()))?;
        let mut src = Self {
            format,
            decoder,
            track_id,
            sample_rate,
            channels,
            total_frames,
            buf: Vec::new(),
            remix: Vec::new(),
            pending: false,
        };
        if src.sample_rate == 0 || src.channels == 0 {
            // Learn the format from the first decoded block.
            src.channels = 0;
            if src.decode_next()?.is_none() {
                bail!("{} contains no audio", path.display());
            }
            src.pending = true;
        }
        if src.sample_rate == 0 || src.channels == 0 {
            bail!("{}: cannot determine sample rate or channel count", path.display());
        }
        Ok(src)
    }

    /// Decode the next packet into `self.buf`. Returns the number of frames, `None` at the end.
    fn decode_next(&mut self) -> Result<Option<usize>> {
        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => return Ok(None),
                // A broken tail (truncated recording) ends the stream rather than failing it.
                Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Ok(None);
                }
                Err(SymError::ResetRequired) => {
                    bail!("the audio stream changes format mid-file, which is not supported")
                }
                Err(e) => return Err(anyhow!(e).context("cannot read audio packet")),
            };
            if packet.track_id != self.track_id {
                continue;
            }
            let decoded = match self.decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymError::DecodeError(e)) => {
                    log::warn!("skipping undecodable audio packet: {e}");
                    continue;
                }
                Err(SymError::IoError(e)) => {
                    log::warn!("skipping audio packet after I/O error: {e}");
                    continue;
                }
                Err(e) => return Err(anyhow!(e).context("cannot decode audio")),
            };
            let frames = decoded.frames();
            if frames == 0 {
                continue;
            }
            let spec_channels = decoded.spec().channels().count();
            if self.sample_rate == 0 {
                self.sample_rate = decoded.spec().rate();
            }
            decoded.copy_to_vec_interleaved::<f32>(&mut self.buf);
            if self.channels == 0 {
                self.channels = spec_channels;
            } else if spec_channels != self.channels && spec_channels > 0 {
                // Rare: the channel layout changed mid-stream. Map onto the original layout.
                self.remix.clear();
                for frame in self.buf.chunks_exact(spec_channels) {
                    for c in 0..self.channels {
                        self.remix.push(frame[c.min(spec_channels - 1)]);
                    }
                }
                std::mem::swap(&mut self.buf, &mut self.remix);
            }
            return Ok(Some(frames));
        }
    }

    /// The next block of interleaved samples (`channels` per frame), or `None` at the end.
    pub(crate) fn next_block(&mut self) -> Result<Option<&[f32]>> {
        if self.pending {
            self.pending = false;
            return Ok(Some(&self.buf));
        }
        Ok(self.decode_next()?.map(|_| self.buf.as_slice()))
    }
}
