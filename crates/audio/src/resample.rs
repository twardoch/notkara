//! Streaming, high-quality sample-rate conversion with rubato's windowed-sinc resampler.
//!
//! Input arrives in arbitrary block sizes; the resampler consumes fixed-size chunks. The
//! wrapper buffers the remainder, trims the filter delay at the start and flushes the tail, so
//! the output has exactly `round(input_frames × ratio)` frames, aligned with the input.

use anyhow::{Context, Result};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

/// Input frames handed to the resampler per call.
const CHUNK: usize = 4096;

/// Converts interleaved `f32` audio from one sample rate to another, block by block.
pub(crate) struct StreamResampler {
    inner: Async<f32>,
    channels: usize,
    ratio: f64,
    /// Interleaved input not consumed yet.
    pending: Vec<f32>,
    /// Scratch output buffer (interleaved), sized for one chunk.
    out: Vec<f32>,
    /// Output frames still to drop (the filter delay).
    to_trim: usize,
    in_frames: u64,
    out_frames: u64,
}

impl StreamResampler {
    /// A resampler from `from` Hz to `to` Hz for `channels` interleaved channels.
    pub(crate) fn new(from: u32, to: u32, channels: usize) -> Result<Self> {
        let ratio = f64::from(to) / f64::from(from);
        let params = SincInterpolationParameters::new(256, WindowFunction::BlackmanHarris2)
            .oversampling_factor(256)
            .interpolation(SincInterpolationType::Cubic);
        let inner = Async::<f32>::new_sinc(ratio, 1.0, &params, CHUNK, channels, FixedAsync::Input)
            .with_context(|| format!("cannot create resampler {from} Hz → {to} Hz"))?;
        let out = vec![0.0; inner.output_frames_max() * channels];
        let to_trim = inner.output_delay();
        Ok(Self {
            inner,
            channels,
            ratio,
            pending: Vec::with_capacity(CHUNK * channels * 2),
            out,
            to_trim,
            in_frames: 0,
            out_frames: 0,
        })
    }

    /// Feed interleaved input; resampled output is passed to `sink` (possibly several times).
    pub(crate) fn push(&mut self, input: &[f32], sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        self.in_frames += (input.len() / self.channels) as u64;
        self.pending.extend_from_slice(input);
        let mut consumed = 0usize; // in samples
        loop {
            let need = self.inner.input_frames_next();
            let avail = (self.pending.len() - consumed) / self.channels;
            if avail < need {
                break;
            }
            let start = consumed;
            let end = start + need * self.channels;
            let n_in = self.run(start, end, None, sink)?;
            consumed += n_in * self.channels;
        }
        self.pending.drain(..consumed);
        Ok(())
    }

    /// Process the buffered tail and flush the filter, emitting the final output frames.
    pub(crate) fn finish(mut self, sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let expected = (self.in_frames as f64 * self.ratio).round() as u64;
        let left = self.pending.len() / self.channels;
        if left > 0 {
            let end = left * self.channels;
            self.run(0, end, Some(left), sink)?;
        }
        // Pump silence until the delayed tail has come out.
        let mut guard = 0;
        while self.out_frames < expected && guard < 64 {
            self.run(0, 0, Some(0), sink)?;
            guard += 1;
        }
        Ok(())
    }

    /// Run one resampler call over `pending[start..end]` and emit the trimmed output.
    fn run(
        &mut self,
        start: usize,
        end: usize,
        partial: Option<usize>,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<usize> {
        let ch = self.channels;
        // With `partial_len` the input adapter must still span a full chunk; pad with zeros.
        let padded;
        let input: &[f32] = if partial.is_some() {
            let need = self.inner.input_frames_next() * ch;
            let mut v = vec![0.0f32; need.max(end - start)];
            v[..end - start].copy_from_slice(&self.pending[start..end]);
            padded = v;
            &padded
        } else {
            &self.pending[start..end]
        };
        let in_frames = input.len() / ch;
        let input = InterleavedSlice::new(input, ch, in_frames).context("resampler input")?;
        let out_cap = self.out.len() / ch;
        let mut output =
            InterleavedSlice::new_mut(&mut self.out, ch, out_cap).context("resampler output")?;
        let indexing = Indexing { partial_len: partial, ..Indexing::new() };
        let (n_in, n_out) = self
            .inner
            .process_into_buffer(&input, &mut output, Some(&indexing))
            .context("resampling failed")?;
        let skip = self.to_trim.min(n_out);
        self.to_trim -= skip;
        let expected_total = if partial.is_some() {
            Some((self.in_frames as f64 * self.ratio).round() as u64)
        } else {
            None
        };
        let mut emit = n_out - skip;
        if let Some(total) = expected_total {
            emit = emit.min(total.saturating_sub(self.out_frames) as usize);
        }
        if emit > 0 {
            sink(&self.out[skip * ch..(skip + emit) * ch])?;
            self.out_frames += emit as u64;
        }
        Ok(n_in)
    }
}

/// True when `rate` is a sample rate MPEG-1/2/2.5 Layer III can encode.
pub(crate) fn is_mp3_rate(rate: u32) -> bool {
    matches!(rate, 8000 | 11025 | 12000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000)
}

/// The MP3-legal rate to convert `rate` to: itself if legal; 44.1 kHz for the 44.1k family
/// above 48 kHz; otherwise the smallest legal rate not below it (never above 48 kHz).
pub(crate) fn mp3_target_rate(rate: u32) -> u32 {
    if is_mp3_rate(rate) {
        return rate;
    }
    if rate > 48000 {
        return if rate.is_multiple_of(11025) { 44100 } else { 48000 };
    }
    const LEGAL: [u32; 9] = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000];
    LEGAL.into_iter().find(|&r| r >= rate).unwrap_or(48000)
}
