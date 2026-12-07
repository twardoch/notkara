//! Speech preparation for transcription and diarization: loudness normalization, a gentle
//! speech leveler, optional neural denoising and a peak limiter.
//!
//! Design: `docs/research/audio-preprocessing.md`. Everything stays in `f32` without clamping
//! until the final limiter, so float recordings above full scale (Zoom Instamic files peak at
//! +16…+21 dBFS) are never hard-clipped.
//!
//! Chain:
//! 1. decode + downmix (values above 1.0 kept), non-finite samples → 0;
//! 2. 80 Hz Butterworth high-pass (also removes DC) — when `normalize` is on;
//! 3. measure (same pass): EBU R128 integrated loudness, sample peak and an SNR estimate
//!    (P90 − P10 of 20 ms frame levels), while resampling to 16 kHz;
//! 4. static gain to −20 LUFS (±30 dB); with `normalize` off, only a gain *down* so that the
//!    peak fits under −1 dBFS ("gain to fit");
//! 5. denoise (transcription path only): a second decode pass at 48 kHz through
//!    DeepFilterNet3 with an attenuation limit (never full suppression);
//! 6. leveler (transcription path only): slow 3 s speech-gated loudness rider, −6…+10 dB,
//!    holds in pauses;
//! 7. look-ahead peak limiter at −1 dBFS on the 16 kHz output (the clamp after it is only a
//!    NaN/overflow guard).
//!
//! Memory: the file is streamed; only the 16 kHz outputs are held (≈ 230 MB per hour each).

#[cfg(feature = "denoise")]
use crate::denoise::{DF_RATE, DfEngine};
use crate::{ASR_SAMPLE_RATE, Mp3Tags, decode, fsutil, mp3, resample};
use anyhow::{Context, Result};
use ebur128::{EbuR128, Mode};
use notkara_core::{Cancel, Mp3Quality, Progress, cancelled};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

/// Loudness the static gain aims for (LUFS, integrated, gated).
pub const TARGET_LUFS: f64 = -20.0;
/// Largest static gain, up or down (dB).
pub const MAX_GAIN_DB: f64 = 30.0;
/// Output peak ceiling of the limiter (dBFS).
pub const LIMIT_DBFS: f64 = -1.0;
/// "Auto" denoise applies Light below this estimated SNR (dB).
pub const AUTO_DENOISE_SNR_DB: f64 = 12.0;
/// High-pass corner frequency (Hz): below Polish male F0, removes rumble, wind and thumps.
const HPF_HZ: f64 = 80.0;
/// Files quieter than this (integrated) are treated as silence: no loudness gain.
const SILENCE_LUFS: f64 = -60.0;
/// Reported instead of −∞ (silence), so the stats serialize as JSON numbers.
const FLOOR_DB: f64 = -120.0;
/// Reported SNR when it cannot be estimated (too little signal) or is very high.
const MAX_SNR_DB: f64 = 60.0;
/// Loudness of the "Clean" listening MP3 ([`export_clean_mp3`]), LUFS.
pub const LISTEN_TARGET_LUFS: f64 = -16.0;
/// Limiter ceiling before MP3 encoding: 1 dB below [`LIMIT_DBFS`], so that the decoded MP3
/// (the codec overshoots a little) still peaks at or below −1 dBFS.
const LISTEN_CEILING_DBFS: f64 = -2.0;
/// The listening copy uses Strong denoise below this estimated SNR (dB), Light otherwise.
pub const LISTEN_STRONG_BELOW_SNR_DB: f64 = 6.0;

/// Neural noise reduction for the transcription path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Denoise {
    /// Never denoise.
    #[default]
    Off,
    /// Light denoise, only when the file is noisy (estimated SNR below
    /// [`AUTO_DENOISE_SNR_DB`]).
    Auto,
    /// Always denoise, noise attenuated by at most 12 dB (about 25 % of the original mixed back).
    Light,
    /// Always denoise, at most 18 dB attenuation.
    Strong,
}

impl Denoise {
    /// Attenuation limit in dB for a mode that actually denoises.
    fn atten_limit_db(self) -> Option<f32> {
        match self {
            Denoise::Light => Some(12.0),
            Denoise::Strong => Some(18.0),
            Denoise::Off | Denoise::Auto => None,
        }
    }
}

/// What [`load_prepared`] does besides decoding. Every combination is peak-safe (never clips).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanOptions {
    /// 80 Hz high-pass plus static gain to −20 LUFS. When off, the signal is untouched except
    /// for a gain *down* if it would otherwise peak above −1 dBFS.
    pub normalize: bool,
    /// Gentle speech leveler (transcription output only).
    pub level: bool,
    /// Neural denoising (transcription output only).
    pub denoise: Denoise,
}

impl CleanOptions {
    /// Plain decode: no filtering, no loudness change, no leveling, no denoise — only the
    /// anti-clipping gain/limiter. This is what [`crate::load_mono_16k`] uses.
    pub const OFF: Self = Self { normalize: false, level: false, denoise: Denoise::Off };

    /// Map the single user switch (`TranscriptAction.clean_audio`): `true` → normalize +
    /// level + `Denoise::Auto`; `false` → [`CleanOptions::OFF`].
    pub fn from_switch(clean_audio: bool) -> Self {
        if clean_audio {
            Self { normalize: true, level: true, denoise: Denoise::Auto }
        } else {
            Self::OFF
        }
    }
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self::from_switch(true)
    }
}

/// Measurements and decisions of one [`load_prepared`] run; store it with the ToC entry so
/// the UI can show "noisy" and Redo can reproduce or override the settings.
///
/// All values are finite (silence is reported as −120), so they serialize as JSON numbers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CleanStats {
    /// Integrated loudness of the source (after the high-pass, before any gain), LUFS.
    pub integrated_lufs: f64,
    /// Sample peak of the source (after the high-pass, before any gain), dBFS; can be > 0
    /// for float recordings.
    pub peak_dbfs: f64,
    /// Estimated speech-to-noise ratio (P90 − P10 of 20 ms frame levels), dB, capped at 60.
    pub est_snr_db: f64,
    /// Static gain applied to both outputs, dB.
    pub gain_db: f64,
    /// Strength actually applied to the transcription output (`Light`/`Strong`), or `None`.
    pub denoised: Option<Denoise>,
    /// Whether the leveler ran on the transcription output.
    #[serde(default)]
    pub leveled: bool,
}

/// Prepared 16 kHz mono audio.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// For speech recognition: gain, [denoise], [leveler], limiter. Mono, 16 kHz, `-1..=1`.
    pub whisper: Vec<f32>,
    /// For diarization, when it differs from `whisper` (only when denoising was applied):
    /// gain + limiter, no denoise, no leveler. `None` = use `whisper` (the leveler is a slow
    /// gain, harmless for diarization, whose models normalize level anyway).
    pub diarize: Option<Vec<f32>>,
    /// What was measured and done.
    pub stats: CleanStats,
}

impl Prepared {
    /// The samples to give the diarizer (`diarize`, or `whisper` when they are the same).
    pub fn diarize_samples(&self) -> &[f32] {
        self.diarize.as_deref().unwrap_or(&self.whisper)
    }
}

/// Decode `path` and prepare mono 16 kHz audio for transcription and diarization.
///
/// `progress` receives one weighted fraction `0..=1` for the whole step; `cancel` is checked
/// every decoded block (and every frame batch inside the denoiser). The source is only read.
///
/// Cost: one decode pass; a second pass at 48 kHz only when denoising (DeepFilterNet3 runs on
/// all cores but one: roughly 2–3 min for 2 h of audio on an 8-core Apple M2).
pub fn load_prepared(
    path: &Path,
    opts: &CleanOptions,
    progress: &mut dyn FnMut(f32),
    cancel: &Cancel,
) -> Result<Prepared> {
    progress(0.0);
    let may_denoise = opts.denoise != Denoise::Off && cfg!(feature = "denoise");
    let p1_weight = if may_denoise { 0.15 } else { 0.9 };

    // Pass 1: decode → [HPF] → measure, and resample to 16 kHz (no gain yet).
    let mut base = Vec::new();
    let m = {
        let mut p = |f: f32| progress(f * p1_weight);
        measure(path, opts.normalize, Some(&mut base), None, &mut p, cancel)?
    };

    let peak_db = lin_to_db(m.peak);
    let gain_db = if opts.normalize && m.integrated.is_finite() && m.integrated >= SILENCE_LUFS {
        (TARGET_LUFS - m.integrated).clamp(-MAX_GAIN_DB, MAX_GAIN_DB)
    } else if peak_db > LIMIT_DBFS {
        // Gain to fit: a linear gain down is distortion-free, unlike limiting +20 dB overs.
        (LIMIT_DBFS - peak_db).max(-60.0)
    } else {
        0.0
    };
    let gain = db_to_lin(gain_db) as f32;
    if gain != 1.0 {
        for s in &mut base {
            *s *= gain;
        }
    }

    let wanted = match opts.denoise {
        Denoise::Off => None,
        Denoise::Auto => (m.snr_db < AUTO_DENOISE_SNR_DB).then_some(Denoise::Light),
        d => Some(d),
    };
    let denoised = match wanted {
        Some(d) if cfg!(feature = "denoise") => Some(d),
        Some(d) => {
            log::info!("denoise {d:?} requested, but notkara-audio was built without the `denoise` feature");
            None
        }
        None => None,
    };

    let (mut whisper, mut diarize) = match denoised {
        Some(d) => {
            let lim = d.atten_limit_db().context("denoise strength")?;
            // Keep the denoiser input below full scale (DeepFilterNet expects |x| < 1).
            let peak_after_gain = m.peak * f64::from(gain);
            let in_scale = if peak_after_gain > 0.9 { (0.9 / peak_after_gain) as f32 } else { 1.0 };
            let mut p = |f: f32| progress(p1_weight + f * (0.95 - p1_weight));
            let w = denoise_pass(path, opts.normalize, gain, lim, in_scale, base.len(), &mut p, cancel)?;
            (w, Some(base))
        }
        None => (base, None),
    };
    progress(0.95);

    let leveled = opts.level;
    if leveled {
        level(&mut whisper, cancel)?;
    }
    limit(&mut whisper, ASR_SAMPLE_RATE, db_to_lin(LIMIT_DBFS) as f32);
    if let Some(d) = diarize.as_mut() {
        limit(d, ASR_SAMPLE_RATE, db_to_lin(LIMIT_DBFS) as f32);
    }
    progress(1.0);

    Ok(Prepared {
        whisper,
        diarize,
        stats: CleanStats {
            integrated_lufs: finite_or(m.integrated, FLOOR_DB),
            peak_dbfs: finite_or(peak_db, FLOOR_DB),
            est_snr_db: m.snr_db,
            gain_db,
            denoised,
            leveled,
        },
    })
}

/// "Clean" import: an MP3 of the cleaned-up sound, for listening (the recording itself is
/// never changed). Same LAME settings and ID3 tags as [`crate::convert_to_mp3_tagged`].
///
/// Chain: decode (any format, MP3 included) → mono → 80 Hz high-pass → static gain to
/// −16 LUFS (±30 dB) → DeepFilterNet3 denoise at 48 kHz, always (Light, 12 dB limit; Strong,
/// 18 dB, when the estimated SNR is below 6 dB) → speech leveler → look-ahead limiter →
/// MP3, mono, 48 kHz (without the `denoise` feature: no denoise, source rate or the nearest
/// MP3 rate). Two streaming passes (measure, then process); memory stays small for any
/// length. The output has the source's duration (the denoiser delay is compensated).
///
/// Writes to a temporary file beside `dst`, renamed into place when complete.
pub fn export_clean_mp3(
    src: &Path,
    dst: &Path,
    quality: Mp3Quality,
    tags: &Mp3Tags<'_>,
    progress: Progress,
    cancel: &Cancel,
) -> Result<CleanStats> {
    fsutil::ensure_distinct(src, dst)?;
    progress(0.0);
    const P1: f32 = 0.1;
    let mut mom = Vec::new();
    let m = {
        let mut p = |f: f32| progress(f * P1);
        measure(src, true, None, Some(&mut mom), &mut p, cancel)?
    };
    let peak_db = lin_to_db(m.peak);
    let gain_db = if m.integrated.is_finite() && m.integrated >= SILENCE_LUFS {
        (LISTEN_TARGET_LUFS - m.integrated).clamp(-MAX_GAIN_DB, MAX_GAIN_DB)
    } else if peak_db > LISTEN_CEILING_DBFS {
        (LISTEN_CEILING_DBFS - peak_db).max(-60.0)
    } else {
        0.0
    };
    let gain = db_to_lin(gain_db) as f32;
    let strength = if m.snr_db < LISTEN_STRONG_BELOW_SNR_DB { Denoise::Strong } else { Denoise::Light };
    let denoised = if cfg!(feature = "denoise") {
        Some(strength)
    } else {
        log::info!("clean MP3 without denoise: notkara-audio was built without the `denoise` feature");
        None
    };
    // The leveler is relative to the integrated loudness, so the static gain does not matter.
    let lev = leveler_gains(&mom, m.integrated);
    let leveled = lev.is_some();
    drop(mom);

    let mut source = decode::Source::open(src)?;
    let rate = source.sample_rate;
    let ch = source.channels;
    let total = source.total_frames;
    let out_rate = if denoised.is_some() { 48_000 } else { resample::mp3_target_rate(rate) };
    let total_out = total.map(|t| (t as f64 * f64::from(out_rate) / f64::from(rate)).round() as u64);
    let mut hpf = Biquad::highpass(f64::from(rate), HPF_HZ);
    let mut up = (out_rate != rate).then(|| resample::StreamResampler::new(rate, out_rate, 1)).transpose()?;
    let mut sink = ListenSink {
        leveler: lev.map(|g| LevelerGain::new(g, out_rate)),
        limiter: Limiter::new(out_rate, db_to_lin(LISTEN_CEILING_DBFS) as f32),
        writer: mp3::Mp3Writer::new(dst, out_rate, 1, quality)?,
        scratch: Vec::new(),
    };
    #[cfg(feature = "denoise")]
    let mut engine = match denoised {
        Some(d) => {
            debug_assert_eq!(out_rate, DF_RATE);
            let lim = d.atten_limit_db().context("denoise strength")?;
            let peak_after_gain = m.peak * f64::from(gain);
            let in_scale = if peak_after_gain > 0.9 { (0.9 / peak_after_gain) as f32 } else { 1.0 };
            Some(DfEngine::new(lim, in_scale, total_out, cancel.clone())?)
        }
        None => None,
    };
    #[cfg(not(feature = "denoise"))]
    let mut engine: Option<NoEngine> = None;

    let stage = |x: &[f32], engine: &mut Option<_>, sink: &mut ListenSink| -> Result<()> {
        match engine.as_mut() {
            Some(e) => feed_engine(e, x, sink),
            None => sink.push(x),
        }
    };
    let mut mono = Vec::new();
    let mut done = 0u64;
    while let Some(block) = source.next_block()? {
        if cancelled(cancel) {
            return Err(fsutil::cancelled_error());
        }
        done += downmix(block, ch, &mut mono) as u64;
        hpf.run(&mut mono);
        for s in &mut mono {
            *s *= gain;
        }
        match up.as_mut() {
            Some(rs) => rs.push(&mono, &mut |o| stage(o, &mut engine, &mut sink))?,
            None => stage(&mono, &mut engine, &mut sink)?,
        }
        if let Some(t) = total.filter(|&t| t > 0) {
            let mut f = done as f64 / t as f64;
            if let (Some(e), Some(to)) = (engine.as_ref(), total_out.filter(|&t| t > 0)) {
                f = 0.5 * f + 0.5 * (engine_emitted(e) as f64 / to as f64);
            }
            progress(P1 + (1.0 - P1) * (f.min(0.99) as f32));
        }
    }
    if let Some(rs) = up {
        rs.finish(&mut |o| stage(o, &mut engine, &mut sink))?;
    }
    if let Some(e) = engine {
        finish_engine(e, &mut sink)?;
    }
    sink.finish(tags, cancel)?;
    progress(1.0);
    Ok(CleanStats {
        integrated_lufs: finite_or(m.integrated, FLOOR_DB),
        peak_dbfs: finite_or(peak_db, FLOOR_DB),
        est_snr_db: m.snr_db,
        gain_db,
        denoised,
        leveled,
    })
}

#[cfg(feature = "denoise")]
fn feed_engine(e: &mut DfEngine, x: &[f32], sink: &mut ListenSink) -> Result<()> {
    e.push(x, &mut |o| sink.push(o))
}
#[cfg(feature = "denoise")]
fn finish_engine(e: DfEngine, sink: &mut ListenSink) -> Result<()> {
    e.finish(&mut |o| sink.push(o))
}
#[cfg(feature = "denoise")]
fn engine_emitted(e: &DfEngine) -> u64 {
    e.emitted()
}

/// Stand-in so [`export_clean_mp3`] compiles without the `denoise` feature (never built).
#[cfg(not(feature = "denoise"))]
enum NoEngine {}
#[cfg(not(feature = "denoise"))]
fn feed_engine(e: &mut NoEngine, _: &[f32], _: &mut ListenSink) -> Result<()> {
    match *e {}
}
#[cfg(not(feature = "denoise"))]
fn finish_engine(e: NoEngine, _: &mut ListenSink) -> Result<()> {
    match e {}
}
#[cfg(not(feature = "denoise"))]
fn engine_emitted(e: &NoEngine) -> u64 {
    match *e {}
}

/// Leveler → limiter → MP3 encoder, for [`export_clean_mp3`].
struct ListenSink {
    leveler: Option<LevelerGain>,
    limiter: Limiter,
    writer: mp3::Mp3Writer,
    scratch: Vec<f32>,
}

impl ListenSink {
    fn push(&mut self, x: &[f32]) -> Result<()> {
        self.scratch.clear();
        self.scratch.extend_from_slice(x);
        if let Some(l) = self.leveler.as_mut() {
            l.apply(&mut self.scratch);
        }
        let writer = &mut self.writer;
        let mut res = Ok(());
        self.limiter.push(&self.scratch, &mut |o| {
            if res.is_ok() {
                res = writer.write(o);
            }
        });
        res
    }

    fn finish(self, tags: &Mp3Tags<'_>, cancel: &Cancel) -> Result<()> {
        let mut writer = self.writer;
        let mut res = Ok(());
        self.limiter.finish(&mut |o| {
            if res.is_ok() {
                res = writer.write(o);
            }
        });
        res?;
        writer.finish(tags, cancel)
    }
}

/// Write mono 16 kHz samples as a 32-bit float WAV (temporary file beside `path`, then
/// rename). For debugging and for handing a buffer to a tool that reads files.
pub fn write_wav_16k(path: &Path, samples: &[f32]) -> Result<()> {
    let tmp = fsutil::TempOut::beside(path)?;
    {
        let file = tmp.create()?;
        let mut w = std::io::BufWriter::new(file);
        let data_len = u32::try_from(samples.len() * 4).context("audio too long for WAV")?;
        let rate = ASR_SAMPLE_RATE;
        w.write_all(b"RIFF")?;
        w.write_all(&(36 + data_len).to_le_bytes())?;
        w.write_all(b"WAVEfmt ")?;
        w.write_all(&16u32.to_le_bytes())?;
        w.write_all(&3u16.to_le_bytes())?; // IEEE float
        w.write_all(&1u16.to_le_bytes())?; // mono
        w.write_all(&rate.to_le_bytes())?;
        w.write_all(&(rate * 4).to_le_bytes())?;
        w.write_all(&4u16.to_le_bytes())?; // block align
        w.write_all(&32u16.to_le_bytes())?;
        w.write_all(b"data")?;
        w.write_all(&data_len.to_le_bytes())?;
        for s in samples {
            w.write_all(&s.to_le_bytes())?;
        }
        w.flush().with_context(|| format!("cannot write {}", tmp.path().display()))?;
    }
    tmp.commit()
}

// ---------------------------------------------------------------------------------------------
// Pass 1: measure

struct Measured {
    integrated: f64,
    /// Linear sample peak (after the high-pass, if any).
    peak: f64,
    snr_db: f64,
}

/// Decode, downmix, optionally high-pass; measure loudness/peak/SNR. With `out`, append the
/// signal resampled to 16 kHz (no gain); with `momentary`, record the 400 ms loudness every
/// 100 ms (for the leveler).
fn measure(
    path: &Path,
    highpass: bool,
    mut out: Option<&mut Vec<f32>>,
    mut momentary: Option<&mut Vec<f64>>,
    progress: &mut dyn FnMut(f32),
    cancel: &Cancel,
) -> Result<Measured> {
    let mut source = decode::Source::open(path)?;
    let rate = source.sample_rate;
    let ch = source.channels;
    let total = source.total_frames;
    if let (Some(t), Some(out)) = (total, out.as_mut()) {
        out.reserve((t as f64 * f64::from(ASR_SAMPLE_RATE) / f64::from(rate)) as usize + 1024);
    }
    let mut hpf = highpass.then(|| Biquad::highpass(f64::from(rate), HPF_HZ));
    let mut meter = EbuR128::new(1, rate, Mode::I | Mode::M | Mode::SAMPLE_PEAK | Mode::HISTOGRAM)
        .context("loudness meter")?;
    let mut meter_err = None;
    let mut hop100 = Hopper::new((rate / 10).max(1) as usize);
    // 20 ms frame levels for the SNR estimate: short enough to catch the floor between
    // syllables and words.
    let mut hop20 = Hopper::new((rate / 50).max(1) as usize);
    let mut frame_db: Vec<f32> = Vec::new();
    let mut resampler = out.is_some().then(|| Resampler16k::new(rate)).transpose()?;
    let mut mono = Vec::new();
    let mut done = 0u64;
    while let Some(block) = source.next_block()? {
        if cancelled(cancel) {
            return Err(fsutil::cancelled_error());
        }
        done += downmix(block, ch, &mut mono) as u64;
        if let Some(f) = hpf.as_mut() {
            f.run(&mut mono);
        }
        hop100.push(&mono, &mut |chunk| {
            if meter_err.is_some() {
                return;
            }
            if let Err(e) = meter.add_frames_f32(chunk) {
                meter_err = Some(e);
                return;
            }
            if let Some(m) = momentary.as_mut() {
                m.push(meter.loudness_momentary().unwrap_or(f64::NEG_INFINITY));
            }
        });
        if let Some(e) = meter_err.take() {
            anyhow::bail!("loudness meter: {e:?}");
        }
        hop20.push(&mono, &mut |chunk| {
            let ms = chunk.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / chunk.len() as f64;
            frame_db.push((10.0 * ms.max(1e-10).log10()) as f32);
        });
        if let (Some(rs), Some(out)) = (resampler.as_mut(), out.as_mut()) {
            rs.push(&mono, out)?;
        }
        if let Some(t) = total.filter(|&t| t > 0) {
            progress((done as f64 / t as f64).min(0.99) as f32);
        }
    }
    let rest = hop100.take_rest();
    if !rest.is_empty() {
        meter.add_frames_f32(&rest).map_err(|e| anyhow::anyhow!("loudness meter: {e:?}"))?;
    }
    if let (Some(rs), Some(out)) = (resampler, out) {
        rs.finish(out)?;
    }
    let integrated = meter.loudness_global().unwrap_or(f64::NEG_INFINITY);
    let peak = meter.sample_peak(0).unwrap_or(0.0);
    progress(1.0);
    Ok(Measured { integrated, peak, snr_db: estimate_snr(&mut frame_db) })
}

/// Speech level minus noise floor: P90 − P10 of 20 ms frame levels (dBFS, floor −100).
/// Digital silence counts as a very low floor (high SNR); too little audio or an almost
/// silent file gives [`MAX_SNR_DB`].
fn estimate_snr(frame_db: &mut [f32]) -> f64 {
    if frame_db.len() < 50 {
        return MAX_SNR_DB;
    }
    frame_db.sort_by(f32::total_cmp);
    let at = |q: f64| frame_db[((frame_db.len() - 1) as f64 * q).round() as usize];
    let (hi, lo) = (at(0.9), at(0.1));
    if hi < -90.0 {
        return MAX_SNR_DB;
    }
    f64::from(hi - lo).clamp(0.0, MAX_SNR_DB)
}

// ---------------------------------------------------------------------------------------------
// Pass 2: denoise

#[cfg(feature = "denoise")]
#[allow(clippy::too_many_arguments)]
fn denoise_pass(
    path: &Path,
    highpass: bool,
    gain: f32,
    atten_db: f32,
    in_scale: f32,
    expected_len: usize,
    progress: &mut dyn FnMut(f32),
    cancel: &Cancel,
) -> Result<Vec<f32>> {
    let mut source = decode::Source::open(path)?;
    let rate = source.sample_rate;
    let ch = source.channels;
    let total = source.total_frames;
    let total48 = total.map(|t| (t as f64 * f64::from(DF_RATE) / f64::from(rate)).round() as u64);
    let mut hpf = highpass.then(|| Biquad::highpass(f64::from(rate), HPF_HZ));
    let mut up = (rate != DF_RATE).then(|| resample::StreamResampler::new(rate, DF_RATE, 1)).transpose()?;
    let mut down = Resampler16k::new(DF_RATE)?;
    let mut engine = DfEngine::new(atten_db, in_scale, total48, cancel.clone())?;
    let mut out: Vec<f32> = Vec::with_capacity(expected_len + 1024);
    let mut mono = Vec::new();
    let mut fed48: u64 = 0;
    while let Some(block) = source.next_block()? {
        if cancelled(cancel) {
            return Err(fsutil::cancelled_error());
        }
        downmix(block, ch, &mut mono);
        if let Some(f) = hpf.as_mut() {
            f.run(&mut mono);
        }
        for s in &mut mono {
            *s *= gain;
        }
        match up.as_mut() {
            Some(rs) => rs.push(&mono, &mut |o| {
                fed48 += o.len() as u64;
                engine.push(o, &mut |e| down.push(e, &mut out))
            })?,
            None => {
                fed48 += mono.len() as u64;
                engine.push(&mono, &mut |e| down.push(e, &mut out))?;
            }
        }
        if let Some(t) = total48.filter(|&t| t > 0) {
            // Count work done by the denoiser (it lags the decoder by the segments in flight).
            let f = 0.5 * (fed48 as f64 / t as f64) + 0.5 * (engine.emitted() as f64 / t as f64);
            progress(f.min(0.99) as f32);
        }
    }
    if let Some(rs) = up {
        rs.finish(&mut |o| engine.push(o, &mut |e| down.push(e, &mut out)))?;
    }
    engine.finish(&mut |e| down.push(e, &mut out))?;
    down.finish(&mut out)?;
    // Same length as the diarization buffer (resampler rounding can differ by a frame).
    out.resize(expected_len, 0.0);
    progress(1.0);
    Ok(out)
}

#[cfg(not(feature = "denoise"))]
#[allow(clippy::too_many_arguments)]
fn denoise_pass(
    _path: &Path,
    _highpass: bool,
    _gain: f32,
    _atten_db: f32,
    _in_scale: f32,
    _expected_len: usize,
    _progress: &mut dyn FnMut(f32),
    _cancel: &Cancel,
) -> Result<Vec<f32>> {
    anyhow::bail!("built without the `denoise` feature")
}

// ---------------------------------------------------------------------------------------------
// Building blocks

/// Average interleaved `block` (`ch` channels) into `mono`; non-finite samples become 0.
/// Returns the frame count.
fn downmix(block: &[f32], ch: usize, mono: &mut Vec<f32>) -> usize {
    mono.clear();
    let fix = |x: f32| if x.is_finite() { x } else { 0.0 };
    if ch <= 1 {
        mono.extend(block.iter().map(|&x| fix(x)));
    } else {
        let scale = 1.0 / ch as f32;
        mono.extend(block.chunks_exact(ch).map(|f| fix(f.iter().sum::<f32>() * scale)));
    }
    mono.len()
}

/// Streaming conversion to 16 kHz (pass-through when the input already is 16 kHz).
struct Resampler16k(Option<resample::StreamResampler>);

impl Resampler16k {
    fn new(rate: u32) -> Result<Self> {
        Ok(Self(if rate != ASR_SAMPLE_RATE {
            Some(resample::StreamResampler::new(rate, ASR_SAMPLE_RATE, 1)?)
        } else {
            None
        }))
    }
    fn push(&mut self, x: &[f32], out: &mut Vec<f32>) -> Result<()> {
        match self.0.as_mut() {
            Some(rs) => rs.push(x, &mut |o| {
                out.extend_from_slice(o);
                Ok(())
            }),
            None => {
                out.extend_from_slice(x);
                Ok(())
            }
        }
    }
    fn finish(self, out: &mut Vec<f32>) -> Result<()> {
        match self.0 {
            Some(rs) => rs.finish(&mut |o| {
                out.extend_from_slice(o);
                Ok(())
            }),
            None => Ok(()),
        }
    }
}

/// Splits a stream into fixed-size chunks.
struct Hopper {
    size: usize,
    buf: Vec<f32>,
}

impl Hopper {
    fn new(size: usize) -> Self {
        Self { size, buf: Vec::with_capacity(size) }
    }
    fn push(&mut self, mut x: &[f32], f: &mut dyn FnMut(&[f32])) {
        if !self.buf.is_empty() {
            let need = self.size - self.buf.len();
            let take = need.min(x.len());
            self.buf.extend_from_slice(&x[..take]);
            x = &x[take..];
            if self.buf.len() < self.size {
                return;
            }
            f(&self.buf);
            self.buf.clear();
        }
        let mut chunks = x.chunks_exact(self.size);
        for c in &mut chunks {
            f(c);
        }
        self.buf.extend_from_slice(chunks.remainder());
    }
    fn take_rest(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.buf)
    }
}

/// Second-order section (transposed direct form II, `f64` state).
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    /// Butterworth high-pass (RBJ cookbook, Q = 1/√2) at `f0` Hz for sample rate `fs`.
    fn highpass(fs: f64, f0: f64) -> Self {
        let f0 = f0.min(fs * 0.45);
        let w0 = 2.0 * std::f64::consts::PI * f0 / fs;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 + cos) / 2.0 / a0,
            b1: -(1.0 + cos) / a0,
            b2: (1.0 + cos) / 2.0 / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
    fn run(&mut self, x: &mut [f32]) {
        for s in x {
            let xi = f64::from(*s);
            let y = self.b0 * xi + self.z1;
            self.z1 = self.b1 * xi - self.a1 * y + self.z2;
            self.z2 = self.b2 * xi - self.a2 * y;
            *s = y as f32;
        }
    }
}

/// Gentle speech leveler on a 16 kHz buffer, in place.
///
/// Every 100 ms it takes the speech level around that moment: the power mean of the 400 ms
/// (momentary) loudness blocks within ±1.5 s that are speech (above integrated − 20 LU).
/// Pauses are left out of that mean, so the level does not sag at the end of a sentence.
/// The target gain is `integrated − level`, limited to −6…+10 dB; where the window holds less
/// than 0.5 s of speech, the last gain is held, so the noise floor in pauses is not pumped
/// up. The gain is smoothed in dB (0.3 s when lowering, 1.5 s when raising) and interpolated
/// per sample.
fn level(buf: &mut [f32], cancel: &Cancel) -> Result<()> {
    const HOP: usize = (ASR_SAMPLE_RATE / 10) as usize;
    if buf.len() < HOP * 10 {
        return Ok(());
    }
    let mut meter = EbuR128::new(1, ASR_SAMPLE_RATE, Mode::I | Mode::M | Mode::HISTOGRAM)
        .context("loudness meter")?;
    let mut mom: Vec<f64> = Vec::with_capacity(buf.len() / HOP + 1);
    for (i, chunk) in buf.chunks(HOP).enumerate() {
        if i % 600 == 0 && cancelled(cancel) {
            return Err(fsutil::cancelled_error());
        }
        meter.add_frames_f32(chunk).map_err(|e| anyhow::anyhow!("loudness meter: {e:?}"))?;
        mom.push(meter.loudness_momentary().unwrap_or(f64::NEG_INFINITY));
    }
    let integrated = meter.loudness_global().unwrap_or(f64::NEG_INFINITY);
    let Some(gains) = leveler_gains(&mom, integrated) else {
        return Ok(());
    };
    let mut apply = LevelerGain::new(gains, ASR_SAMPLE_RATE);
    for (i, chunk) in buf.chunks_mut(HOP * 600).enumerate() {
        if i > 0 && cancelled(cancel) {
            return Err(fsutil::cancelled_error());
        }
        apply.apply(chunk);
    }
    Ok(())
}

/// Leveler gains (linear), one per 100 ms hop, from the 400 ms momentary loudness read after
/// each hop (`mom[j]` = block ending at hop `j`). `None` for (near) silence.
fn leveler_gains(mom: &[f64], integrated: f64) -> Option<Vec<f32>> {
    const CENTRE_SHIFT: usize = 2; // a 400 ms block ending at hop j+2 is centred on hop j
    const HALF: usize = 15; // ±1.5 s
    const MIN_ACTIVE: usize = 5; // 0.5 s of speech
    if !integrated.is_finite() || integrated < SILENCE_LUFS || mom.is_empty() {
        return None;
    }
    let gate = (integrated - 20.0).max(-70.0);
    let n = mom.len();
    // Prefix sums of active power and active-block counts, centred.
    let mut psum = vec![0f64; n + 1];
    let mut cnt = vec![0usize; n + 1];
    for j in 0..n {
        let l = mom[(j + CENTRE_SHIFT).min(n - 1)];
        let active = l.is_finite() && l > gate;
        psum[j + 1] = psum[j] + if active { 10f64.powf(l / 10.0) } else { 0.0 };
        cnt[j + 1] = cnt[j] + usize::from(active);
    }
    let level_at = |j: usize| -> Option<f64> {
        let (lo, hi) = (j.saturating_sub(HALF), (j + HALF + 1).min(n));
        let c = cnt[hi] - cnt[lo];
        (c >= MIN_ACTIVE).then(|| 10.0 * ((psum[hi] - psum[lo]) / c as f64).log10())
    };
    let target_at = |l: f64| (integrated - l).clamp(-6.0, 10.0);
    // Start from the first speech target, so the beginning does not ramp.
    let mut held = (0..n).find_map(level_at).map(target_at).unwrap_or(0.0);
    let attack = (-0.1f64 / 0.3).exp();
    let release = (-0.1f64 / 1.5).exp();
    let mut cur = held;
    let mut gains: Vec<f32> = Vec::with_capacity(n);
    for j in 0..n {
        if let Some(l) = level_at(j) {
            held = target_at(l);
        }
        let a = if held < cur { attack } else { release };
        cur = held + (cur - held) * a;
        gains.push(db_to_lin(cur) as f32);
    }
    Some(gains)
}

/// Applies per-hop leveler gains to a stream at `rate`, interpolating linearly within each
/// 100 ms hop.
struct LevelerGain {
    gains: Vec<f32>,
    hop: f64,
    pos: u64,
}

impl LevelerGain {
    fn new(gains: Vec<f32>, rate: u32) -> Self {
        Self { gains, hop: f64::from(rate) / 10.0, pos: 0 }
    }
    fn apply(&mut self, x: &mut [f32]) {
        let last = self.gains.len() - 1;
        for s in x {
            let h = self.pos as f64 / self.hop;
            let j = (h as usize).min(last);
            let t = (h - j as f64).clamp(0.0, 1.0) as f32;
            let (g0, g1) = (self.gains[j], self.gains[(j + 1).min(last)]);
            *s *= g0 + (g1 - g0) * t;
            self.pos += 1;
        }
    }
}

/// Look-ahead peak limiter, in place: the output never exceeds `ceiling`.
pub(crate) fn limit(buf: &mut [f32], rate: u32, ceiling: f32) {
    let mut lim = Limiter::new(rate, ceiling);
    let mut written = 0usize;
    let mut i = 0usize;
    // Outputs lag inputs by at most the look-ahead, so writing back in place is safe.
    while i < buf.len() {
        let end = (i + 65_536).min(buf.len());
        let chunk = buf[i..end].to_vec();
        let mut outs: Vec<f32> = Vec::new();
        lim.push(&chunk, &mut |o| outs.extend_from_slice(o));
        buf[written..written + outs.len()].copy_from_slice(&outs);
        written += outs.len();
        i = end;
    }
    let mut outs: Vec<f32> = Vec::new();
    lim.finish(&mut |o| outs.extend_from_slice(o));
    buf[written..written + outs.len()].copy_from_slice(&outs);
}

/// Streaming look-ahead peak limiter (output delayed by 5 ms, same length as the input).
///
/// Gain needed per sample → minimum over the next 5 ms (look-ahead) → 5 ms moving average
/// (a smooth attack that reaches the needed gain exactly at the peak) → 50 ms exponential
/// release. The final clamp only guards against NaN/rounding.
struct Limiter {
    ceiling: f32,
    la: usize,
    release: f32,
    dq: std::collections::VecDeque<(u64, f32)>,
    ring: Vec<f32>,
    sum: f64,
    env: f32,
    /// Input not yet output; `buf[0]` has absolute index `base`.
    buf: Vec<f32>,
    base: u64,
    /// Next absolute index to enter the look-ahead window.
    next: u64,
    out: Vec<f32>,
}

impl Limiter {
    fn new(rate: u32, ceiling: f32) -> Self {
        let la = ((rate as f32 * 0.005) as usize).max(1);
        Self {
            ceiling,
            la,
            release: (-1.0 / (0.050 * f64::from(rate))).exp() as f32,
            dq: std::collections::VecDeque::new(),
            ring: vec![1.0; la + 1],
            sum: (la + 1) as f64,
            env: 1.0,
            buf: Vec::new(),
            base: 0,
            next: 0,
            out: Vec::new(),
        }
    }

    fn push(&mut self, x: &[f32], sink: &mut dyn FnMut(&[f32])) {
        self.buf.extend_from_slice(x);
        self.run(false, sink);
    }

    fn finish(mut self, sink: &mut dyn FnMut(&[f32])) {
        self.run(true, sink);
    }

    fn run(&mut self, last: bool, sink: &mut dyn FnMut(&[f32])) {
        let end = self.base + self.buf.len() as u64;
        let la = self.la as u64;
        let ceiling = self.ceiling;
        let need = |x: f32| {
            let a = x.abs();
            if a > ceiling { ceiling / a } else { 1.0 }
        };
        self.out.clear();
        let mut i = self.base;
        while i < end && (last || i + la < end) {
            let horizon = (i + la).min(end - 1);
            while self.next <= horizon {
                let g = need(self.buf[(self.next - self.base) as usize]);
                while self.dq.back().is_some_and(|b| b.1 >= g) {
                    self.dq.pop_back();
                }
                self.dq.push_back((self.next, g));
                self.next += 1;
            }
            while self.dq.front().is_some_and(|f| f.0 < i) {
                self.dq.pop_front();
            }
            let h = self.dq.front().map_or(1.0, |f| f.1);
            let slot = (i % (la + 1)) as usize;
            self.sum += f64::from(h) - f64::from(self.ring[slot]);
            self.ring[slot] = h;
            let avg = (self.sum / (la + 1) as f64) as f32;
            self.env = avg.min(1.0 - (1.0 - self.env) * self.release);
            let y = self.buf[(i - self.base) as usize] * self.env;
            self.out.push(if y.is_finite() { y.clamp(-ceiling, ceiling) } else { 0.0 });
            i += 1;
        }
        let n = (i - self.base) as usize;
        self.buf.drain(..n);
        self.base = i;
        if !self.out.is_empty() {
            sink(&self.out);
        }
    }
}

fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

fn lin_to_db(x: f64) -> f64 {
    if x > 0.0 { 20.0 * x.log10() } else { f64::NEG_INFINITY }
}

fn finite_or(x: f64, floor: f64) -> f64 {
    if x.is_finite() { x.max(floor) } else { floor }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limiter_holds_ceiling_and_looks_ahead() {
        let rate = 16_000;
        let ceiling = db_to_lin(-1.0) as f32;
        let mut x = vec![0.1f32; 16_000];
        x[2000] = 4.0; // +12 dBFS spike
        let orig = x.clone();
        limit(&mut x, rate, ceiling);
        let peak = x.iter().fold(0f32, |a, &s| a.max(s.abs()));
        assert!(peak <= ceiling + 1e-6, "peak {peak}");
        // The spike itself is reduced to (about) the ceiling, not zeroed.
        assert!(x[2000] > ceiling * 0.9, "spike {}", x[2000]);
        // Look-ahead: gain reduction starts before the spike…
        assert!(x[1990] < orig[1990] * 0.999, "no look-ahead");
        // …but not long before (5 ms + 5 ms ramp = 160 samples).
        assert!((x[1800] - orig[1800]).abs() < 1e-6);
        // Release (50 ms time constant): partly recovered after 50 ms, back to unity by 0.8 s.
        assert!(x[2800] > orig[2800] * 0.5 && x[2800] < orig[2800] * 0.95, "{}", x[2800]);
        assert!((x[15_999] - orig[15_999]).abs() < 1e-4);
    }

    #[test]
    fn limiter_leaves_quiet_signal_alone() {
        let mut x: Vec<f32> = (0..16000).map(|i| 0.5 * (i as f32 * 0.1).sin()).collect();
        let orig = x.clone();
        limit(&mut x, 16_000, db_to_lin(-1.0) as f32);
        assert_eq!(x, orig);
    }

    #[test]
    fn highpass_removes_dc_and_rumble_keeps_speech_band() {
        let fs = 48_000.0;
        let tone = |f: f64| -> Vec<f32> {
            (0..48_000).map(|i| (2.0 * std::f64::consts::PI * f * i as f64 / fs).sin() as f32 + 0.3).collect()
        };
        let rms = |x: &[f32]| (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt();
        let mut low = tone(20.0);
        Biquad::highpass(fs, HPF_HZ).run(&mut low);
        let mut mid = tone(1000.0);
        Biquad::highpass(fs, HPF_HZ).run(&mut mid);
        assert!(rms(&low[24_000..]) < 0.05, "20 Hz + DC rms {}", rms(&low[24_000..]));
        assert!((rms(&mid[24_000..]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01);
    }

    #[test]
    fn snr_estimate() {
        let mut v: Vec<f32> = (0..100).map(|i| if i % 2 == 0 { -20.0 } else { -50.0 }).collect();
        assert!((estimate_snr(&mut v) - 30.0).abs() < 0.1);
        let mut few = vec![-20.0f32; 5];
        assert_eq!(estimate_snr(&mut few), MAX_SNR_DB);
        let mut silent = vec![-100.0f32; 500];
        assert_eq!(estimate_snr(&mut silent), MAX_SNR_DB);
    }

    #[test]
    fn hopper_splits_evenly() {
        let mut h = Hopper::new(10);
        let mut sizes = Vec::new();
        for n in [3, 7, 25, 1, 4] {
            h.push(&vec![0.0; n], &mut |c| sizes.push(c.len()));
        }
        assert_eq!(sizes, vec![10, 10, 10, 10]);
        assert_eq!(h.take_rest().len(), 0);
    }
}
