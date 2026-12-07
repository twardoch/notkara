//! MP3 encoding with LAME (VBR) and ID3v2.4 tagging.

use crate::decode::Source;
use crate::fsutil::{TempOut, cancelled_error, ensure_distinct};
use crate::resample::{StreamResampler, mp3_target_rate};
use anyhow::{Context, Result, anyhow};
use chrono::{Datelike, NaiveDateTime, Timelike};
use id3::TagLike;
use mp3lame_encoder::{Builder, Encoder, FlushGap, InterleavedPcm, MonoPcm, Quality, VbrMode};
use notkara_core::{Cancel, Mp3Quality, Progress, cancelled};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::num::NonZeroU32;
use std::path::Path;

/// Optional ID3 metadata written into a new MP3.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mp3Tags<'a> {
    /// Title (`TIT2`).
    pub title: Option<&'a str>,
    /// Recording time (`TDRC`).
    pub recorded: Option<NaiveDateTime>,
}

/// LAME VBR quality (`-V n`) for each preset.
fn vbr_quality(q: Mp3Quality) -> Quality {
    match q {
        Mp3Quality::Good => Quality::Nice,     // V4
        Mp3Quality::High => Quality::NearBest, // V2
        Mp3Quality::Best => Quality::Best,     // V0
    }
}

fn lame_err(what: &str) -> impl FnOnce(mp3lame_encoder::BuildError) -> anyhow::Error + '_ {
    move |e| anyhow!("LAME: cannot {what}: {e:?}")
}

fn build_encoder(rate: u32, channels: u8, quality: Mp3Quality) -> Result<Encoder> {
    let mut b = Builder::new().context("LAME: cannot allocate encoder")?;
    b.set_num_channels(channels).map_err(lame_err("set channel count"))?;
    b.set_sample_rate(rate).map_err(lame_err("set sample rate"))?;
    b.set_output_sample_rate(NonZeroU32::new(rate)).map_err(lame_err("set output sample rate"))?;
    b.set_mode(if channels == 1 { mp3lame_encoder::Mode::Mono } else { mp3lame_encoder::Mode::JointStereo })
        .map_err(lame_err("set channel mode"))?;
    b.set_vbr_mode(VbrMode::Mtrh).map_err(lame_err("enable VBR"))?;
    b.set_vbr_quality(vbr_quality(quality)).map_err(lame_err("set VBR quality"))?;
    // Algorithm quality 2: LAME's recommended high-quality setting.
    b.set_quality(Quality::NearBest).map_err(lame_err("set algorithm quality"))?;
    b.set_to_write_vbr_tag(true).map_err(lame_err("enable the VBR tag"))?;
    b.build().map_err(lame_err("initialise"))
}

/// Downmix interleaved frames with `from` channels to stereo (even channels left, odd right).
fn to_stereo(input: &[f32], from: usize, out: &mut Vec<f32>) {
    out.clear();
    for frame in input.chunks_exact(from) {
        let (mut l, mut r, mut nl, mut nr) = (0.0f32, 0.0f32, 0u32, 0u32);
        for (i, s) in frame.iter().enumerate() {
            if i % 2 == 0 {
                l += s;
                nl += 1;
            } else {
                r += s;
                nr += 1;
            }
        }
        out.push(l / nl.max(1) as f32);
        out.push(r / nr.max(1) as f32);
    }
}

/// Streaming LAME encoder writing to a temporary file beside the destination; renamed into
/// place by [`Mp3Writer::finish`] (dropped unfinished, the temporary file is removed).
pub(crate) struct Mp3Writer {
    encoder: Encoder,
    channels: usize,
    tmp: TempOut,
    writer: BufWriter<std::fs::File>,
    mp3buf: Vec<u8>,
}

impl Mp3Writer {
    pub(crate) fn new(dst: &Path, rate: u32, channels: usize, quality: Mp3Quality) -> Result<Self> {
        let encoder = build_encoder(rate, channels as u8, quality)?;
        let tmp = TempOut::beside(dst)?;
        let file = tmp.create()?;
        Ok(Self {
            encoder,
            channels,
            tmp,
            writer: BufWriter::with_capacity(1 << 20, file),
            mp3buf: Vec::new(),
        })
    }

    /// Encode interleaved samples (`channels` per frame).
    pub(crate) fn write(&mut self, pcm: &[f32]) -> Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        let frames = pcm.len() / self.channels;
        self.mp3buf.clear();
        self.mp3buf.reserve(frames * 5 / 4 + 7200);
        let res = if self.channels == 1 {
            self.encoder.encode_to_vec(MonoPcm(pcm), &mut self.mp3buf)
        } else {
            self.encoder.encode_to_vec(InterleavedPcm(pcm), &mut self.mp3buf)
        };
        res.map_err(|e| anyhow!("LAME: encoding failed: {e:?}"))?;
        self.writer.write_all(&self.mp3buf).context("cannot write MP3 data")
    }

    /// Flush, write the LAME tag and ID3 `tags`, then rename into place.
    pub(crate) fn finish(mut self, tags: &Mp3Tags<'_>, cancel: &Cancel) -> Result<()> {
        self.mp3buf.clear();
        self.mp3buf.reserve(7200);
        self.encoder
            // `FlushGap` (lame_encode_flush) pads and emits the final partial frame; `FlushNoGap`
            // is for chaining files and leaves up to ~50 ms of the tail in the encoder.
            .flush_to_vec::<FlushGap>(&mut self.mp3buf)
            .map_err(|e| anyhow!("LAME: flush failed: {e:?}"))?;
        self.writer.write_all(&self.mp3buf).context("cannot write MP3 data")?;
        let mut file =
            self.writer.into_inner().map_err(|e| anyhow!("cannot write MP3 data: {}", e.error()))?;

        // Replace the placeholder first frame with the final Xing/LAME tag (accurate duration
        // and gapless info for players).
        let mut lame_tag = Vec::with_capacity(self.encoder.lame_tag_size().max(1));
        if self.encoder.lame_tag_encode_to_vec(&mut lame_tag).is_some() {
            file.seek(SeekFrom::Start(0)).context("cannot seek MP3")?;
            file.write_all(&lame_tag).context("cannot write LAME tag")?;
        }
        file.sync_all().context("cannot sync MP3")?;
        drop(file);

        write_tags(self.tmp.path(), tags, true)?;
        if cancelled(cancel) {
            return Err(cancelled_error());
        }
        self.tmp.commit()
    }
}

/// Decode `src`, encode MP3 at `dst` (temporary file, then rename), with optional tags.
pub(crate) fn convert(
    src: &Path,
    dst: &Path,
    quality: Mp3Quality,
    tags: &Mp3Tags<'_>,
    progress: Progress,
    cancel: &Cancel,
) -> Result<()> {
    ensure_distinct(src, dst)?;
    let mut source = Source::open(src)?;
    let in_ch = source.channels;
    let out_ch: usize = if in_ch == 1 { 1 } else { 2 };
    let in_rate = source.sample_rate;
    let out_rate = mp3_target_rate(in_rate);
    let total = source.total_frames;
    let mut out = Mp3Writer::new(dst, out_rate, out_ch, quality)?;
    let mut resampler = if out_rate != in_rate {
        log::info!("{}: resampling {in_rate} Hz → {out_rate} Hz for MP3", src.display());
        Some(StreamResampler::new(in_rate, out_rate, out_ch)?)
    } else {
        None
    };

    progress(0.0);
    let mut stereo = Vec::new();
    let mut done: u64 = 0;
    while let Some(block) = source.next_block()? {
        if cancelled(cancel) {
            return Err(cancelled_error());
        }
        done += (block.len() / in_ch) as u64;
        let pcm: &[f32] = if in_ch > 2 {
            to_stereo(block, in_ch, &mut stereo);
            &stereo
        } else {
            block
        };
        match resampler.as_mut() {
            Some(rs) => rs.push(pcm, &mut |o| out.write(o))?,
            None => out.write(pcm)?,
        }
        if let Some(t) = total.filter(|&t| t > 0) {
            progress((done as f64 / t as f64).min(0.99) as f32);
        }
    }
    if let Some(rs) = resampler.take() {
        rs.finish(&mut |o| out.write(o))?;
    }
    out.finish(tags, cancel)?;
    progress(1.0);
    Ok(())
}

fn id3_timestamp(dt: NaiveDateTime) -> id3::Timestamp {
    id3::Timestamp {
        year: dt.year(),
        month: Some(dt.month() as u8),
        day: Some(dt.day() as u8),
        hour: Some(dt.hour() as u8),
        minute: Some(dt.minute() as u8),
        second: Some(dt.second() as u8),
    }
}

/// Read the existing ID3v2 tag of `path`, or start an empty one.
fn read_or_new(path: &Path) -> Result<id3::Tag> {
    match id3::Tag::read_from_path(path) {
        Ok(t) => Ok(t),
        Err(e) if matches!(e.kind, id3::ErrorKind::NoTag) => Ok(id3::Tag::new()),
        Err(e) => {
            // A broken tag must not block retitling: replace it.
            log::warn!("{}: unreadable ID3 tag replaced: {e}", path.display());
            Ok(id3::Tag::new())
        }
    }
}

/// Merge `tags` into the ID3v2.4 tag of the MP3 at `path` (in place).
/// With `encoder`, also records the encoder (`TSSE`) as "Notkara (LAME …)".
pub(crate) fn write_tags(path: &Path, tags: &Mp3Tags<'_>, encoder: bool) -> Result<()> {
    let mut tag = read_or_new(path)?;
    if encoder {
        tag.set_text("TSSE", format!("Notkara (LAME {})", mp3lame_encoder::mp3lame_version()));
    }
    if let Some(title) = tags.title {
        tag.set_title(title);
    }
    if let Some(dt) = tags.recorded {
        tag.set_date_recorded(id3_timestamp(dt));
    }
    tag.write_to_path(path, id3::Version::Id3v24)
        .with_context(|| format!("cannot write ID3 tag to {}", path.display()))
}

/// Set the title of an existing MP3 via a temporary copy, so a crash never corrupts it.
pub(crate) fn set_title(path: &Path, title: &str) -> Result<()> {
    let tmp = TempOut::beside(path)?;
    std::fs::copy(path, tmp.path())
        .with_context(|| format!("cannot copy {} for retagging", path.display()))?;
    write_tags(tmp.path(), &Mp3Tags { title: Some(title), recorded: None }, false)?;
    tmp.commit()
}
