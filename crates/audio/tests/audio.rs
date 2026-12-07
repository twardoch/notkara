//! Integration tests: synthetic WAVs (always) and a copy of the Zoom Instamic sample
//! `/Volumes/INSTAMIC/BLIK_005.wav` (skipped when the recorder is not mounted).
//! The recorder is only ever read; all writes go to a temporary directory.

use notkara_audio::*;
use notkara_core::{Cancel, Mp3Quality};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const INSTAMIC_SAMPLE: &str = "/Volumes/INSTAMIC/BLIK_005.wav";

fn no_cancel() -> Cancel {
    Arc::new(AtomicBool::new(false))
}

/// Write a sine WAV; `float` selects 32-bit float, otherwise 16-bit PCM.
fn sine_wav(path: &Path, rate: u32, channels: u16, secs: f64, float: bool) {
    let spec = hound::WavSpec {
        channels,
        sample_rate: rate,
        bits_per_sample: if float { 32 } else { 16 },
        sample_format: if float { hound::SampleFormat::Float } else { hound::SampleFormat::Int },
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    let frames = (secs * f64::from(rate)).round() as usize;
    for i in 0..frames {
        let t = i as f64 / f64::from(rate);
        for c in 0..channels {
            let f = 440.0 * f64::from(c + 1);
            let v = 0.5 * (2.0 * std::f64::consts::PI * f * t).sin();
            if float {
                w.write_sample(v as f32).unwrap();
            } else {
                w.write_sample((v * 32767.0) as i16).unwrap();
            }
        }
    }
    w.finalize().unwrap();
}

/// Copy the Instamic sample into `dir` (never touching the recorder), or None if absent.
fn instamic_copy(dir: &Path) -> Option<PathBuf> {
    let src = Path::new(INSTAMIC_SAMPLE);
    if !src.is_file() {
        eprintln!("skipping: {INSTAMIC_SAMPLE} not mounted");
        return None;
    }
    let dst = dir.join("BLIK_005.wav");
    std::fs::copy(src, &dst).unwrap();
    Some(dst)
}

fn assert_no_temp_files(dir: &Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".part"), "leftover temp file {name}");
    }
}

#[test]
fn probe_synthetic_wav() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("sine.wav");
    sine_wav(&p, 44100, 2, 1.5, false);
    let info = probe(&p).unwrap();
    assert_eq!(info.sample_rate, 44100);
    assert_eq!(info.channels, 2);
    assert_eq!(info.codec, "pcm");
    assert!((info.duration_secs - 1.5).abs() < 1e-3, "{info:?}");
}

#[test]
fn probe_rejects_garbage() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("junk.wav");
    std::fs::write(&p, b"definitely not audio").unwrap();
    assert!(probe(&p).is_err());
    assert!(recording_time(&p).is_none());
    assert!(load_mono_16k(&p, &mut |_| {}, &no_cancel()).is_err());
}

#[test]
fn copy_keeps_bytes_and_mtime() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("a.wav");
    sine_wav(&src, 48000, 1, 2.0, true);
    let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
    std::fs::File::options().write(true).open(&src).unwrap().set_modified(old).unwrap();
    let dst = dir.path().join("b.wav");
    let mut last = 0.0;
    copy_original(&src, &dst, &mut |p| last = p, &no_cancel()).unwrap();
    assert_eq!(last, 1.0);
    assert_eq!(std::fs::read(&src).unwrap(), std::fs::read(&dst).unwrap());
    assert_eq!(std::fs::metadata(&dst).unwrap().modified().unwrap(), old);
    assert_no_temp_files(dir.path());
    // Copying a file onto itself is refused.
    assert!(copy_original(&src, &src, &mut |_| {}, &no_cancel()).is_err());
}

#[test]
fn cancelled_copy_leaves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("a.wav");
    sine_wav(&src, 48000, 1, 1.0, true);
    let dst = dir.path().join("b.wav");
    let cancel: Cancel = Arc::new(AtomicBool::new(true));
    assert!(copy_original(&src, &dst, &mut |_| {}, &cancel).is_err());
    assert!(!dst.exists());
    assert_no_temp_files(dir.path());
}

#[test]
fn load_mono_16k_downmixes_and_resamples() {
    let dir = tempfile::tempdir().unwrap();
    for (rate, ch) in [(48000u32, 2u16), (44100, 1), (16000, 1), (22050, 3)] {
        let p = dir.path().join(format!("s{rate}_{ch}.wav"));
        sine_wav(&p, rate, ch, 2.0, false);
        let mut calls = 0;
        let pcm = load_mono_16k(&p, &mut |_| calls += 1, &no_cancel()).unwrap();
        assert_eq!(pcm.len(), 32000, "rate {rate} ch {ch}");
        assert!(calls >= 2);
        assert!(pcm.iter().all(|s| (-1.0..=1.0).contains(s)));
        // The 440 Hz tone (amplitude 0.5, averaged with higher harmonics) must survive:
        let rms = (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
        assert!(rms > 0.05, "rms {rms} for rate {rate}");
    }
}

#[test]
fn load_mono_16k_is_aligned() {
    // A 1 kHz tone resampled 48 kHz → 16 kHz must keep its amplitude and stay aligned with an
    // ideal 16 kHz tone. rubato reports its filter delay in whole output frames, so a
    // sub-sample offset (≈1 input sample, 21 µs) remains; that is irrelevant for ASR.
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("tone.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(&p, spec).unwrap();
    for i in 0..48000 {
        let t = f64::from(i) / 48000.0;
        w.write_sample((0.5 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()) as f32).unwrap();
    }
    w.finalize().unwrap();
    let pcm = load_mono_16k(&p, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(pcm.len(), 16000);
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for (i, &s) in pcm.iter().enumerate().take(14000).skip(2000) {
        let w = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 16000.0;
        a += f64::from(s) * w.sin();
        b += f64::from(s) * w.cos();
    }
    let n = 6000.0;
    let (amp, phase) = ((a * a + b * b).sqrt() / n, b.atan2(a));
    let offset_in_samples = phase / (2.0 * std::f64::consts::PI * 1000.0) * 48000.0;
    assert!((amp - 0.5).abs() < 0.005, "amplitude {amp}");
    assert!(offset_in_samples.abs() < 1.5, "offset {offset_in_samples} input samples");
}

#[test]
fn mp3_roundtrip_mono_and_stereo() {
    let dir = tempfile::tempdir().unwrap();
    for (rate, ch, q) in [
        (48000u32, 1u16, Mp3Quality::High),
        (44100, 2, Mp3Quality::Good),
        (96000, 2, Mp3Quality::Best), // not MP3-legal: resampled to 48 kHz
    ] {
        let src = dir.path().join(format!("in{rate}_{ch}.wav"));
        sine_wav(&src, rate, ch, 3.0, true);
        let dst = dir.path().join(format!("out{rate}_{ch}.mp3"));
        let mut last = 0.0;
        convert_to_mp3(&src, &dst, q, Some("Zażółć gęślą jaźń"), &mut |p| last = p, &no_cancel())
            .unwrap();
        assert_eq!(last, 1.0);
        let info = probe(&dst).unwrap();
        assert_eq!(info.codec, "mp3");
        assert_eq!(info.channels, ch);
        assert_eq!(info.sample_rate, if rate == 96000 { 48000 } else { rate });
        assert!((info.duration_secs - 3.0).abs() < 0.1, "{info:?}");
        let pcm = load_mono_16k(&dst, &mut |_| {}, &no_cancel()).unwrap();
        assert!((pcm.len() as f64 / 16000.0 - 3.0).abs() < 0.1, "decoded {} samples", pcm.len());
        let size = std::fs::metadata(&dst).unwrap().len();
        assert!(size > 10_000 && size < 400_000, "size {size}");
        let tag = id3::Tag::read_from_path(&dst).unwrap();
        assert_eq!(id3::TagLike::title(&tag), Some("Zażółć gęślą jaźń"));
    }
    assert_no_temp_files(dir.path());
}

#[test]
fn mp3_tags_and_retitle() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.wav");
    sine_wav(&src, 48000, 1, 1.0, false);
    let dst = dir.path().join("out.mp3");
    let when = chrono::NaiveDate::from_ymd_opt(2026, 12, 7).unwrap().and_hms_opt(12, 59, 8).unwrap();
    let tags = Mp3Tags { title: None, recorded: Some(when) };
    convert_to_mp3_tagged(&src, &dst, Mp3Quality::High, &tags, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(recording_time(&dst), Some(when));
    set_title_tag(&dst, "Nowy tytuł").unwrap();
    let tag = id3::Tag::read_from_path(&dst).unwrap();
    assert_eq!(id3::TagLike::title(&tag), Some("Nowy tytuł"));
    assert_eq!(recording_time(&dst), Some(when), "date survives retitling");
    assert!((probe(&dst).unwrap().duration_secs - 1.0).abs() < 0.1);
    // Non-MP3 files are left untouched.
    let before = std::fs::read(&src).unwrap();
    set_title_tag(&src, "x").unwrap();
    assert_eq!(before, std::fs::read(&src).unwrap());
    assert_no_temp_files(dir.path());
}

#[test]
fn cancelled_mp3_leaves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.wav");
    sine_wav(&src, 48000, 1, 1.0, false);
    let dst = dir.path().join("out.mp3");
    let cancel: Cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    let res = convert_to_mp3(&src, &dst, Mp3Quality::High, None, &mut |_| c2.store(true, Ordering::Relaxed), &cancel);
    assert!(res.is_err());
    assert!(!dst.exists());
    assert_no_temp_files(dir.path());
}

#[test]
fn bext_in_synthetic_wav() {
    // Build a WAV with a bext chunk before fmt (like the Instamic does).
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("plain.wav");
    sine_wav(&plain, 48000, 1, 0.5, false);
    assert_eq!(recording_time(&plain), None);
    let bytes = std::fs::read(&plain).unwrap();
    let mut bext = vec![0u8; 602];
    bext[320..330].copy_from_slice(b"2025:03:04");
    bext[330..338].copy_from_slice(b"05-06-07");
    let mut body = b"WAVE".to_vec();
    body.extend_from_slice(b"bext");
    body.extend_from_slice(&(bext.len() as u32).to_le_bytes());
    body.extend_from_slice(&bext);
    body.extend_from_slice(&bytes[12..]);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    let p = dir.path().join("bwf.wav");
    std::fs::write(&p, out).unwrap();
    let want = chrono::NaiveDate::from_ymd_opt(2025, 3, 4).unwrap().and_hms_opt(5, 6, 7).unwrap();
    assert_eq!(recording_time(&p), Some(want));
    let ids: Vec<String> = wav_chunks(&p).unwrap().into_iter().map(|c| c.id).collect();
    assert_eq!(ids, ["bext", "fmt ", "data"]);
    assert!((probe(&p).unwrap().duration_secs - 0.5).abs() < 1e-3);
}

#[test]
fn instamic_sample() {
    let dir = tempfile::tempdir().unwrap();
    let Some(wav) = instamic_copy(dir.path()) else { return };

    println!("chunks of {INSTAMIC_SAMPLE}:");
    for c in wav_chunks(&wav).unwrap() {
        println!("  {:?} at {} size {}", c.id, c.offset, c.size);
    }
    let info = probe(&wav).unwrap();
    println!("probe: {info:?}");
    assert_eq!(info.sample_rate, 48000);
    assert_eq!(info.channels, 1);
    assert_eq!(info.codec, "pcm");
    assert!(info.duration_secs > 1.0);

    let when = recording_time(&wav);
    println!("recording_time: {when:?}");
    assert!(when.is_some(), "Instamic writes BWF bext origination date/time");

    // Copy: byte-identical and mtime kept.
    let copy = dir.path().join("copy.wav");
    copy_original(&wav, &copy, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(std::fs::read(&wav).unwrap(), std::fs::read(&copy).unwrap());
    let mt = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
    assert_eq!(mt(&wav), mt(&copy));

    // MP3: decodes back, same duration, sane size.
    let mp3 = dir.path().join("copy.mp3");
    let tags = Mp3Tags { title: Some("Instamic test"), recorded: when };
    convert_to_mp3_tagged(&wav, &mp3, Mp3Quality::High, &tags, &mut |_| {}, &no_cancel()).unwrap();
    let m = probe(&mp3).unwrap();
    println!("mp3: {m:?}, {} bytes", std::fs::metadata(&mp3).unwrap().len());
    assert_eq!(m.channels, 1);
    assert_eq!(m.sample_rate, 48000);
    assert!((m.duration_secs - info.duration_secs).abs() < 0.1);
    let size = std::fs::metadata(&mp3).unwrap().len() as f64;
    assert!(size > info.duration_secs * 4_000.0 && size < info.duration_secs * 40_000.0);
    assert_eq!(recording_time(&mp3), when);

    // 16 kHz mono.
    let pcm = load_mono_16k(&wav, &mut |_| {}, &no_cancel()).unwrap();
    let expect = info.duration_secs * 16000.0;
    assert!((pcm.len() as f64 - expect).abs() <= 2.0, "{} vs {expect}", pcm.len());
    let pcm_mp3 = load_mono_16k(&mp3, &mut |_| {}, &no_cancel()).unwrap();
    assert!((pcm_mp3.len() as f64 - expect).abs() < 1600.0);
    assert_no_temp_files(dir.path());
}
