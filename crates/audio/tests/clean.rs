//! Tests for `load_prepared` (speech preparation) on synthetic signals, plus an ignored test
//! on a real recording (`NOTKARA_TEST_WAV=/path/to/copy.wav cargo test -p notkara-audio
//! --release -- --ignored --nocapture real_file`). Only temporary files are written.

use notkara_audio::*;
use notkara_core::Cancel;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn no_cancel() -> Cancel {
    Arc::new(AtomicBool::new(false))
}

fn write_float_wav(path: &Path, rate: u32, x: &[f32]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &s in x {
        w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
}

/// Deterministic white noise in -1..1.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Speech-like signal: a 140 Hz harmonic "voice" with 4 Hz syllable modulation, in 1.5 s
/// words separated by 0.4 s pauses. Peak-free-ish, RMS about 0.1 during words.
fn speechy(rate: u32, secs: f64, f0: f64) -> Vec<f32> {
    let n = (secs * f64::from(rate)) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / f64::from(rate);
        let in_word = (t % 1.9) < 1.5;
        let syll = (2.0 * std::f64::consts::PI * 4.0 * t).sin().max(0.0).powi(2);
        let mut v = 0.0;
        let mut k = 1.0;
        while k * f0 < 3500.0 {
            v += (2.0 * std::f64::consts::PI * k * f0 * t + k).sin() / k;
            k += 1.0;
        }
        out.push(if in_word { (0.12 * syll * v) as f32 } else { 0.0 });
    }
    out
}

fn scale(x: &mut [f32], g: f32) {
    for s in x {
        *s *= g;
    }
}

fn lufs(x: &[f32], rate: u32) -> f64 {
    let mut m = ebur128::EbuR128::new(1, rate, ebur128::Mode::I).unwrap();
    m.add_frames_f32(x).unwrap();
    m.loudness_global().unwrap()
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |a, &s| a.max(s.abs()))
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

fn db(x: f32) -> f32 {
    20.0 * x.log10()
}

/// Set the integrated loudness of `x` (at `rate`) to `target` LUFS.
fn set_lufs(x: &mut [f32], rate: u32, target: f64) {
    let l = lufs(x, rate);
    scale(x, 10f64.powf((target - l) / 20.0) as f32);
}

const CEILING: f32 = 0.891_251; // −1 dBFS

#[test]
fn over_full_scale_is_not_clipped() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("hot.wav");
    // 1 kHz at amplitude 8 (+18 dBFS), like a hot Instamic float file.
    let x: Vec<f32> =
        (0..48_000 * 3).map(|i| 8.0 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin()).collect();
    write_float_wav(&p, 48_000, &x);

    let plain = load_mono_16k(&p, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(plain.len(), 16_000 * 3);
    assert!(peak(&plain) <= CEILING + 1e-4, "peak {}", peak(&plain));
    // A clipped sine has a crest factor well below √2; a scaled one keeps it.
    let body = &plain[1600..plain.len() - 1600];
    let crest = peak(body) / rms(body);
    assert!(crest > 1.38, "crest factor {crest}: clipped?");
    assert!(peak(body) > 0.85, "turned down too far: {}", peak(body));

    for opts in [CleanOptions::from_switch(true), CleanOptions { level: false, ..CleanOptions::from_switch(true) }] {
        let prep = load_prepared(&p, &opts, &mut |_| {}, &no_cancel()).unwrap();
        assert!(peak(&prep.whisper) <= CEILING + 1e-4);
        assert!(prep.stats.peak_dbfs > 17.0 && prep.stats.peak_dbfs < 19.0, "{:?}", prep.stats);
        assert!(prep.stats.gain_db < -20.0, "{:?}", prep.stats);
    }
}

#[test]
fn quiet_speech_is_raised_to_target() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("quiet.wav");
    let mut x = speechy(48_000, 20.0, 140.0);
    set_lufs(&mut x, 48_000, -42.0);
    write_float_wav(&p, 48_000, &x);
    let opts = CleanOptions { normalize: true, level: false, denoise: Denoise::Off };
    let prep = load_prepared(&p, &opts, &mut |_| {}, &no_cancel()).unwrap();
    assert!((prep.stats.integrated_lufs + 42.0).abs() < 0.5, "{:?}", prep.stats);
    assert!((prep.stats.gain_db - 22.0).abs() < 0.5, "{:?}", prep.stats);
    let out = lufs(&prep.whisper, 16_000);
    assert!((out - TARGET_LUFS).abs() < 1.0, "output {out} LUFS");
    assert!(prep.diarize.is_none());
    assert!(prep.stats.denoised.is_none());
    // Stats round-trip through JSON (the ToC stores them).
    let js = serde_json::to_string(&prep.stats).unwrap();
    let back: CleanStats = serde_json::from_str(&js).unwrap();
    assert!((back.gain_db - prep.stats.gain_db).abs() < 1e-9 && back.denoised == prep.stats.denoised);
}

#[test]
fn gain_is_clamped_to_30_db() {
    let dir = tempfile::tempdir().unwrap();
    let opts = CleanOptions { normalize: true, level: false, denoise: Denoise::Off };
    let p = dir.path().join("very_quiet.wav");
    let mut x = speechy(48_000, 10.0, 140.0);
    set_lufs(&mut x, 48_000, -56.0);
    write_float_wav(&p, 48_000, &x);
    let prep = load_prepared(&p, &opts, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(prep.stats.gain_db, MAX_GAIN_DB);

    let p = dir.path().join("very_loud.wav");
    let mut x = speechy(48_000, 10.0, 140.0);
    set_lufs(&mut x, 48_000, 14.0);
    write_float_wav(&p, 48_000, &x);
    let prep = load_prepared(&p, &opts, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(prep.stats.gain_db, -MAX_GAIN_DB);
    assert!(peak(&prep.whisper) <= CEILING + 1e-4);

    // Digital silence: no gain, no NaN, finite stats.
    let p = dir.path().join("silence.wav");
    write_float_wav(&p, 48_000, &vec![0.0; 48_000 * 2]);
    let prep = load_prepared(&p, &CleanOptions::from_switch(true), &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(prep.stats.gain_db, 0.0);
    assert!(prep.whisper.iter().all(|s| *s == 0.0));
    assert!(serde_json::to_string(&prep.stats).unwrap().contains("-120"));
}

#[test]
fn leveler_raises_quiet_speaker_but_not_pauses() {
    let dir = tempfile::tempdir().unwrap();
    let rate = 48_000;
    // Speaker A (loud) 15 s, a 10 s pause with a faint noise floor, speaker B (12 dB quieter) 15 s.
    let mut a = speechy(rate, 15.0, 120.0);
    set_lufs(&mut a, rate, -20.0);
    let mut b = speechy(rate, 15.0, 200.0);
    set_lufs(&mut b, rate, -32.0);
    let mut noise = Lcg(7);
    let floor: Vec<f32> = (0..rate as usize * 10).map(|_| 0.001 * noise.next()).collect();
    let mut x = a.clone();
    x.extend_from_slice(&floor);
    x.extend_from_slice(&b);
    let p = dir.path().join("two.wav");
    write_float_wav(&p, rate, &x);

    let flat = CleanOptions { normalize: true, level: false, denoise: Denoise::Off };
    let lev = CleanOptions { level: true, ..flat };
    let f = load_prepared(&p, &flat, &mut |_| {}, &no_cancel()).unwrap().whisper;
    let l = load_prepared(&p, &lev, &mut |_| {}, &no_cancel()).unwrap();
    assert!(l.stats.leveled);
    let l = l.whisper;
    let sr = 16_000usize;
    let seg = |v: &[f32], from: f64, to: f64| v[(from * sr as f64) as usize..(to * sr as f64) as usize].to_vec();
    // A vs B difference shrinks.
    let diff_flat = lufs(&seg(&f, 2.0, 14.0), 16_000) - lufs(&seg(&f, 27.0, 39.0), 16_000);
    let diff_lev = lufs(&seg(&l, 2.0, 14.0), 16_000) - lufs(&seg(&l, 27.0, 39.0), 16_000);
    eprintln!("A−B: flat {diff_flat:.1} dB, leveled {diff_lev:.1} dB");
    assert!(diff_flat > 8.0, "flat diff {diff_flat}");
    assert!(diff_lev < diff_flat - 5.0, "leveled diff {diff_lev} vs flat {diff_flat}");
    // The pause (well inside it, away from the transitions) is not boosted more than the
    // speech before it: the gain is held.
    let pause_flat = rms(&seg(&f, 18.0, 21.0));
    let pause_lev = rms(&seg(&l, 18.0, 21.0));
    let boost = db(pause_lev) - db(pause_flat);
    assert!(boost < 3.0, "pause boosted by {boost} dB");
    assert!(peak(&l) <= CEILING + 1e-4);
}

#[test]
fn cancel_stops_work() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("c.wav");
    write_float_wav(&p, 48_000, &speechy(48_000, 5.0, 140.0));
    let cancel = no_cancel();
    cancel.store(true, Ordering::Relaxed);
    let err = load_prepared(&p, &CleanOptions::from_switch(true), &mut |_| {}, &cancel).unwrap_err();
    assert!(err.to_string().contains("cancel"), "{err}");

    // Raised mid-way, from the progress callback.
    let cancel = no_cancel();
    let c2 = cancel.clone();
    let res = load_prepared(
        &p,
        &CleanOptions { denoise: Denoise::Strong, ..CleanOptions::from_switch(true) },
        &mut |f| {
            if f > 0.05 {
                c2.store(true, Ordering::Relaxed);
            }
        },
        &cancel,
    );
    assert!(res.is_err());
}

#[test]
fn progress_is_monotonic_and_lengths_match() {
    let dir = tempfile::tempdir().unwrap();
    for rate in [16_000u32, 44_100, 48_000] {
        let p = dir.path().join(format!("r{rate}.wav"));
        let mut x = speechy(rate, 3.0, 140.0);
        set_lufs(&mut x, rate, -30.0);
        write_float_wav(&p, rate, &x);
        let mut seen = Vec::new();
        let prep = load_prepared(&p, &CleanOptions::from_switch(true), &mut |f| seen.push(f), &no_cancel()).unwrap();
        assert_eq!(prep.whisper.len(), 48_000, "rate {rate}");
        assert!(seen.windows(2).all(|w| w[1] >= w[0] - 1e-6), "progress {seen:?}");
        assert_eq!(*seen.last().unwrap(), 1.0);
        assert!(prep.whisper.iter().all(|s| s.is_finite() && s.abs() <= CEILING + 1e-4));
    }
}

#[test]
fn write_wav_16k_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("out.wav");
    let x: Vec<f32> = (0..16_000).map(|i| 0.25 * (i as f32 * 0.05).sin()).collect();
    write_wav_16k(&p, &x).unwrap();
    let info = probe(&p).unwrap();
    assert_eq!(info.sample_rate, 16_000);
    assert_eq!(info.channels, 1);
    let back = load_mono_16k(&p, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(back, x);
}

#[test]
fn auto_denoise_follows_snr() {
    let dir = tempfile::tempdir().unwrap();
    let rate = 48_000;
    let mut clean = speechy(rate, 12.0, 140.0);
    set_lufs(&mut clean, rate, -25.0);
    let p_clean = dir.path().join("clean.wav");
    write_float_wav(&p_clean, rate, &clean);
    let prep = load_prepared(&p_clean, &CleanOptions::from_switch(true), &mut |_| {}, &no_cancel()).unwrap();
    assert!(prep.stats.est_snr_db > AUTO_DENOISE_SNR_DB, "{:?}", prep.stats);
    assert!(prep.stats.denoised.is_none());

    // Same speech with steady noise not far below it.
    let mut n = Lcg(11);
    let noisy: Vec<f32> = clean.iter().map(|s| s + 0.06 * n.next()).collect();
    let p_noisy = dir.path().join("noisy.wav");
    write_float_wav(&p_noisy, rate, &noisy);
    let prep = load_prepared(&p_noisy, &CleanOptions::from_switch(true), &mut |_| {}, &no_cancel()).unwrap();
    assert!(prep.stats.est_snr_db < AUTO_DENOISE_SNR_DB, "{:?}", prep.stats);
    if cfg!(feature = "denoise") {
        assert_eq!(prep.stats.denoised, Some(Denoise::Light));
        let d = prep.diarize.as_ref().expect("separate diarization buffer");
        assert_eq!(d.len(), prep.whisper.len());
    } else {
        assert!(prep.stats.denoised.is_none());
        assert!(prep.diarize.is_none());
    }
}

#[cfg(feature = "denoise")]
#[test]
fn denoise_lowers_noise_keeps_speech_aligned() {
    let dir = tempfile::tempdir().unwrap();
    let rate = 48_000;
    // Longer than one 30 s denoiser segment, to cover the segment join.
    let secs = 40.0;
    let mut clean = speechy(rate, secs, 140.0);
    set_lufs(&mut clean, rate, -26.0);
    let mut n = Lcg(3);
    let noisy: Vec<f32> = clean.iter().map(|s| s + 0.02 * n.next()).collect();
    let p = dir.path().join("noisy.wav");
    write_float_wav(&p, rate, &noisy);

    let base = CleanOptions { normalize: true, level: false, denoise: Denoise::Off };
    let off = load_prepared(&p, &base, &mut |_| {}, &no_cancel()).unwrap();
    let t0 = std::time::Instant::now();
    let light = load_prepared(&p, &CleanOptions { denoise: Denoise::Light, ..base }, &mut |_| {}, &no_cancel()).unwrap();
    eprintln!("light denoise of {secs} s took {:?}", t0.elapsed());
    let strong = load_prepared(&p, &CleanOptions { denoise: Denoise::Strong, ..base }, &mut |_| {}, &no_cancel()).unwrap();
    assert_eq!(light.stats.denoised, Some(Denoise::Light));
    assert_eq!(strong.stats.denoised, Some(Denoise::Strong));
    assert_eq!(light.whisper.len(), off.whisper.len());
    // The diarization buffer is the un-denoised signal.
    assert_eq!(light.diarize.as_deref().unwrap(), &off.whisper[..]);

    // Noise in the pauses between "words" (1.5..1.9 s of every 1.9 s), at 16 kHz.
    let pause_rms = |v: &[f32]| {
        let mut acc = 0.0f64;
        let mut cnt = 0usize;
        for (i, s) in v.iter().enumerate() {
            let t = i as f64 / 16_000.0;
            let ph = t % 1.9;
            if (1.58..1.82).contains(&ph) && t > 2.0 {
                acc += f64::from(*s) * f64::from(*s);
                cnt += 1;
            }
        }
        (acc / cnt as f64).sqrt() as f32
    };
    let n_off = db(pause_rms(&off.whisper));
    let n_light = db(pause_rms(&light.whisper));
    let n_strong = db(pause_rms(&strong.whisper));
    eprintln!("pause noise: off {n_off:.1} dB, light {n_light:.1} dB, strong {n_strong:.1} dB");
    assert!(n_off - n_light > 5.0, "light reduced noise by only {:.1} dB", n_off - n_light);
    assert!(n_light - n_strong > 1.0, "strong not stronger than light");
    assert!(n_off - n_strong < 19.0, "attenuation limit not respected");

    // Speech stays aligned with the input (delay compensated): correlation peak at lag 0.
    let x = &off.whisper[16_000..16_000 * 38];
    let y = &light.whisper[16_000..16_000 * 38];
    let corr = |lag: i64| -> f64 {
        let mut s = 0.0;
        for i in 100..x.len() - 100 {
            s += f64::from(x[i]) * f64::from(y[(i as i64 + lag) as usize]);
        }
        s
    };
    let best = (-40..=40).max_by(|&a, &b| corr(a).total_cmp(&corr(b))).unwrap();
    assert!(best.abs() <= 1, "denoised output is shifted by {best} samples");
}

/// Run on a real recording: `NOTKARA_TEST_WAV=/path/to/copy.wav`.
#[test]
#[ignore]
fn real_file() {
    let Ok(path) = std::env::var("NOTKARA_TEST_WAV") else {
        eprintln!("NOTKARA_TEST_WAV not set");
        return;
    };
    let path = Path::new(&path);
    let info = probe(path).unwrap();
    eprintln!("{}: {:.1} s, {} Hz, {} ch", path.display(), info.duration_secs, info.sample_rate, info.channels);
    for (name, opts) in [
        ("off", CleanOptions::OFF),
        ("switch", CleanOptions::from_switch(true)),
        ("light", CleanOptions { denoise: Denoise::Light, ..CleanOptions::from_switch(true) }),
    ] {
        let t0 = std::time::Instant::now();
        let prep = load_prepared(path, &opts, &mut |_| {}, &no_cancel()).unwrap();
        let dt = t0.elapsed();
        eprintln!(
            "{name:7} {:6.2} s (RTF {:.4})  out {:.1} LUFS, peak {:.2} dBFS  {}",
            dt.as_secs_f64(),
            dt.as_secs_f64() / info.duration_secs,
            lufs(&prep.whisper, 16_000),
            db(peak(&prep.whisper)),
            serde_json::to_string(&prep.stats).unwrap()
        );
        if let Ok(dir) = std::env::var("NOTKARA_TEST_OUT") {
            write_wav_16k(&Path::new(&dir).join(format!("{name}.wav")), &prep.whisper).unwrap();
        }
    }
    let out_dir = std::env::var("NOTKARA_TEST_OUT").map(std::path::PathBuf::from);
    let tmp = tempfile::tempdir().unwrap();
    let dst = out_dir.unwrap_or_else(|_| tmp.path().to_path_buf()).join("clean.mp3");
    let t0 = std::time::Instant::now();
    let stats = export_clean_mp3(path, &dst, notkara_core::Mp3Quality::High, &Mp3Tags::default(), &mut |_| {}, &no_cancel()).unwrap();
    let dt = t0.elapsed();
    let pcm = load_mono_16k(&dst, &mut |_| {}, &no_cancel()).unwrap();
    eprintln!(
        "clean mp3 {:6.2} s (RTF {:.4})  out {:.1} LUFS, peak {:.2} dBFS, {:.3} s  {}",
        dt.as_secs_f64(),
        dt.as_secs_f64() / info.duration_secs,
        lufs(&pcm, 16_000),
        db(peak(&pcm)),
        probe(&dst).unwrap().duration_secs,
        serde_json::to_string(&stats).unwrap()
    );
}

#[test]
fn export_clean_mp3_listening_copy() {
    let dir = tempfile::tempdir().unwrap();
    // 44.1 kHz stereo float source, hot (+6 dBFS peaks) with noise: exercises the resampler,
    // the downmix, the gain and the denoiser's delay trim.
    let rate = 44_100u32;
    let secs = 7.3;
    let mono = speechy(rate, secs, 150.0);
    let mut n = Lcg(5);
    let spec = hound::WavSpec { channels: 2, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let src = dir.path().join("in.wav");
    let mut w = hound::WavWriter::create(&src, spec).unwrap();
    for s in &mono {
        w.write_sample(12.0 * s + 0.05 * n.next()).unwrap();
        w.write_sample(12.0 * s + 0.05 * n.next()).unwrap();
    }
    w.finalize().unwrap();

    let dst = dir.path().join("out.mp3");
    let mut seen = Vec::new();
    let tags = Mp3Tags { title: Some("Czysty dźwięk"), recorded: None };
    let stats = export_clean_mp3(&src, &dst, notkara_core::Mp3Quality::High, &tags, &mut |f| seen.push(f), &no_cancel()).unwrap();
    eprintln!("{}", serde_json::to_string(&stats).unwrap());
    assert!(stats.leveled);
    assert!(stats.peak_dbfs > 0.0, "{stats:?}");
    if cfg!(feature = "denoise") {
        assert!(matches!(stats.denoised, Some(Denoise::Light | Denoise::Strong)));
    }
    assert_eq!(*seen.last().unwrap(), 1.0);
    assert!(seen.windows(2).all(|w| w[1] >= w[0] - 1e-6));

    let info = probe(&dst).unwrap();
    let plain = dir.path().join("plain.mp3");
    convert_to_mp3(&src, &plain, notkara_core::Mp3Quality::High, None, &mut |_| {}, &no_cancel()).unwrap();
    if let Ok(keep) = std::env::var("NOTKARA_TEST_OUT") {
        std::fs::copy(&dst, Path::new(&keep).join("clean.mp3")).unwrap();
        std::fs::copy(&plain, Path::new(&keep).join("plain.mp3")).unwrap();
    }
    eprintln!(
        "durations: clean probe {} decoded {}, plain probe {} decoded {}",
        info.duration_secs,
        load_mono_16k(&dst, &mut |_| {}, &no_cancel()).unwrap().len() as f64 / 16000.0,
        probe(&plain).unwrap().duration_secs,
        load_mono_16k(&plain, &mut |_| {}, &no_cancel()).unwrap().len() as f64 / 16000.0
    );
    assert_eq!(info.channels, 1);
    assert!((info.duration_secs - secs).abs() < 0.05, "duration {} vs {secs}", info.duration_secs);
    let pcm = load_mono_16k(&dst, &mut |_| {}, &no_cancel()).unwrap();
    // Decoded peak (the plain decode applies no gain at or below −1 dBFS).
    let p = peak(&pcm);
    assert!(p <= CEILING + 1e-4, "decoded peak {} dBFS", db(p));
    // Gain targets −16 LUFS before the denoiser and limiter; both take some level away
    // (on real recordings the result lands around −17…−21 LUFS).
    let l = lufs(&pcm, 16_000);
    assert!(l < LISTEN_TARGET_LUFS + 1.0 && l > LISTEN_TARGET_LUFS - 6.0, "loudness {l} LUFS");
    // The listening copy is aligned with the source: speech starts and pauses line up.
    let src16 = load_prepared(&src, &CleanOptions { normalize: true, level: false, denoise: Denoise::Off }, &mut |_| {}, &no_cancel()).unwrap().whisper;
    let corr = |lag: i64| -> f64 {
        let mut s = 0.0;
        for i in 2000..src16.len().min(pcm.len()) - 2000 {
            s += f64::from(src16[i]) * f64::from(pcm[(i as i64 + lag) as usize]);
        }
        s
    };
    let best = (-200..=200).max_by(|&a, &b| corr(a).total_cmp(&corr(b))).unwrap();
    eprintln!("clean MP3 lag vs source: {best} samples @16 kHz");
    assert!(best.abs() <= 40, "clean MP3 shifted by {best} samples (16 kHz)");
    let id3 = std::fs::read(&dst).unwrap();
    assert!(id3.starts_with(b"ID3"));
    // Refuses to overwrite its source.
    assert!(export_clean_mp3(&src, &src, notkara_core::Mp3Quality::Good, &Mp3Tags::default(), &mut |_| {}, &no_cancel()).is_err());
}

#[test]
fn export_clean_mp3_from_mp3() {
    let dir = tempfile::tempdir().unwrap();
    let mut x = speechy(48_000, 4.0, 130.0);
    set_lufs(&mut x, 48_000, -35.0);
    let wav = dir.path().join("a.wav");
    write_float_wav(&wav, 48_000, &x);
    let mp3 = dir.path().join("a.mp3");
    convert_to_mp3(&wav, &mp3, notkara_core::Mp3Quality::Good, None, &mut |_| {}, &no_cancel()).unwrap();
    let out = dir.path().join("b.mp3");
    let stats = export_clean_mp3(&mp3, &out, notkara_core::Mp3Quality::Good, &Mp3Tags::default(), &mut |_| {}, &no_cancel()).unwrap();
    assert!(stats.gain_db > 15.0, "{stats:?}");
    let info = probe(&out).unwrap();
    assert!((info.duration_secs - probe(&mp3).unwrap().duration_secs).abs() < 0.05, "{info:?}");
    let pcm = load_mono_16k(&out, &mut |_| {}, &no_cancel()).unwrap();
    assert!(peak(&pcm) <= CEILING + 1e-4);
    // Cancelled: nothing left behind.
    let cancel = no_cancel();
    cancel.store(true, Ordering::Relaxed);
    let out2 = dir.path().join("c.mp3");
    assert!(export_clean_mp3(&mp3, &out2, notkara_core::Mp3Quality::Good, &Mp3Tags::default(), &mut |_| {}, &cancel).is_err());
    assert!(!out2.exists());
    assert!(std::fs::read_dir(dir.path()).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".part")));
}
