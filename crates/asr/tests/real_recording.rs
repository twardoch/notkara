//! End-to-end transcription of a real recorder file. Ignored by default (needs the recorder
//! volume and downloads a ~570 MB model on first run):
//!
//! ```sh
//! cargo test -p notkara-asr --test real_recording -- --ignored --nocapture
//! ```
//!
//! `NOTKARA_TEST_WAV` overrides the input; `NOTKARA_TEST_MODEL=small` uses the small
//! model. The source is only ever read (copied to a temp dir first); nothing under `/Volumes`
//! is written.

use notkara_asr::{TranscribeOptions, cached_model, ensure_model, transcribe};
use notkara_core::{AsrModel, Cancel};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_WAV: &str = "/Volumes/INSTAMIC/BLIK_005.wav";

/// Read a WAV file as mono f32 at its native rate.
fn read_wav(path: &Path) -> (Vec<f32>, u32) {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.unwrap() as f32 / scale).collect()
        }
    };
    let mono = interleaved.chunks(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
    (mono, spec.sample_rate)
}

/// Windowed-sinc low-pass + linear-position resampling to 16 kHz (good enough for a test; the
/// app uses the audio crate's decoder).
fn resample_16k(input: &[f32], rate: u32) -> Vec<f32> {
    if rate == 16_000 {
        return input.to_vec();
    }
    let ratio = rate as f64 / 16_000.0;
    let cutoff = 0.5 / ratio.max(1.0) * 0.9; // cycles per input sample
    let half = 32isize;
    let out_len = (input.len() as f64 / ratio) as usize;
    (0..out_len)
        .map(|i| {
            let center = i as f64 * ratio;
            let c = center.floor() as isize;
            let (mut acc, mut norm) = (0.0f64, 0.0f64);
            for k in (c - half)..=(c + half) {
                if k < 0 || k as usize >= input.len() {
                    continue;
                }
                let x = k as f64 - center;
                let sinc = if x == 0.0 { 1.0 } else { (2.0 * std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * x) / (2.0 * cutoff) };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * x / (half as f64 + 1.0)).cos(); // Hann
                acc += input[k as usize] as f64 * sinc * w;
                norm += sinc * w;
            }
            (acc / norm) as f32
        })
        .collect()
}

#[test]
#[ignore = "needs the recorder volume and a whisper model download"]
fn transcribe_real_recording() {
    let _ = env_logger::builder().is_test(true).try_init();
    let source = PathBuf::from(std::env::var("NOTKARA_TEST_WAV").unwrap_or_else(|_| DEFAULT_WAV.into()));
    assert!(source.is_file(), "{} not found (connect the recorder or set NOTKARA_TEST_WAV)", source.display());
    let model = match std::env::var("NOTKARA_TEST_MODEL").as_deref() {
        Ok("small") => AsrModel::Small,
        Ok("large-v3") => AsrModel::LargeV3,
        _ => AsrModel::LargeV3Turbo,
    };

    // Work on a copy; the recorder is read-only for us.
    let dir = std::env::temp_dir().join(format!("notkara-asr-it-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join(source.file_name().unwrap());
    std::fs::copy(&source, &wav).unwrap();

    let t = Instant::now();
    let (raw, rate) = read_wav(&wav);
    let samples = resample_16k(&raw, rate);
    let audio_secs = samples.len() as f64 / 16_000.0;
    println!("decoded {} ({rate} Hz → 16 kHz, {audio_secs:.1} s) in {:.2?}", source.display(), t.elapsed());

    let cancel = Cancel::default();
    println!("model {} cached: {:?}", model.label(), cached_model(model));
    let t = Instant::now();
    let mut last = -1;
    let model_path = ensure_model(
        model,
        &mut |f| {
            let pct = (f * 100.0) as i32;
            if pct / 10 != last / 10 {
                println!("  download {pct}%");
                last = pct;
            }
        },
        &cancel,
    )
    .expect("model");
    println!("model ready at {} in {:.1?}", model_path.display(), t.elapsed());
    assert_eq!(cached_model(model).as_deref(), Some(model_path.as_path()));

    for run in 1..=2 {
        let t = Instant::now();
        let mut steps = 0;
        let transcript = transcribe(&model_path, &samples, &TranscribeOptions::default(), &mut |_| steps += 1, &cancel)
            .expect("transcribe");
        let secs = t.elapsed().as_secs_f64();
        println!(
            "run {run}: language {}, {} segments, {secs:.2} s, RTF {:.3} ({} progress calls){}",
            transcript.language,
            transcript.segments.len(),
            secs / audio_secs,
            steps,
            if run == 1 { " — includes model load" } else { "" }
        );
        if run == 2 {
            for s in &transcript.segments {
                println!("  [{:6.2} → {:6.2}] {}", s.start_secs, s.end_secs, s.text);
            }
            let text = transcript.to_text();
            println!("--- to_text ---\n{text}---");
            assert!(!text.trim().is_empty());
            assert_eq!(transcript.language.len(), 2);
        }
    }

    // Cancelling mid-run aborts the computation.
    let mid = Cancel::default();
    let flag = mid.clone();
    let setter = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    let t = Instant::now();
    let err = transcribe(&model_path, &samples, &TranscribeOptions::default(), &mut |_| {}, &mid).unwrap_err();
    setter.join().unwrap();
    println!("cancelled mid-run after {:.2?}: {err}", t.elapsed());

    // Cancellation before start is immediate.
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(transcribe(&model_path, &samples, &TranscribeOptions::default(), &mut |_| {}, &cancel).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
