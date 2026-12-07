//! Diarization of real recorder files, then the speaker-labelled transcript. Ignored by
//! default (needs the recorder volume; downloads the speaker models, ~300 MB on macOS, and uses
//! the cached whisper large-v3-turbo model):
//!
//! ```sh
//! cargo test --release -p notkara-diarize --test real_recording -- --ignored --nocapture
//! ```
//!
//! `NOTKARA_TEST_WAVS` (comma-separated paths) overrides the inputs; `NOTKARA_DIARIZE_CPU=1`
//! benchmarks the CPU backend; `NOTKARA_TEST_NO_ASR=1` skips the transcript (clean RSS figures). Sources are only ever read (copied to a temp dir first);
//! nothing under `/Volumes` is written.

use notkara_asr::{TranscribeOptions, assign_speakers, transcribe};
use notkara_core::{AsrModel, Cancel};
use notkara_diarize::{cached_model, diarize, ensure_model};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_WAVS: &str = "/Volumes/INSTAMIC/BLIK_005.wav,/Volumes/INSTAMIC/BLIK_003.wav";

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

/// Windowed-sinc low-pass + linear-position resampling to 16 kHz (good enough for a test).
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

/// Peak resident set size of this process so far, in MB (macOS reports bytes, Linux KiB).
fn peak_rss_mb() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: getrusage fills the struct it is given.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return f64::NAN;
    }
    // SAFETY: initialised by the successful call above.
    let max = unsafe { usage.assume_init() }.ru_maxrss as f64;
    if cfg!(target_os = "macos") { max / 1e6 } else { max / 1e3 }
}

#[test]
#[ignore = "needs the recorder volume and model downloads"]
fn diarize_real_recordings() {
    let _ = env_logger::builder().is_test(true).try_init();
    let sources: Vec<PathBuf> =
        std::env::var("NOTKARA_TEST_WAVS").unwrap_or_else(|_| DEFAULT_WAVS.into()).split(',').map(PathBuf::from).collect();
    let dir = std::env::temp_dir().join(format!("notkara-diarize-it-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cancel = Cancel::default();

    println!("speaker models cached: {:?}", cached_model());
    let t = Instant::now();
    let mut last = -1;
    let models = ensure_model(
        &mut |f| {
            let pct = (f * 100.0) as i32;
            if pct / 10 != last / 10 {
                println!("  download {pct}%");
                last = pct;
            }
        },
        &cancel,
    )
    .expect("speaker models");
    println!("speaker models at {} ({:.1?})", models.display(), t.elapsed());
    assert_eq!(cached_model().as_deref(), Some(models.as_path()));

    let whisper = notkara_asr::cached_model(AsrModel::LargeV3Turbo);

    for source in &sources {
        assert!(source.is_file(), "{} not found (connect the recorder or set NOTKARA_TEST_WAVS)", source.display());
        // Work on a copy; the recorder is read-only for us.
        let wav = dir.join(source.file_name().unwrap());
        std::fs::copy(source, &wav).unwrap();
        let (raw, rate) = read_wav(&wav);
        let samples = resample_16k(&raw, rate);
        let audio_secs = samples.len() as f64 / 16_000.0;
        println!("\n=== {} ({audio_secs:.1} s)", source.display());

        for run in 1..=2 {
            let t = Instant::now();
            let mut calls = 0;
            let turns = diarize(&samples, &mut |_| calls += 1, &cancel).expect("diarize");
            let secs = t.elapsed().as_secs_f64();
            println!(
                "diarize run {run}: {secs:.2} s ({:.0}× real time), {} turns, {} speakers, {calls} progress calls, peak RSS {:.0} MB",
                audio_secs / secs,
                turns.len(),
                turns.iter().map(|t| t.speaker).max().unwrap_or(0),
                peak_rss_mb()
            );
            if run == 1 {
                for t in &turns {
                    println!("  [{:7.2} → {:7.2}] speaker {}", t.start, t.end, t.speaker);
                }
                assert!(turns.windows(2).all(|w| w[0].end <= w[1].start + 1e-9), "overlapping turns");
                assert_eq!(turns.first().map(|t| t.speaker), Some(1));
            }
        }

        if std::env::var("NOTKARA_TEST_NO_ASR").as_deref() == Ok("1") {
            continue;
        }
        let Some(model) = whisper.as_deref() else {
            println!("(whisper large-v3-turbo not cached; skipping the labelled transcript)");
            continue;
        };
        let turns = diarize(&samples, &mut |_| {}, &cancel).unwrap();
        let t = Instant::now();
        let mut transcript = transcribe(model, &samples, &TranscribeOptions::default(), &mut |_| {}, &cancel).expect("transcribe");
        println!("transcribed in {:.1?} ({})", t.elapsed(), transcript.language);
        let words: usize = transcript.segments.iter().map(|s| s.words.len()).sum();
        println!("{} segments, {words} words with timing", transcript.segments.len());
        for s in transcript.segments.iter().take(6) {
            let w: Vec<String> = s.words.iter().map(|w| format!("{}[{:.2}-{:.2}]", w.text, w.start, w.end)).collect();
            println!("  {}", w.join(" "));
        }
        assert!(words > 0, "no word timing");
        assign_speakers(&mut transcript, &turns);
        let label = |n: u32| if transcript.language == "pl" { format!("Mówca {n}") } else { format!("Speaker {n}") };
        println!("--- to_text_with_speakers ---\n{}---", transcript.to_text_with_speakers(label));
    }
    notkara_asr::unload_model();
    let _ = std::fs::remove_dir_all(&dir);
}
