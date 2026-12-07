//! Who spoke when. CONTRACT: signatures below are used by `notkara-engine`.
//!
//! - [`cached_model`] / [`ensure_model`]: the speakrs model files (pyannote segmentation-3.0,
//!   WeSpeaker ResNet34, community-1 PLDA) from `avencera/speakrs-models` at a pinned commit,
//!   in the standard Hugging Face hub cache (same resolution as `notkara-asr`).
//! - [`diarize`]: speakrs (a Rust port of pyannote community-1: powerset segmentation,
//!   per-window speaker embeddings, PLDA + VBx clustering) on 16 kHz mono samples. CoreML on
//!   macOS (falling back to the pure-Rust CPU backend if CoreML fails), CPU elsewhere. The
//!   pipeline is built per call and dropped before returning, so no model stays in memory
//!   (or alive at process exit).
//! - [`SpeakerTurn`] is `notkara_asr::SpeakerTurn`: feed the turns straight to
//!   `notkara_asr::assign_speakers`.
//!
//! Model licences: segmentation-3.0 MIT; WeSpeaker ResNet34 and the community-1 PLDA
//! CC-BY-4.0 (© pyannote / CNRS, WeSpeaker): credit them in About/README.

use anyhow::{Context, Result, anyhow, bail};
use notkara_core::{Cancel, Progress, cancelled};
use speakrs::{ExecutionMode, OwnedDiarizationPipeline, PipelineBuilder, PipelineConfig, RuntimeConfig};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub use notkara_asr::SpeakerTurn;

/// Hugging Face repo of the speakrs models.
pub const MODEL_REPO: &str = speakrs::models::MODEL_REPOSITORY;
/// The commit of [`MODEL_REPO`] that speakrs 0.8.1 is built for.
pub const MODEL_REVISION: &str = speakrs::models::MODEL_REVISION;

/// Same-speaker turns separated by at most this pause are joined.
const MERGE_GAP_SECS: f64 = 0.3;
/// A speaker with less than this share of all speech is folded into the most similar one
/// (a laugh, a cough or a moved recorder can grow a spurious cluster).
const MIN_SPEAKER_SHARE: f64 = 0.08;
/// …and so is one with less than this much speech in total, whatever the share.
const MIN_SPEAKER_SECS: f64 = 2.0;
/// Two speakers whose voice centroids are more similar than this (cosine) are one person.
/// Needs calibration on real recordings; the values are logged at debug level.
const SAME_SPEAKER_COSINE: f32 = 0.75;

/// Set to `1` to skip CoreML on macOS (debugging and benchmarking the CPU backend).
const FORCE_CPU_ENV: &str = "NOTKARA_DIARIZE_CPU";

/// The model files this build loads: CoreML bundles on macOS plus the CPU weights for the
/// fallback; the CPU weights elsewhere. Paths relative to the repo root.
fn model_files() -> Vec<String> {
    let mut files = speakrs::models::required_model_files(ExecutionMode::Cpu);
    #[cfg(target_os = "macos")]
    files.extend(speakrs::models::required_model_files(ExecutionMode::CoreMl));
    files.sort();
    files.dedup();
    files
}

/// The directory holding every model file (the pinned snapshot in the hub cache), if they are
/// all downloaded. Never touches the network.
pub fn cached_model() -> Option<PathBuf> {
    notkara_asr::cached_snapshot(MODEL_REPO, MODEL_REVISION, &model_files())
}

/// Download the model files into the hub cache if needed (about 300 MB on macOS, 33 MB
/// elsewhere) and return their directory. Reports the byte fraction; honours `cancel`.
pub fn ensure_model(progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
    notkara_asr::download_snapshot(MODEL_REPO, MODEL_REVISION, &model_files(), progress, cancel)
        .context("downloading the speaker models")
}

/// Who speaks when in `samples_16k` (16 kHz mono, `[-1, 1]`): speaker turns sorted by start,
/// never overlapping, speakers numbered 1, 2, … by first appearance. A recording with one
/// voice gives one speaker; silence gives no turns.
///
/// The models must be downloaded ([`ensure_model`]). Progress is coarse (model load, then
/// done): the analysis itself cannot report progress or be interrupted, but it is fast
/// (seconds per hour of audio with CoreML). `cancel` is checked before and after it.
pub fn diarize(samples_16k: &[f32], progress: Progress, cancel: &Cancel) -> Result<Vec<SpeakerTurn>> {
    if cancelled(cancel) {
        bail!("cancelled");
    }
    let dir = cached_model().ok_or_else(|| anyhow!("the speaker models are not downloaded"))?;
    progress(0.0);
    // speakrs needs at least one 10 s window's worth of samples to say anything useful; pad
    // very short clips with silence rather than fail.
    let padded;
    let samples = if samples_16k.len() < 16_000 * 10 {
        padded = [samples_16k, &vec![0.0; 16_000 * 10 - samples_16k.len()]].concat();
        &padded[..]
    } else {
        samples_16k
    };

    let started = Instant::now();
    let use_coreml = cfg!(target_os = "macos") && std::env::var(FORCE_CPU_ENV).as_deref() != Ok("1");
    let result = if use_coreml {
        match run(&dir, ExecutionMode::CoreMl, samples, progress, cancel) {
            Ok(r) => Ok(r),
            Err(e) if cancelled(cancel) => Err(e),
            Err(e) => {
                log::warn!("CoreML diarization failed, using the CPU: {e:#}");
                run(&dir, ExecutionMode::Cpu, samples, progress, cancel)
            }
        }
    } else {
        run(&dir, ExecutionMode::Cpu, samples, progress, cancel)
    }?;
    if cancelled(cancel) {
        bail!("cancelled");
    }

    let raw: Vec<RawTurn> = result
        .exclusive_segments
        .iter()
        .map(|s| RawTurn { start: s.start, end: s.end, label: s.speaker.clone() })
        .collect();
    let centroids: Vec<Centroid> =
        result.speaker_centroids().into_iter().map(|c| Centroid { label: c.label, embedding: c.embedding }).collect();
    drop(result);
    let turns = postprocess(&raw, &centroids);
    let audio_secs = samples_16k.len() as f64 / 16_000.0;
    let speakers = turns.iter().map(|t| t.speaker).max().unwrap_or(0);
    log::info!(
        "diarized {audio_secs:.1} s in {:.1?}: {} raw speakers → {speakers}, {} turns",
        started.elapsed(),
        centroids.len(),
        turns.len()
    );
    progress(1.0);
    Ok(turns)
}

/// Build the pipeline for `mode`, run it, drop it.
fn run(
    dir: &Path,
    mode: ExecutionMode,
    samples: &[f32],
    progress: Progress,
    cancel: &Cancel,
) -> Result<speakrs::DiarizationResult> {
    let t = Instant::now();
    #[allow(unused_mut)]
    let mut runtime = RuntimeConfig::default();
    #[cfg(target_os = "macos")]
    {
        // ~1.5 GB peak instead of ~4 GB on long recordings, same speed and accuracy.
        runtime.coreml_segmentation_batch = speakrs::CoreMlSegmentationBatch::Single;
    }
    let mut config = PipelineConfig::for_mode(mode);
    config.merge_gap = MERGE_GAP_SECS;
    let mut pipeline: OwnedDiarizationPipeline = PipelineBuilder::from_dir(dir, mode)
        .and_then(|b| b.runtime(runtime).pipeline(config).build())
        .map_err(|e| anyhow!("{e}"))
        .with_context(|| format!("loading the speaker models ({mode:?}) from {}", dir.display()))?;
    log::debug!("speaker models ({mode:?}) loaded in {:.1?}", t.elapsed());
    progress(0.1);
    if cancelled(cancel) {
        bail!("cancelled");
    }
    let t = Instant::now();
    // A panic inside the port must not take the whole job (or app) down.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pipeline.run(samples)));
    drop(pipeline);
    let result = match outcome {
        Ok(r) => r.map_err(|e| anyhow!("{e}")).context("speaker diarization failed")?,
        Err(_) => bail!("speaker diarization crashed ({mode:?})"),
    };
    log::debug!("speakrs ({mode:?}) ran in {:.1?}", t.elapsed());
    Ok(result)
}

/// A turn as speakrs labels it (`SPEAKER_00`, …).
#[derive(Debug, Clone)]
struct RawTurn {
    start: f64,
    end: f64,
    label: String,
}

/// A speaker's L2-normalised mean voice embedding.
#[derive(Debug, Clone)]
struct Centroid {
    label: String,
    embedding: Vec<f32>,
}

/// One speaker cluster during merging.
struct Cluster {
    labels: Vec<String>,
    secs: f64,
    /// Sum of member centroids weighted by speech seconds (cosine ignores the scale).
    embedding: Option<Vec<f32>>,
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

/// Fold spurious speakers into real ones, join same-speaker turns across short pauses, and
/// number speakers 1, 2, … by first appearance.
fn postprocess(raw: &[RawTurn], centroids: &[Centroid]) -> Vec<SpeakerTurn> {
    let mut clusters: Vec<Cluster> = Vec::new();
    for t in raw.iter().filter(|t| t.end > t.start) {
        match clusters.iter_mut().find(|c| c.labels[0] == t.label) {
            Some(c) => c.secs += t.end - t.start,
            None => clusters.push(Cluster { labels: vec![t.label.clone()], secs: t.end - t.start, embedding: None }),
        }
    }
    for c in &mut clusters {
        c.embedding = centroids
            .iter()
            .find(|x| x.label == c.labels[0])
            .map(|x| x.embedding.iter().map(|v| v * c.secs as f32).collect());
    }
    let total: f64 = clusters.iter().map(|c| c.secs).sum();

    while clusters.len() > 1 {
        // The smallest speaker that is too small to be real, if any…
        let smallest = (0..clusters.len())
            .filter(|&i| clusters[i].secs < MIN_SPEAKER_SECS || clusters[i].secs < MIN_SPEAKER_SHARE * total)
            .min_by(|&a, &b| clusters[a].secs.total_cmp(&clusters[b].secs));
        let (from, into) = if let Some(i) = smallest {
            // …goes to the most similar voice (or the biggest speaker if similarity is unknown).
            let best = (0..clusters.len()).filter(|&j| j != i).max_by(|&a, &b| {
                similarity(&clusters[i], &clusters[a])
                    .total_cmp(&similarity(&clusters[i], &clusters[b]))
                    .then(clusters[a].secs.total_cmp(&clusters[b].secs))
            });
            log::debug!(
                "folding speaker {:?} ({:.1} s, {:.1} %) into {:?}",
                clusters[i].labels,
                clusters[i].secs,
                100.0 * clusters[i].secs / total.max(1e-9),
                best.map(|j| &clusters[j].labels)
            );
            (i, best.unwrap())
        } else {
            // Otherwise the most similar pair, if they are similar enough to be one person.
            let mut best: Option<(usize, usize, f32)> = None;
            for a in 0..clusters.len() {
                for b in a + 1..clusters.len() {
                    let s = similarity(&clusters[a], &clusters[b]);
                    log::debug!("speakers {:?} / {:?}: cosine {s:.3}", clusters[a].labels, clusters[b].labels);
                    if best.is_none_or(|(_, _, x)| s > x) {
                        best = Some((a, b, s));
                    }
                }
            }
            match best {
                Some((a, b, s)) if s > SAME_SPEAKER_COSINE => {
                    log::debug!("merging similar speakers {:?} and {:?} (cosine {s:.3})", clusters[a].labels, clusters[b].labels);
                    if clusters[a].secs < clusters[b].secs { (a, b) } else { (b, a) }
                }
                _ => break,
            }
        };
        let gone = clusters.remove(from);
        let into = if from < into { into - 1 } else { into };
        let c = &mut clusters[into];
        c.labels.extend(gone.labels);
        c.secs += gone.secs;
        c.embedding = match (c.embedding.take(), gone.embedding) {
            (Some(a), Some(b)) => Some(a.iter().zip(&b).map(|(x, y)| x + y).collect()),
            (a, b) => a.or(b),
        };
    }

    let cluster_of = |label: &str| clusters.iter().position(|c| c.labels.iter().any(|l| l == label));
    let mut turns: Vec<(f64, f64, usize)> =
        raw.iter().filter(|t| t.end > t.start).filter_map(|t| Some((t.start, t.end, cluster_of(&t.label)?))).collect();
    turns.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out: Vec<SpeakerTurn> = Vec::new();
    let mut order: Vec<usize> = Vec::new();
    for (start, end, c) in turns {
        let speaker = match order.iter().position(|&o| o == c) {
            Some(i) => i + 1,
            None => {
                order.push(c);
                order.len()
            }
        } as u32;
        match out.last_mut() {
            Some(last) if last.speaker == speaker && start - last.end <= MERGE_GAP_SECS => last.end = last.end.max(end),
            Some(last) if start < last.end => {
                // Exclusive segments never overlap; keep it that way after relabelling.
                let start = last.end;
                if end > start {
                    out.push(SpeakerTurn { start, end, speaker });
                }
            }
            _ => out.push(SpeakerTurn { start, end, speaker }),
        }
    }
    out
}

/// Cosine similarity of two clusters' voices; `-1` when either is unknown.
fn similarity(a: &Cluster, b: &Cluster) -> f32 {
    match (&a.embedding, &b.embedding) {
        (Some(x), Some(y)) => cosine(x, y),
        _ => -1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(start: f64, end: f64, label: &str) -> RawTurn {
        RawTurn { start, end, label: label.into() }
    }

    fn centroid(label: &str, embedding: &[f32]) -> Centroid {
        Centroid { label: label.into(), embedding: embedding.to_vec() }
    }

    fn triples(turns: &[SpeakerTurn]) -> Vec<(f64, f64, u32)> {
        turns.iter().map(|t| (t.start, t.end, t.speaker)).collect()
    }

    #[test]
    fn numbers_by_first_appearance_and_joins_short_gaps() {
        let r = [raw(5.0, 9.0, "SPEAKER_00"), raw(0.0, 4.0, "SPEAKER_01"), raw(9.2, 12.0, "SPEAKER_00"), raw(13.0, 16.0, "SPEAKER_01")];
        let c = [centroid("SPEAKER_00", &[1.0, 0.0]), centroid("SPEAKER_01", &[0.0, 1.0])];
        assert_eq!(triples(&postprocess(&r, &c)), [(0.0, 4.0, 1), (5.0, 12.0, 2), (13.0, 16.0, 1)]);
    }

    #[test]
    fn folds_a_tiny_speaker_into_the_most_similar_voice() {
        // 60 s + 50 s of two voices, 3 s (2.7 %) of a third that sounds like the second.
        let r = [raw(0.0, 60.0, "SPEAKER_00"), raw(60.0, 63.0, "SPEAKER_02"), raw(63.1, 113.0, "SPEAKER_01")];
        let c = [
            centroid("SPEAKER_00", &[1.0, 0.0, 0.0]),
            centroid("SPEAKER_01", &[0.0, 1.0, 0.0]),
            centroid("SPEAKER_02", &[0.1, 0.6, 0.79]),
        ];
        assert_eq!(triples(&postprocess(&r, &c)), [(0.0, 60.0, 1), (60.0, 113.0, 2)]);
    }

    #[test]
    fn merges_two_similar_voices_into_one_speaker() {
        // Dictation split into two clusters with near-identical voices: one speaker.
        let r = [raw(0.0, 30.0, "SPEAKER_00"), raw(31.0, 60.0, "SPEAKER_01"), raw(61.0, 90.0, "SPEAKER_00")];
        let c = [centroid("SPEAKER_00", &[1.0, 0.1]), centroid("SPEAKER_01", &[0.95, 0.3])];
        assert_eq!(triples(&postprocess(&r, &c)), [(0.0, 30.0, 1), (31.0, 60.0, 1), (61.0, 90.0, 1)]);
        // Different voices stay apart, even when both are short (a 27 s exchange).
        let r = [raw(0.0, 6.0, "SPEAKER_00"), raw(6.5, 14.0, "SPEAKER_01"), raw(14.5, 27.0, "SPEAKER_00")];
        let c = [centroid("SPEAKER_00", &[1.0, 0.1]), centroid("SPEAKER_01", &[0.2, 1.0])];
        assert_eq!(triples(&postprocess(&r, &c)), [(0.0, 6.0, 1), (6.5, 14.0, 2), (14.5, 27.0, 1)]);
    }

    #[test]
    fn missing_centroid_and_empty_input() {
        assert!(postprocess(&[], &[]).is_empty());
        // A tiny speaker without a centroid goes to the biggest one.
        let r = [raw(0.0, 50.0, "SPEAKER_00"), raw(50.0, 51.0, "SPEAKER_05"), raw(51.0, 80.0, "SPEAKER_01")];
        let c = [centroid("SPEAKER_00", &[1.0, 0.0]), centroid("SPEAKER_01", &[0.0, 1.0])];
        assert_eq!(triples(&postprocess(&r, &c)), [(0.0, 51.0, 1), (51.0, 80.0, 2)]);
    }

    #[test]
    fn model_file_list() {
        let files = model_files();
        assert!(files.iter().any(|f| f == "segmentation-3.0.safetensors"), "{files:?}");
        assert!(files.iter().any(|f| f.starts_with("plda_")));
        #[cfg(target_os = "macos")]
        assert!(files.iter().any(|f| f.ends_with(".mlmodelc/model.mil")));
    }

    #[test]
    fn diarize_respects_cancel_first() {
        let cancel = Cancel::default();
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(diarize(&[0.0; 16_000], &mut |_| {}, &cancel).is_err());
    }
}
