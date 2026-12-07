//! One job: the recordings of a volume, one file, or a redo of one entry. See the "Pipeline"
//! section of `docs/PLAN.md`.

use crate::steps::Steps;
use crate::worker::{Inner, Job, source_ref};
use crate::{reconcile, remove, text};
use crate::{Event, Stage};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Local, NaiveDateTime};
use notkara_asr::TranscribeOptions;
use notkara_core::naming::{audio_basename, daily_folder_name, titled_basename};
use notkara_core::{AudioFormat, Config, Entry, SourceRef, StepStatus, Toc, Volume};
use notkara_notes::NoteMeta;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Extensions a basename must be free for (every file an entry may ever have).
pub(crate) const OUTPUT_EXTS: &[&str] = &["wav", "mp3", "m4a", "flac", "ogg", "opus", "aif", "aiff", "wma", "aac", "txt", "md", "html", "pdf"];

const PROGRESS_EVERY: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Done,
    Failed,
    Cancelled,
    Skipped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Audio,
    Transcript,
    Prettify,
    Pdf,
    Share,
}

impl Step {
    fn name(self) -> &'static str {
        match self {
            Step::Audio => "audio",
            Step::Transcript => "transcript",
            Step::Prettify => "prettify",
            Step::Pdf => "pdf",
            Step::Share => "share",
        }
    }

    fn status(self, entry: &mut Entry) -> &mut StepStatus {
        match self {
            Step::Audio => &mut entry.audio,
            Step::Transcript => &mut entry.transcript,
            Step::Prettify => &mut entry.prettify,
            Step::Pdf => &mut entry.pdf,
            Step::Share => &mut entry.share,
        }
    }
}

/// Decide which steps to run: failed and pending ones, and ones the settings enable now that
/// were off; steps whose inputs can never exist stay off.
pub(crate) fn plan(entry: &mut Entry, cfg: &Config) {
    fn want(s: &mut StepStatus, enabled_now: bool, possible: bool) {
        *s = match *s {
            StepStatus::Done => StepStatus::Done,
            _ if !possible => StepStatus::Off,
            StepStatus::Failed | StepStatus::Pending => StepStatus::Pending,
            StepStatus::Off if enabled_now => StepStatus::Pending,
            StepStatus::Off => StepStatus::Off,
        };
    }
    want(&mut entry.audio, cfg.audio.enabled, true);
    want(&mut entry.transcript, cfg.transcript.enabled, true);
    let has_transcript = entry.transcript != StepStatus::Off;
    want(&mut entry.prettify, cfg.transcript.enabled && cfg.transcript.prettify, has_transcript);
    want(&mut entry.pdf, cfg.pdf.enabled, has_transcript);
    let has_pdf = entry.pdf != StepStatus::Off;
    want(&mut entry.share, cfg.pdf.sharing(), has_pdf);
    // This run re-creates the errors of the steps it runs; older ones are history.
    entry.errors.clear();
}

fn local_naive(t: std::time::SystemTime) -> NaiveDateTime {
    DateTime::<Local>::from(t).naive_local()
}

/// A free basename in `dir`: no file with any `OUTPUT_EXTS` extension, and no other ToC entry
/// using it (as id, or as basename in the same folder).
fn unique_basename(dir: &Path, folder: &str, base: &str, toc: &Toc, own_id: Option<&str>) -> String {
    let taken = |cand: &str| {
        OUTPUT_EXTS.iter().any(|e| dir.join(format!("{cand}.{e}")).exists())
            || toc.entries.iter().any(|e| Some(e.id.as_str()) != own_id && (e.id == cand || (e.folder == folder && e.basename == cand)))
    };
    if !taken(base) {
        return base.to_string();
    }
    (2..).map(|n| format!("{base}-{n}")).find(|c| !taken(c)).unwrap_or_else(|| base.to_string())
}

/// Path of the original recording if it is still reachable (and still the same size).
pub(crate) fn locate_source(steps: &dyn Steps, source: &SourceRef) -> Option<PathBuf> {
    if source.path.is_empty() {
        return None;
    }
    let p = Path::new(&source.path);
    let candidate = if p.is_absolute() {
        Some(p.to_path_buf())
    } else {
        steps
            .list_volumes()
            .into_iter()
            .find(|v| v.name == source.volume)
            .map(|v| source.path.split('/').fold(v.path, |acc, c| acc.join(c)))
    };
    candidate.filter(|c| std::fs::metadata(c).is_ok_and(|m| m.is_file() && m.len() == source.size))
}

fn write_text(path: &Path, text: &str) -> Result<()> {
    craft_atomic::atomic_write(path, text.as_bytes()).with_context(|| format!("cannot write {}", path.display()))
}

pub(crate) fn run_job(inner: &Inner, job: &Job) {
    let cfg = inner.config();
    let data_dir = cfg.data_dir();
    let job_volume = match job {
        Job::Process(v) => v.clone(),
        Job::File { path, volume_name } => {
            Volume { name: volume_name.clone(), path: path.parent().map(Path::to_path_buf).unwrap_or_default() }
        }
        Job::Redo(_) | Job::MakeNotes(_) | Job::Reconcile => Volume { name: String::new(), path: PathBuf::new() },
    };
    let fail_job = |msg: String, volume: Volume| {
        inner.emit(Event::Error(msg));
        inner.finish_job(Event::JobFinished { volume, done: 0, failed: 0, cancelled: false });
    };
    if let Err(e) = std::fs::create_dir_all(&data_dir) {
        return fail_job(format!("The data folder {} cannot be created: {e}", data_dir.display()), job_volume);
    }
    if let Err(e) = inner.sync_toc(&mut inner.lock(), &data_dir) {
        return fail_job(format!("Cannot read {}: {e:#}", Toc::path(&data_dir).display()), job_volume);
    }
    let mut run =
        Run { inner, cfg, data_dir, volume: job_volume.clone(), index: 0, total: 0, file: String::new(), save_failed: false, regen: false };

    match job {
        Job::Process(volume) => {
            let list = match inner.unprocessed(volume) {
                Ok(l) => l,
                Err(e) => return fail_job(format!("Cannot read {}: {e}", volume.path.display()), job_volume),
            };
            run.total = list.len();
            inner.emit(Event::JobStarted { volume: volume.clone(), total: run.total });
            let (mut done, mut failed) = (0, 0);
            for (index, (path, source)) in list.into_iter().enumerate() {
                if inner.cancelled() {
                    break;
                }
                run.index = index;
                match run.process_new(&path, source) {
                    Outcome::Done => done += 1,
                    Outcome::Failed => failed += 1,
                    Outcome::Cancelled | Outcome::Skipped => {}
                }
            }
            inner.finish_job(Event::JobFinished { volume: volume.clone(), done, failed, cancelled: inner.cancelled() });
            if let Ok(list) = inner.unprocessed(volume) {
                inner.emit(Event::Pending { volume: volume.clone(), count: list.len() });
            }
        }
        Job::File { path, volume_name } => {
            // A file on a mounted volume of that name is identified like a scanned recording.
            let root = inner
                .steps
                .list_volumes()
                .into_iter()
                .find(|v| &v.name == volume_name && path.starts_with(&v.path))
                .map(|v| v.path)
                .unwrap_or_default();
            run.volume = Volume { name: volume_name.clone(), path: if root.as_os_str().is_empty() { job_volume.path.clone() } else { root.clone() } };
            run.total = 1;
            inner.emit(Event::JobStarted { volume: run.volume.clone(), total: 1 });
            let Some(source) = source_ref(volume_name, &root, path) else {
                inner.emit(Event::Error(format!("Cannot read {}", path.display())));
                inner.finish_job(Event::JobFinished { volume: run.volume.clone(), done: 0, failed: 1, cancelled: false });
                return;
            };
            if let Some(e) = inner.lock().toc.find_source(&source) {
                inner.emit(Event::Error(format!("{} was already processed ({}); use redo to re-run its steps", path.display(), e.id)));
                inner.finish_job(Event::JobFinished { volume: run.volume.clone(), done: 0, failed: 0, cancelled: false });
                return;
            }
            let outcome = run.process_new(path, source);
            inner.finish_job(Event::JobFinished {
                volume: run.volume.clone(),
                done: usize::from(outcome == Outcome::Done),
                failed: usize::from(outcome == Outcome::Failed),
                cancelled: inner.cancelled(),
            });
        }
        Job::Reconcile => run.reconcile(),
        Job::Redo(id) | Job::MakeNotes(id) => {
            let Some(entry) = inner.lock().toc.find(id).cloned() else {
                return fail_job(format!("No entry {id} in {}", Toc::path(&run.data_dir).display()), job_volume);
            };
            let source = run.locate_source(&entry.source);
            run.volume = Volume {
                name: entry.source.volume.clone(),
                path: source.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf).unwrap_or_default(),
            };
            if let Some(v) = inner.steps.list_volumes().into_iter().find(|v| v.name == entry.source.volume) {
                run.volume = v;
            }
            run.total = 1;
            inner.emit(Event::JobStarted { volume: run.volume.clone(), total: 1 });
            let outcome = if matches!(job, Job::MakeNotes(_)) { run.make_notes(entry, source) } else { run.redo(entry, source) };
            inner.finish_job(Event::JobFinished {
                volume: run.volume.clone(),
                done: usize::from(outcome == Outcome::Done),
                failed: usize::from(outcome == Outcome::Failed),
                cancelled: inner.cancelled(),
            });
        }
    }
}

struct Run<'a> {
    inner: &'a Inner,
    cfg: Config,
    data_dir: PathBuf,
    volume: Volume,
    index: usize,
    total: usize,
    /// File name of the recording being processed (for progress).
    file: String,
    /// A ToC save failed in this job already (reported once).
    save_failed: bool,
    /// Re-creating missing files (reconcile): never rename, write only files that are missing.
    regen: bool,
}

impl Run<'_> {
    fn abs(&self, rel: &str) -> PathBuf {
        rel.split('/').fold(self.data_dir.clone(), |p, c| p.join(c))
    }

    fn rel(entry: &Entry, name: &str) -> String {
        format!("{}/{}", entry.folder, name)
    }

    fn existing(&self, rel: Option<&String>) -> Option<PathBuf> {
        rel.map(|r| self.abs(r)).filter(|p| p.is_file())
    }

    /// Progress callback for one stage: sends `Progress` at most every 100 ms (and always the
    /// first and the final report).
    fn progress(&self, stage: Stage) -> impl FnMut(f32) + '_ {
        let mut last: Option<Instant> = None;
        move |fraction: f32| {
            let now = Instant::now();
            if fraction >= 1.0 || last.is_none_or(|t| now.duration_since(t) >= PROGRESS_EVERY) {
                last = Some(now);
                self.inner.emit(Event::Progress {
                    volume: self.volume.clone(),
                    index: self.index,
                    total: self.total,
                    file: self.file.clone(),
                    stage,
                    fraction: fraction.clamp(0.0, 1.0),
                });
            }
        }
    }

    /// Store the entry in the ToC, save it, and tell the UI.
    fn save(&mut self, entry: &Entry) {
        let result = {
            let mut state = self.inner.lock();
            state.toc.upsert(entry.clone());
            state.toc.save(&self.data_dir)
        };
        if let Err(e) = result
            && !self.save_failed
        {
            self.save_failed = true;
            self.inner.emit(Event::Error(format!("Cannot save {}: {e:#}", Toc::path(&self.data_dir).display())));
        }
        self.inner.emit(Event::EntryUpdated(entry.clone()));
    }

    fn locate_source(&self, source: &SourceRef) -> Option<PathBuf> {
        locate_source(&*self.inner.steps, source)
    }

    fn process_new(&mut self, src: &Path, source: SourceRef) -> Outcome {
        self.file = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if self.inner.lock().toc.find_source(&source).is_some() {
            return Outcome::Skipped;
        }
        let steps = &self.inner.steps;
        let recorded_at = steps.recording_time(src).unwrap_or_else(|| {
            std::fs::metadata(src).and_then(|m| m.modified()).map(local_naive).unwrap_or_else(|_| Local::now().naive_local())
        });
        let duration_secs = steps.duration_secs(src);
        let folder = daily_folder_name(recorded_at.date(), &source.volume);
        let folder_abs = self.data_dir.join(&folder);
        if let Err(e) = std::fs::create_dir_all(&folder_abs) {
            self.inner.emit(Event::Error(format!("The folder {} cannot be created: {e}", folder_abs.display())));
            return Outcome::Failed;
        }
        let basename = {
            let state = self.inner.lock();
            unique_basename(&folder_abs, &folder, &audio_basename(recorded_at, &source.volume), &state.toc, None)
        };
        let mut entry = Entry {
            id: basename.clone(),
            source,
            recorded_at: Some(recorded_at),
            duration_secs,
            folder,
            basename,
            processed_at: Some(Local::now()),
            ..Default::default()
        };
        plan(&mut entry, &self.cfg);
        self.save(&entry);
        self.run_steps(&mut entry, None, Some(src), false)
    }

    fn redo(&mut self, mut entry: Entry, source: Option<PathBuf>) -> Outcome {
        self.file = Path::new(&entry.source.path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| entry.id.clone());
        plan(&mut entry, &self.cfg);
        entry.processed_at = Some(Local::now());
        self.save(&entry);
        self.run_steps(&mut entry, None, source.as_deref(), false)
    }

    /// `Command::MakeNotes`: transcript (only if needed and missing), prettify (if the notes are
    /// missing), PDF (always re-made) and share (if on in the settings and not shared yet),
    /// whatever the on/off switches say. The audio step is left alone.
    fn make_notes(&mut self, mut entry: Entry, source: Option<PathBuf>) -> Outcome {
        use StepStatus::*;
        self.file = Path::new(&entry.source.path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| entry.id.clone());
        let have_md = entry.prettify == Done && self.existing(entry.files.markdown.as_ref()).is_some();
        let have_txt = entry.transcript == Done && self.existing(entry.files.transcript.as_ref()).is_some();
        let mut run: Vec<Step> = Vec::new();
        if !have_md {
            if !have_txt {
                entry.transcript = Pending;
                run.push(Step::Transcript);
            }
            entry.prettify = Pending;
            run.push(Step::Prettify);
        }
        entry.pdf = Pending;
        run.push(Step::Pdf);
        if self.cfg.pdf.share && self.cfg.pdf.share_dir.is_some() && entry.share != Done {
            entry.share = Pending;
            run.push(Step::Share);
        }
        entry.errors.retain(|e| !run.iter().any(|s| e.starts_with(&format!("{}: ", s.name()))));
        entry.processed_at = Some(Local::now());
        self.save(&entry);
        self.run_steps(&mut entry, None, source.as_deref(), true)
    }

    /// `Command::Reconcile`: check the data folder, save the ToC once, then re-create what is
    /// missing (one job, cancellable).
    fn reconcile(&mut self) {
        let inner = self.inner;
        let toc = inner.lock().toc.clone();
        let plan = reconcile::plan(&toc, &self.data_dir, &self.cfg, &*inner.steps);
        let report = &plan.report;
        let touched = !report.pruned.is_empty() || !plan.changed.is_empty() || !plan.adopted.is_empty();
        if touched {
            let result = {
                let mut state = inner.lock();
                state.toc.entries.retain(|e| !report.pruned.contains(&e.id));
                for e in plan.changed.iter().chain(&plan.adopted) {
                    state.toc.upsert(e.clone());
                }
                state.toc.save(&self.data_dir)
            };
            if let Err(e) = result {
                inner.emit(Event::Error(format!("Cannot save {}: {e:#}", Toc::path(&self.data_dir).display())));
                self.save_failed = true;
            }
            for e in plan.changed.iter().chain(&plan.adopted) {
                inner.emit(Event::EntryUpdated(e.clone()));
            }
            log::info!(
                "reconciled {}: {} missing file(s), {} to re-create, {} pruned, {} adopted",
                self.data_dir.display(),
                report.missing.len(),
                report.regenerate.len(),
                report.pruned.len(),
                report.adopted.len()
            );
        }
        inner.emit(Event::Reconciled { regenerate: report.regenerate.len(), pruned: report.pruned.clone(), adopted: plan.adopted.len() });
        if report.regenerate.is_empty() {
            return;
        }
        self.total = report.regenerate.len();
        inner.emit(Event::JobStarted { volume: self.volume.clone(), total: self.total });
        let (mut done, mut failed) = (0, 0);
        for (index, id) in report.regenerate.iter().enumerate() {
            if inner.cancelled() {
                break;
            }
            let Some(mut entry) = inner.lock().toc.find(id).cloned() else { continue };
            self.index = index;
            self.file = Path::new(&entry.source.path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| entry.id.clone());
            // Adopted files are new entries (named by title like any other); the others keep
            // their names.
            self.regen = !plan.adopted.iter().any(|a| &a.id == id);
            let source = self.locate_source(&entry.source);
            match self.run_steps(&mut entry, None, source.as_deref(), false) {
                Outcome::Done => done += 1,
                Outcome::Failed => failed += 1,
                Outcome::Cancelled | Outcome::Skipped => {}
            }
        }
        self.regen = false;
        inner.finish_job(Event::JobFinished { volume: self.volume.clone(), done, failed, cancelled: inner.cancelled() });
    }

    /// Run every `Pending` step whose inputs are there, in order, saving after each.
    /// `notes_only`: leave the audio step out (and out of the outcome).
    fn run_steps(&mut self, entry: &mut Entry, mut text: Option<String>, source: Option<&Path>, notes_only: bool) -> Outcome {
        use StepStatus::*;
        if entry.audio == Pending && !notes_only {
            if self.inner.cancelled() {
                return Outcome::Cancelled;
            }
            let r = self.step_audio(entry, source);
            self.finish(entry, Step::Audio, r);
        }
        if entry.transcript == Pending {
            if self.inner.cancelled() {
                return Outcome::Cancelled;
            }
            let r = self.step_transcript(entry, source).map(|t| text = Some(t));
            self.finish(entry, Step::Transcript, r);
        }
        if entry.prettify == Pending && entry.transcript == Done {
            if self.inner.cancelled() {
                return Outcome::Cancelled;
            }
            let r = self.step_prettify(entry, text.as_deref());
            self.finish(entry, Step::Prettify, r);
        }
        // From the prettified notes, or from the transcript when prettify is off.
        if entry.pdf == Pending && (entry.prettify == Done || (entry.transcript == Done && entry.prettify == Off)) {
            if self.inner.cancelled() {
                return Outcome::Cancelled;
            }
            let r = self.step_pdf(entry, text.as_deref());
            self.finish(entry, Step::Pdf, r);
        }
        if entry.share == Pending && entry.pdf == Done {
            if self.inner.cancelled() {
                return Outcome::Cancelled;
            }
            let r = self.step_share(entry);
            self.finish(entry, Step::Share, r);
        }
        let statuses = [if notes_only { Off } else { entry.audio }, entry.transcript, entry.prettify, entry.pdf, entry.share];
        let outcome = if statuses.contains(&Failed) {
            Outcome::Failed
        } else if statuses.contains(&Pending) {
            if self.inner.cancelled() { Outcome::Cancelled } else { Outcome::Failed }
        } else {
            Outcome::Done
        };
        if outcome == Outcome::Done && !self.inner.cancelled() {
            self.maybe_remove(entry);
        }
        outcome
    }

    /// `AudioAction::remove_from_recorder`: delete the recording from the recorder when every
    /// rule in `remove.rs` holds. A refusal or a failed delete is noted in `entry.errors`
    /// (prefix `remove: `) without failing the entry.
    fn maybe_remove(&mut self, entry: &mut Entry) {
        if !(self.cfg.audio.enabled && self.cfg.audio.remove_from_recorder) || entry.removed_from_recorder_at.is_some() {
            return;
        }
        let steps = self.inner.steps.clone();
        let cancel = self.inner.cancel.clone();
        let verdict = {
            let mut p = self.progress(Stage::Removing);
            remove::check(&self.cfg, entry, &self.data_dir, &*steps, &mut p, &cancel)
        };
        let error = match verdict {
            remove::Verdict::Skip(why) => {
                log::info!("{}: not removing the recording from the recorder: {why}", entry.id);
                return;
            }
            remove::Verdict::Refuse(why) => why,
            remove::Verdict::Remove(path) => {
                if self.inner.cancelled() {
                    return;
                }
                match std::fs::remove_file(&path) {
                    Ok(()) => {
                        log::info!("{}: removed {} from the recorder", entry.id, path.display());
                        entry.removed_from_recorder_at = Some(Local::now());
                        entry.errors.retain(|e| !e.starts_with(remove::ERROR_PREFIX));
                        self.progress(Stage::Removing)(1.0);
                        self.save(entry);
                        return;
                    }
                    Err(e) => format!("cannot delete {}: {e}", path.display()),
                }
            }
        };
        log::warn!("{}: {error}", entry.id);
        entry.errors.retain(|e| !e.starts_with(remove::ERROR_PREFIX));
        entry.errors.push(format!("{}{error}", remove::ERROR_PREFIX));
        self.save(entry);
    }

    /// Record a step's result. A step that errs because of a cancel stays `Pending`.
    fn finish(&mut self, entry: &mut Entry, step: Step, result: Result<()>) {
        let prefix = format!("{}: ", step.name());
        entry.errors.retain(|e| !e.starts_with(&prefix));
        *step.status(entry) = match result {
            Ok(()) => StepStatus::Done,
            Err(_) if self.inner.cancelled() => StepStatus::Pending,
            Err(e) => {
                log::warn!("{} {}: {e:#}", entry.id, step.name());
                entry.errors.push(format!("{prefix}{e:#}"));
                StepStatus::Failed
            }
        };
        self.save(entry);
    }

    fn step_audio(&mut self, entry: &mut Entry, source: Option<&Path>) -> Result<()> {
        let src = source.ok_or_else(|| anyhow!("the recording is not available (is the recorder connected?)"))?;
        let src_ext = src.extension().map(|e| e.to_string_lossy().to_lowercase()).filter(|e| !e.is_empty()).unwrap_or_else(|| "wav".into());
        let format = self.cfg.audio.format;
        let convert = format == AudioFormat::Clean;
        let ext = if convert { "mp3".to_string() } else { src_ext };
        let name = format!("{}.{ext}", entry.basename);
        let dst = self.data_dir.join(&entry.folder).join(&name);
        let cancel = self.inner.cancel.clone();
        let steps = self.inner.steps.clone();
        if convert {
            let mut p = self.progress(Stage::Converting);
            p(0.0);
            steps.export_clean_mp3(src, &dst, self.cfg.audio.mp3_quality, entry.title.as_deref(), entry.recorded_at, &mut p, &cancel)?;
            p(1.0);
        } else {
            let mut p = self.progress(Stage::Copying);
            p(0.0);
            steps.copy_original(src, &dst, &mut p, &cancel)?;
            p(1.0);
        }
        entry.files.audio = Some(Self::rel(entry, &name));
        entry.files.audio_format = Some(format);
        Ok(())
    }

    /// Returns the transcript text.
    fn step_transcript(&mut self, entry: &mut Entry, source: Option<&Path>) -> Result<String> {
        // Transcribe from the untouched recording when we have it: the clean copy has already been
        // denoised for listening, and denoising twice (or at all, for Whisper) costs accuracy.
        let copy = self.existing(entry.files.audio.as_ref());
        let copy_is_original = entry.files.audio_format != Some(AudioFormat::Clean);
        let input = copy
            .clone()
            .filter(|_| copy_is_original)
            .or_else(|| source.filter(|p| p.is_file()).map(Path::to_path_buf))
            .or(copy)
            .ok_or_else(|| anyhow!("no audio to transcribe (is the recorder connected?)"))?;
        let cancel = self.inner.cancel.clone();
        let steps = self.inner.steps.clone();
        let model = self.cfg.transcript.model;
        let model_path = if steps.asr_model_cached(model) {
            steps.ensure_asr_model(model, &mut |_| {}, &cancel)?
        } else {
            let mut p = self.progress(Stage::DownloadingAsrModel);
            p(0.0);
            let path = steps.ensure_asr_model(model, &mut p, &cancel).with_context(|| format!("cannot download {}", model.label()))?;
            p(1.0);
            path
        };
        // With cleanup on, diarization gets the un-denoised sound (`raw`) when it differs:
        // denoising can blur the voices apart.
        let (samples, raw) = if self.cfg.transcript.clean_audio {
            let mut p = self.progress(Stage::Cleaning);
            p(0.0);
            let s = steps.decode_clean(&input, &mut p, &cancel).with_context(|| format!("cannot clean up the sound of {}", input.display()))?;
            p(1.0);
            s
        } else {
            let mut p = self.progress(Stage::Decoding);
            p(0.0);
            let s = steps.decode(&input, &mut p, &cancel).with_context(|| format!("cannot decode {}", input.display()))?;
            p(1.0);
            (s, None)
        };
        let opts = TranscribeOptions { language: self.cfg.transcript.language.clone(), threads: 0 };
        let mut transcript = {
            let mut p = self.progress(Stage::Transcribing);
            p(0.0);
            let t = steps.transcribe(&model_path, &samples, &opts, &mut p, &cancel)?;
            p(1.0);
            t
        };
        let turns = if self.cfg.transcript.speakers { self.diarize(raw.as_deref().unwrap_or(&samples))? } else { Vec::new() };
        drop(raw);
        notkara_asr::assign_speakers(&mut transcript, &turns);
        let lang = if transcript.language.is_empty() { self.language(entry) } else { transcript.language.clone() };
        let text = transcript.to_text_with_speakers(|n| text::speaker_label(&lang, n));
        let name = format!("{}.txt", entry.basename);
        write_text(&self.data_dir.join(&entry.folder).join(&name), &text)?;
        entry.files.transcript = Some(Self::rel(entry, &name));
        if !transcript.language.is_empty() {
            entry.language = Some(transcript.language);
        }
        Ok(text)
    }

    /// Speaker turns; a diarizer that fails (not because of a cancel) only costs the labels.
    fn diarize(&self, samples: &[f32]) -> Result<Vec<crate::steps::SpeakerTurn>> {
        let cancel = self.inner.cancel.clone();
        let steps = self.inner.steps.clone();
        let result = (|| {
            if !steps.diarizer_cached() {
                let mut p = self.progress(Stage::DownloadingDiarizer);
                p(0.0);
                steps.ensure_diarizer(&mut p, &cancel).context("cannot download the speaker model")?;
                p(1.0);
            }
            let mut p = self.progress(Stage::Diarizing);
            p(0.0);
            let turns = steps.diarize(samples, &mut p, &cancel)?;
            p(1.0);
            Ok(turns)
        })();
        match result {
            Err(e) if self.inner.cancelled() => Err(e),
            Err(e) => {
                log::warn!("telling speakers apart failed: {e:#}");
                Ok(Vec::new())
            }
            ok => ok,
        }
    }

    /// The entry's detected language, else the one set in the settings, else English.
    fn language(&self, entry: &Entry) -> String {
        entry.language.clone().or_else(|| self.cfg.transcript.language.clone()).unwrap_or_else(|| "en".into())
    }

    fn transcript_text(&self, entry: &Entry, text: Option<&str>) -> Result<String> {
        if let Some(t) = text {
            return Ok(t.to_string());
        }
        let path = self.existing(entry.files.transcript.as_ref()).ok_or_else(|| anyhow!("the transcript file is missing"))?;
        std::fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))
    }

    fn step_prettify(&mut self, entry: &mut Entry, text: Option<&str>) -> Result<()> {
        let text = self.transcript_text(entry, text)?;
        if text.trim().is_empty() {
            bail!("the transcript is empty");
        }
        let choice = self.cfg.transcript.llm;
        let cancel = self.inner.cancel.clone();
        let steps = self.inner.steps.clone();
        if !steps.llm_available(choice) {
            bail!("{} is not available on this computer", choice.label());
        }
        if let Some(model) = steps.llm_missing(choice) {
            let mut p = self.progress(Stage::DownloadingLlm);
            p(0.0);
            steps.ensure_llm_model(model, &mut p, &cancel).with_context(|| format!("cannot download {}", model.label()))?;
            p(1.0);
        }
        let language = self.language(entry);
        let pretty = {
            let mut p = self.progress(Stage::Prettifying);
            p(0.0);
            let r = steps.prettify(choice, &text, &language, &mut p, &cancel)?;
            p(1.0);
            r
        };
        let title = pretty.title.trim().trim_end_matches(['.', '!', '?', ':', ';', ',']).trim().to_string();
        // Re-creating missing notes keeps the names (and the title) the files already have.
        let keep_names = self.regen && !entry.basename.is_empty();
        if keep_names {
            if entry.title.is_none() && !title.is_empty() {
                entry.title = Some(title.clone());
            }
        } else if !title.is_empty() {
            let date = entry.recorded_at.map(|d| d.date()).unwrap_or_else(|| Local::now().date_naive());
            let wanted = titled_basename(date, &title);
            if wanted != entry.basename {
                let folder_abs = self.data_dir.join(&entry.folder);
                let new_base = {
                    let state = self.inner.lock();
                    unique_basename(&folder_abs, &entry.folder, &wanted, &state.toc, Some(&entry.id))
                };
                self.rename_all(entry, &new_base)?;
            }
            entry.title = Some(title.clone());
        }
        let name = format!("{}.md", entry.basename);
        write_text(&self.data_dir.join(&entry.folder).join(&name), &pretty.markdown)?;
        entry.files.markdown = Some(Self::rel(entry, &name));
        if let Some(audio) = self.existing(entry.files.audio.as_ref())
            && audio.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp3"))
            && !title.is_empty()
            && !keep_names
            && let Err(e) = steps.set_title_tag(&audio, &title)
        {
            log::warn!("cannot set the title tag of {}: {e:#}", audio.display());
        }
        Ok(())
    }

    /// Give every existing file of the entry the basename `new_base` (keeping extensions).
    fn rename_all(&mut self, entry: &mut Entry, new_base: &str) -> Result<()> {
        let old_base = std::mem::replace(&mut entry.basename, new_base.to_string());
        let folder = entry.folder.clone();
        let files = &mut entry.files;
        for slot in [&mut files.audio, &mut files.transcript, &mut files.markdown, &mut files.html, &mut files.pdf] {
            let Some(rel) = slot.clone() else { continue };
            let from = self.abs(&rel);
            let ext = from.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
            let name = if ext.is_empty() { new_base.to_string() } else { format!("{new_base}.{ext}") };
            let to = self.data_dir.join(&folder).join(&name);
            if !from.exists() {
                continue;
            }
            std::fs::rename(&from, &to).with_context(|| format!("cannot rename {} to {}", from.display(), to.display()))?;
            *slot = Some(format!("{folder}/{name}"));
        }
        log::info!("{}: renamed {old_base} to {new_base}", entry.id);
        Ok(())
    }

    fn step_pdf(&mut self, entry: &mut Entry, text: Option<&str>) -> Result<()> {
        let language = self.language(entry);
        let prettified = (entry.prettify == StepStatus::Done).then(|| self.existing(entry.files.markdown.as_ref())).flatten();
        let (markdown, title) = match prettified {
            Some(md) => {
                let markdown = std::fs::read_to_string(&md).with_context(|| format!("cannot read {}", md.display()))?;
                (markdown, entry.title.clone().unwrap_or_else(|| entry.basename.clone()))
            }
            None => {
                let text = self.transcript_text(entry, text)?;
                let heading = entry.recorded_at.map(|at| text::format_recorded_at(at, &language)).unwrap_or_else(|| entry.basename.clone());
                (text::transcript_markdown(&heading, &text), heading)
            }
        };
        let meta = NoteMeta {
            title,
            recorded_at: entry.recorded_at,
            source: entry.source.volume.clone(),
            duration_secs: entry.duration_secs,
            language,
        };
        let style = self.cfg.pdf.style;
        let steps = self.inner.steps.clone();
        let folder_abs = self.data_dir.join(&entry.folder);
        let mut p = self.progress(Stage::Typesetting);
        p(0.0);
        // When re-creating (`regen`), a file that is still there is kept as it is.
        let html_name = format!("{}.html", entry.basename);
        let html_path = folder_abs.join(&html_name);
        if !(self.regen && html_path.is_file()) {
            let html = steps.render_html(&markdown, &meta, &style);
            write_text(&html_path, &html)?;
        }
        entry.files.html = Some(Self::rel(entry, &html_name));
        p(0.3);
        let pdf_name = format!("{}.pdf", entry.basename);
        let pdf_path = folder_abs.join(&pdf_name);
        if !(self.regen && pdf_path.is_file()) {
            let pdf = steps.render_pdf(&markdown, &meta, &style)?;
            craft_atomic::atomic_write(&pdf_path, &pdf).with_context(|| format!("cannot write {}", pdf_path.display()))?;
        }
        entry.files.pdf = Some(Self::rel(entry, &pdf_name));
        p(1.0);
        Ok(())
    }

    fn step_share(&mut self, entry: &mut Entry) -> Result<()> {
        let dir = self.cfg.pdf.share_dir.clone().ok_or_else(|| anyhow!("no folder to share to is set"))?;
        if !dir.is_dir() {
            bail!("the share folder {} is not available", dir.display());
        }
        let pdf = self.existing(entry.files.pdf.as_ref()).ok_or_else(|| anyhow!("the PDF is missing"))?;
        let mut p = self.progress(Stage::Sharing);
        p(0.0);
        let bytes = std::fs::read(&pdf).with_context(|| format!("cannot read {}", pdf.display()))?;
        // Never overwrite: pick a free name, and let `write_new` refuse if one appears meanwhile.
        let mut attempt = 0;
        let dst = loop {
            let base = notkara_core::naming::unique_basename(&dir, &entry.basename, &["pdf"]);
            let dst = dir.join(format!("{base}.pdf"));
            match craft_atomic::write_new(&dst, &bytes) {
                Ok(()) => break dst,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 5 => attempt += 1,
                Err(e) => return Err(e).with_context(|| format!("cannot write {}", dst.display())),
            }
        };
        p(1.0);
        let abs = std::path::absolute(&dst).unwrap_or(dst);
        entry.files.shared_pdf = Some(abs.to_string_lossy().into_owned());
        Ok(())
    }
}
