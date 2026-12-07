//! End-to-end tests of the engine in a temp data folder with a temp "volume" holding WAVs.
//! `FakeSteps` stands in for the codecs and models so naming, the ToC, renaming by title,
//! sharing, Redo, Cancel and "already processed" are tested deterministically.

use crate::steps::{RealSteps, Steps};
use crate::{Command, Engine, Event, Stage};
use anyhow::{Result, bail};
use chrono::{NaiveDate, NaiveDateTime};
use crossbeam_channel::{Receiver, Sender};
use notkara_asr::{Segment, TranscribeOptions, Transcript};
use notkara_core::*;
use notkara_llm::Prettified;
use notkara_notes::NoteMeta;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

#[derive(Default)]
struct FakeSteps {
    volumes: Mutex<Vec<Volume>>,
    /// Step names that fail: "copy", "mp3", "asr", "decode", "transcribe", "prettify", "pdf".
    fail: Mutex<HashSet<&'static str>>,
    /// Raise the cancel flag inside this step (as if the user pressed Stop meanwhile).
    cancel_in: Mutex<Option<&'static str>>,
    title: Mutex<String>,
    calls: Mutex<Vec<String>>,
}

impl FakeSteps {
    fn new() -> Arc<Self> {
        let f = FakeSteps::default();
        *f.title.lock().unwrap() = "Spotkanie zespołu.".into();
        Arc::new(f)
    }

    fn step(&self, name: &'static str, progress: Progress, cancel: &Cancel) -> Result<()> {
        self.calls.lock().unwrap().push(name.into());
        for f in [0.0, 0.5, 1.0] {
            progress(f);
        }
        if *self.cancel_in.lock().unwrap() == Some(name) {
            cancel.store(true, Ordering::SeqCst);
        }
        if self.fail.lock().unwrap().contains(name) {
            bail!("{name} broke");
        }
        Ok(())
    }

    fn calls(&self, name: &str) -> usize {
        self.calls.lock().unwrap().iter().filter(|c| *c == name).count()
    }
}

impl Steps for FakeSteps {
    fn list_volumes(&self) -> Vec<Volume> {
        self.volumes.lock().unwrap().clone()
    }

    fn scan_recordings(&self, volume: &Volume) -> std::io::Result<Vec<PathBuf>> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&volume.path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| volumes::AUDIO_EXTENSIONS.contains(&e.to_string_lossy().to_lowercase().as_str())))
            .collect();
        v.sort();
        Ok(v)
    }

    fn recording_time(&self, path: &Path) -> Option<NaiveDateTime> {
        // BLIK_00N.wav was recorded at 11:4N:01 on 7 December 2026.
        let n: u32 = path.file_stem()?.to_str()?.rsplit('_').next()?.parse().ok()?;
        NaiveDate::from_ymd_opt(2026, 12, 7)?.and_hms_opt(11, 40 + n, 1)
    }

    fn duration_secs(&self, _path: &Path) -> Option<f64> {
        Some(2.0)
    }

    fn copy_original(&self, src: &Path, dst: &Path, progress: Progress, cancel: &Cancel) -> Result<()> {
        self.step("copy", progress, cancel)?;
        std::fs::copy(src, dst)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_to_mp3(&self, _src: &Path, dst: &Path, _q: Mp3Quality, _title: Option<&str>, _rec: Option<NaiveDateTime>, progress: Progress, cancel: &Cancel) -> Result<()> {
        self.step("mp3", progress, cancel)?;
        std::fs::write(dst, b"ID3fake")?;
        Ok(())
    }

    fn set_title_tag(&self, _path: &Path, title: &str) -> Result<()> {
        self.calls.lock().unwrap().push(format!("tag:{title}"));
        Ok(())
    }

    fn asr_model_cached(&self, _model: AsrModel) -> bool {
        false
    }

    fn ensure_asr_model(&self, _model: AsrModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
        self.step("asr", progress, cancel)?;
        Ok(PathBuf::from("/models/fake.bin"))
    }

    fn decode(&self, path: &Path, progress: Progress, cancel: &Cancel) -> Result<Vec<f32>> {
        assert!(path.is_file(), "decoding a missing file {}", path.display());
        self.step("decode", progress, cancel)?;
        Ok(vec![0.0; 16_000])
    }

    fn transcribe(&self, _m: &Path, _s: &[f32], _o: &TranscribeOptions, progress: Progress, cancel: &Cancel) -> Result<Transcript> {
        self.step("transcribe", progress, cancel)?;
        let seg = |a, b, t: &str| Segment { start_secs: a, end_secs: b, text: t.into() };
        Ok(Transcript { language: "pl".into(), segments: vec![seg(0.0, 1.0, "Dzień dobry."), seg(1.0, 2.0, "To jest test.")] })
    }

    fn llm_available(&self, _choice: LlmChoice) -> bool {
        true
    }

    fn llm_missing(&self, _choice: LlmChoice) -> Option<GgufModel> {
        None
    }

    fn ensure_llm_model(&self, _model: GgufModel, _progress: Progress, _cancel: &Cancel) -> Result<PathBuf> {
        unreachable!()
    }

    fn prettify(&self, _c: LlmChoice, transcript: &str, language: &str, progress: Progress, cancel: &Cancel) -> Result<Prettified> {
        assert_eq!(language, "pl");
        self.step("prettify", progress, cancel)?;
        let title = self.title.lock().unwrap().clone();
        Ok(Prettified { markdown: format!("# {title}\n\n{transcript}"), title })
    }

    fn render_html(&self, markdown: &str, meta: &NoteMeta, _style: &NoteStyle) -> String {
        format!("<h1>{}</h1>{markdown}", meta.title)
    }

    fn render_pdf(&self, markdown: &str, meta: &NoteMeta, _style: &NoteStyle) -> Result<Vec<u8>> {
        self.step("pdf", &mut |_| {}, &Arc::new(Default::default()))?;
        Ok(format!("%PDF-fake\n{}\n{markdown}", meta.title).into_bytes())
    }
}

struct Setup {
    _tmp: tempfile::TempDir,
    data: PathBuf,
    share: PathBuf,
    volume: Volume,
    config: Arc<RwLock<Config>>,
}

fn write_wav(path: &Path, secs: u32) {
    let spec = hound::WavSpec { channels: 1, sample_rate: 16_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..16_000 * secs {
        let s = (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin();
        w.write_sample((s * 8_000.0) as i16).unwrap();
    }
    w.finalize().unwrap();
}

fn setup(files: &[&str]) -> Setup {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let share = tmp.path().join("share");
    let vol = tmp.path().join("INSTAMIC");
    std::fs::create_dir_all(&vol).unwrap();
    std::fs::create_dir_all(&share).unwrap();
    for f in files {
        write_wav(&vol.join(f), 2);
    }
    let mut config = Config { data_dir: Some(data.clone()), ..Default::default() };
    config.recorders.push(RecorderConfig { volume_name: "INSTAMIC".into(), enabled: true });
    config.pdf.share = true;
    config.pdf.share_dir = Some(share.clone());
    Setup { _tmp: tmp, data, share, volume: Volume { name: "INSTAMIC".into(), path: vol }, config: Arc::new(RwLock::new(config)) }
}

fn start(s: &Setup, fake: &Arc<FakeSteps>) -> (Engine, Receiver<Event>, Sender<VolumeEvent>) {
    fake.volumes.lock().unwrap().push(s.volume.clone());
    Engine::start_with(s.config.clone(), fake.clone())
}

/// Collect events up to and including the next `JobFinished`.
fn until_finished(events: &Receiver<Event>) -> Vec<Event> {
    let mut out = Vec::new();
    loop {
        let e = events.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("the job did not finish; events so far: {out:#?}"));
        let last = matches!(e, Event::JobFinished { .. });
        out.push(e);
        if last {
            return out;
        }
    }
}

fn finished(events: &[Event]) -> (usize, usize, bool) {
    match events.last() {
        Some(Event::JobFinished { done, failed, cancelled, .. }) => (*done, *failed, *cancelled),
        e => panic!("no JobFinished: {e:?}"),
    }
}

/// The latest state of every entry, by id, from `EntryUpdated` events.
fn entries(events: &[Event]) -> Vec<Entry> {
    let mut out: Vec<Entry> = Vec::new();
    for e in events {
        if let Event::EntryUpdated(entry) = e {
            match out.iter_mut().find(|x| x.id == entry.id) {
                Some(x) => *x = entry.clone(),
                None => out.push(entry.clone()),
            }
        }
    }
    out
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

#[test]
fn full_pipeline_renames_by_title_and_shares() {
    let s = setup(&["BLIK_003.wav", "BLIK_005.wav"]);
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (2, 0, false));
    assert!(matches!(&ev[0], Event::JobStarted { total: 2, .. }), "{:?}", ev[0]);

    let all = entries(&ev);
    assert_eq!(all.len(), 2);
    let e = &all[0];
    assert_eq!(e.id, "2026-12-07-114301-INSTAMIC");
    assert_eq!(e.source.path, "BLIK_003.wav");
    assert_eq!(e.folder, "2026-12-07-INSTAMIC");
    assert_eq!(e.title.as_deref(), Some("Spotkanie zespołu"));
    assert_eq!(e.basename, naming::titled_basename(NaiveDate::from_ymd_opt(2026, 12, 7).unwrap(), "Spotkanie zespołu"));
    assert_eq!(e.language.as_deref(), Some("pl"));
    for s in [e.audio, e.transcript, e.prettify, e.pdf, e.share] {
        assert_eq!(s, StepStatus::Done);
    }
    assert!(e.errors.is_empty());
    // The second recording gets the same title → a unique basename.
    assert_eq!(all[1].basename, format!("{}-2", e.basename));

    let folder = s.data.join("2026-12-07-INSTAMIC");
    let b = &e.basename;
    let b2 = &all[1].basename;
    let mut expected: Vec<String> = ["html", "md", "pdf", "txt", "wav"].iter().flat_map(|x| [format!("{b}.{x}"), format!("{b2}.{x}")]).collect();
    expected.sort();
    assert_eq!(names(&folder), expected);
    assert_eq!(e.files.audio.as_deref(), Some(format!("2026-12-07-INSTAMIC/{b}.wav").as_str()));
    assert!(std::fs::read_to_string(folder.join(format!("{b}.txt"))).unwrap().starts_with("Dzień dobry."));
    // Shared copies, never overwriting each other.
    let mut shared = vec![format!("{b}-2.pdf"), format!("{b}.pdf")];
    shared.sort();
    assert_eq!(names(&s.share), shared);
    assert!(Path::new(e.files.shared_pdf.as_deref().unwrap()).is_absolute());
    // The source is never touched.
    assert_eq!(names(&s.volume.path), vec!["BLIK_003.wav", "BLIK_005.wav"]);

    // Progress: every stage seen, fractions within bounds.
    let stages: HashSet<Stage> = ev.iter().filter_map(|e| if let Event::Progress { stage, .. } = e { Some(*stage) } else { None }).collect();
    for st in [Stage::Copying, Stage::DownloadingAsrModel, Stage::Decoding, Stage::Transcribing, Stage::Prettifying, Stage::Typesetting, Stage::Sharing] {
        assert!(stages.contains(&st), "no progress for {st:?}");
    }
    // Pending after the job.
    let next = events.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(next, Event::Pending { count: 0, .. }), "{next:?}");

    // Processing again: everything is in the ToC, nothing to do.
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (0, 0, false));
    assert!(matches!(&ev[0], Event::JobStarted { total: 0, .. }));
    assert_eq!(fake.calls("copy"), 2);
}

#[test]
fn transcript_without_audio_reads_the_source_and_pdf_uses_a_date_heading() {
    let s = setup(&["BLIK_004.wav"]);
    {
        let mut c = s.config.write().unwrap();
        c.audio.enabled = false;
        c.transcript.prettify = false;
        c.pdf.share = false;
    }
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    let e = &entries(&ev)[0];
    assert_eq!((e.audio, e.transcript, e.prettify, e.pdf, e.share), (StepStatus::Off, StepStatus::Done, StepStatus::Off, StepStatus::Done, StepStatus::Off));
    assert_eq!(e.basename, "2026-12-07-114401-INSTAMIC");
    let folder = s.data.join(&e.folder);
    assert_eq!(names(&folder), vec![format!("{}.html", e.basename), format!("{}.pdf", e.basename), format!("{}.txt", e.basename)]);
    let pdf = std::fs::read_to_string(folder.join(format!("{}.pdf", e.basename))).unwrap();
    assert!(pdf.starts_with("%PDF-fake\n7 grudnia 2026, 11:44\n# 7 grudnia 2026, 11:44\n\nDzień dobry."), "{pdf}");
}

#[test]
fn mp3_and_failures_skip_dependent_steps_then_redo_fixes_them() {
    let s = setup(&["BLIK_003.wav"]);
    s.config.write().unwrap().audio.format = AudioFormat::Mp3;
    let fake = FakeSteps::new();
    fake.fail.lock().unwrap().insert("prettify");
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (0, 1, false));
    let e = entries(&ev).remove(0);
    assert_eq!((e.audio, e.transcript, e.prettify, e.pdf, e.share), (StepStatus::Done, StepStatus::Done, StepStatus::Failed, StepStatus::Pending, StepStatus::Pending));
    assert_eq!(e.errors, vec!["prettify: prettify broke".to_string()]);
    assert_eq!(e.files.audio.as_deref(), Some("2026-12-07-INSTAMIC/2026-12-07-114301-INSTAMIC.mp3"));

    // Process again does not re-process an entry with failed steps.
    engine.send(Command::Process(s.volume.clone()));
    assert_eq!(finished(&until_finished(&events)), (0, 0, false));

    // Redo with the volume gone: re-runs prettify from the existing .txt, then pdf and share.
    fake.fail.lock().unwrap().clear();
    fake.volumes.lock().unwrap().clear();
    engine.send(Command::Redo { entry_id: e.id.clone() });
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    let e = entries(&ev).pop().unwrap();
    assert_eq!((e.audio, e.transcript, e.prettify, e.pdf, e.share), (StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Done));
    assert!(e.errors.is_empty());
    assert!(e.basename.starts_with("2026-12-07-spotkanie-"));
    assert_eq!(e.files.audio, Some(format!("2026-12-07-INSTAMIC/{}.mp3", e.basename)));
    assert!(fake.calls.lock().unwrap().contains(&"tag:Spotkanie zespołu".to_string()));
    assert_eq!(fake.calls("mp3"), 1);
    assert_eq!(fake.calls("transcribe"), 1);
    assert!(s.data.join(&e.folder).join(format!("{}.pdf", e.basename)).is_file());
    assert!(!s.data.join(&e.folder).join("2026-12-07-114301-INSTAMIC.mp3").exists());
}

#[test]
fn redo_runs_newly_enabled_steps() {
    let s = setup(&["BLIK_003.wav"]);
    {
        let mut c = s.config.write().unwrap();
        c.transcript.enabled = false;
        c.pdf.enabled = false;
    }
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    let e = entries(&ev).remove(0);
    assert_eq!((e.audio, e.transcript, e.pdf), (StepStatus::Done, StepStatus::Off, StepStatus::Off));
    {
        let mut c = s.config.write().unwrap();
        c.transcript.enabled = true;
        c.pdf.enabled = true;
        c.pdf.share = false;
    }
    engine.send(Command::ConfigChanged);
    engine.send(Command::Redo { entry_id: e.id.clone() });
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    let e = entries(&ev).pop().unwrap();
    assert_eq!((e.audio, e.transcript, e.prettify, e.pdf, e.share), (StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Off));
    assert_eq!(fake.calls("copy"), 1, "the audio copy is reused");
}

#[test]
fn cancel_finishes_the_current_step_and_leaves_the_rest_pending() {
    let s = setup(&["BLIK_003.wav", "BLIK_004.wav"]);
    let fake = FakeSteps::new();
    *fake.cancel_in.lock().unwrap() = Some("decode");
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (0, 0, true));
    let all = entries(&ev);
    assert_eq!(all.len(), 1, "the second recording is not started");
    let e = &all[0];
    // The step in which Stop was pressed finishes (the fake ignores the flag), the next ones
    // are not started.
    assert_eq!(e.audio, StepStatus::Done);
    assert_eq!(e.transcript, StepStatus::Done);
    assert_eq!(fake.calls("prettify"), 0);
    assert!(matches!(e.prettify, StepStatus::Pending));
    assert!(matches!(e.pdf, StepStatus::Pending));
    assert!(e.errors.is_empty());

    // A failing step during cancel stays Pending (not Failed).
    *fake.cancel_in.lock().unwrap() = Some("copy");
    fake.fail.lock().unwrap().insert("copy");
    let s2_file = s.volume.path.join("BLIK_004.wav");
    engine.send(Command::ProcessFile { path: s2_file, volume_name: "INSTAMIC".into() });
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (0, 0, true));
    let e = entries(&ev).pop().unwrap();
    assert_eq!(e.audio, StepStatus::Pending);
    assert_eq!(e.source.path, "BLIK_004.wav");
    assert!(e.errors.is_empty());
}

#[test]
fn mount_announces_pending_and_auto_processes() {
    let s = setup(&["BLIK_003.wav"]);
    let fake = FakeSteps::new();
    let other = Volume { name: "USBSTICK".into(), path: s.data.parent().unwrap().join("nothing") };
    let (_engine, events, volumes) = start(&s, &fake);
    volumes.send(VolumeEvent::Mounted(other.clone())).unwrap();
    assert_eq!(events.recv_timeout(Duration::from_secs(5)).unwrap(), Event::VolumeMounted { volume: other.clone(), is_recorder: false });
    volumes.send(VolumeEvent::Mounted(s.volume.clone())).unwrap();
    assert_eq!(events.recv_timeout(Duration::from_secs(5)).unwrap(), Event::VolumeMounted { volume: s.volume.clone(), is_recorder: true });
    assert_eq!(events.recv_timeout(Duration::from_secs(5)).unwrap(), Event::Pending { volume: s.volume.clone(), count: 1 });
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    volumes.send(VolumeEvent::Unmounted(other.clone())).unwrap();
    loop {
        if let Event::VolumeUnmounted { volume } = events.recv_timeout(Duration::from_secs(5)).unwrap() {
            assert_eq!(volume, other);
            break;
        }
    }
}

#[test]
fn unwritable_data_folder_is_a_job_error() {
    let s = setup(&["BLIK_003.wav"]);
    let blocker = s.data.parent().unwrap().join("blocker");
    std::fs::write(&blocker, b"a file, not a folder").unwrap();
    s.config.write().unwrap().data_dir = Some(blocker.join("data"));
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert!(matches!(&ev[0], Event::Error(_)), "{ev:?}");
    assert_eq!(finished(&ev), (0, 0, false));
}

/// The same flow with the real crates. Needs the models (downloads them) — run with
/// `cargo test -p notkara-engine -- --ignored`.
#[test]
#[ignore]
fn real_pipeline_on_a_generated_wav() {
    let s = setup(&["BLIK_003.wav"]);
    let (engine, events, _) = Engine::start_with(s.config.clone(), Arc::new(RealSteps));
    engine.send(Command::ProcessFile { path: s.volume.path.join("BLIK_003.wav"), volume_name: "INSTAMIC".into() });
    let ev = until_finished(&events);
    let e = entries(&ev).pop().expect("an entry");
    eprintln!("{e:#?}");
    assert_eq!(e.audio, StepStatus::Done);
    assert_eq!(e.transcript, StepStatus::Done);
}
