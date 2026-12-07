//! End-to-end tests of the engine in a temp data folder with a temp "volume" holding WAVs.
//! `FakeSteps` stands in for the codecs and models so naming, the ToC, renaming by title,
//! sharing, Redo, Cancel and "already processed" are tested deterministically.

use crate::steps::{RealSteps, SpeakerTurn, Steps};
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
    /// Diarization result.
    speakers: Mutex<Vec<SpeakerTurn>>,
    /// `copy_original` writes a copy whose last byte differs.
    corrupt_copy: Mutex<bool>,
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
        if *self.corrupt_copy.lock().unwrap() {
            let mut bytes = std::fs::read(dst)?;
            if let Some(b) = bytes.last_mut() {
                *b ^= 0xff;
            }
            std::fs::write(dst, bytes)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn export_clean_mp3(&self, _src: &Path, dst: &Path, _q: Mp3Quality, _title: Option<&str>, _rec: Option<NaiveDateTime>, progress: Progress, cancel: &Cancel) -> Result<()> {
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
        let seg = |a, b, t: &str| Segment::new(a, b, t);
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

    fn decode_clean(&self, path: &Path, progress: Progress, cancel: &Cancel) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        assert!(path.is_file(), "decoding a missing file {}", path.display());
        self.step("clean", progress, cancel)?;
        Ok((vec![0.0; 16_000], None))
    }

    fn diarizer_cached(&self) -> bool {
        false
    }

    fn ensure_diarizer(&self, progress: Progress, cancel: &Cancel) -> Result<()> {
        self.step("diarizer", progress, cancel)
    }

    fn diarize(&self, _samples_16k: &[f32], progress: Progress, cancel: &Cancel) -> Result<Vec<SpeakerTurn>> {
        self.step("diarize", progress, cancel)?;
        Ok(self.speakers.lock().unwrap().clone())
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
    config.audio.format = AudioFormat::Original; // tests opt into Clean explicitly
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
    for st in [Stage::Copying, Stage::DownloadingAsrModel, Stage::Cleaning, Stage::Transcribing, Stage::Prettifying, Stage::Typesetting, Stage::Sharing] {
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
    s.config.write().unwrap().audio.format = AudioFormat::Clean;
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
    *fake.cancel_in.lock().unwrap() = Some("clean"); // decode + cleanup (cleanup is on by default)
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

fn stages(events: &[Event]) -> HashSet<Stage> {
    events.iter().filter_map(|e| if let Event::Progress { stage, .. } = e { Some(*stage) } else { None }).collect()
}

fn statuses(e: &Entry) -> (StepStatus, StepStatus, StepStatus, StepStatus, StepStatus) {
    (e.audio, e.transcript, e.prettify, e.pdf, e.share)
}

#[test]
fn clean_audio_and_speakers_label_the_transcript() {
    let s = setup(&["BLIK_003.wav"]);
    s.config.write().unwrap().transcript.prettify = false;
    let fake = FakeSteps::new();
    *fake.speakers.lock().unwrap() = vec![SpeakerTurn { start: 0.0, end: 1.0, speaker: 3 }, SpeakerTurn { start: 1.0, end: 2.0, speaker: 0 }];
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    let st = stages(&ev);
    for stage in [Stage::Cleaning, Stage::DownloadingDiarizer, Stage::Diarizing] {
        assert!(st.contains(&stage), "no progress for {stage:?}");
    }
    let e = entries(&ev).pop().unwrap();
    let txt = std::fs::read_to_string(s.data.join(e.files.transcript.unwrap())).unwrap();
    assert_eq!(txt, "Mówca 1: Dzień dobry.\n\nMówca 2: To jest test.\n");

    // Both off: neither hook runs.
    {
        let mut c = s.config.write().unwrap();
        c.transcript.clean_audio = false;
        c.transcript.speakers = false;
    }
    write_wav(&s.volume.path.join("BLIK_004.wav"), 2);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    assert_eq!((fake.calls("clean"), fake.calls("diarize")), (1, 1));
    let e = entries(&ev).pop().unwrap();
    let txt = std::fs::read_to_string(s.data.join(e.files.transcript.unwrap())).unwrap();
    assert!(txt.starts_with("Dzień dobry."), "{txt}");
}

#[test]
fn make_notes_runs_transcript_prettify_and_pdf_even_when_off() {
    let s = setup(&["BLIK_003.wav"]);
    {
        let mut c = s.config.write().unwrap();
        c.transcript.enabled = false;
        c.pdf.enabled = false;
    }
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let e = entries(&until_finished(&events)).remove(0);
    assert_eq!(statuses(&e), (StepStatus::Done, StepStatus::Off, StepStatus::Off, StepStatus::Off, StepStatus::Off));
    assert!(matches!(events.recv_timeout(Duration::from_secs(5)).unwrap(), Event::Pending { .. }));

    // The recorder is gone: the transcript comes from the imported copy.
    fake.volumes.lock().unwrap().clear();
    engine.send(Command::MakeNotes { entry_id: e.id.clone() });
    let ev = until_finished(&events);
    assert!(matches!(&ev[0], Event::JobStarted { total: 1, .. }), "{:?}", ev[0]);
    assert_eq!(finished(&ev), (1, 0, false));
    let e = entries(&ev).pop().unwrap();
    // Share is on in the settings (setup), so the new PDF is shared too.
    assert_eq!(statuses(&e), (StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Done));
    assert_eq!(e.title.as_deref(), Some("Spotkanie zespołu"));
    assert!(s.data.join(e.files.pdf.as_ref().unwrap()).is_file());
    assert_eq!(names(&s.share).len(), 1);
    assert_eq!(fake.calls("copy"), 1);

    // Again: transcript and notes exist, only the PDF is re-made (not shared twice).
    engine.send(Command::MakeNotes { entry_id: e.id.clone() });
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    assert_eq!((fake.calls("transcribe"), fake.calls("prettify"), fake.calls("pdf")), (1, 1, 2));
    assert_eq!(names(&s.share).len(), 1);

    engine.send(Command::MakeNotes { entry_id: "nope".into() });
    let ev = until_finished(&events);
    assert!(matches!(&ev[0], Event::Error(m) if m.contains("nope")), "{ev:?}");
}

fn removal_setup(files: &[&str]) -> (Setup, Arc<FakeSteps>) {
    let s = setup(files);
    s.config.write().unwrap().audio.remove_from_recorder = true;
    (s, FakeSteps::new())
}

#[test]
fn removes_from_recorder_after_everything_succeeded() {
    let (s, fake) = removal_setup(&["BLIK_003.wav"]);
    std::fs::write(s.volume.path.join("BLIK_003.hprj"), b"sidecar").unwrap();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    let e = entries(&ev).pop().unwrap();
    assert!(e.removed_from_recorder_at.is_some());
    assert!(e.errors.is_empty(), "{:?}", e.errors);
    assert!(stages(&ev).contains(&Stage::Removing));
    // The sidecar stays.
    assert_eq!(names(&s.volume.path), vec!["BLIK_003.hprj"]);
    assert!(s.data.join(e.files.audio.as_ref().unwrap()).is_file());
    let toc = Toc::load(&s.data).unwrap();
    assert!(toc.find(&e.id).unwrap().removed_from_recorder_at.is_some());
    // Nothing is new afterwards.
    assert!(matches!(events.recv_timeout(Duration::from_secs(5)).unwrap(), Event::Pending { count: 0, .. }));
    engine.send(Command::Process(s.volume.clone()));
    assert_eq!(finished(&until_finished(&events)), (0, 0, false));
}

#[test]
fn removes_after_mp3_conversion_too() {
    let (s, fake) = removal_setup(&["BLIK_003.wav"]);
    s.config.write().unwrap().audio.format = AudioFormat::Clean;
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let e = entries(&until_finished(&events)).pop().unwrap();
    assert!(e.removed_from_recorder_at.is_some());
    assert!(names(&s.volume.path).is_empty());
}

#[test]
fn keeps_the_recording_after_a_failure() {
    let (s, fake) = removal_setup(&["BLIK_003.wav"]);
    fake.fail.lock().unwrap().insert("pdf");
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (0, 1, false));
    assert!(entries(&ev).pop().unwrap().removed_from_recorder_at.is_none());
    assert_eq!(names(&s.volume.path), vec!["BLIK_003.wav"]);

    // Once Redo succeeds, it goes.
    fake.fail.lock().unwrap().clear();
    let id = entries(&ev).pop().unwrap().id;
    engine.send(Command::Redo { entry_id: id });
    let e = entries(&until_finished(&events)).pop().unwrap();
    assert!(e.removed_from_recorder_at.is_some());
    assert!(names(&s.volume.path).is_empty());
}

#[test]
fn keeps_the_recording_after_a_cancel() {
    let (s, fake) = removal_setup(&["BLIK_003.wav"]);
    *fake.cancel_in.lock().unwrap() = Some("prettify");
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert!(finished(&ev).2, "cancelled");
    assert!(entries(&ev).pop().unwrap().removed_from_recorder_at.is_none());
    assert_eq!(names(&s.volume.path), vec!["BLIK_003.wav"]);
}

#[test]
fn keeps_the_recording_when_audio_import_is_off() {
    let (s, fake) = removal_setup(&["BLIK_003.wav"]);
    s.config.write().unwrap().audio.enabled = false;
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false));
    assert!(entries(&ev).pop().unwrap().removed_from_recorder_at.is_none());
    assert_eq!(names(&s.volume.path), vec!["BLIK_003.wav"]);
}

#[test]
fn keeps_the_recording_when_the_copy_differs() {
    let (s, fake) = removal_setup(&["BLIK_003.wav"]);
    *fake.corrupt_copy.lock().unwrap() = true;
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let ev = until_finished(&events);
    assert_eq!(finished(&ev), (1, 0, false), "a refused removal does not fail the entry");
    let e = entries(&ev).pop().unwrap();
    assert!(e.removed_from_recorder_at.is_none());
    assert!(e.errors.iter().any(|m| m.starts_with("remove: ") && m.contains("differs")), "{:?}", e.errors);
    assert_eq!(names(&s.volume.path), vec!["BLIK_003.wav"]);
}

#[test]
fn keeps_files_that_are_not_on_a_recorder() {
    let (s, fake) = removal_setup(&[]);
    let outside = s.data.parent().unwrap().join("elsewhere");
    std::fs::create_dir_all(&outside).unwrap();
    write_wav(&outside.join("BLIK_003.wav"), 2);
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::ProcessFile { path: outside.join("BLIK_003.wav"), volume_name: "INSTAMIC".into() });
    let e = entries(&until_finished(&events)).pop().unwrap();
    assert!(e.removed_from_recorder_at.is_none());
    assert!(outside.join("BLIK_003.wav").is_file());
}

/// Events up to `Reconciled`, then (when something is re-created) up to `JobFinished`.
fn until_reconciled(events: &Receiver<Event>) -> (Vec<Event>, usize, Vec<String>, usize) {
    let mut out = Vec::new();
    loop {
        let e = events.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("no Reconciled; events so far: {out:#?}"));
        if let Event::Reconciled { regenerate, pruned, adopted } = &e {
            let r = (*regenerate, pruned.clone(), *adopted);
            out.push(e);
            if r.0 > 0 {
                out.extend(until_finished(events));
            }
            return (out, r.0, r.1, r.2);
        }
        out.push(e);
    }
}

fn processed(files: &[&str]) -> (Setup, Arc<FakeSteps>, Engine, Receiver<Event>, Entry) {
    let s = setup(files);
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    engine.send(Command::Process(s.volume.clone()));
    let e = entries(&until_finished(&events)).pop().unwrap();
    let _ = events.recv_timeout(Duration::from_secs(5)); // Pending
    (s, fake, engine, events, e)
}

#[test]
fn reconcile_does_nothing_when_nothing_changed() {
    let (_s, fake, engine, events, _e) = processed(&["BLIK_003.wav"]);
    let calls = fake.calls.lock().unwrap().len();
    engine.send(Command::Reconcile);
    let (ev, regen, pruned, adopted) = until_reconciled(&events);
    assert_eq!((regen, pruned.len(), adopted), (0, 0, 0));
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert_eq!(fake.calls.lock().unwrap().len(), calls);
}

#[test]
fn reconcile_recreates_only_the_missing_files_keeping_names() {
    let (s, fake, engine, events, e) = processed(&["BLIK_003.wav"]);
    let folder = s.data.join(&e.folder);
    let before = names(&folder);
    let md = folder.join(format!("{}.md", e.basename));
    std::fs::write(&md, "# Edited by hand\n").unwrap();
    let html = folder.join(format!("{}.html", e.basename));
    std::fs::write(&html, "hand-made").unwrap();
    std::fs::remove_file(folder.join(format!("{}.txt", e.basename))).unwrap();
    std::fs::remove_file(folder.join(format!("{}.pdf", e.basename))).unwrap();
    // The recorder is gone; the imported audio is enough.
    fake.volumes.lock().unwrap().clear();
    *fake.title.lock().unwrap() = "Zupełnie inny tytuł".into();

    engine.send(Command::Reconcile);
    let (ev, regen, pruned, adopted) = until_reconciled(&events);
    assert_eq!((regen, pruned.len(), adopted), (1, 0, 0));
    assert_eq!(finished(&ev), (1, 0, false));
    let after = entries(&ev).pop().unwrap();
    assert_eq!(after.basename, e.basename);
    assert_eq!(after.title, e.title);
    assert_eq!(statuses(&after), statuses(&e));
    assert_eq!(names(&folder), before);
    assert_eq!(std::fs::read_to_string(&md).unwrap(), "# Edited by hand\n", "the .md is kept");
    assert_eq!(std::fs::read_to_string(&html).unwrap(), "hand-made", "the .html is kept");
    let pdf = std::fs::read_to_string(folder.join(format!("{}.pdf", e.basename))).unwrap();
    assert!(pdf.contains("# Edited by hand"), "the PDF is made from the kept notes: {pdf}");
    assert_eq!((fake.calls("transcribe"), fake.calls("prettify"), fake.calls("copy")), (2, 1, 1));
    assert_eq!(names(&s.share).len(), 1, "not shared again");
    let toc = Toc::load(&s.data).unwrap();
    assert_eq!(toc.find(&e.id).unwrap(), &after);
}

#[test]
fn reconcile_respects_disabled_steps_and_reimports_audio() {
    let (s, fake, engine, events, e) = processed(&["BLIK_003.wav"]);
    s.config.write().unwrap().pdf.enabled = false;
    let folder = s.data.join(&e.folder);
    std::fs::remove_file(folder.join(format!("{}.pdf", e.basename))).unwrap();
    std::fs::remove_file(folder.join(format!("{}.wav", e.basename))).unwrap();
    engine.send(Command::Reconcile);
    let (ev, regen, _, _) = until_reconciled(&events);
    assert_eq!(regen, 1);
    let after = entries(&ev).pop().unwrap();
    assert_eq!(after.pdf, StepStatus::Off);
    assert_eq!(after.files.pdf, None);
    assert_eq!(after.audio, StepStatus::Done);
    assert!(folder.join(format!("{}.wav", e.basename)).is_file(), "re-imported from the recorder");
    assert!(!folder.join(format!("{}.pdf", e.basename)).exists());
    assert_eq!(fake.calls("copy"), 2);

    // Audio import off and the audio deleted again: only forgotten.
    s.config.write().unwrap().audio.enabled = false;
    std::fs::remove_file(folder.join(format!("{}.wav", e.basename))).unwrap();
    engine.send(Command::Reconcile);
    let (ev, regen, _, _) = until_reconciled(&events);
    assert_eq!(regen, 0);
    let after = entries(&ev).pop().unwrap();
    assert_eq!((after.audio, after.files.audio.as_deref()), (StepStatus::Off, None));
    assert_eq!(fake.calls("copy"), 2);
}

#[test]
fn reconcile_prunes_entries_with_nothing_left() {
    let (s, fake, engine, events, e) = processed(&["BLIK_003.wav", "BLIK_004.wav"]);
    let all = Toc::load(&s.data).unwrap().entries;
    let other = all.iter().find(|x| x.id != e.id).unwrap().clone();
    // `e`: every local file gone; `other`: only its PDF left.
    for f in std::fs::read_dir(s.data.join(&e.folder)).unwrap().flatten() {
        let name = f.file_name().to_string_lossy().into_owned();
        if name.starts_with(&format!("{}.", e.basename)) || (name.starts_with(&format!("{}.", other.basename)) && !name.ends_with(".pdf")) {
            std::fs::remove_file(f.path()).unwrap();
        }
    }
    // While the recorder is mounted the recording is still there: nothing is pruned. (With
    // import and transcription off nothing is re-made from it either.)
    {
        let mut c = s.config.write().unwrap();
        c.audio.enabled = false;
        c.transcript.enabled = false;
    }
    engine.send(Command::Reconcile);
    let (_, _, pruned, _) = until_reconciled(&events);
    assert!(pruned.is_empty());
    let _ = events.try_iter().count();

    fake.volumes.lock().unwrap().clear();
    engine.send(Command::Reconcile);
    let (_, regen, pruned, _) = until_reconciled(&events);
    assert_eq!(pruned, vec![e.id.clone()]);
    assert_eq!(regen, 0, "nothing can be re-made without audio or text");
    let toc = Toc::load(&s.data).unwrap();
    assert_eq!(toc.entries.len(), 1);
    let kept = toc.find(&other.id).unwrap();
    assert!(kept.files.pdf.is_some());
    assert_eq!(kept.files.audio, None);
}

#[test]
fn reconcile_adopts_orphan_audio_in_daily_folders_only() {
    let s = setup(&[]);
    let day = s.data.join("2026-12-05-ZOOM");
    std::fs::create_dir_all(&day).unwrap();
    write_wav(&day.join("2026-12-05-101500-ZOOM.wav"), 2);
    std::fs::write(day.join("2026-12-05-101500-ZOOM.txt"), "Stary tekst.\n").unwrap();
    std::fs::create_dir_all(s.data.join("misc")).unwrap();
    write_wav(&s.data.join("misc/stray.wav"), 1);
    write_wav(&s.data.join("loose.wav"), 1);
    {
        let mut c = s.config.write().unwrap();
        c.pdf.share = false;
        c.transcript.language = Some("pl".into());
    }
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);

    // Dry run: the plan, nothing written.
    let toc = Toc::load(&s.data).unwrap();
    let report = crate::reconcile::plan(&toc, &s.data, &s.config.read().unwrap(), &*fake).report;
    assert_eq!(report.adopted, vec!["2026-12-05-ZOOM/2026-12-05-101500-ZOOM.wav".to_string()]);
    assert!(!Toc::path(&s.data).exists());

    engine.send(Command::Reconcile);
    let (ev, regen, _, adopted) = until_reconciled(&events);
    assert_eq!((regen, adopted), (1, 1));
    assert_eq!(finished(&ev), (1, 0, false));
    let e = entries(&ev).pop().unwrap();
    assert_eq!(e.id, "2026-12-05-101500-ZOOM");
    assert_eq!(e.source.volume, "ZOOM");
    assert_eq!(e.recorded_at, NaiveDate::from_ymd_opt(2026, 12, 5).unwrap().and_hms_opt(10, 15, 0));
    assert_eq!(statuses(&e), (StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Done, StepStatus::Off));
    assert_eq!(fake.calls("transcribe"), 0, "the existing .txt is used");
    // A new entry: prettify names it by its title.
    assert!(e.basename.starts_with("2026-12-05-spotkanie"), "{}", e.basename);
    assert!(s.data.join(e.files.pdf.as_ref().unwrap()).is_file());
    let toc = Toc::load(&s.data).unwrap();
    assert_eq!(toc.entries.len(), 1);

    // Adopted once only.
    engine.send(Command::Reconcile);
    let (_, regen, _, adopted) = until_reconciled(&events);
    assert_eq!((regen, adopted), (0, 0));
}

#[test]
fn changing_the_data_folder_reconciles_it() {
    let s = setup(&[]);
    let other = s.data.parent().unwrap().join("other");
    let day = other.join("2026-12-05-ZOOM");
    std::fs::create_dir_all(&day).unwrap();
    write_wav(&day.join("2026-12-05-101500-ZOOM.wav"), 1);
    {
        let mut c = s.config.write().unwrap();
        c.transcript.enabled = false;
        c.pdf.enabled = false;
    }
    let fake = FakeSteps::new();
    let (engine, events, _) = start(&s, &fake);
    s.config.write().unwrap().data_dir = Some(other.clone());
    engine.send(Command::ConfigChanged);
    let (_, regen, _, adopted) = until_reconciled(&events);
    assert_eq!((regen, adopted), (0, 1));
    assert_eq!(Toc::load(&other).unwrap().entries.len(), 1);
}
