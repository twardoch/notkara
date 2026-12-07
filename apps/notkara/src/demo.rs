//! Demo mode (`NOTKARA_DEMO=1`): a fake engine that plays a scripted session, so every
//! state of the window can be seen without a recorder or models. It answers the same
//! [`Command`]s as the real engine (`MakeNotes` included).
//!
//! It never touches the user's data: the demo's data folder is a fresh folder in the system's
//! temporary directory ([`prepare_folder`]), where it writes sample notes (one as long as a
//! two-hour meeting) and placeholder PDFs, so the notes viewer and "Open PDF" have files.

use crate::demo_notes;
use chrono::{Duration as Days, Local, NaiveDateTime};
use crossbeam_channel::{Receiver, Sender, select};
use notkara_core::{Config, Entry, EntryFiles, SourceRef, StepStatus, Volume};
use notkara_engine::{Command, Event, Stage};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// True when the app should run in demo mode.
pub fn enabled() -> bool {
    std::env::var("NOTKARA_DEMO").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The demo's data folder: `<temp>/notkara-demo-<pid>`, created empty.
pub fn prepare_folder() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("notkara-demo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        log::warn!("demo folder {}: {e}", dir.display());
    }
    dir
}

/// Only ever write below the temporary directory.
fn is_demo_folder(dir: &Path) -> bool {
    dir.starts_with(std::env::temp_dir()) && dir.file_name().is_some_and(|n| n.to_string_lossy().starts_with("notkara-demo-"))
}

/// Write the entry's files that it lists (sample content) into the demo folder.
fn write_files(dir: &Path, entry: &Entry) {
    if !is_demo_folder(dir) {
        log::error!("demo: refusing to write outside the temporary folder: {}", dir.display());
        return;
    }
    let title = entry.title.clone().unwrap_or_else(|| entry.basename.clone());
    let write = |rel: &Option<String>, bytes: &[u8]| {
        let Some(rel) = rel else { return };
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(&path, bytes) {
            log::warn!("demo: {}: {e}", path.display());
        }
    };
    let note = if title == LONG_NOTE { demo_notes::long(&title) } else { demo_notes::short(&title) };
    write(&entry.files.transcript, demo_notes::transcript().as_bytes());
    write(&entry.files.markdown, note.as_bytes());
    write(&entry.files.pdf, &demo_notes::pdf(&title));
}

/// The sample entry whose notes are as long as a two-hour meeting.
const LONG_NOTE: &str = "Rozmowa z wydawcą";

/// The fake engine. Dropping it stops its thread.
pub struct Demo {
    commands: Sender<Command>,
}

impl Demo {
    /// Start the script; `entries` is the journal the window starts with (their files are
    /// written to the demo folder, `config.data_dir`).
    pub fn start(config: Arc<RwLock<Config>>, entries: Vec<Entry>, repaint: impl Fn() + Send + 'static) -> (Demo, Receiver<Event>) {
        let (commands, command_rx) = crossbeam_channel::unbounded();
        let (event_tx, events) = crossbeam_channel::unbounded();
        let dir = config.read().map(|c| c.data_dir()).unwrap_or_default();
        for e in &entries {
            write_files(&dir, e);
        }
        std::thread::Builder::new()
            .name("notkara-demo".into())
            .spawn(move || {
                Script {
                    config,
                    dir,
                    events: event_tx,
                    commands: command_rx,
                    repaint: Box::new(repaint),
                    mounted: Vec::new(),
                    entries,
                    queue: Vec::new(),
                }
                .run()
            })
            .ok();
        (Demo { commands }, events)
    }

    pub fn send(&self, command: Command) {
        let _ = self.commands.send(command);
    }
}

impl Drop for Demo {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Shutdown);
    }
}

fn volume(name: &str) -> Volume {
    Volume { name: name.into(), path: PathBuf::from(format!("/Volumes/{name}")) }
}

/// Journal entries from earlier days, shown at start.
pub fn sample_entries() -> Vec<Entry> {
    let now = Local::now().naive_local();
    let at = |days: i64, h: u32, m: u32| -> NaiveDateTime {
        (now - Days::days(days)).date().and_hms_opt(h, m, 0).unwrap_or(now)
    };
    vec![
        done_entry("Plan na grudzień", at(1, 9, 12), "INSTAMIC"),
        {
            let mut e = done_entry(LONG_NOTE, at(1, 16, 40), "INSTAMIC");
            e.duration_secs = Some(7_140.0);
            e
        },
        {
            // Tidying up failed: no notes and no PDF yet (clicking either makes them).
            let mut e = done_entry("", at(3, 11, 5), "INSTAMIC");
            e.title = None;
            e.prettify = StepStatus::Failed;
            e.pdf = StepStatus::Failed;
            e.files.markdown = None;
            e.files.html = None;
            e.files.pdf = None;
            e.errors = vec!["The language model did not answer in time.".into()];
            e
        },
        {
            // Made with the PDF off: notes, but no PDF.
            let mut e = done_entry("Ideas for the font talk", at(9, 18, 30), "INSTAMIC");
            e.pdf = StepStatus::Off;
            e.files.html = None;
            e.files.pdf = None;
            e
        },
    ]
}

fn done_entry(title: &str, at: NaiveDateTime, vol: &str) -> Entry {
    let day = at.format("%Y-%m-%d").to_string();
    let folder = format!("{day}-{vol}");
    let id = format!("{}-{vol}", at.format("%Y-%m-%d-%H%M%S"));
    let basename = if title.is_empty() { id.clone() } else { format!("{day}-{}", slug(title)) };
    let file = |ext: &str| Some(format!("{folder}/{basename}.{ext}"));
    Entry {
        id: id.clone(),
        source: SourceRef { volume: vol.into(), path: format!("{id}.WAV"), size: 1, modified: 0 },
        recorded_at: Some(at),
        duration_secs: Some(612.0),
        folder: folder.clone(),
        basename: basename.clone(),
        title: (!title.is_empty()).then(|| title.to_owned()),
        language: Some("pl".into()),
        files: EntryFiles { audio: file("mp3"), audio_format: Some(notkara_core::AudioFormat::Clean), transcript: file("txt"), markdown: file("md"), html: file("html"), pdf: file("pdf"), shared_pdf: None },
        audio: StepStatus::Done,
        transcript: StepStatus::Done,
        prettify: StepStatus::Done,
        pdf: StepStatus::Done,
        share: StepStatus::Off,
        processed_at: Some(Local::now()),
        removed_from_recorder_at: None,
        errors: Vec::new(),
    }
}

/// A file-name-safe lowercase title (the real engine has its own slugify).
fn slug(title: &str) -> String {
    title
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

struct Script {
    config: Arc<RwLock<Config>>,
    /// The demo folder (in the temporary directory).
    dir: PathBuf,
    events: Sender<Event>,
    commands: Receiver<Command>,
    repaint: Box<dyn Fn() + Send>,
    mounted: Vec<Volume>,
    /// The journal as the demo knows it.
    entries: Vec<Entry>,
    /// Entries to make notes for, after the current job.
    queue: Vec<String>,
}

/// What a wait was interrupted by.
enum Interrupt {
    Cancel,
    Shutdown,
}

impl Script {
    fn emit(&self, event: Event) {
        let _ = self.events.send(event);
        (self.repaint)();
    }

    fn update(&mut self, entry: &Entry) {
        match self.entries.iter_mut().find(|e| e.id == entry.id) {
            Some(e) => *e = entry.clone(),
            None => self.entries.push(entry.clone()),
        }
        self.emit(Event::EntryUpdated(entry.clone()));
    }

    fn is_recorder(&self, v: &Volume) -> bool {
        self.config.read().map(|c| c.recorder(&v.name).is_some_and(|r| r.enabled)).unwrap_or(false)
    }

    fn config(&self) -> Config {
        self.config.read().map(|c| c.clone()).unwrap_or_default()
    }

    fn mount(&mut self, v: Volume) {
        let is_recorder = self.is_recorder(&v);
        self.mounted.push(v.clone());
        self.emit(Event::VolumeMounted { volume: v.clone(), is_recorder });
        if is_recorder {
            self.emit(Event::Pending { volume: v, count: 3 });
        }
    }

    /// Sleep, but handle commands meanwhile. Returns an interrupt for Cancel/Shutdown.
    fn wait(&mut self, d: Duration) -> Result<(), Interrupt> {
        let deadline = std::time::Instant::now() + d;
        loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            select! {
                recv(self.commands) -> cmd => match cmd {
                    Ok(Command::Cancel) => {
                        self.queue.clear();
                        return Err(Interrupt::Cancel);
                    }
                    Ok(Command::Shutdown) | Err(_) => return Err(Interrupt::Shutdown),
                    Ok(other) => self.handle_idle(other)?,
                },
                default(left) => return Ok(()),
            }
        }
    }

    /// Commands that do not need a job (or arrive during one and are queued or noted only).
    fn handle_idle(&mut self, cmd: Command) -> Result<(), Interrupt> {
        match cmd {
            Command::ConfigChanged => {
                for v in self.mounted.clone() {
                    let is_recorder = self.is_recorder(&v);
                    self.emit(Event::VolumeMounted { volume: v.clone(), is_recorder });
                    self.emit(Event::Pending { volume: v, count: if is_recorder { 3 } else { 0 } });
                }
            }
            Command::Redo { entry_id } | Command::MakeNotes { entry_id } => {
                if !self.queue.contains(&entry_id) {
                    self.queue.push(entry_id);
                }
            }
            Command::Shutdown => return Err(Interrupt::Shutdown),
            _ => {}
        }
        Ok(())
    }

    /// Run the queued "make notes" jobs.
    fn drain_queue(&mut self) -> Result<(), Interrupt> {
        while !self.queue.is_empty() {
            let id = self.queue.remove(0);
            match self.make_notes(&id) {
                Err(Interrupt::Shutdown) => return Err(Interrupt::Shutdown),
                Err(Interrupt::Cancel) | Ok(()) => {}
            }
        }
        Ok(())
    }

    fn run(mut self) {
        // A volume that is not a recorder yet, then the recorder.
        if self.wait(Duration::from_millis(600)).is_err() {
            return;
        }
        // As the real engine at start: the journal matches the folder, nothing to restore.
        self.emit(Event::Reconciled { regenerate: 0, pruned: Vec::new(), adopted: 0 });
        self.mount(volume("ZOOM-H1"));
        if self.wait(Duration::from_millis(900)).is_err() {
            return;
        }
        self.mount(volume("INSTAMIC"));
        let instamic = volume("INSTAMIC");
        let mut auto_pending = self.is_recorder(&instamic) && self.config().auto_process;
        loop {
            if self.drain_queue().is_err() {
                return;
            }
            if auto_pending {
                auto_pending = false;
                if let Err(Interrupt::Shutdown) = self.job(instamic.clone()) {
                    return;
                }
                continue;
            }
            match self.commands.recv() {
                Ok(Command::Process(v)) => {
                    if let Err(Interrupt::Shutdown) = self.job(v) {
                        return;
                    }
                }
                Ok(Command::ConfigChanged) => {
                    let was = self.is_recorder(&instamic);
                    if self.handle_idle(Command::ConfigChanged).is_err() {
                        return;
                    }
                    // Newly marked as a recorder: start as the real engine would.
                    auto_pending = !was && self.is_recorder(&instamic) && self.config().auto_process;
                }
                Ok(Command::Shutdown) | Err(_) => return,
                Ok(other) => {
                    if self.handle_idle(other).is_err() {
                        return;
                    }
                }
            }
        }
    }

    /// Report a stage from 0 to 100 %. `ms`: the time per tenth.
    fn stage(&mut self, v: &Volume, index: usize, total: usize, file: &str, stage: Stage, ms: u64) -> Result<(), Interrupt> {
        for step in 0..=10 {
            let fraction = step as f32 / 10.0;
            self.emit(Event::Progress { volume: v.clone(), index, total, file: file.to_owned(), stage, fraction });
            self.wait(Duration::from_millis(ms))?;
        }
        Ok(())
    }

    /// `Command::MakeNotes`: tidy up (transcribing first if needed) and typeset one entry.
    fn make_notes(&mut self, id: &str) -> Result<(), Interrupt> {
        let Some(mut entry) = self.entries.iter().find(|e| e.id == id).cloned() else {
            self.emit(Event::Error(format!("No entry {id}")));
            return Ok(());
        };
        let v = volume(&entry.source.volume);
        let file = entry.source.path.clone();
        self.emit(Event::JobStarted { volume: v.clone(), total: 1 });
        entry.prettify = StepStatus::Pending;
        entry.pdf = StepStatus::Pending;
        self.update(&entry);
        let mut stages = Vec::new();
        if entry.files.transcript.is_none() {
            stages.extend([Stage::Cleaning, Stage::Diarizing, Stage::Transcribing]);
        }
        stages.extend([Stage::Prettifying, Stage::Typesetting]);
        for stage in stages {
            if let Err(e) = self.stage(&v, 0, 1, &file, stage, 90) {
                if let Interrupt::Cancel = e {
                    entry.prettify = StepStatus::Failed;
                    entry.pdf = StepStatus::Failed;
                    self.update(&entry);
                    self.emit(Event::JobFinished { volume: v, done: 0, failed: 0, cancelled: true });
                }
                return Err(e);
            }
        }
        let at = entry.recorded_at.unwrap_or_else(|| Local::now().naive_local());
        let title = entry.title.clone().unwrap_or_else(|| "Notatki z poniedziałku".to_owned());
        let made = done_entry(&title, at, &entry.source.volume);
        entry.title = Some(title);
        entry.basename = made.basename;
        entry.files = made.files;
        entry.transcript = StepStatus::Done;
        entry.prettify = StepStatus::Done;
        entry.pdf = StepStatus::Done;
        entry.errors.clear();
        write_files(&self.dir, &entry);
        self.update(&entry);
        self.emit(Event::JobFinished { volume: v, done: 1, failed: 0, cancelled: false });
        Ok(())
    }

    /// A job of three recordings; the second one fails at tidying up.
    fn job(&mut self, v: Volume) -> Result<(), Interrupt> {
        let total = 3;
        let cfg = self.config();
        self.emit(Event::JobStarted { volume: v.clone(), total });
        let titles = ["Spotkanie zespołu", "", "Pomysły na weekend"];
        let (mut done, mut failed) = (0, 0);
        for (index, title) in titles.into_iter().enumerate() {
            let at = Local::now().naive_local() - chrono::Duration::minutes(90 - 30 * index as i64);
            let file = format!("BLIK_{:03}.WAV", 7 + index);
            let mut entry = done_entry(title, at, &v.name);
            entry.audio = StepStatus::Pending;
            entry.transcript = StepStatus::Pending;
            entry.prettify = StepStatus::Pending;
            entry.pdf = StepStatus::Pending;
            entry.title = None;
            // Until a title is known the files carry the date-time name.
            entry.basename = entry.id.clone();
            let named = entry.files.clone();
            entry.files = EntryFiles::default();
            let mut stages = vec![Stage::Copying];
            if cfg.transcript.clean_audio {
                stages.push(Stage::Cleaning);
            }
            if cfg.transcript.speakers {
                // The speaker model is downloaded once.
                if index == 0 {
                    stages.push(Stage::DownloadingDiarizer);
                }
                stages.push(Stage::Diarizing);
            }
            stages.extend([Stage::Transcribing, Stage::Prettifying, Stage::Typesetting]);
            if cfg.audio.remove_from_recorder {
                stages.push(Stage::Removing);
            }
            for stage in stages {
                let ms = match stage {
                    Stage::Transcribing => 200,
                    Stage::Diarizing | Stage::DownloadingDiarizer => 110,
                    _ => 60,
                };
                match self.stage(&v, index, total, &file, stage, ms) {
                    Ok(()) => {}
                    Err(Interrupt::Cancel) => {
                        self.emit(Event::JobFinished { volume: v.clone(), done, failed, cancelled: true });
                        self.emit(Event::Pending { volume: v, count: total - index });
                        return Ok(());
                    }
                    Err(e) => return Err(e),
                }
                match stage {
                    Stage::Copying => {
                        entry.audio = StepStatus::Done;
                        entry.files.audio = Some(format!("{}/{}.mp3", entry.folder, entry.id));
                    }
                    Stage::Transcribing => {
                        entry.transcript = StepStatus::Done;
                        entry.files.transcript = Some(format!("{}/{}.txt", entry.folder, entry.id));
                    }
                    Stage::Prettifying if index == 1 => {
                        entry.prettify = StepStatus::Failed;
                        entry.pdf = StepStatus::Failed;
                        entry.errors = vec!["Apple Foundation Model is not available on this Mac.".into()];
                    }
                    Stage::Prettifying => {
                        entry.prettify = StepStatus::Done;
                        entry.title = Some(title.into());
                        entry.basename = done_entry(title, at, &v.name).basename;
                        entry.files = EntryFiles { pdf: None, html: None, ..named.clone() };
                    }
                    Stage::Typesetting if index != 1 => {
                        entry.pdf = StepStatus::Done;
                        entry.files = named.clone();
                    }
                    Stage::Removing => entry.removed_from_recorder_at = Some(Local::now()),
                    _ => continue,
                }
                write_files(&self.dir, &entry);
                self.update(&entry);
            }
            if index == 1 { failed += 1 } else { done += 1 }
        }
        self.emit(Event::JobFinished { volume: v.clone(), done, failed, cancelled: false });
        self.emit(Event::Pending { volume: v, count: 0 });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs() {
        assert_eq!(slug("Plan na grudzień"), "plan-na-grudzień");
        assert_eq!(slug("  Ideas: for the talk! "), "ideas-for-the-talk");
    }

    #[test]
    fn writes_only_into_a_demo_folder() {
        assert!(!is_demo_folder(Path::new("/Users/someone/Music/Notkara")));
        assert!(!is_demo_folder(&std::env::temp_dir().join("other")));
        let dir = std::env::temp_dir().join(format!("notkara-demo-test-{}", std::process::id()));
        assert!(is_demo_folder(&dir));
        let entry = sample_entries().remove(1);
        write_files(&dir, &entry);
        let md = dir.join(entry.files.markdown.as_deref().unwrap_or_default());
        let text = std::fs::read_to_string(&md).unwrap_or_default();
        assert!(text.split_whitespace().count() > 15_000);
        assert!(dir.join(entry.files.pdf.as_deref().unwrap_or_default()).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
