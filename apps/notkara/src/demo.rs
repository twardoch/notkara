//! Demo mode (`NOTKARA_DEMO=1`): a fake engine that plays a scripted session, so every
//! state of the window can be seen without a recorder or models. It answers the same
//! [`Command`]s as the real engine and never touches the disk.

use chrono::{Duration as Days, Local, NaiveDateTime};
use crossbeam_channel::{Receiver, Sender, select};
use notkara_core::{Config, Entry, EntryFiles, SourceRef, StepStatus, Volume};
use notkara_engine::{Command, Event, Stage};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// True when the app should run in demo mode.
pub fn enabled() -> bool {
    std::env::var("NOTKARA_DEMO").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The fake engine. Dropping it stops its thread.
pub struct Demo {
    commands: Sender<Command>,
}

impl Demo {
    pub fn start(config: Arc<RwLock<Config>>, repaint: impl Fn() + Send + 'static) -> (Demo, Receiver<Event>) {
        let (commands, command_rx) = crossbeam_channel::unbounded();
        let (event_tx, events) = crossbeam_channel::unbounded();
        std::thread::Builder::new()
            .name("notkara-demo".into())
            .spawn(move || Script { config, events: event_tx, commands: command_rx, repaint: Box::new(repaint), mounted: Vec::new() }.run())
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
        done_entry("Rozmowa z wydawcą", at(1, 16, 40), "INSTAMIC"),
        {
            let mut e = done_entry("", at(3, 11, 5), "INSTAMIC");
            e.title = None;
            e.prettify = StepStatus::Failed;
            e.pdf = StepStatus::Failed;
            e.files.markdown = None;
            e.files.pdf = None;
            e.errors = vec!["The language model did not answer in time.".into()];
            e
        },
        done_entry("Ideas for the font talk", at(9, 18, 30), "INSTAMIC"),
    ]
}

fn done_entry(title: &str, at: NaiveDateTime, vol: &str) -> Entry {
    let day = at.format("%Y-%m-%d").to_string();
    let folder = format!("{day}-{vol}");
    let id = format!("{}-{vol}", at.format("%Y-%m-%d-%H%M%S"));
    let basename = if title.is_empty() { id.clone() } else { format!("{day}-{}", title.to_lowercase().replace(' ', "-")) };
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
        files: EntryFiles { audio: file("mp3"), transcript: file("txt"), markdown: file("md"), html: file("html"), pdf: file("pdf"), shared_pdf: None },
        audio: StepStatus::Done,
        transcript: StepStatus::Done,
        prettify: StepStatus::Done,
        pdf: StepStatus::Done,
        share: StepStatus::Off,
        processed_at: Some(Local::now()),
        errors: Vec::new(),
    }
}

struct Script {
    config: Arc<RwLock<Config>>,
    events: Sender<Event>,
    commands: Receiver<Command>,
    repaint: Box<dyn Fn() + Send>,
    mounted: Vec<Volume>,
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

    fn is_recorder(&self, v: &Volume) -> bool {
        self.config.read().map(|c| c.recorder(&v.name).is_some_and(|r| r.enabled)).unwrap_or(false)
    }

    fn auto(&self) -> bool {
        self.config.read().map(|c| c.auto_process).unwrap_or(false)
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
                    Ok(Command::Cancel) => return Err(Interrupt::Cancel),
                    Ok(Command::Shutdown) | Err(_) => return Err(Interrupt::Shutdown),
                    Ok(other) => self.handle_idle(other)?,
                },
                default(left) => return Ok(()),
            }
        }
    }

    /// Commands that do not need a job (or arrive during one and are noted only).
    fn handle_idle(&mut self, cmd: Command) -> Result<(), Interrupt> {
        match cmd {
            Command::ConfigChanged => {
                for v in self.mounted.clone() {
                    let is_recorder = self.is_recorder(&v);
                    self.emit(Event::VolumeMounted { volume: v.clone(), is_recorder });
                    self.emit(Event::Pending { volume: v, count: if is_recorder { 3 } else { 0 } });
                }
            }
            Command::Redo { entry_id } => {
                if let Some(mut e) = sample_entries().into_iter().find(|e| e.id == entry_id) {
                    e.title = Some("Notatki z poniedziałku".into());
                    self.emit(Event::EntryUpdated(e));
                }
            }
            Command::Shutdown => return Err(Interrupt::Shutdown),
            _ => {}
        }
        Ok(())
    }

    fn run(mut self) {
        // A volume that is not a recorder yet, then the recorder.
        if self.wait(Duration::from_millis(600)).is_err() {
            return;
        }
        self.mount(volume("ZOOM-H1"));
        if self.wait(Duration::from_millis(900)).is_err() {
            return;
        }
        self.mount(volume("INSTAMIC"));
        let instamic = volume("INSTAMIC");
        let mut auto_pending = self.is_recorder(&instamic) && self.auto();
        loop {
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
                    auto_pending = !was && self.is_recorder(&instamic) && self.auto();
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

    /// A job of three recordings; the second one fails at tidying up.
    fn job(&mut self, v: Volume) -> Result<(), Interrupt> {
        let total = 3;
        self.emit(Event::JobStarted { volume: v.clone(), total });
        let stages = [Stage::Copying, Stage::Transcribing, Stage::Prettifying, Stage::Typesetting];
        let titles = ["Spotkanie zespołu", "", "Pomysły na weekend"];
        let (mut done, mut failed) = (0, 0);
        for index in 0..total {
            let at = Local::now().naive_local() - chrono::Duration::minutes(90 - 30 * index as i64);
            let file = format!("BLIK_{:03}.WAV", 7 + index);
            let mut entry = done_entry(titles[index], at, &v.name);
            entry.audio = StepStatus::Pending;
            entry.transcript = StepStatus::Pending;
            entry.prettify = StepStatus::Pending;
            entry.pdf = StepStatus::Pending;
            entry.title = None;
            // Until a title is known the files carry the date-time name.
            entry.basename = entry.id.clone();
            for (i, stage) in stages.iter().enumerate() {
                for step in 0..=10 {
                    let fraction = step as f32 / 10.0;
                    self.emit(Event::Progress { volume: v.clone(), index, total, file: file.clone(), stage: *stage, fraction });
                    match self.wait(Duration::from_millis(if *stage == Stage::Transcribing { 220 } else { 70 })) {
                        Ok(()) => {}
                        Err(Interrupt::Cancel) => {
                            self.emit(Event::JobFinished { volume: v.clone(), done, failed, cancelled: true });
                            self.emit(Event::Pending { volume: v, count: total - index });
                            return Ok(());
                        }
                        Err(e) => return Err(e),
                    }
                }
                match i {
                    0 => entry.audio = StepStatus::Done,
                    1 => entry.transcript = StepStatus::Done,
                    2 if index == 1 => {
                        entry.prettify = StepStatus::Failed;
                        entry.pdf = StepStatus::Failed;
                        entry.errors = vec!["Apple Foundation Model is not available on this Mac.".into()];
                    }
                    2 => {
                        entry.prettify = StepStatus::Done;
                        entry.title = Some(titles[index].into());
                        entry.basename = done_entry(titles[index], at, &v.name).basename;
                    }
                    _ if index != 1 => entry.pdf = StepStatus::Done,
                    _ => {}
                }
                self.emit(Event::EntryUpdated(entry.clone()));
            }
            if index == 1 { failed += 1 } else { done += 1 }
        }
        self.emit(Event::JobFinished { volume: v.clone(), done, failed, cancelled: false });
        self.emit(Event::Pending { volume: v, count: 0 });
        Ok(())
    }
}
