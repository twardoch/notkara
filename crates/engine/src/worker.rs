//! The control thread (commands, volume changes, the job queue) and the worker thread (jobs).

use crate::pipeline;
use crate::steps::Steps;
use crate::{Command, Event};
use crossbeam_channel::{Receiver, Sender, select};
use notkara_core::{Cancel, Config, SourceRef, Toc, Volume, VolumeEvent};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};

/// One unit of work for the worker.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Job {
    Process(Volume),
    File { path: PathBuf, volume_name: String },
    Redo(String),
    /// Transcript (if missing), prettify, PDF and share for one entry, whatever the switches.
    MakeNotes(String),
    /// Check the data folder against the ToC and re-create missing files.
    Reconcile,
}

impl Job {
    /// Two jobs that would do the same work.
    fn same_as(&self, other: &Job) -> bool {
        match (self, other) {
            (Job::Process(a), Job::Process(b)) => a.name == b.name,
            (Job::File { path: a, .. }, Job::File { path: b, .. }) => a == b,
            (Job::Redo(a), Job::Redo(b)) | (Job::MakeNotes(a), Job::MakeNotes(b)) => a == b,
            (Job::Reconcile, Job::Reconcile) => true,
            _ => false,
        }
    }
}

pub(crate) struct State {
    pub queue: VecDeque<Job>,
    pub running: Option<Job>,
    pub shutdown: bool,
    /// The data folder `toc` was loaded from.
    pub toc_dir: Option<PathBuf>,
    pub toc: Toc,
}

/// Everything both threads share.
pub(crate) struct Inner {
    pub config: Arc<RwLock<Config>>,
    pub steps: Arc<dyn Steps>,
    pub events: Sender<Event>,
    pub state: Mutex<State>,
    pub wake: Condvar,
    /// The running job's cancel flag (lowered when a job starts).
    pub cancel: Cancel,
}

impl Inner {
    pub fn emit(&self, event: Event) {
        let _ = self.events.send(event);
    }

    /// Mark the job finished (so an identical command is queued again) and send `JobFinished`.
    pub fn finish_job(&self, finished: Event) {
        self.lock().running = None;
        self.emit(finished);
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn config(&self) -> Config {
        self.config.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn cancelled(&self) -> bool {
        notkara_core::cancelled(&self.cancel)
    }

    /// Make sure `state.toc` is the ToC of `data_dir` (re-loading it after the data folder
    /// changed).
    pub fn sync_toc(&self, state: &mut State, data_dir: &Path) -> anyhow::Result<()> {
        if state.toc_dir.as_deref() != Some(data_dir) {
            state.toc = Toc::load(data_dir)?;
            state.toc_dir = Some(data_dir.to_path_buf());
        }
        Ok(())
    }

    /// Recordings on `volume` that have no ToC entry yet, sorted by path.
    pub fn unprocessed(&self, volume: &Volume) -> std::io::Result<Vec<(PathBuf, SourceRef)>> {
        let files = self.steps.scan_recordings(volume)?;
        let data_dir = self.config().data_dir();
        let mut state = self.lock();
        if state.running.is_none()
            && let Err(e) = self.sync_toc(&mut state, &data_dir)
        {
            log::warn!("cannot read the ToC in {}: {e:#}", data_dir.display());
        }
        Ok(files
            .into_iter()
            .filter_map(|p| {
                let source = source_ref(&volume.name, &volume.path, &p)?;
                state.toc.find_source(&source).is_none().then_some((p, source))
            })
            .collect())
    }

    pub(crate) fn enqueue(&self, job: Job) {
        let mut state = self.lock();
        if state.shutdown || state.running.as_ref().is_some_and(|r| r.same_as(&job)) || state.queue.iter().any(|q| q.same_as(&job)) {
            log::debug!("not queueing {job:?}: already queued or running");
            return;
        }
        state.queue.push_back(job);
        self.wake.notify_all();
    }
}

/// `SourceRef` of a file: `path` relative to `root` with `/` separators, or the full path when
/// the file is not under `root`. `None` when the file cannot be read.
pub(crate) fn source_ref(volume_name: &str, root: &Path, file: &Path) -> Option<SourceRef> {
    let meta = std::fs::metadata(file).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let path = match file.strip_prefix(root) {
        Ok(rel) if !root.as_os_str().is_empty() => {
            rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
        }
        _ => file.to_string_lossy().into_owned(),
    };
    Some(SourceRef { volume: volume_name.to_string(), path, size: meta.len(), modified })
}

pub(crate) fn spawn(
    config: Arc<RwLock<Config>>,
    steps: Arc<dyn Steps>,
    events: Sender<Event>,
    commands: Receiver<Command>,
    volumes: Receiver<VolumeEvent>,
    volume_keepalive: Sender<VolumeEvent>,
) -> std::thread::JoinHandle<()> {
    let data_dir = config.read().unwrap_or_else(|p| p.into_inner()).data_dir();
    let inner = Arc::new(Inner {
        config,
        steps,
        events,
        state: Mutex::new(State { queue: VecDeque::new(), running: None, shutdown: false, toc_dir: None, toc: Toc::default() }),
        wake: Condvar::new(),
        cancel: Arc::new(AtomicBool::new(false)),
    });
    let worker = inner.clone();
    let handle = std::thread::Builder::new()
        .name("notkara-worker".into())
        .spawn(move || {
            work(&worker);
            // Free whisper's (Metal) resources before the process exits; ggml aborts otherwise.
            notkara_asr::unload_model();
        })
        .expect("spawn the worker thread");
    std::thread::Builder::new()
        .name("notkara-control".into())
        .spawn(move || {
            // Keeps `volumes` connected when no watcher runs (a disconnected channel would spin).
            let _keepalive = volume_keepalive;
            Control { inner, mounted: BTreeMap::new(), data_dir }.run(&commands, &volumes);
        })
        .expect("spawn the control thread");
    handle
}

fn work(inner: &Inner) {
    loop {
        let job = {
            let mut state = inner.lock();
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.queue.pop_front() {
                    state.running = Some(job.clone());
                    inner.cancel.store(false, Ordering::SeqCst);
                    break job;
                }
                state = inner.wake.wait(state).unwrap_or_else(|p| p.into_inner());
            }
        };
        pipeline::run_job(inner, &job);
        inner.lock().running = None;
    }
}

struct Control {
    inner: Arc<Inner>,
    /// Mounted volumes by name, with whether they counted as a recorder when last announced.
    mounted: BTreeMap<String, (Volume, bool)>,
    /// The data folder of the settings last seen (a change queues a reconcile).
    data_dir: PathBuf,
}

impl Control {
    fn run(mut self, commands: &Receiver<Command>, volumes: &Receiver<VolumeEvent>) {
        loop {
            select! {
                recv(commands) -> c => match c {
                    Ok(Command::Shutdown) | Err(_) => break,
                    Ok(c) => self.command(c),
                },
                recv(volumes) -> v => if let Ok(v) = v { self.volume(v) },
            }
        }
        let mut state = self.inner.lock();
        state.shutdown = true;
        state.queue.clear();
        self.inner.cancel.store(true, Ordering::SeqCst);
        self.inner.wake.notify_all();
    }

    fn command(&mut self, command: Command) {
        match command {
            Command::Process(v) => self.inner.enqueue(Job::Process(v)),
            Command::ProcessFile { path, volume_name } => self.inner.enqueue(Job::File { path, volume_name }),
            Command::Redo { entry_id } => self.inner.enqueue(Job::Redo(entry_id)),
            Command::MakeNotes { entry_id } => self.inner.enqueue(Job::MakeNotes(entry_id)),
            Command::Reconcile => self.inner.enqueue(Job::Reconcile),
            Command::Cancel => {
                let mut state = self.inner.lock();
                state.queue.clear();
                if state.running.is_some() {
                    self.inner.cancel.store(true, Ordering::SeqCst);
                }
            }
            Command::ConfigChanged => self.config_changed(),
            Command::Shutdown => {}
        }
    }

    fn is_recorder(config: &Config, volume: &Volume) -> bool {
        config.recorder(&volume.name).is_some_and(|r| r.enabled)
    }

    fn volume(&mut self, event: VolumeEvent) {
        match event {
            VolumeEvent::Mounted(volume) => {
                let config = self.inner.config();
                let is_recorder = Self::is_recorder(&config, &volume);
                self.mounted.insert(volume.name.clone(), (volume.clone(), is_recorder));
                self.inner.emit(Event::VolumeMounted { volume: volume.clone(), is_recorder });
                if is_recorder {
                    self.announce_pending(&volume, config.auto_process);
                }
            }
            VolumeEvent::Unmounted(volume) => {
                self.mounted.remove(&volume.name);
                self.inner.emit(Event::VolumeUnmounted { volume });
            }
        }
    }

    /// Count unprocessed recordings, send `Pending`, and queue a job if asked to.
    fn announce_pending(&self, volume: &Volume, process: bool) {
        match self.inner.unprocessed(volume) {
            Ok(list) => {
                self.inner.emit(Event::Pending { volume: volume.clone(), count: list.len() });
                if process && !list.is_empty() {
                    self.inner.enqueue(Job::Process(volume.clone()));
                }
            }
            Err(e) => self.inner.emit(Event::Error(format!("Cannot read {}: {e}", volume.path.display()))),
        }
    }

    fn config_changed(&mut self) {
        let config = self.inner.config();
        if config.data_dir() != self.data_dir {
            self.data_dir = config.data_dir();
            self.inner.enqueue(Job::Reconcile);
        }
        {
            let mut state = self.inner.lock();
            if state.running.is_none()
                && let Err(e) = self.inner.sync_toc(&mut state, &config.data_dir())
            {
                self.inner.emit(Event::Error(format!("Cannot read {}: {e:#}", Toc::path(&config.data_dir()).display())));
            }
        }
        let mounted: Vec<(Volume, bool)> = self.mounted.values().cloned().collect();
        for (volume, was_recorder) in mounted {
            let is_recorder = Self::is_recorder(&config, &volume);
            self.mounted.insert(volume.name.clone(), (volume.clone(), is_recorder));
            self.inner.emit(Event::VolumeMounted { volume: volume.clone(), is_recorder });
            if is_recorder {
                // A volume that just became a recorder is treated like a fresh mount.
                self.announce_pending(&volume, config.auto_process && !was_recorder);
            }
        }
    }
}
