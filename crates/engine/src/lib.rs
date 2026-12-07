//! The engine: one background worker that watches volumes and processes recorders.
//! CONTRACT: the GUI (`apps/notkara`) and the CLI (`apps/notkara-cli`) use exactly
//! this API. All work happens off the caller's thread; results arrive as `Event`s.
//!
//! Inside, a *control* thread receives `Command`s and volume changes and answers at once
//! (announcing volumes, counting pending recordings, queueing jobs, raising the cancel flag),
//! while a *worker* thread runs one job at a time (`pipeline.rs`). They share the in-memory
//! `notkara.json` behind a mutex; the engine is its only writer.

mod pipeline;
mod reconcile;
mod remove;
mod steps;
mod text;
mod worker;

#[cfg(test)]
mod tests;

use crossbeam_channel::{Receiver, Sender};
use notkara_core::{Config, Entry, Volume, VolumeEvent, VolumeWatcher};
use std::path::PathBuf;

pub use reconcile::ReconcileReport;

/// What `Command::Reconcile` would do now, without changing anything (dry run).
pub fn check(config: &Config) -> anyhow::Result<ReconcileReport> {
    let data_dir = config.data_dir();
    let toc = notkara_core::Toc::load(&data_dir)?;
    Ok(reconcile::plan(&toc, &data_dir, config, &steps::RealSteps).report)
}
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// Pipeline stage of one recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Copying,
    Converting,
    Decoding,
    /// Denoising and loudness normalization of the audio for transcription.
    Cleaning,
    DownloadingDiarizer,
    /// Telling speakers apart.
    Diarizing,
    DownloadingAsrModel,
    Transcribing,
    DownloadingLlm,
    Prettifying,
    Typesetting,
    Sharing,
    /// Deleting the recording from the recorder.
    Removing,
}

#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)] // `EntryUpdated` is rare; keeping `Entry` unboxed keeps the API plain.
pub enum Event {
    /// A volume appeared. `is_recorder`: it is in `Config::recorders` and enabled.
    VolumeMounted { volume: Volume, is_recorder: bool },
    VolumeUnmounted { volume: Volume },
    /// A recorder has this many recordings not processed yet (sent after a mount and after a job).
    Pending { volume: Volume, count: usize },
    JobStarted { volume: Volume, total: usize },
    /// `index` is 0-based within the job; `fraction` is the stage's own progress.
    Progress { volume: Volume, index: usize, total: usize, file: String, stage: Stage, fraction: f32 },
    /// An entry was created or changed (also written to notkara.json already).
    EntryUpdated(Entry),
    JobFinished { volume: Volume, done: usize, failed: usize, cancelled: bool },
    /// Something went wrong outside a single entry (e.g. data folder not writable).
    Error(String),
    /// The data folder was checked against `notkara.json` (`Command::Reconcile`, also run at
    /// start and when the data folder changes). Already saved to notkara.json; changed and adopted
    /// entries were sent as `EntryUpdated`. `pruned`: ids removed from the ToC (drop them).
    /// When `regenerate > 0`, a job follows (`JobStarted` … `JobFinished`, empty volume name)
    /// that re-creates the missing files.
    Reconciled { regenerate: usize, pruned: Vec<String>, adopted: usize },
}

/// Commands the engine accepts.
#[derive(Debug, Clone)]
pub enum Command {
    /// Process every unprocessed recording on this volume.
    Process(Volume),
    /// Process one file (any path; `volume_name` names the source in file names).
    ProcessFile { path: PathBuf, volume_name: String },
    /// Re-run the steps that failed or are now enabled for an existing entry.
    Redo { entry_id: String },
    /// Make the notes and PDF for an entry now, even if Prettify or PDF are off in the settings
    /// (the user clicked a missing PDF). Runs the transcript first if it is missing.
    MakeNotes { entry_id: String },
    /// Check the data folder against notkara.json: forget files that are gone, re-create missing
    /// ones the settings ask for, prune entries with nothing left, adopt unknown audio files in
    /// daily folders. Sent automatically by `Engine::start(_, true)`. See `reconcile.rs`.
    Reconcile,
    /// Stop the current job after the current step (queued jobs are dropped too).
    Cancel,
    /// Re-read the settings (the `Arc<RwLock<Config>>` changed) and re-announce volumes.
    ConfigChanged,
    Shutdown,
}

/// How often the volume watcher polls the mount list.
pub const WATCH_INTERVAL: Duration = Duration::from_secs(2);

pub struct Engine {
    commands: Sender<Command>,
    _watcher: Option<VolumeWatcher>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Engine {
    /// Start the worker and the volume watcher. `watch_volumes: false` for the CLI's one-shot
    /// commands. With `watch_volumes`, a `Command::Reconcile` is queued first (the startup check
    /// of the data folder).
    pub fn start(config: Arc<RwLock<Config>>, watch_volumes: bool) -> (Engine, Receiver<Event>) {
        let (mut engine, events, volume_tx) = Self::start_with(config, Arc::new(steps::RealSteps));
        if watch_volumes {
            engine.send(Command::Reconcile);
            engine._watcher = Some(VolumeWatcher::spawn(WATCH_INTERVAL, move |e| {
                let _ = volume_tx.send(e);
            }));
        }
        (engine, events)
    }

    /// Start with any step implementation; the returned sender feeds volume changes (tests use
    /// it instead of the real watcher).
    pub(crate) fn start_with(config: Arc<RwLock<Config>>, steps: Arc<dyn steps::Steps>) -> (Engine, Receiver<Event>, Sender<VolumeEvent>) {
        let (commands, command_rx) = crossbeam_channel::unbounded();
        let (event_tx, events) = crossbeam_channel::unbounded();
        let (volume_tx, volume_rx) = crossbeam_channel::unbounded();
        let worker = worker::spawn(config, steps, event_tx, command_rx, volume_rx, volume_tx.clone());
        (Engine { commands, _watcher: None, worker: Some(worker) }, events, volume_tx)
    }

    pub fn send(&self, command: Command) {
        let _ = self.commands.send(command);
    }

    /// Stop: cancel the running job (it ends after its current step), drop queued jobs, and
    /// wait until the worker has exited and freed the models. Call before the process exits.
    pub fn shutdown(mut self) {
        self._watcher = None;
        let _ = self.commands.send(Command::Shutdown);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// Dropping asks the threads to stop but does not wait (see `Engine::shutdown`).
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Shutdown);
    }
}
