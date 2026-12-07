//! Mounted volumes and recorder detection: macOS `/Volumes/*`, Linux `/media/$USER/*` and
//! `/run/media/$USER/*`, Windows drive letters with their volume labels.
//!
//! Everything here only reads: nothing is ever written to a recorder.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Volume {
    /// Name as the OS shows it (`INSTAMIC`).
    pub name: String,
    /// Mount point (`/Volumes/INSTAMIC`, `E:\`).
    pub path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VolumeEvent {
    Mounted(Volume),
    Unmounted(Volume),
}

/// Removable/external volumes mounted right now (never the system volume), sorted by name.
pub fn list_volumes() -> Vec<Volume> {
    let mut v = platform::list();
    v.sort();
    v.dedup();
    v
}

/// The volumes in `dir` that are mount points (their device differs from `dir`'s and from
/// the root's), skipping hidden names and the names in `skip`.
#[cfg(unix)]
fn mounted_children(dir: &Path, skip: &[&str]) -> Vec<Volume> {
    use std::os::unix::fs::MetadataExt;
    let Ok(parent) = std::fs::metadata(dir) else { return Vec::new() };
    let root_dev = std::fs::metadata("/").map(|m| m.dev()).ok();
    let Ok(read) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out = Vec::new();
    for entry in read.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || skip.contains(&name.as_str()) {
            continue;
        }
        let path = entry.path();
        // Symlinks (macOS links the boot volume into /Volumes as one) are never recorders.
        match std::fs::symlink_metadata(&path) {
            Ok(m) if m.is_dir() => {}
            _ => continue,
        }
        let Ok(meta) = std::fs::metadata(&path) else { continue };
        if meta.dev() == parent.dev() || Some(meta.dev()) == root_dev {
            continue; // a plain folder, not a mount point, or the system volume
        }
        out.push(Volume { name, path });
    }
    out
}

#[cfg(target_os = "macos")]
mod platform {
    use super::*;

    /// Entries of `/Volumes` that are never recorders.
    const SKIP: &[&str] = &["Macintosh HD", "Recovery", "Preboot", "VM", "Update", "com.apple.TimeMachine.localsnapshots"];

    pub fn list() -> Vec<Volume> {
        mounted_children(Path::new("/Volumes"), SKIP)
            .into_iter()
            .filter(|v| !is_time_machine(&v.path) && !v.name.contains("TimeMachine"))
            .collect()
    }

    /// Time Machine backup disks: HFS+ (`Backups.backupdb`) or APFS (`*.backup`/`*.previous`
    /// snapshots and the `.timemachine` marker folders).
    fn is_time_machine(path: &Path) -> bool {
        if path.join("Backups.backupdb").exists() {
            return true;
        }
        let Ok(read) = std::fs::read_dir(path) else { return false };
        read.flatten().take(64).any(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.ends_with(".backup") || n.ends_with(".previous") || n.ends_with(".inprogress")
        })
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use super::*;

    pub fn list() -> Vec<Volume> {
        let user = std::env::var("USER").or_else(|_| std::env::var("LOGNAME")).unwrap_or_default();
        let mut out = Vec::new();
        if !user.is_empty() {
            out.extend(mounted_children(&Path::new("/media").join(&user), &[]));
            out.extend(mounted_children(&Path::new("/run/media").join(&user), &[]));
        }
        // Older layouts mount straight into /media; the user's own folder is not a volume.
        let skip: Vec<&str> = if user.is_empty() { Vec::new() } else { vec![user.as_str()] };
        out.extend(mounted_children(Path::new("/media"), &skip));
        out
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use windows_sys::Win32::Storage::FileSystem::{
        GetDriveTypeW, GetLogicalDrives, GetVolumeInformationW,
    };

    // GetDriveTypeW results (winbase.h).
    const DRIVE_REMOVABLE: u32 = 2;
    const DRIVE_FIXED: u32 = 3;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn label(root: &str) -> Option<String> {
        let root_w = wide(root);
        let mut name = [0u16; 261];
        // SAFETY: `root_w` is NUL-terminated, `name` is a writable buffer of the length passed,
        // and the other out-pointers are null, which the API allows.
        let ok = unsafe {
            GetVolumeInformationW(
                root_w.as_ptr(),
                name.as_mut_ptr(),
                name.len() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if ok == 0 {
            return None;
        }
        let len = name.iter().position(|&c| c == 0).unwrap_or(name.len());
        let s = String::from_utf16_lossy(&name[..len]).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    pub fn list() -> Vec<Volume> {
        let system = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into()).to_ascii_uppercase();
        // SAFETY: no arguments; returns a bitmask of drive letters.
        let mask = unsafe { GetLogicalDrives() };
        let mut out = Vec::new();
        for i in 0..26u32 {
            if mask & (1 << i) == 0 {
                continue;
            }
            let letter = char::from(b'A' + i as u8);
            if format!("{letter}:") == system {
                continue;
            }
            let root = format!("{letter}:\\");
            let root_w = wide(&root);
            // SAFETY: `root_w` is a NUL-terminated wide string.
            let kind = unsafe { GetDriveTypeW(root_w.as_ptr()) };
            if kind != DRIVE_REMOVABLE && kind != DRIVE_FIXED {
                continue; // network, CD-ROM, RAM disk, no media
            }
            // An empty card reader slot has no volume information: skip it.
            let Some(name) = label(&root).or_else(|| Path::new(&root).exists().then(|| letter.to_string())) else {
                continue;
            };
            out.push(Volume { name, path: PathBuf::from(root) });
        }
        out
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    use super::*;
    pub fn list() -> Vec<Volume> {
        Vec::new()
    }
}

/// Polls `list_volumes` on its own thread and reports changes. The first poll reports every
/// volume already mounted as `Mounted`. Dropping the watcher stops the thread.
pub struct VolumeWatcher {
    stop: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl VolumeWatcher {
    /// Start polling every `interval` (2 s is a good value), calling `on_event` from the
    /// watcher thread for each change.
    pub fn spawn(interval: Duration, on_event: impl FnMut(VolumeEvent) + Send + 'static) -> VolumeWatcher {
        Self::spawn_with(interval, list_volumes, on_event)
    }

    /// Like [`spawn`](Self::spawn) with a custom volume lister (tests, other sources).
    pub fn spawn_with(
        interval: Duration,
        mut list: impl FnMut() -> Vec<Volume> + Send + 'static,
        mut on_event: impl FnMut(VolumeEvent) + Send + 'static,
    ) -> VolumeWatcher {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("notkara-volumes".into())
            .spawn(move || {
                let mut known: BTreeSet<Volume> = BTreeSet::new();
                loop {
                    let now: BTreeSet<Volume> = list().into_iter().collect();
                    for gone in known.difference(&now) {
                        on_event(VolumeEvent::Unmounted(gone.clone()));
                    }
                    for new in now.difference(&known) {
                        on_event(VolumeEvent::Mounted(new.clone()));
                    }
                    known = now;
                    match stop_rx.recv_timeout(interval) {
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        // A stop message, or the watcher was dropped.
                        _ => break,
                    }
                }
            });
        let thread = match thread {
            Ok(t) => Some(t),
            Err(e) => {
                log::error!("could not start the volume watcher: {e}");
                None
            }
        };
        VolumeWatcher { stop: Some(stop_tx), thread }
    }
}

impl Drop for VolumeWatcher {
    fn drop(&mut self) {
        // Closing the channel wakes the thread at once; it finishes its current poll and exits.
        self.stop.take();
        if let Some(t) = self.thread.take()
            && t.join().is_err()
        {
            log::warn!("the volume watcher thread panicked");
        }
    }
}

impl std::fmt::Debug for VolumeWatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VolumeWatcher").field("running", &self.thread.is_some()).finish()
    }
}

/// How deep `scan_recordings` descends below the volume root.
pub const SCAN_MAX_DEPTH: usize = 6;

/// Folder names never scanned (besides hidden ones).
const SKIP_DIRS: &[&str] = &["System Volume Information", "$RECYCLE.BIN", "RECYCLER", "LOST.DIR"];

/// Audio files on a recorder volume, recursively, skipping hidden files (`.`/`._` AppleDouble),
/// system folders and non-audio files; sorted by path. Paths are absolute.
///
/// Symlinks are not followed, empty files are skipped, the walk stops [`SCAN_MAX_DEPTH`] levels
/// down. An unreadable root is an error; an unreadable subfolder is logged and skipped.
pub fn scan_recordings(volume: &Volume) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let root = std::fs::read_dir(&volume.path)?;
    scan_dir(root, 0, &mut out);
    out.sort();
    Ok(out)
}

fn scan_dir(read: std::fs::ReadDir, depth: usize, out: &mut Vec<PathBuf>) {
    for entry in read.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') || SKIP_DIRS.iter().any(|s| s.eq_ignore_ascii_case(&name)) {
            continue;
        }
        // `DirEntry::file_type` does not follow symlinks.
        let Ok(kind) = entry.file_type() else { continue };
        let path = entry.path();
        if kind.is_dir() {
            if depth + 1 >= SCAN_MAX_DEPTH {
                continue;
            }
            match std::fs::read_dir(&path) {
                Ok(sub) => scan_dir(sub, depth + 1, out),
                Err(e) => log::warn!("skipping {}: {e}", path.display()),
            }
        } else if kind.is_file() && is_audio(&path) && entry.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            out.push(path);
        }
    }
}

/// True when the file's extension (any case) is in [`AUDIO_EXTENSIONS`].
pub fn is_audio(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| AUDIO_EXTENSIONS.iter().any(|a| a.eq_ignore_ascii_case(e)))
}

/// Extensions treated as audio (lowercase).
pub const AUDIO_EXTENSIONS: &[&str] = &["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "aif", "aiff", "wma"];

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn list_volumes_smoke() {
        let vols = list_volumes();
        println!("volumes: {vols:#?}");
        for v in &vols {
            assert!(!v.name.is_empty());
            assert_ne!(v.path, Path::new("/"));
        }
    }

    #[test]
    fn scan_tree() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        let w = |rel: &str, bytes: &[u8]| {
            let f = p.join(rel);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, bytes).unwrap();
        };
        w("BLIK_003.wav", b"x");
        w("._BLIK_003.wav", b"x");
        w("BLIK_004.WAV", b"x");
        w("empty.wav", b"");
        w("notes.txt", b"x");
        w("FOLDER01/rec.mp3", b"x");
        w(".Trashes/old.wav", b"x");
        w("System Volume Information/x.wav", b"x");
        w("a/b/c/d/e/f/g/deep.wav", b"x");
        w("a/b/c/d/ok.flac", b"x");
        #[cfg(unix)]
        std::os::unix::fs::symlink(p.join("FOLDER01"), p.join("link")).unwrap();

        let vol = Volume { name: "TEST".into(), path: p.to_path_buf() };
        let found: Vec<String> = scan_recordings(&vol)
            .unwrap()
            .iter()
            .map(|f| f.strip_prefix(p).unwrap().to_string_lossy().replace('\\', "/"))
            .collect();
        assert_eq!(found, ["BLIK_003.wav", "BLIK_004.WAV", "FOLDER01/rec.mp3", "a/b/c/d/ok.flac"]);
    }

    #[test]
    fn scan_missing_root_is_error() {
        let vol = Volume { name: "X".into(), path: PathBuf::from("/nonexistent/notkara-test") };
        assert!(scan_recordings(&vol).is_err());
    }

    /// Read-only look at the real recorder when it is plugged in.
    #[test]
    fn scan_instamic_if_present() {
        let vol = Volume { name: "INSTAMIC".into(), path: PathBuf::from("/Volumes/INSTAMIC") };
        if !vol.path.is_dir() {
            return;
        }
        let files = scan_recordings(&vol).unwrap();
        println!("INSTAMIC: {files:#?}");
        assert!(files.iter().all(|f| !f.file_name().unwrap().to_string_lossy().starts_with('.')));
    }

    #[test]
    fn watcher_diffs_and_stops() {
        let a = Volume { name: "A".into(), path: "/a".into() };
        let b = Volume { name: "B".into(), path: "/b".into() };
        let script = Arc::new(Mutex::new(vec![vec![a.clone()], vec![a.clone(), b.clone()], vec![b.clone()]]));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (s, e) = (script.clone(), events.clone());
        let watcher = VolumeWatcher::spawn_with(
            Duration::from_millis(5),
            move || {
                let mut s = s.lock().unwrap();
                if s.len() > 1 { s.remove(0) } else { s[0].clone() }
            },
            move |ev| e.lock().unwrap().push(ev),
        );
        let start = std::time::Instant::now();
        while events.lock().unwrap().len() < 3 && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(watcher);
        let got = events.lock().unwrap().clone();
        assert_eq!(got, [VolumeEvent::Mounted(a.clone()), VolumeEvent::Mounted(b), VolumeEvent::Unmounted(a)]);
    }
}
