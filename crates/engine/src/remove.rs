//! Deleting a recording from the recorder once it has been imported
//! (`AudioAction::remove_from_recorder`). This is the only place Notkara ever writes to a
//! recorder, so it is deliberately strict. The recording is deleted only when ALL of these hold
//! (checked in this order; the first that fails leaves the recording where it is):
//!
//! 1. The settings have audio import on and `remove_from_recorder` on.
//! 2. The entry's job ended with no step failed or pending and was not cancelled (the caller
//!    only asks then), its audio step is `Done`, and every step the settings enable (transcript,
//!    prettify, PDF, share) is `Done`. Not removed before (`removed_from_recorder_at`).
//! 3. The source path in the ToC is relative to a volume (a file processed from outside a volume
//!    is never deleted) and made only of plain names (no `..`, no root, no drive prefix).
//! 4. A volume of that name is mounted now and is a configured, enabled recorder.
//! 5. Nothing from the volume root down to the file is a symlink; the file is a regular file;
//!    its canonical path lies inside the volume's canonical root.
//! 6. It is an audio file (`notkara_core::volumes::is_audio`).
//! 7. Its size and modification time (seconds) still equal the `SourceRef` taken when it was
//!    imported. (Otherwise → refused, noted in the entry.)
//! 8. The imported copy in the data folder is good. If it is an `original` import (older entries:
//!    if it has the source's extension) it is a byte copy: same size and the same BLAKE3 hash of the full contents (both files are read,
//!    streaming). Otherwise it was converted to MP3: it must exist, be non-empty and probe as
//!    audio with a positive duration (`notkara_audio::probe`). (Otherwise → refused, noted.)
//! 9. Rule 7 is checked again right before `std::fs::remove_file` (no trash: recorders are FAT).
//!
//! Sidecar files the recorder may write next to a recording (e.g. Zoom `.hprj`/`.ZDT`, Sony
//! `.msf`, marker or project files) are left alone: their formats and sharing between
//! recordings are not known, so deleting them is not clearly safe. Empty folders stay too.

use crate::steps::Steps;
use crate::worker::source_ref;
use notkara_core::{Cancel, Config, Entry, Progress, StepStatus};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Prefix of the entry error written when a removal is refused or fails.
pub(crate) const ERROR_PREFIX: &str = "remove: ";

#[derive(Debug, PartialEq)]
pub(crate) enum Verdict {
    /// Every rule holds: delete this file.
    Remove(PathBuf),
    /// Not applicable now (recorder not connected, not a recorder, …): leave it, quietly.
    Skip(String),
    /// Something does not match: leave it and tell the user.
    Refuse(String),
}

pub(crate) fn check(cfg: &Config, entry: &Entry, data_dir: &Path, steps: &dyn Steps, progress: Progress, cancel: &Cancel) -> Verdict {
    use StepStatus::*;
    use Verdict::*;
    // 1, 2
    if !(cfg.audio.enabled && cfg.audio.remove_from_recorder) {
        return Skip("removing is off".into());
    }
    if entry.removed_from_recorder_at.is_some() {
        return Skip("already removed".into());
    }
    let statuses = [entry.audio, entry.transcript, entry.prettify, entry.pdf, entry.share];
    if statuses.iter().any(|s| matches!(s, Failed | Pending)) || entry.audio != Done {
        return Skip("not every step is done".into());
    }
    let t = &cfg.transcript;
    let wanted = [
        (t.enabled, entry.transcript),
        (t.enabled && t.prettify, entry.prettify),
        (cfg.pdf.enabled, entry.pdf),
        (cfg.pdf.sharing(), entry.share),
    ];
    if wanted.iter().any(|(on, s)| *on && *s != Done) {
        return Skip("a step the settings ask for is not done".into());
    }
    if notkara_core::cancelled(cancel) {
        return Skip("cancelled".into());
    }
    // 3
    let source = &entry.source;
    let parts: Vec<&str> = source.path.split('/').collect();
    let plain = |c: &&str| {
        let mut comps = Path::new(c).components();
        matches!((comps.next(), comps.next()), (Some(Component::Normal(_)), None)) && !c.contains('\\')
    };
    if source.path.is_empty() || Path::new(&source.path).is_absolute() || !parts.iter().all(plain) {
        return Skip(format!("{} is not a file on a recorder", source.path));
    }
    // 4
    if !cfg.recorder(&source.volume).is_some_and(|r| r.enabled) {
        return Skip(format!("{} is not a configured recorder", source.volume));
    }
    let Some(volume) = steps.list_volumes().into_iter().find(|v| v.name == source.volume) else {
        return Skip(format!("{} is not connected", source.volume));
    };
    // 5
    let mut path = volume.path.clone();
    for part in &parts {
        path.push(part);
        match std::fs::symlink_metadata(&path) {
            Ok(m) if m.file_type().is_symlink() => return Refuse(format!("{} is a symbolic link; the recording was left on the recorder", path.display())),
            Ok(_) => {}
            Err(_) => return Skip(format!("{} is not on the recorder any more", path.display())),
        }
    }
    match std::fs::symlink_metadata(&path) {
        Ok(m) if m.is_file() => {}
        _ => return Skip(format!("{} is not a regular file", path.display())),
    }
    match (std::fs::canonicalize(&volume.path), std::fs::canonicalize(&path)) {
        (Ok(root), Ok(file)) if file.starts_with(&root) && file != root => {}
        _ => return Refuse(format!("{} is not inside {}; the recording was left on the recorder", path.display(), volume.path.display())),
    }
    // 6
    if !notkara_core::volumes::is_audio(&path) {
        return Skip(format!("{} is not an audio file", path.display()));
    }
    // 7
    if let Some(why) = changed_since_import(entry, &volume.path, &path) {
        return Refuse(why);
    }
    // 8
    let Some(copy) = entry.files.audio.as_ref().map(|rel| rel.split('/').fold(data_dir.to_path_buf(), |p, c| p.join(c))) else {
        return Refuse("the imported audio is not recorded; the recording was left on the recorder".into());
    };
    let copy_meta = match std::fs::metadata(&copy) {
        Ok(m) if m.is_file() && m.len() > 0 => m,
        _ => return Refuse(format!("the imported audio {} is missing or empty; the recording was left on the recorder", copy.display())),
    };
    let ext = |p: &Path| p.extension().map(|e| e.to_string_lossy().to_lowercase());
    let byte_copy = match entry.files.audio_format {
        Some(notkara_core::AudioFormat::Original) => true,
        Some(notkara_core::AudioFormat::Clean) => false,
        None => ext(&copy) == ext(&path), // entries from before `audio_format` existed
    };
    if byte_copy {
        if copy_meta.len() != source.size {
            return Refuse(format!("the imported copy {} differs in size; the recording was left on the recorder", copy.display()));
        }
        progress(0.0);
        match same_content(&path, &copy, source.size, progress, cancel) {
            Ok(true) => {}
            Ok(false) => return Refuse(format!("the imported copy {} differs from the recording; the recording was left on the recorder", copy.display())),
            Err(_) if notkara_core::cancelled(cancel) => return Skip("cancelled".into()),
            Err(e) => return Refuse(format!("cannot compare the recording with its copy: {e}; the recording was left on the recorder")),
        }
    } else {
        progress(0.0);
        if steps.duration_secs(&copy).is_none() {
            return Refuse(format!("the imported {} cannot be read as audio; the recording was left on the recorder", copy.display()));
        }
    }
    // 9
    if notkara_core::cancelled(cancel) {
        return Skip("cancelled".into());
    }
    if let Some(why) = changed_since_import(entry, &volume.path, &path) {
        return Refuse(why);
    }
    Remove(path)
}

/// Rule 7: `Some(reason)` when size or modification time differ from the ToC's `SourceRef`.
fn changed_since_import(entry: &Entry, root: &Path, path: &Path) -> Option<String> {
    match source_ref(&entry.source.volume, root, path) {
        Some(now) if now.size == entry.source.size && now.modified == entry.source.modified && now.path == entry.source.path => None,
        _ => Some(format!("{} changed on the recorder since it was imported; it was left there", path.display())),
    }
}

/// BLAKE3 of both files, streamed 1 MiB at a time; `Ok(true)` when equal.
fn same_content(a: &Path, b: &Path, size: u64, progress: Progress, cancel: &Cancel) -> std::io::Result<bool> {
    let mut fa = std::fs::File::open(a)?;
    let mut fb = std::fs::File::open(b)?;
    let (mut ha, mut hb) = (blake3::Hasher::new(), blake3::Hasher::new());
    let mut buf = vec![0u8; 1 << 20];
    let mut read_total: u64 = 0;
    for (file, hasher) in [(&mut fa, &mut ha), (&mut fb, &mut hb)] {
        loop {
            if notkara_core::cancelled(cancel) {
                return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "cancelled"));
            }
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            read_total += n as u64;
            progress((read_total as f64 / (2 * size.max(1)) as f64).min(0.99) as f32);
        }
    }
    Ok(ha.finalize() == hb.finalize())
}
