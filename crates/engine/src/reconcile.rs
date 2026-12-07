//! The startup check (`Command::Reconcile`): compare `notkara.json` with the files in the data
//! folder and with the mounted recorders. Only `stat`s and folder listings unless something is
//! missing (orphan audio is probed for its duration). `plan` decides; the worker applies the
//! plan (saves the ToC once) and then runs the `Pending` steps of `report.regenerate`.
//!
//! Rules, per ToC entry:
//! * Each recorded file (audio, transcript, markdown, html, pdf) that no longer exists is
//!   forgotten (its field cleared); a step `Done` without a file counts as missing too.
//!   `shared_pdf` is forgotten when it is gone but its folder exists (an unmounted share drive
//!   changes nothing); a shared copy is never re-shared.
//! * No local file left AND the source is not on a mounted volume (same name, same size)
//!   → the entry is pruned. Entries with any local file stay.
//! * Missing files are re-created only if their step is on in the settings, in order:
//!   - audio: if audio import is on and the source is on a mounted volume → `Pending`
//!     (re-import), else `Off`;
//!   - transcript (.txt): if transcription is on and there is audio (the local copy, a pending
//!     re-import or the source) → `Pending`, else `Off`;
//!   - prettify (.md): if transcription and prettify are on and there is (or will be) a
//!     transcript → `Pending`, else `Off`;
//!   - PDF notes (.html/.pdf): if PDF is on and there are (or will be) notes or a transcript →
//!     `Pending` (only the missing one of the two is written), else a missing .pdf → `Off`.
//!
//!   A .txt is re-made without touching an existing .md (and so on). Names never change:
//!   re-created files keep the entry's basename and title.
//! * Orphans: audio files directly inside daily folders (`YYYY-MM-DD-*` folders of the data
//!   folder) that no entry references are adopted as entries — id and basename from the file
//!   name, volume from the folder name, recording time from a `YYYY-MM-DD-HHMMSS` name, else
//!   the audio's own recording time, else its mtime. Unreferenced `.txt/.md/.html/.pdf` with the
//!   same basename are attached; the steps the settings enable and that are missing become
//!   `Pending` (like a new recording, so prettify may rename them by title). If a mounted
//!   enabled recorder of that name holds a recording of the same size and mtime that is not in
//!   the ToC, it becomes the entry's source (so it is not imported twice). An audio file whose
//!   basename belongs to an entry without audio is given back to that entry instead. Nothing
//!   outside daily folders is adopted.

use crate::pipeline::{locate_source, plan as plan_steps};
use crate::steps::Steps;
use crate::worker::source_ref;
use chrono::{DateTime, Local, NaiveDate, NaiveDateTime};
use notkara_core::{Config, Entry, SourceRef, StepStatus, Toc};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// What a reconcile found (and, for `notkara_engine::check`, would do).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReconcileReport {
    /// Files listed in notkara.json that are gone (relative to the data folder; a shared PDF
    /// absolute).
    pub missing: Vec<String>,
    /// Entries with files to re-create (ids), adopted ones included.
    pub regenerate: Vec<String>,
    /// Entries removed from notkara.json (ids).
    pub pruned: Vec<String>,
    /// Audio files adopted as new entries (relative to the data folder).
    pub adopted: Vec<String>,
}

impl ReconcileReport {
    pub fn is_empty(&self) -> bool {
        self.missing.is_empty() && self.regenerate.is_empty() && self.pruned.is_empty() && self.adopted.is_empty()
    }
}

pub(crate) struct Plan {
    pub report: ReconcileReport,
    /// Entries whose record changed, as they should be stored.
    pub changed: Vec<Entry>,
    /// New entries for orphan audio files.
    pub adopted: Vec<Entry>,
}

fn abs(data_dir: &Path, rel: &str) -> PathBuf {
    rel.split('/').fold(data_dir.to_path_buf(), |p, c| p.join(c))
}

pub(crate) fn plan(toc: &Toc, data_dir: &Path, cfg: &Config, steps: &dyn Steps) -> Plan {
    use StepStatus::*;
    let mut report = ReconcileReport::default();
    let mut changed: Vec<Entry> = Vec::new();
    let mut kept: Vec<Entry> = Vec::new();
    if !data_dir.is_dir() {
        return Plan { report, changed, adopted: Vec::new() };
    }
    let t = &cfg.transcript;
    for entry in &toc.entries {
        let mut e = entry.clone();
        let lost = |slot: &mut Option<String>, status_done: bool, report: &mut ReconcileReport| -> bool {
            match slot {
                Some(rel) if !abs(data_dir, rel).is_file() => {
                    report.missing.push(rel.clone());
                    *slot = None;
                    true
                }
                None => status_done,
                _ => false,
            }
        };
        let audio_lost = lost(&mut e.files.audio, e.audio == Done, &mut report);
        let txt_lost = lost(&mut e.files.transcript, e.transcript == Done, &mut report);
        let md_lost = lost(&mut e.files.markdown, e.prettify == Done, &mut report);
        let html_lost = lost(&mut e.files.html, e.pdf == Done, &mut report);
        let pdf_lost = lost(&mut e.files.pdf, e.pdf == Done, &mut report);
        if let Some(shared) = &e.files.shared_pdf {
            let p = Path::new(shared);
            if !p.is_file() && p.parent().is_some_and(Path::is_dir) {
                report.missing.push(shared.clone());
                e.files.shared_pdf = None;
            }
        }
        let f = &e.files;
        let has_local = [&f.audio, &f.transcript, &f.markdown, &f.html, &f.pdf].iter().any(|s| s.is_some());
        let source = locate_source(steps, &e.source);
        if !has_local && source.is_none() {
            report.pruned.push(e.id.clone());
            continue;
        }
        if audio_lost {
            e.audio = if cfg.audio.enabled && source.is_some() { Pending } else { Off };
        }
        let audio_avail = e.files.audio.is_some() || e.audio == Pending || source.is_some();
        if txt_lost {
            e.transcript = if t.enabled && audio_avail { Pending } else { Off };
        }
        let txt_avail = e.files.transcript.is_some() || e.transcript == Pending;
        if md_lost {
            e.prettify = if t.enabled && t.prettify && txt_avail { Pending } else { Off };
        }
        let notes_avail = (e.prettify == Done && e.files.markdown.is_some()) || e.prettify == Pending || txt_avail;
        if html_lost || pdf_lost {
            if cfg.pdf.enabled && notes_avail {
                e.pdf = Pending;
            } else if pdf_lost {
                e.pdf = Off;
            }
        }
        let wants_work = [audio_lost, txt_lost, md_lost, html_lost || pdf_lost]
            .into_iter()
            .zip([e.audio, e.transcript, e.prettify, e.pdf])
            .any(|(l, s)| l && s == Pending);
        if wants_work {
            report.regenerate.push(e.id.clone());
        }
        if &e != entry {
            changed.push(e.clone());
        }
        kept.push(e);
    }
    let adopted = adopt_orphans(data_dir, cfg, steps, toc, &mut kept, &mut changed, &mut report);
    Plan { report, changed, adopted }
}

/// `YYYY-MM-DD-` + something: a daily folder name. Returns the volume part.
fn daily_volume(name: &str) -> Option<&str> {
    let (date, volume) = (name.get(..10)?, name.get(11..)?);
    (name.as_bytes().get(10) == Some(&b'-') && !volume.is_empty() && NaiveDate::parse_from_str(date, "%Y-%m-%d").is_ok()).then_some(volume)
}

fn adopt_orphans(
    data_dir: &Path,
    cfg: &Config,
    steps: &dyn Steps,
    toc: &Toc,
    kept: &mut [Entry],
    changed: &mut Vec<Entry>,
    report: &mut ReconcileReport,
) -> Vec<Entry> {
    use StepStatus::*;
    let mut adopted: Vec<Entry> = Vec::new();
    let Ok(read) = std::fs::read_dir(data_dir) else { return adopted };
    let mut folders: Vec<(String, PathBuf)> = read
        .flatten()
        .filter(|d| d.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|d| Some((d.file_name().to_str()?.to_string(), d.path())))
        .filter(|(n, _)| daily_volume(n).is_some())
        .collect();
    folders.sort();
    // Every file any entry (kept or not) refers to.
    let referenced: HashSet<String> = toc
        .entries
        .iter()
        .chain(kept.iter())
        .flat_map(|e| [&e.files.audio, &e.files.transcript, &e.files.markdown, &e.files.html, &e.files.pdf])
        .flatten()
        .cloned()
        .collect();
    let mut recorder_files: BTreeMap<String, Vec<(PathBuf, SourceRef)>> = BTreeMap::new();
    for (folder, dir) in folders {
        let volume = daily_volume(&folder).unwrap_or_default().to_string();
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        let mut files: Vec<(String, PathBuf)> = read
            .flatten()
            .filter(|d| d.file_type().is_ok_and(|t| t.is_file()))
            .filter_map(|d| Some((d.file_name().to_str()?.to_string(), d.path())))
            .filter(|(n, p)| !n.starts_with('.') && notkara_core::volumes::is_audio(p))
            .collect();
        files.sort();
        for (name, path) in files {
            let rel = format!("{folder}/{name}");
            let Ok(meta) = std::fs::metadata(&path) else { continue };
            if referenced.contains(&rel) || meta.len() == 0 || adopted.iter().any(|a| a.files.audio.as_ref() == Some(&rel)) {
                continue;
            }
            let stem = Path::new(&name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            // An entry with this basename and no audio: give the audio back to it.
            if let Some(owner) = kept.iter_mut().find(|e| e.folder == folder && e.basename == stem) {
                if owner.files.audio.is_none() {
                    owner.files.audio = Some(rel.clone());
                    owner.audio = Done;
                    match changed.iter_mut().find(|c| c.id == owner.id) {
                        Some(c) => *c = owner.clone(),
                        None => changed.push(owner.clone()),
                    }
                } else {
                    log::info!("not adopting {rel}: {} already has audio", owner.id);
                }
                continue;
            }
            if adopted.iter().any(|a| a.folder == folder && a.basename == stem) {
                continue;
            }
            let mtime = meta.modified().ok().map(|t| DateTime::<Local>::from(t).naive_local());
            let recorded_at: Option<NaiveDateTime> = stem
                .get(..17)
                .and_then(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%d-%H%M%S").ok())
                .or_else(|| steps.recording_time(&path))
                .or(mtime);
            let taken = |id: &str| toc.entries.iter().chain(kept.iter()).chain(adopted.iter()).any(|e| e.id == id);
            let id = if taken(&stem) { (2..).map(|n| format!("{stem}-{n}")).find(|c| !taken(c)).unwrap_or_default() } else { stem.clone() };
            let fallback = source_ref(&volume, Path::new(""), &path).map(|s| SourceRef { volume: volume.clone(), path: String::new(), ..s });
            let source = matching_recording(cfg, steps, toc, &volume, &meta, &mut recorder_files, &adopted)
                .or(fallback)
                .unwrap_or_else(|| SourceRef { volume: volume.clone(), ..Default::default() });
            let mut e = Entry {
                id,
                source,
                recorded_at,
                duration_secs: steps.duration_secs(&path),
                folder: folder.clone(),
                basename: stem.clone(),
                processed_at: Some(Local::now()),
                audio: Done,
                ..Default::default()
            };
            e.files.audio = Some(rel.clone());
            for ext in ["txt", "md", "html", "pdf"] {
                let sib = format!("{folder}/{stem}.{ext}");
                if referenced.contains(&sib) || !dir.join(format!("{stem}.{ext}")).is_file() {
                    continue;
                }
                match ext {
                    "txt" => (e.files.transcript, e.transcript) = (Some(sib), Done),
                    "md" => {
                        e.title = std::fs::read_to_string(dir.join(format!("{stem}.md")))
                            .ok()
                            .and_then(|md| md.lines().find_map(|l| l.strip_prefix("# ").map(|t| t.trim().to_string())))
                            .filter(|t| !t.is_empty());
                        (e.files.markdown, e.prettify) = (Some(sib), Done);
                    }
                    "html" => e.files.html = Some(sib),
                    _ => (e.files.pdf, e.pdf) = (Some(sib), Done),
                }
            }
            if e.files.html.is_some() && e.pdf != Done {
                e.files.html = None;
            }
            plan_steps(&mut e, cfg);
            report.adopted.push(rel);
            if [e.transcript, e.prettify, e.pdf, e.share].contains(&Pending) {
                report.regenerate.push(e.id.clone());
            }
            adopted.push(e);
        }
    }
    adopted
}

/// A recording on a mounted, enabled recorder named `volume` with the same size and mtime as the
/// orphan copy (an original-format copy keeps both), not yet in the ToC.
fn matching_recording(
    cfg: &Config,
    steps: &dyn Steps,
    toc: &Toc,
    volume: &str,
    meta: &std::fs::Metadata,
    cache: &mut BTreeMap<String, Vec<(PathBuf, SourceRef)>>,
    adopted: &[Entry],
) -> Option<SourceRef> {
    if !cfg.recorder(volume).is_some_and(|r| r.enabled) {
        return None;
    }
    let list = cache.entry(volume.to_string()).or_insert_with(|| {
        let Some(v) = steps.list_volumes().into_iter().find(|v| v.name == volume) else { return Vec::new() };
        steps
            .scan_recordings(&v)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|p| Some((p.clone(), source_ref(volume, &v.path, &p)?)))
            .collect()
    });
    let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs() as i64;
    list.iter()
        .map(|(_, s)| s)
        .find(|s| s.size == meta.len() && s.modified == modified && toc.find_source(s).is_none() && !adopted.iter().any(|a| &a.source == *s))
        .cloned()
}
