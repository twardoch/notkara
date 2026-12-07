//! `notkara.json`: the table of contents in the root of the data folder.
//! One `Entry` per recording ever processed. Paths inside are relative to the data folder,
//! with `/` separators, so the folder can move between machines.

use chrono::{DateTime, Local, NaiveDateTime};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const TOC_FILE: &str = "notkara.json";
pub const TOC_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Toc {
    pub version: u32,
    pub entries: Vec<Entry>,
}

impl Default for Toc {
    fn default() -> Self {
        Self { version: TOC_VERSION, entries: Vec::new() }
    }
}

/// The recording on the recorder this entry came from. Identifies "already processed".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SourceRef {
    pub volume: String,
    /// Path on the volume, relative to its root, `/` separators.
    pub path: String,
    pub size: u64,
    /// Modification time, seconds since the Unix epoch.
    pub modified: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum StepStatus {
    /// Not requested by the settings at the time.
    #[default]
    Off,
    Pending,
    Done,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EntryFiles {
    /// Relative to the data folder, e.g. `2026-12-07-INSTAMIC/2026-12-07-team-sync.wav`.
    pub audio: Option<String>,
    /// How `audio` was made: `original` (byte copy of the recording) or `clean` (MP3 of the
    /// cleaned-up sound). `None` in entries written before this field existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_format: Option<crate::AudioFormat>,
    pub transcript: Option<String>,
    pub markdown: Option<String>,
    pub html: Option<String>,
    pub pdf: Option<String>,
    /// Absolute path of the shared copy, if shared.
    pub shared_pdf: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Entry {
    /// Stable id: `audio_basename` at first processing.
    pub id: String,
    pub source: SourceRef,
    pub recorded_at: Option<NaiveDateTime>,
    pub duration_secs: Option<f64>,
    /// Relative daily folder, e.g. `2026-12-07-INSTAMIC`.
    pub folder: String,
    /// Current basename of the files (changes once a title is known).
    pub basename: String,
    pub title: Option<String>,
    pub language: Option<String>,
    pub files: EntryFiles,
    pub audio: StepStatus,
    pub transcript: StepStatus,
    pub prettify: StepStatus,
    pub pdf: StepStatus,
    pub share: StepStatus,
    pub processed_at: Option<DateTime<Local>>,
    /// When the recording was deleted from the recorder (`AudioAction::remove_from_recorder`).
    pub removed_from_recorder_at: Option<DateTime<Local>>,
    /// Last error per failed step, human-readable.
    pub errors: Vec<String>,
}

impl Toc {
    pub fn path(data_dir: &Path) -> PathBuf {
        data_dir.join(TOC_FILE)
    }

    /// Load from the data folder; a missing file is an empty ToC. A damaged file (not JSON, or
    /// not shaped like a ToC) is moved aside to `notkara.json.damaged-YYYYMMDD-HHMMSS`, a
    /// warning logged, and an empty ToC returned. A file written by a newer version of the app
    /// (`version` > [`TOC_VERSION`]) is an error: it is left alone so it is never clobbered.
    pub fn load(data_dir: &Path) -> anyhow::Result<Toc> {
        let path = Self::path(data_dir);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Toc::default()),
            Err(e) => return Err(anyhow::anyhow!("could not read {}: {e}", path.display())),
        };
        let value: serde_json::Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(e) => return Self::set_aside(&path, &e.to_string()),
        };
        if let Some(v) = value.get("version").and_then(serde_json::Value::as_u64)
            && v > u64::from(TOC_VERSION)
        {
            anyhow::bail!(
                "{} was written by a newer Notkara (format {v}, this one knows {TOC_VERSION}); update the app",
                path.display()
            );
        }
        match serde_json::from_value::<Toc>(value) {
            Ok(mut toc) => {
                toc.sort();
                Ok(toc)
            }
            Err(e) => Self::set_aside(&path, &e.to_string()),
        }
    }

    /// Move a damaged ToC aside and start empty.
    fn set_aside(path: &Path, why: &str) -> anyhow::Result<Toc> {
        let stamp = Local::now().format("%Y%m%d-%H%M%S");
        let name = format!("{TOC_FILE}.damaged-{stamp}");
        let mut aside = path.with_file_name(&name);
        let mut n = 2;
        while aside.exists() {
            aside = path.with_file_name(format!("{name}-{n}"));
            n += 1;
        }
        std::fs::rename(path, &aside)
            .map_err(|e| anyhow::anyhow!("{} is damaged ({why}) and could not be moved aside: {e}", path.display()))?;
        log::warn!("{} is damaged ({why}); moved to {} and starting a new one", path.display(), aside.display());
        Ok(Toc::default())
    }

    /// Sort entries by `recorded_at` (unknown first), then by `id`.
    pub fn sort(&mut self) {
        self.entries.sort_by(|a, b| a.recorded_at.cmp(&b.recorded_at).then_with(|| a.id.cmp(&b.id)));
    }

    /// Atomic save (craft-atomic), pretty-printed, entries sorted by `recorded_at`. Creates the
    /// data folder if needed. Always writes the current [`TOC_VERSION`].
    pub fn save(&self, data_dir: &Path) -> anyhow::Result<()> {
        std::fs::create_dir_all(data_dir)
            .map_err(|e| anyhow::anyhow!("could not create {}: {e}", data_dir.display()))?;
        let mut toc = self.clone();
        toc.version = TOC_VERSION;
        toc.sort();
        let mut json = serde_json::to_vec_pretty(&toc)?;
        json.push(b'\n');
        let path = Self::path(data_dir);
        craft_atomic::atomic_write(&path, &json).map_err(|e| anyhow::anyhow!("could not save {}: {e}", path.display()))
    }

    /// The entry for a recording, if it was processed before.
    pub fn find_source(&self, source: &SourceRef) -> Option<&Entry> {
        self.entries.iter().find(|e| &e.source == source)
    }

    pub fn find(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Insert or replace (by `id`).
    pub fn upsert(&mut self, entry: Entry) {
        match self.entries.iter_mut().find(|e| e.id == entry.id) {
            Some(e) => *e = entry,
            None => self.entries.push(entry),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    fn entry(id: &str, h: u32) -> Entry {
        Entry {
            id: id.into(),
            source: SourceRef { volume: "INSTAMIC".into(), path: format!("{id}.wav"), size: 10, modified: 1 },
            recorded_at: NaiveDate::from_ymd_opt(2026, 12, 7).and_then(|d| d.and_hms_opt(h, 0, 0)),
            folder: "2026-12-07-INSTAMIC".into(),
            basename: id.into(),
            title: Some("Zażółć".into()),
            audio: StepStatus::Done,
            transcript: StepStatus::Failed,
            errors: vec!["boom".into()],
            ..Default::default()
        }
    }

    #[test]
    fn missing_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Toc::load(dir.path()).unwrap(), Toc::default());
    }

    #[test]
    fn roundtrip_sorted() {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("nested/data");
        let mut toc = Toc::default();
        toc.upsert(entry("b", 12));
        toc.upsert(entry("a", 9));
        toc.upsert(Entry { id: "z".into(), ..Default::default() });
        toc.save(&data).unwrap();
        let text = std::fs::read_to_string(Toc::path(&data)).unwrap();
        assert!(text.contains("\n  \"entries\""), "pretty-printed");
        let loaded = Toc::load(&data).unwrap();
        let ids: Vec<_> = loaded.entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["z", "a", "b"]);
        assert_eq!(loaded.find("a"), toc.find("a"));
        assert_eq!(loaded.find_source(&entry("b", 12).source).map(|e| e.id.as_str()), Some("b"));
    }

    #[test]
    fn damaged_is_moved_aside() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(Toc::path(dir.path()), "{ not json").unwrap();
        assert_eq!(Toc::load(dir.path()).unwrap(), Toc::default());
        assert!(!Toc::path(dir.path()).exists());
        let aside: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(aside.len(), 1);
        assert!(aside[0].starts_with("notkara.json.damaged-"), "{aside:?}");

        // Valid JSON of the wrong shape counts as damaged too; a second one gets its own name.
        std::fs::write(Toc::path(dir.path()), r#"{"entries": 5}"#).unwrap();
        assert_eq!(Toc::load(dir.path()).unwrap(), Toc::default());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn newer_version_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let text = r#"{"version": 99, "entries": []}"#;
        std::fs::write(Toc::path(dir.path()), text).unwrap();
        assert!(Toc::load(dir.path()).is_err());
        assert_eq!(std::fs::read_to_string(Toc::path(dir.path())).unwrap(), text);
    }
}
