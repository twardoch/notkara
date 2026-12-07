//! The view model: what the window shows, derived from engine [`Event`]s and the journal
//! entries. Pure logic without egui, so it is unit-tested.

use crate::tr;
use chrono::{Datelike, Local, NaiveDate, NaiveDateTime, NaiveTime};
use notkara_core::{Entry, StepStatus, Volume};
use notkara_engine::{Event, Stage};
use std::collections::BTreeMap;

/// A mounted volume as the engine reported it.
#[derive(Debug, Clone, PartialEq)]
pub struct MountedVolume {
    pub volume: Volume,
    pub is_recorder: bool,
    /// Recordings not processed yet (from `Event::Pending`).
    pub pending: usize,
}

/// The job in progress.
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub volume: Volume,
    pub total: usize,
    /// 0-based index of the recording being worked on.
    pub index: usize,
    pub file: String,
    pub stage: Option<Stage>,
    pub fraction: f32,
}

/// The outcome of the last job.
#[derive(Debug, Clone, PartialEq)]
pub struct JobResult {
    pub volume: Volume,
    pub done: usize,
    pub failed: usize,
    pub cancelled: bool,
}

/// What the status line says.
#[derive(Debug, Clone, PartialEq)]
pub enum StatusLine {
    Waiting,
    /// A recorder is connected. `last` is the outcome of its last job, if any.
    Connected { name: String, pending: usize, last: Option<JobResult> },
    Working { index: usize, total: usize, stage: Option<Stage>, fraction: f32 },
    Error(String),
}

/// State fed by engine events.
#[derive(Debug, Default)]
pub struct StatusModel {
    pub volumes: Vec<MountedVolume>,
    pub job: Option<Job>,
    pub last_result: Option<JobResult>,
    /// The last error outside a single entry, until dismissed or a new job starts.
    pub error: Option<String>,
}

impl StatusModel {
    /// Update from one engine event. Returns true when the journal should be re-read
    /// from `notkara.json` (a job ended).
    pub fn apply(&mut self, event: &Event) -> bool {
        match event {
            Event::VolumeMounted { volume, is_recorder } => {
                match self.volumes.iter_mut().find(|v| v.volume == *volume) {
                    Some(v) => v.is_recorder = *is_recorder,
                    None => self.volumes.push(MountedVolume { volume: volume.clone(), is_recorder: *is_recorder, pending: 0 }),
                }
            }
            Event::VolumeUnmounted { volume } => {
                self.volumes.retain(|v| v.volume != *volume);
                if self.last_result.as_ref().is_some_and(|r| r.volume == *volume) {
                    self.last_result = None;
                }
            }
            Event::Pending { volume, count } => match self.volumes.iter_mut().find(|v| v.volume == *volume) {
                Some(v) => v.pending = *count,
                None => self.volumes.push(MountedVolume { volume: volume.clone(), is_recorder: true, pending: *count }),
            },
            Event::JobStarted { volume, total } => {
                self.error = None;
                self.job = Some(Job { volume: volume.clone(), total: *total, index: 0, file: String::new(), stage: None, fraction: 0.0 });
            }
            Event::Progress { volume, index, total, file, stage, fraction } => {
                self.job = Some(Job {
                    volume: volume.clone(),
                    total: *total,
                    index: *index,
                    file: file.clone(),
                    stage: Some(*stage),
                    fraction: fraction.clamp(0.0, 1.0),
                });
            }
            Event::EntryUpdated(_) => {}
            Event::JobFinished { volume, done, failed, cancelled } => {
                self.job = None;
                self.last_result = Some(JobResult { volume: volume.clone(), done: *done, failed: *failed, cancelled: *cancelled });
                return true;
            }
            Event::Error(message) => self.error = Some(message.clone()),
        }
        false
    }

    /// The recorder the status line talks about: one with new recordings first.
    pub fn current_recorder(&self) -> Option<&MountedVolume> {
        let mut recorders = self.volumes.iter().filter(|v| v.is_recorder);
        let first = recorders.clone().next();
        recorders.find(|v| v.pending > 0).or(first)
    }

    /// Mounted volumes that are not recorders (candidates to offer).
    pub fn other_volumes(&self) -> impl Iterator<Item = &MountedVolume> {
        self.volumes.iter().filter(|v| !v.is_recorder)
    }

    pub fn line(&self) -> StatusLine {
        if let Some(job) = &self.job {
            return StatusLine::Working { index: job.index, total: job.total, stage: job.stage, fraction: job.fraction };
        }
        if let Some(e) = &self.error {
            return StatusLine::Error(e.clone());
        }
        match self.current_recorder() {
            Some(r) => StatusLine::Connected {
                name: r.volume.name.clone(),
                pending: r.pending,
                last: self.last_result.clone().filter(|l| l.volume == r.volume),
            },
            None => StatusLine::Waiting,
        }
    }
}

impl StatusLine {
    /// The status text in the current UI language.
    pub fn text(&self) -> String {
        match self {
            StatusLine::Waiting => tr!("status.waiting"),
            StatusLine::Connected { name, pending, last } => {
                let head = tr!("status.connected", name = name);
                let tail = if *pending > 0 {
                    tr!("status.pending", count = pending)
                } else if let Some(l) = last.as_ref().filter(|l| l.failed > 0) {
                    tr!("status.failed", count = l.failed)
                } else {
                    tr!("status.up_to_date")
                };
                format!("{head} · {tail}")
            }
            StatusLine::Working { index, total, stage, fraction } => {
                let mut s = tr!("status.working", index = index + 1, total = total);
                if let Some(stage) = stage {
                    s.push_str(" · ");
                    s.push_str(&stage_text(*stage));
                    if *fraction > 0.0 && *fraction < 1.0 {
                        s.push_str(&format!(" {}%", (fraction * 100.0).round() as u32));
                    }
                }
                s
            }
            StatusLine::Error(e) => e.clone(),
        }
    }
}

/// "Transcribing…" etc.
pub fn stage_text(stage: Stage) -> String {
    let key = match stage {
        Stage::Copying => "stage.copying",
        Stage::Converting => "stage.converting",
        Stage::Decoding => "stage.decoding",
        Stage::DownloadingAsrModel => "stage.downloading_asr",
        Stage::Transcribing => "stage.transcribing",
        Stage::DownloadingLlm => "stage.downloading_llm",
        Stage::Prettifying => "stage.prettifying",
        Stage::Typesetting => "stage.typesetting",
        Stage::Sharing => "stage.sharing",
    };
    tr!(key)
}

// ---------------------------------------------------------------------------------------------
// The journal

/// When a recording was made, as best we know: `recorded_at`, else the date and time in its
/// id (`YYYY-MM-DD-HHMMSS-…`), else when it was processed.
pub fn entry_time(entry: &Entry) -> Option<NaiveDateTime> {
    entry
        .recorded_at
        .or_else(|| parse_id_time(&entry.id))
        .or_else(|| entry.processed_at.map(|t| t.naive_local()))
}

/// The `YYYY-MM-DD[-HHMMSS]` prefix of a basename.
fn parse_id_time(id: &str) -> Option<NaiveDateTime> {
    let date = NaiveDate::parse_from_str(id.get(..10)?, "%Y-%m-%d").ok()?;
    let time = id.get(11..17).and_then(|t| NaiveTime::parse_from_str(t, "%H%M%S").ok()).unwrap_or(NaiveTime::MIN);
    Some(date.and_time(time))
}

/// One day of the journal, newest entry first.
#[derive(Debug, Clone, PartialEq)]
pub struct Day<'a> {
    /// `None` collects entries without any date.
    pub date: Option<NaiveDate>,
    pub entries: Vec<&'a Entry>,
}

/// Group entries by day, newest day first and newest entry first within a day.
pub fn group_by_day(entries: &[Entry]) -> Vec<Day<'_>> {
    let mut days: BTreeMap<Option<NaiveDate>, Vec<&Entry>> = BTreeMap::new();
    for e in entries {
        days.entry(entry_time(e).map(|t| t.date())).or_default().push(e);
    }
    let mut out: Vec<Day<'_>> = days
        .into_iter()
        .rev() // Some(newest) … Some(oldest), None last (None < Some).
        .map(|(date, mut entries)| {
            entries.sort_by(|a, b| entry_time(b).cmp(&entry_time(a)).then_with(|| b.id.cmp(&a.id)));
            Day { date, entries }
        })
        .collect();
    // BTreeMap orders None first, so after `rev` it is last already; keep it explicit.
    out.sort_by_key(|d| d.date.is_none());
    out
}

/// The day heading: "Today", "Yesterday", or "Monday, 7 December" (with the year when it is
/// not this year).
pub fn day_label(date: Option<NaiveDate>, today: NaiveDate) -> String {
    let Some(date) = date else { return tr!("day.undated") };
    if date == today {
        return tr!("day.today");
    }
    if Some(date) == today.pred_opt() {
        return tr!("day.yesterday");
    }
    let weekday = tr!(&format!("weekday.{}", date.weekday().num_days_from_monday() + 1));
    let month = tr!(&format!("month.{}", date.month()));
    if date.year() == today.year() {
        tr!("day.format", weekday = weekday, day = date.day(), month = month)
    } else {
        tr!("day.format_year", weekday = weekday, day = date.day(), month = month, year = date.year())
    }
}

/// Today's local date.
pub fn today() -> NaiveDate {
    Local::now().date_naive()
}

/// The row text of an entry: its title, else its basename.
pub fn entry_title(entry: &Entry) -> &str {
    entry.title.as_deref().filter(|t| !t.trim().is_empty()).unwrap_or(if entry.basename.is_empty() { &entry.id } else { &entry.basename })
}

/// The steps of an entry with their status, for the failure tooltip.
pub fn steps(entry: &Entry) -> [(&'static str, StepStatus); 5] {
    [
        ("step.audio", entry.audio),
        ("step.transcript", entry.transcript),
        ("step.prettify", entry.prettify),
        ("step.pdf", entry.pdf),
        ("step.share", entry.share),
    ]
}

/// True when any step failed.
pub fn has_failure(entry: &Entry) -> bool {
    steps(entry).iter().any(|(_, s)| *s == StepStatus::Failed)
}

/// True when any step still waits to run.
pub fn is_pending(entry: &Entry) -> bool {
    steps(entry).iter().any(|(_, s)| *s == StepStatus::Pending)
}

/// The failure tooltip: the failed steps and the recorded errors.
pub fn failure_text(entry: &Entry) -> String {
    let failed: Vec<String> = steps(entry).iter().filter(|(_, s)| *s == StepStatus::Failed).map(|(k, _)| tr!(k)).collect();
    let mut s = tr!("journal.failed", steps = failed.join(", "));
    for e in &entry.errors {
        s.push('\n');
        s.push_str(e);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::{Lang, set_language};
    use std::path::PathBuf;

    fn vol(name: &str) -> Volume {
        Volume { name: name.into(), path: PathBuf::from(format!("/Volumes/{name}")) }
    }

    fn entry(id: &str, at: Option<&str>) -> Entry {
        Entry {
            id: id.into(),
            basename: id.into(),
            recorded_at: at.map(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap()),
            ..Default::default()
        }
    }

    /// The tests set the language and read text, so they share one lock.
    fn english() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_language(Lang::En);
        g
    }

    #[test]
    fn groups_newest_first() {
        let entries = vec![
            entry("a", Some("2026-12-06 09:00")),
            entry("b", Some("2026-12-07 08:00")),
            entry("c", Some("2026-12-07 15:30")),
            entry("2026-12-05-101500-INSTAMIC", None),
            entry("zzz", None),
        ];
        let days = group_by_day(&entries);
        let dates: Vec<_> = days.iter().map(|d| d.date.map(|d| d.to_string())).collect();
        assert_eq!(
            dates,
            vec![Some("2026-12-07".into()), Some("2026-12-06".into()), Some("2026-12-05".into()), None]
        );
        let first: Vec<_> = days[0].entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(first, ["c", "b"]);
        assert_eq!(days[3].entries[0].id, "zzz");
    }

    #[test]
    fn id_times() {
        let t = parse_id_time("2026-12-05-101500-INSTAMIC").unwrap();
        assert_eq!(t.to_string(), "2026-12-05 10:15:00");
        let t = parse_id_time("2026-12-05-team-sync").unwrap();
        assert_eq!(t.to_string(), "2026-12-05 00:00:00");
        assert!(parse_id_time("BLIK_005").is_none());
    }

    #[test]
    fn day_labels() {
        let _g = english();
        let today = NaiveDate::from_ymd_opt(2026, 12, 7).unwrap();
        assert_eq!(day_label(Some(today), today), "Today");
        assert_eq!(day_label(today.pred_opt(), today), "Yesterday");
        assert_eq!(day_label(NaiveDate::from_ymd_opt(2026, 12, 3), today), "Thursday, 3 December");
        assert_eq!(day_label(NaiveDate::from_ymd_opt(2025, 1, 1), today), "Wednesday, 1 January 2025");
        set_language(Lang::Pl);
        assert_eq!(day_label(NaiveDate::from_ymd_opt(2026, 12, 3), today), "czwartek, 3 grudnia");
        set_language(Lang::En);
    }

    #[test]
    fn status_line_follows_events() {
        let _g = english();
        let mut m = StatusModel::default();
        assert_eq!(m.line().text(), "Waiting for a recorder");

        m.apply(&Event::VolumeMounted { volume: vol("BACKUP"), is_recorder: false });
        assert_eq!(m.line(), StatusLine::Waiting);
        assert_eq!(m.other_volumes().count(), 1);

        m.apply(&Event::VolumeMounted { volume: vol("INSTAMIC"), is_recorder: true });
        m.apply(&Event::Pending { volume: vol("INSTAMIC"), count: 3 });
        assert_eq!(m.line().text(), "INSTAMIC connected · 3 new recordings");

        m.apply(&Event::JobStarted { volume: vol("INSTAMIC"), total: 3 });
        assert_eq!(m.line().text(), "Working on 1 of 3");
        m.apply(&Event::Progress {
            volume: vol("INSTAMIC"),
            index: 1,
            total: 3,
            file: "BLIK_006.WAV".into(),
            stage: Stage::Transcribing,
            fraction: 0.45,
        });
        assert_eq!(m.line().text(), "Working on 2 of 3 · Transcribing… 45%");

        let reload = m.apply(&Event::JobFinished { volume: vol("INSTAMIC"), done: 2, failed: 1, cancelled: false });
        assert!(reload);
        m.apply(&Event::Pending { volume: vol("INSTAMIC"), count: 0 });
        assert_eq!(m.line().text(), "INSTAMIC connected · 1 failed");

        m.apply(&Event::Error("Data folder is not writable".into()));
        assert_eq!(m.line().text(), "Data folder is not writable");
        m.error = None;

        m.apply(&Event::VolumeUnmounted { volume: vol("INSTAMIC") });
        assert_eq!(m.line(), StatusLine::Waiting);
    }

    #[test]
    fn prefers_the_recorder_with_new_recordings() {
        let mut m = StatusModel::default();
        m.apply(&Event::VolumeMounted { volume: vol("A"), is_recorder: true });
        m.apply(&Event::VolumeMounted { volume: vol("B"), is_recorder: true });
        m.apply(&Event::Pending { volume: vol("B"), count: 2 });
        assert_eq!(m.current_recorder().map(|v| v.volume.name.as_str()), Some("B"));
    }

    #[test]
    fn failures() {
        let _g = english();
        let mut e = entry("x", None);
        assert!(!has_failure(&e));
        e.transcript = StepStatus::Failed;
        e.errors = vec!["model download failed".into()];
        assert!(has_failure(&e));
        assert_eq!(failure_text(&e), "Failed: transcript\nmodel download failed");
        assert_eq!(entry_title(&e), "x");
        e.title = Some("Team sync".into());
        assert_eq!(entry_title(&e), "Team sync");
    }
}
