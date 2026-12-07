//! The window: a status line on top, the journal below; the settings sheet and the notes
//! viewer replace the journal when open (Cmd+, toggles the settings, Esc goes back).

use crate::demo::{self, Demo};
use crate::devshot::{DevShots, ShotView};
use crate::i18n::{self, Lang};
use crate::model::{self, NavKey, PendingOpens, Resolution, Screens, StatusLine, StatusModel, Want};
use crate::settings::{self, ModelState};
use crate::style;
use crate::tr;
use crate::viewer::{NoteView, ViewerAction};
use crossbeam_channel::Receiver;
use eframe::egui::{self, Align, Key, KeyboardShortcut, Layout, Modifiers, RichText, Sense};
use notkara_core::{Config, Entry, RecorderConfig, Toc, Volume};
use notkara_engine::{Command, Engine, Event};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// eframe storage key for the volumes the user chose to ignore.
const IGNORED_KEY: &str = "ignored_volumes";

/// Cmd+, on macOS, Ctrl+, elsewhere: open or close the settings.
const SETTINGS_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Comma);

/// Whether journal files exist, re-checked at most every two seconds (rows ask every frame).
#[derive(Default)]
struct FileCache(HashMap<PathBuf, (Instant, bool)>);

impl FileCache {
    const FRESH: Duration = Duration::from_secs(2);

    fn exists(&mut self, path: &Path) -> bool {
        let now = Instant::now();
        match self.0.get(path) {
            Some((at, exists)) if now.duration_since(*at) < Self::FRESH => *exists,
            _ => {
                let exists = path.is_file();
                self.0.insert(path.to_owned(), (now, exists));
                exists
            }
        }
    }

    /// Files may have appeared (an engine event): check again.
    fn forget(&mut self) {
        self.0.clear();
    }
}

/// The file of an entry that a click wants, relative to the data folder.
fn wanted_file(entry: &Entry, want: Want) -> Option<&String> {
    match want {
        Want::Notes => entry.files.markdown.as_ref(),
        Want::Pdf => entry.files.pdf.as_ref(),
    }
}

/// What a journal row was clicked for.
enum RowAction {
    Retry(String),
    Open(String, Want),
}

/// The real engine or the demo script; both take the same commands.
enum Backend {
    Engine(Engine),
    Demo(Demo),
    /// After `shutdown`: commands are dropped.
    Stopped,
}

impl Backend {
    fn send(&self, command: Command) {
        match self {
            Backend::Engine(e) => e.send(command),
            Backend::Demo(d) => d.send(command),
            Backend::Stopped => {}
        }
    }

    /// Cancel any job and wait for the engine to free its models (whisper/ggml must be gone
    /// before the process exits, or Metal aborts in its static destructors).
    fn shutdown(&mut self) {
        if let Backend::Engine(e) = std::mem::replace(self, Backend::Stopped) {
            e.shutdown();
        }
    }
}

pub struct NotkaraApp {
    /// The settings the engine reads.
    config: Arc<RwLock<Config>>,
    /// The copy the settings sheet edits; committed when it differs from `config`.
    draft: Config,
    backend: Backend,
    events: Receiver<Event>,
    status: StatusModel,
    toc: Toc,
    demo: bool,
    settings_open: bool,
    /// Volume names the user answered "Ignore" for.
    ignored: BTreeSet<String>,
    models: ModelState,
    /// A message that is not an engine event (e.g. settings not saved).
    notice: Option<String>,
    /// `NOTKARA_SCREENSHOT`: planned screenshots (development aid).
    shots: Option<DevShots>,
    /// The notes viewer, when open (it replaces the journal).
    viewer: Option<NoteView>,
    /// Notes or PDFs to open as soon as the engine has made them.
    pending: PendingOpens,
    files: FileCache,
}

impl NotkaraApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        style::setup(&cc.egui_ctx);
        let demo = demo::enabled();
        let mut config = notkara_core::load_config();
        if demo && config.recorder("INSTAMIC").is_none() {
            config.recorders.push(RecorderConfig { volume_name: "INSTAMIC".into(), enabled: true });
        }
        // Demo only: sample files go to a temporary folder, never the user's data folder.
        if demo {
            config.data_dir = Some(demo::prepare_folder());
        }
        // Demo only: try the other language without touching the saved settings.
        if demo && let Ok(lang) = std::env::var("NOTKARA_LANG") {
            config.ui.language = lang;
        }
        i18n::set_language(Lang::resolve(&config.ui.language));
        let shared = Arc::new(RwLock::new(config.clone()));
        let (backend, events, toc) = if demo {
            let ctx = cc.egui_ctx.clone();
            let entries = demo::sample_entries();
            let (d, rx) = Demo::start(shared.clone(), entries.clone(), move || ctx.request_repaint());
            (Backend::Demo(d), rx, Toc { entries, ..Toc::default() })
        } else {
            let (e, rx) = Engine::start(shared.clone(), true);
            (Backend::Engine(e), rx, load_toc(&config.data_dir()))
        };
        let ignored = cc.storage.and_then(|s| eframe::get_value(s, IGNORED_KEY)).unwrap_or_default();
        let models = ModelState::default();
        models.refresh(&config, cc.egui_ctx.clone());
        Self {
            config: shared,
            draft: config,
            backend,
            events,
            status: StatusModel::default(),
            toc,
            demo,
            settings_open: false,
            ignored,
            models,
            notice: None,
            shots: DevShots::from_env(),
            viewer: None,
            pending: PendingOpens::default(),
            files: FileCache::default(),
        }
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        let mut reload = false;
        let mut any = false;
        while let Ok(event) = self.events.try_recv() {
            log::debug!("event: {event:?}");
            any = true;
            reload |= self.status.apply(&event);
            if let Event::EntryUpdated(entry) = event {
                self.toc.upsert(entry);
            }
        }
        if reload {
            self.reload_toc();
            self.models.refresh(&self.draft, ctx.clone());
        }
        if any {
            self.files.forget();
            self.settle_pending();
            self.refresh_viewer();
        }
    }

    /// Open what became ready; forget what will not come.
    fn settle_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let data_dir = self.draft.data_dir();
        let idle = self.status.job.is_none();
        let files = &mut self.files;
        let done = self.pending.resolve(&self.toc.entries, idle, |entry, want| {
            wanted_file(entry, want).is_some_and(|rel| files.exists(&data_dir.join(rel)))
        });
        for r in done {
            match r {
                Resolution::Open { entry_id, want: Want::Notes } => self.open_notes(&entry_id),
                Resolution::Open { entry_id, want: Want::Pdf } => {
                    if let Some(rel) = self.entry(&entry_id).and_then(|e| e.files.pdf.clone()) {
                        reveal(&data_dir.join(rel), false);
                    }
                }
                Resolution::GaveUp { entry_id } => log::info!("{entry_id}: the notes could not be made"),
            }
        }
    }

    fn entry(&self, id: &str) -> Option<&Entry> {
        self.toc.entries.iter().find(|e| e.id == id)
    }

    /// The viewer's title, subtitle and file for an entry.
    fn note_of(&self, entry: &Entry) -> Option<(PathBuf, String, String)> {
        let rel = entry.files.markdown.as_ref()?;
        Some((self.draft.data_dir().join(rel), model::entry_title(entry).to_owned(), model::entry_subtitle(entry, model::today())))
    }

    /// Show an entry's notes in the viewer.
    fn open_notes(&mut self, entry_id: &str) {
        let Some((path, title, subtitle)) = self.entry(entry_id).and_then(|e| self.note_of(e)) else { return };
        self.viewer = Some(NoteView::open(entry_id, path, title, subtitle));
        self.settings_open = false;
    }

    /// The open note's entry changed (renamed after its title, rewritten): follow it.
    fn refresh_viewer(&mut self) {
        let Some(id) = self.viewer.as_ref().map(|v| v.entry_id.clone()) else { return };
        if let Some((path, title, subtitle)) = self.entry(&id).and_then(|e| self.note_of(e))
            && let Some(v) = &mut self.viewer
        {
            v.refresh(path, title, subtitle);
        }
    }

    /// A click on a row's notes or PDF icon: open the file, or have the engine make it first.
    fn open_or_make(&mut self, entry_id: &str, want: Want) {
        let data_dir = self.draft.data_dir();
        let Some(entry) = self.entry(entry_id).cloned() else { return };
        let exists = wanted_file(&entry, want).is_some_and(|rel| self.files.exists(&data_dir.join(rel)));
        if exists {
            match want {
                Want::Notes => self.open_notes(entry_id),
                Want::Pdf => {
                    if let Some(rel) = &entry.files.pdf {
                        reveal(&data_dir.join(rel), false);
                    }
                }
            }
            return;
        }
        if !self.pending.is_waiting(entry_id) {
            self.backend.send(Command::MakeNotes { entry_id: entry_id.to_owned() });
        }
        self.pending.request(&entry, want);
    }

    /// The longest note in the journal (for the viewer screenshot).
    fn longest_note(&self) -> Option<String> {
        let data_dir = self.draft.data_dir();
        self.toc
            .entries
            .iter()
            .filter_map(|e| {
                let len = std::fs::metadata(data_dir.join(e.files.markdown.as_ref()?)).ok()?.len();
                Some((len, e.id.clone()))
            })
            .max()
            .map(|(_, id)| id)
    }

    fn reload_toc(&mut self) {
        if !self.demo {
            self.toc = load_toc(&self.draft.data_dir());
        }
    }

    /// Store, save and announce the draft settings if they changed.
    fn commit_settings(&mut self, ctx: &egui::Context) {
        let old = match self.config.read() {
            Ok(c) => c.clone(),
            Err(_) => return,
        };
        if old == self.draft {
            return;
        }
        if let Ok(mut c) = self.config.write() {
            *c = self.draft.clone();
        }
        if !self.demo
            && let Err(e) = notkara_core::save_config(&self.draft)
        {
            log::error!("saving settings: {e:#}");
            self.notice = Some(tr!("settings.save_failed", error = e));
        }
        if old.ui.language != self.draft.ui.language {
            i18n::set_language(Lang::resolve(&self.draft.ui.language));
        }
        if old.data_dir() != self.draft.data_dir() {
            self.reload_toc();
            self.pending.clear();
            self.viewer = None;
        }
        if old.transcript != self.draft.transcript {
            self.models.refresh(&self.draft, ctx.clone());
        }
        self.backend.send(Command::ConfigChanged);
    }

    fn use_as_recorder(&mut self, volume: &Volume) {
        match self.draft.recorders.iter_mut().find(|r| r.volume_name == volume.name) {
            Some(r) => r.enabled = true,
            None => self.draft.recorders.push(RecorderConfig { volume_name: volume.name.clone(), enabled: true }),
        }
    }

    /// Cmd+, toggles the settings; Esc closes the settings, else the viewer.
    fn keys(&mut self, ctx: &egui::Context, popup_open: bool) {
        let toggle = ctx.input_mut(|i| i.consume_shortcut(&SETTINGS_SHORTCUT));
        let back = !popup_open && ctx.input(|i| i.key_pressed(Key::Escape));
        let mut screens = Screens { settings: self.settings_open, viewer: self.viewer.is_some() };
        if toggle {
            screens = screens.on_key(NavKey::ToggleSettings);
        }
        if back {
            screens = screens.on_key(NavKey::Back);
        }
        self.settings_open = screens.settings;
        if !screens.viewer {
            self.viewer = None;
        }
    }

    // -----------------------------------------------------------------------------------------
    // Status line

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let theme = ui.ctx().theme();
        let line = match &self.notice {
            Some(n) if self.status.job.is_none() => StatusLine::Error(n.clone()),
            _ => self.status.line(),
        };
        let dot = match &line {
            StatusLine::Waiting => ui.visuals().weak_text_color(),
            StatusLine::Connected { last: Some(l), pending: 0, .. } if l.failed > 0 => style::warning(theme),
            StatusLine::Connected { .. } => style::ok(theme),
            StatusLine::Working { .. } => style::accent(theme),
            StatusLine::Error(_) => style::warning(theme),
            StatusLine::Restored(_) => style::ok(theme),
        };
        egui::Sides::new().shrink_left().show(
            ui,
            |ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 16.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.0, dot);
                ui.add(egui::Label::new(RichText::new(line.text()).color(ui.visuals().strong_text_color())).truncate());
            },
            |ui| {
                let tip = format!("{} ({})", tr!("settings.open"), ui.ctx().format_shortcut(&SETTINGS_SHORTCUT));
                let gear = ui.add(egui::Button::new(RichText::new("⚙").size(16.0)).frame(false)).on_hover_text(tip);
                if gear.clicked() {
                    self.settings_open = !self.settings_open;
                }
                match &line {
                    StatusLine::Working { .. } => {
                        if ui.add(egui::Button::new("✖").small().frame(false)).on_hover_text(tr!("status.cancel")).clicked() {
                            self.backend.send(Command::Cancel);
                            self.pending.clear();
                        }
                    }
                    StatusLine::Connected { pending, .. } if *pending > 0 => {
                        if let Some(r) = self.status.current_recorder()
                            && ui.button(tr!("status.process")).clicked()
                        {
                            self.backend.send(Command::Process(r.volume.clone()));
                        }
                    }
                    StatusLine::Error(_)
                        if ui.add(egui::Button::new("✖").small().frame(false)).on_hover_text(tr!("status.dismiss")).clicked() =>
                    {
                        self.notice = None;
                        self.status.error = None;
                    }
                    _ => {}
                }
            },
        );
        if let Some(job) = &self.status.job {
            let overall = if job.total == 0 { 0.0 } else { (job.index as f32 + job.fraction) / job.total as f32 };
            ui.add(egui::ProgressBar::new(overall).desired_height(3.0).fill(style::accent(theme)).corner_radius(1));
        }

        // Volumes that are not recorders yet: ask once.
        let offers: Vec<Volume> = self
            .status
            .other_volumes()
            .filter(|v| !self.ignored.contains(&v.volume.name) && self.draft.recorder(&v.volume.name).is_none())
            .map(|v| v.volume.clone())
            .collect();
        for volume in offers {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr!("offer.question", name = volume.name)).color(ui.visuals().strong_text_color()));
                if ui.button(tr!("offer.use")).clicked() {
                    self.use_as_recorder(&volume);
                }
                if ui.button(tr!("offer.ignore")).clicked() {
                    self.ignored.insert(volume.name.clone());
                }
            });
        }
    }

    // -----------------------------------------------------------------------------------------
    // Journal

    fn journal(&mut self, ui: &mut egui::Ui) {
        if self.toc.entries.is_empty() {
            ui.add_space(ui.available_height() * 0.35);
            ui.vertical_centered(|ui| ui.label(RichText::new(tr!("journal.empty")).color(ui.visuals().weak_text_color())));
            return;
        }
        let data_dir = self.draft.data_dir();
        let today = model::today();
        let mut action = None;
        let (toc, files, pending) = (&self.toc, &mut self.files, &self.pending);
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            for day in model::group_by_day(&toc.entries) {
                ui.add_space(6.0);
                ui.label(RichText::new(model::day_label(day.date, today)).family(style::semibold()).size(11.0).color(ui.visuals().weak_text_color()));
                for entry in day.entries {
                    if let Some(a) = entry_row(ui, entry, &data_dir, files, pending.is_waiting(&entry.id)) {
                        action = Some(a);
                    }
                }
            }
            ui.add_space(8.0);
        });
        match action {
            Some(RowAction::Retry(entry_id)) => self.backend.send(Command::Redo { entry_id }),
            Some(RowAction::Open(entry_id, want)) => self.open_or_make(&entry_id, want),
            None => {}
        }
    }
}

/// One journal row. `waiting`: the user asked for notes or a PDF the engine is making.
fn entry_row(ui: &mut egui::Ui, entry: &Entry, data_dir: &Path, files: &mut FileCache, waiting: bool) -> Option<RowAction> {
    let mut action = None;
    let theme = ui.ctx().theme();
    let time = model::entry_time(entry).map(|t| t.format("%H:%M").to_string()).unwrap_or_default();
    egui::Sides::new().shrink_left().height(22.0).show(
        ui,
        |ui| {
            // A fixed-width cell keeps the times in one column (Inter's figures are proportional).
            let weak = ui.visuals().weak_text_color();
            ui.allocate_ui_with_layout(
                egui::vec2(36.0, 22.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(36.0);
                    ui.label(RichText::new(time).color(weak));
                },
            );
            ui.add(egui::Label::new(model::entry_title(entry)).truncate());
        },
        |ui| {
            // Right to left: folder, audio, notes, PDF.
            if icon_button(ui, "🗀", false).on_hover_text(tr!("journal.open_folder")).clicked() {
                let target = [&entry.files.pdf, &entry.files.audio, &entry.files.transcript]
                    .into_iter()
                    .flatten()
                    .next()
                    .map(|rel| data_dir.join(rel))
                    .unwrap_or_else(|| data_dir.join(&entry.folder));
                reveal(&target, true);
            }
            if let Some(rel) = &entry.files.audio
                && icon_button(ui, "🔊", false).on_hover_text(tr!("journal.open_audio")).clicked()
            {
                reveal(&data_dir.join(rel), false);
            }
            // Notes and PDF are always offered: a missing one is made on click (dimmed icon).
            for (want, icon, open_tip, make_tip) in [
                (Want::Notes, "📝", "journal.open_markdown", "journal.make_notes"),
                (Want::Pdf, "📄", "journal.open_pdf", "journal.make_pdf"),
            ] {
                let exists = wanted_file(entry, want).is_some_and(|rel| files.exists(&data_dir.join(rel)));
                let tip = tr!(if exists { open_tip } else { make_tip });
                if icon_button(ui, icon, !exists).on_hover_text(tip).clicked() {
                    action = Some(RowAction::Open(entry.id.clone(), want));
                }
            }
            if waiting {
                ui.add(egui::Spinner::new().size(12.0)).on_hover_text(tr!("journal.working"));
            } else if model::has_failure(entry) {
                if ui.small_button(tr!("journal.retry")).clicked() {
                    action = Some(RowAction::Retry(entry.id.clone()));
                }
                ui.label(RichText::new("⚠").color(style::warning(theme))).on_hover_text(model::failure_text(entry));
            } else if model::is_pending(entry) {
                ui.add(egui::Spinner::new().size(12.0)).on_hover_text(tr!("journal.working"));
            }
        },
    );
    action
}

/// A frameless icon; `dim` for an action that makes the file first.
fn icon_button(ui: &mut egui::Ui, icon: &str, dim: bool) -> egui::Response {
    let mut text = RichText::new(icon).size(14.0);
    if dim {
        text = text.color(ui.visuals().weak_text_color().gamma_multiply(0.7));
    }
    ui.add(egui::Button::new(text).frame(false))
}

/// Open a file with its app, or show it in the file manager.
pub(crate) fn reveal(path: &Path, in_folder: bool) {
    let result = if in_folder {
        if cfg!(target_os = "macos") && path.exists() {
            std::process::Command::new("open").arg("-R").arg(path).spawn().map(|_| ())
        } else {
            let dir = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
            open::that_detached(dir)
        }
    } else {
        open::that_detached(path)
    };
    if let Err(e) = result {
        log::warn!("could not open {}: {e}", path.display());
    }
}

fn load_toc(data_dir: &Path) -> Toc {
    Toc::load(data_dir).unwrap_or_else(|e| {
        log::error!("reading the journal in {}: {e:#}", data_dir.display());
        Toc::default()
    })
}

impl eframe::App for NotkaraApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_events(ctx);
        // macOS: leave through -[NSApplication terminate:] (see craft-quit), elsewhere close.
        if ctx.input(|i| i.viewport().close_requested()) {
            self.backend.shutdown();
        }
        if ctx.input(|i| i.viewport().close_requested()) && craft_quit::quit() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        if let Some(view) = self.shots.as_ref().and_then(DevShots::wants_view) {
            match view {
                ShotView::Journal => {
                    self.settings_open = false;
                    self.viewer = None;
                }
                ShotView::Settings => self.settings_open = true,
                ShotView::Viewer { at_end } => {
                    self.settings_open = false;
                    if self.viewer.is_none()
                        && let Some(id) = self.longest_note()
                    {
                        self.open_notes(&id);
                    }
                    if at_end && let Some(v) = &mut self.viewer {
                        v.scroll_to_end();
                    }
                }
            }
        }
        if let Some(shots) = &mut self.shots
            && shots.tick(ctx)
        {
            self.shots = None;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        let busy = self.status.job.is_some();
        ctx.request_repaint_after(Duration::from_millis(if busy { 100 } else { 250 }));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // A popup (combo box) open at the start of the frame takes Esc for itself.
        let popup_open = egui::Popup::is_any_open(&ctx);
        let panel_fill = ui.visuals().panel_fill;
        egui::Panel::top("status")
            .frame(egui::Frame::new().fill(panel_fill).inner_margin(egui::Margin { left: 10, right: 8, top: 8, bottom: 6 }))
            .show(ui, |ui| self.status_bar(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(panel_fill).inner_margin(egui::Margin { left: 10, right: 10, top: 2, bottom: 0 }))
            .show(ui, |ui| {
                if self.settings_open {
                    ui.with_layout(Layout::top_down(Align::Min), |ui| {
                        let close = settings::show(ui, &mut self.draft, &self.status, &self.models, self.demo);
                        if close {
                            self.settings_open = false;
                        }
                    });
                } else if let Some(viewer) = &mut self.viewer {
                    if viewer.show(ui) == Some(ViewerAction::Back) {
                        self.viewer = None;
                    }
                } else {
                    self.journal(ui);
                }
            });
        self.keys(&ctx, popup_open);
        self.commit_settings(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, IGNORED_KEY, &self.ignored);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.backend.shutdown();
    }
}
