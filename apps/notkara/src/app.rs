//! The window: a status line on top, the journal below, settings as a sheet over the journal.

use crate::demo::{self, Demo};
use crate::devshot::DevShots;
use crate::i18n::{self, Lang};
use crate::model::{self, StatusLine, StatusModel};
use crate::settings::{self, ModelState};
use crate::style;
use crate::tr;
use crossbeam_channel::Receiver;
use eframe::egui::{self, Align, Layout, RichText, Sense};
use notkara_core::{Config, Entry, RecorderConfig, Toc, Volume};
use notkara_engine::{Command, Engine, Event};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// eframe storage key for the volumes the user chose to ignore.
const IGNORED_KEY: &str = "ignored_volumes";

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
}

impl NotkaraApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        style::setup(&cc.egui_ctx);
        let demo = demo::enabled();
        let mut config = notkara_core::load_config();
        if demo && config.recorder("INSTAMIC").is_none() {
            config.recorders.push(RecorderConfig { volume_name: "INSTAMIC".into(), enabled: true });
        }
        // Demo only: try the other language without touching the saved settings.
        if demo && let Ok(lang) = std::env::var("NOTKARA_LANG") {
            config.ui.language = lang;
        }
        i18n::set_language(Lang::resolve(&config.ui.language));
        let shared = Arc::new(RwLock::new(config.clone()));
        let (backend, events) = if demo {
            let ctx = cc.egui_ctx.clone();
            let (d, rx) = Demo::start(shared.clone(), move || ctx.request_repaint());
            (Backend::Demo(d), rx)
        } else {
            let (e, rx) = Engine::start(shared.clone(), true);
            (Backend::Engine(e), rx)
        };
        let ignored = cc.storage.and_then(|s| eframe::get_value(s, IGNORED_KEY)).unwrap_or_default();
        let toc = if demo { Toc { entries: demo::sample_entries(), ..Toc::default() } } else { load_toc(&config.data_dir()) };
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
        }
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        let mut reload = false;
        while let Ok(event) = self.events.try_recv() {
            log::debug!("event: {event:?}");
            reload |= self.status.apply(&event);
            if let Event::EntryUpdated(entry) = event {
                self.toc.upsert(entry);
            }
        }
        if reload {
            self.reload_toc();
            self.models.refresh(&self.draft, ctx.clone());
        }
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
        };
        egui::Sides::new().shrink_left().show(
            ui,
            |ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 16.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.0, dot);
                ui.add(egui::Label::new(RichText::new(line.text()).color(ui.visuals().strong_text_color())).truncate());
            },
            |ui| {
                let gear = ui
                    .add(egui::Button::new(RichText::new("⚙").size(16.0)).frame(false))
                    .on_hover_text(tr!("settings.open"));
                if gear.clicked() {
                    self.settings_open = !self.settings_open;
                }
                match &line {
                    StatusLine::Working { .. } => {
                        if ui.add(egui::Button::new("✖").small().frame(false)).on_hover_text(tr!("status.cancel")).clicked() {
                            self.backend.send(Command::Cancel);
                        }
                    }
                    StatusLine::Connected { pending, .. } if *pending > 0 => {
                        if let Some(r) = self.status.current_recorder()
                            && ui.button(tr!("status.process")).clicked()
                        {
                            self.backend.send(Command::Process(r.volume.clone()));
                        }
                    }
                    StatusLine::Error(_) => {
                        if ui.add(egui::Button::new("✖").small().frame(false)).on_hover_text(tr!("status.dismiss")).clicked() {
                            self.notice = None;
                            self.status.error = None;
                        }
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
        let mut redo = None;
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            for day in model::group_by_day(&self.toc.entries) {
                ui.add_space(6.0);
                ui.label(RichText::new(model::day_label(day.date, today)).family(style::semibold()).size(11.0).color(ui.visuals().weak_text_color()));
                for entry in day.entries {
                    if let Some(id) = entry_row(ui, entry, &data_dir) {
                        redo = Some(id);
                    }
                }
            }
            ui.add_space(8.0);
        });
        if let Some(entry_id) = redo {
            self.backend.send(Command::Redo { entry_id });
        }
    }
}

/// One journal row. Returns the entry id when Retry was clicked.
fn entry_row(ui: &mut egui::Ui, entry: &Entry, data_dir: &Path) -> Option<String> {
    let mut retry = None;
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
            let open = |ui: &mut egui::Ui, icon: &str, tip: &str, rel: Option<&String>| {
                let Some(rel) = rel else { return };
                if icon_button(ui, icon).on_hover_text(tip).clicked() {
                    reveal(&data_dir.join(rel), false);
                }
            };
            // Right to left: folder, audio, notes, PDF.
            if icon_button(ui, "🗀").on_hover_text(tr!("journal.open_folder")).clicked() {
                let target = [&entry.files.pdf, &entry.files.audio, &entry.files.transcript]
                    .into_iter()
                    .flatten()
                    .next()
                    .map(|rel| data_dir.join(rel))
                    .unwrap_or_else(|| data_dir.join(&entry.folder));
                reveal(&target, true);
            }
            open(ui, "🔊", &tr!("journal.open_audio"), entry.files.audio.as_ref());
            open(ui, "📝", &tr!("journal.open_markdown"), entry.files.markdown.as_ref().or(entry.files.transcript.as_ref()));
            open(ui, "📄", &tr!("journal.open_pdf"), entry.files.pdf.as_ref());
            if model::has_failure(entry) {
                if ui.small_button(tr!("journal.retry")).clicked() {
                    retry = Some(entry.id.clone());
                }
                ui.label(RichText::new("⚠").color(style::warning(theme))).on_hover_text(model::failure_text(entry));
            } else if model::is_pending(entry) {
                ui.add(egui::Spinner::new().size(12.0)).on_hover_text(tr!("journal.working"));
            }
        },
    );
    retry
}

fn icon_button(ui: &mut egui::Ui, icon: &str) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(icon).size(14.0)).frame(false))
}

/// Open a file with its app, or show it in the file manager.
fn reveal(path: &Path, in_folder: bool) {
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
        if let Some(shots) = &mut self.shots {
            if let Some(settings) = shots.wants_settings() {
                self.settings_open = settings;
            }
            if shots.tick(ctx) {
                self.shots = None;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        let busy = self.status.job.is_some();
        ctx.request_repaint_after(Duration::from_millis(if busy { 100 } else { 250 }));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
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
                } else {
                    self.journal(ui);
                }
            });
        self.commit_settings(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, IGNORED_KEY, &self.ignored);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.backend.shutdown();
    }
}
