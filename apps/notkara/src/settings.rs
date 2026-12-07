//! The settings sheet. It edits a draft `Config`; the app commits the draft when it changed.

use crate::i18n::Lang;
use crate::model::StatusModel;
use crate::tr;
use eframe::egui::{self, RichText};
use notkara_core::{AsrModel, AudioFormat, Config, GgufModel, LlmChoice, Mp3Quality, Orientation, Paper, Theme};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Which models are on disk (and whether Apple's model can run), checked off the UI thread.
#[derive(Clone, Default)]
pub struct ModelState(Arc<Mutex<ModelInfo>>);

#[derive(Debug, Clone, Default)]
pub struct ModelInfo {
    pub asr: Vec<(AsrModel, bool)>,
    pub gguf: Vec<(GgufModel, bool)>,
    /// `None` until checked.
    pub apple: Option<bool>,
}

impl ModelState {
    /// Re-check in the background; repaints when done.
    pub fn refresh(&self, _config: &Config, ctx: egui::Context) {
        let shared = self.0.clone();
        let spawned = std::thread::Builder::new().name("notkara-models".into()).spawn(move || {
            let info = ModelInfo {
                asr: AsrModel::ALL.iter().map(|m| (*m, notkara_asr::cached_model(*m).is_some())).collect(),
                gguf: GgufModel::ALL.iter().map(|m| (*m, notkara_llm::cached_model(*m).is_some())).collect(),
                apple: cfg!(target_os = "macos").then(|| notkara_llm::available(LlmChoice::AppleFoundation)),
            };
            if let Ok(mut m) = shared.lock() {
                *m = info;
            }
            ctx.request_repaint();
        });
        if let Err(e) = spawned {
            log::warn!("could not check the models: {e}");
        }
    }

    pub fn get(&self) -> ModelInfo {
        self.0.lock().map(|m| m.clone()).unwrap_or_default()
    }
}

/// Spoken languages offered for transcription: ISO 639-1 code and native name.
const SPEECH_LANGUAGES: &[(&str, &str)] = &[
    ("pl", "Polski"),
    ("en", "English"),
    ("de", "Deutsch"),
    ("fr", "Français"),
    ("es", "Español"),
    ("it", "Italiano"),
    ("cs", "Čeština"),
    ("uk", "Українська"),
];

/// Draw the sheet. Returns true when the user closed it.
pub fn show(ui: &mut egui::Ui, c: &mut Config, status: &StatusModel, models: &ModelState, demo: bool) -> bool {
    let mut close = false;
    egui::Sides::new().show(
        ui,
        |ui| ui.label(RichText::new(tr!("settings.title")).heading()),
        |ui| close = ui.button(tr!("settings.done")).clicked(),
    );
    if demo {
        ui.label(RichText::new(tr!("settings.demo")).small().color(ui.visuals().weak_text_color()));
    }
    let info = models.get();
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        general(ui, c, status);
        audio(ui, c);
        transcript(ui, c, &info);
        pdf(ui, c);
        ui.add_space(10.0);
    });
    close
}

/// Space and a hairline between sections; each section starts with its on/off checkbox.
fn section(ui: &mut egui::Ui) {
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(2.0);
}

/// Two-column rows: a short label, then the control.
fn grid(ui: &mut egui::Ui, id: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Grid::new(id).num_columns(2).spacing([10.0, 5.0]).min_col_width(70.0).show(ui, add);
}

fn path_label(ui: &mut egui::Ui, path: Option<&Path>) {
    let text = match path {
        Some(p) => RichText::new(tilde(p)),
        None => RichText::new(tr!("settings.no_folder")).italics(),
    };
    ui.add(egui::Label::new(text.color(ui.visuals().weak_text_color())).truncate()).on_hover_text(path.map(|p| p.display().to_string()).unwrap_or_default());
}

/// `~/Music/Notkara` instead of the full home path.
fn tilde(p: &Path) -> String {
    if let Some(home) = std::env::home_dir()
        && let Ok(rest) = p.strip_prefix(&home)
    {
        return format!("~/{}", rest.display());
    }
    p.display().to_string()
}

fn pick_folder(start: Option<&Path>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new();
    if let Some(s) = start.filter(|s| s.is_dir()) {
        dialog = dialog.set_directory(s);
    }
    dialog.pick_folder()
}

fn general(ui: &mut egui::Ui, c: &mut Config, status: &StatusModel) {
    ui.add_space(4.0);
    grid(ui, "general", |ui| {
        ui.label(tr!("settings.data_folder"));
        ui.vertical(|ui| {
            let dir = c.data_dir();
            path_label(ui, Some(&dir));
            ui.horizontal(|ui| {
                if ui.small_button(tr!("settings.change")).clicked()
                    && let Some(p) = pick_folder(Some(&dir))
                {
                    c.data_dir = (p != notkara_core::default_data_dir()).then_some(p);
                }
                if ui.small_button(tr!("settings.show")).clicked() {
                    let _ = std::fs::create_dir_all(&dir);
                    if let Err(e) = open::that_detached(&dir) {
                        log::warn!("could not open {}: {e}", dir.display());
                    }
                }
            });
        });
        ui.end_row();

        ui.label(tr!("settings.language"));
        let current = Lang::from_tag(&c.ui.language).map(Lang::native_name).map(str::to_owned).unwrap_or_else(|| tr!("settings.auto"));
        egui::ComboBox::from_id_salt("ui-language").selected_text(current).show_ui(ui, |ui| {
            ui.selectable_value(&mut c.ui.language, "auto".to_owned(), tr!("settings.auto"));
            for lang in Lang::ALL {
                ui.selectable_value(&mut c.ui.language, lang.code().to_owned(), lang.native_name());
            }
        });
        ui.end_row();

        ui.label(tr!("settings.recorders"));
        ui.vertical(|ui| {
            if c.recorders.is_empty() {
                ui.label(RichText::new(tr!("settings.no_recorders")).small().color(ui.visuals().weak_text_color()));
            }
            let mut remove = None;
            for (i, r) in c.recorders.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut r.enabled, &r.volume_name);
                    if ui.add(egui::Button::new("✖").small().frame(false)).on_hover_text(tr!("settings.remove")).clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = remove {
                c.recorders.remove(i);
            }
            let candidates: Vec<String> =
                status.volumes.iter().map(|v| v.volume.name.clone()).filter(|n| c.recorder(n).is_none()).collect();
            if candidates.is_empty() {
                ui.add_enabled(false, egui::Button::new(format!("+ {}", tr!("settings.add"))).small()).on_disabled_hover_text(tr!("settings.add_none"));
            } else {
                ui.menu_button(format!("+ {}", tr!("settings.add")), |ui| {
                    for name in candidates {
                        if ui.button(&name).clicked() {
                            c.recorders.push(notkara_core::RecorderConfig { volume_name: name, enabled: true });
                        }
                    }
                });
            }
        });
        ui.end_row();
    });
    ui.checkbox(&mut c.auto_process, tr!("settings.auto_process"));
}

fn audio(ui: &mut egui::Ui, c: &mut Config) {
    section(ui);
    ui.checkbox(&mut c.audio.enabled, tr!("settings.audio"));
    if !c.audio.enabled {
        return;
    }
    ui.indent("audio", |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut c.audio.format, AudioFormat::Original, tr!("settings.original"));
            ui.selectable_value(&mut c.audio.format, AudioFormat::Clean, tr!("settings.clean"));
            if c.audio.format == AudioFormat::Clean {
                let label = |q: Mp3Quality| match q {
                    Mp3Quality::Good => tr!("settings.mp3_good"),
                    Mp3Quality::High => tr!("settings.mp3_high"),
                    Mp3Quality::Best => tr!("settings.mp3_best"),
                };
                egui::ComboBox::from_id_salt("mp3-quality").width(90.0).selected_text(label(c.audio.mp3_quality)).show_ui(ui, |ui| {
                    for q in [Mp3Quality::Good, Mp3Quality::High, Mp3Quality::Best] {
                        ui.selectable_value(&mut c.audio.mp3_quality, q, label(q));
                    }
                });
            }
        });
        ui.checkbox(&mut c.audio.remove_from_recorder, tr!("settings.remove_from_recorder"));
        if c.audio.remove_from_recorder {
            hint(ui, &tr!("settings.remove_hint"));
        }
    });
}

/// A small grey line under the option it explains, aligned with the checkbox text.
fn hint(ui: &mut egui::Ui, text: &str) {
    let icon = ui.spacing().icon_width + ui.spacing().icon_spacing;
    ui.horizontal(|ui| {
        ui.add_space(icon);
        ui.add(egui::Label::new(RichText::new(text).small().color(ui.visuals().weak_text_color())).wrap());
    });
}

fn transcript(ui: &mut egui::Ui, c: &mut Config, info: &ModelInfo) {
    section(ui);
    ui.checkbox(&mut c.transcript.enabled, tr!("settings.transcript"));
    if !c.transcript.enabled {
        return;
    }
    let t = &mut c.transcript;
    ui.indent("transcript", |ui| {
        grid(ui, "transcript-grid", |ui| {
            ui.label(tr!("settings.model"));
            let asr_label = |m: AsrModel| {
                let mark = if info.asr.contains(&(m, true)) { "  ✔" } else { "" };
                format!("{} · {}{mark}", m.label().trim_start_matches("Whisper "), size(m.approx_size_mb()))
            };
            egui::ComboBox::from_id_salt("asr-model").width(190.0).selected_text(asr_label(t.model)).show_ui(ui, |ui| {
                for m in AsrModel::ALL {
                    ui.selectable_value(&mut t.model, m, asr_label(m));
                }
            });
            ui.end_row();

            ui.label(tr!("settings.speech_language"));
            let name = |code: Option<&str>| match code {
                None => tr!("settings.auto"),
                Some(code) => SPEECH_LANGUAGES.iter().find(|(c, _)| *c == code).map(|(_, n)| (*n).to_owned()).unwrap_or_else(|| code.to_owned()),
            };
            egui::ComboBox::from_id_salt("speech-language").width(190.0).selected_text(name(t.language.as_deref())).show_ui(ui, |ui| {
                ui.selectable_value(&mut t.language, None, tr!("settings.auto"));
                for (code, n) in SPEECH_LANGUAGES {
                    ui.selectable_value(&mut t.language, Some((*code).to_owned()), *n);
                }
            });
            ui.end_row();
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut t.clean_audio, tr!("settings.clean_audio"));
            ui.add_space(6.0);
            ui.checkbox(&mut t.speakers, tr!("settings.speakers"));
        });
        ui.checkbox(&mut t.prettify, tr!("settings.prettify"));
        if t.prettify {
            ui.indent("prettify", |ui| {
                grid(ui, "llm-grid", |ui| {
                    ui.label(tr!("settings.llm"));
                    let llm_label = |choice: LlmChoice| match choice {
                        LlmChoice::AppleFoundation => match info.apple {
                            Some(false) => format!("{} ({})", choice.label(), tr!("settings.not_available")),
                            _ => choice.label().to_owned(),
                        },
                        LlmChoice::Gguf(m) => {
                            let mark = if info.gguf.contains(&(m, true)) { "  ✔" } else { "" };
                            format!("{} · {}{mark}", m.label(), size(m.approx_size_mb()))
                        }
                    };
                    egui::ComboBox::from_id_salt("llm").width(190.0).selected_text(llm_label(t.llm)).show_ui(ui, |ui| {
                        if cfg!(target_os = "macos") {
                            ui.selectable_value(&mut t.llm, LlmChoice::AppleFoundation, llm_label(LlmChoice::AppleFoundation));
                        }
                        for m in GgufModel::ALL {
                            ui.selectable_value(&mut t.llm, LlmChoice::Gguf(m), llm_label(LlmChoice::Gguf(m)));
                        }
                    });
                    ui.end_row();
                });
            });
        }
    });
}

/// "574 MB", "1.1 GB".
fn size(mb: u32) -> String {
    if mb >= 1000 { format!("{:.1} GB", mb as f32 / 1000.0) } else { format!("{mb} MB") }
}

fn pdf(ui: &mut egui::Ui, c: &mut Config) {
    section(ui);
    ui.checkbox(&mut c.pdf.enabled, tr!("settings.pdf"));
    if !c.pdf.enabled {
        return;
    }
    let p = &mut c.pdf;
    ui.indent("pdf", |ui| {
        grid(ui, "pdf-grid", |ui| {
            ui.label(tr!("settings.theme"));
            let theme_label = |t: Theme| match t {
                Theme::Renaissance => tr!("settings.theme_renaissance"),
                Theme::Textbook => tr!("settings.theme_textbook"),
                Theme::Modern => tr!("settings.theme_modern"),
            };
            egui::ComboBox::from_id_salt("pdf-theme").selected_text(theme_label(p.style.theme)).show_ui(ui, |ui| {
                // The default (Textbook) first.
                for t in [Theme::Textbook, Theme::Renaissance, Theme::Modern] {
                    ui.selectable_value(&mut p.style.theme, t, theme_label(t));
                }
            });
            ui.end_row();

            ui.label(tr!("settings.paper"));
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("pdf-paper").width(70.0).selected_text(p.style.paper.label()).show_ui(ui, |ui| {
                    for paper in Paper::ALL {
                        ui.selectable_value(&mut p.style.paper, paper, paper.label());
                    }
                });
                ui.selectable_value(&mut p.style.orientation, Orientation::Portrait, tr!("settings.portrait"));
                ui.selectable_value(&mut p.style.orientation, Orientation::Landscape, tr!("settings.landscape"));
            });
            ui.end_row();
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut p.share, tr!("settings.share"));
            if p.share && ui.small_button(tr!("settings.choose")).clicked()
                && let Some(dir) = pick_folder(p.share_dir.as_deref())
            {
                p.share_dir = Some(dir);
            }
        });
        if p.share {
            ui.indent("share", |ui| path_label(ui, p.share_dir.as_deref()));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(size(574), "574 MB");
        assert_eq!(size(1080), "1.1 GB");
    }
}
