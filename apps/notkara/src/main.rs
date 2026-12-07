//! Notkara, the desktop app: watches for your audio recorder and turns its recordings
//! into a daily journal (audio, transcript, notes, PDF). eframe/egui 0.37, English and Polish.
//!
//! Modules:
//! - [`app`]: the window (status line, journal, settings sheet, notes viewer) and the engine
//!   connection
//! - [`settings`]: the settings sheet
//! - [`viewer`]: the built-in Markdown notes viewer; [`markdown`] parses for it (unit-tested)
//! - [`model`]: the view model (status line from events, journal grouped by day), unit-tested
//! - [`i18n`]: catalogs in `i18n/*.toml`, `tr!`, CLDR plurals
//! - [`demo`]: `NOTKARA_DEMO=1` plays a fake session to show every state
//! - [`style`]: fonts, spacing and colours
//! - [`devshot`]: `NOTKARA_SCREENSHOT` saves pictures of the window (development aid)
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod demo;
mod demo_notes;
mod devshot;
mod i18n;
mod markdown;
mod model;
mod settings;
mod style;
mod viewer;

/// The window and taskbar icon (the macOS .app carries its own .icns as well).
fn icon() -> Option<eframe::egui::IconData> {
    let img = image::load_from_memory_with_format(include_bytes!("../assets/icon/notkara-256.png"), image::ImageFormat::Png)
        .ok()?
        .into_rgba8();
    let (width, height) = img.dimensions();
    Some(eframe::egui::IconData { rgba: img.into_raw(), width, height })
}

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let mut viewport = eframe::egui::ViewportBuilder::default();
    if let Some(icon) = icon() {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }
    let options = eframe::NativeOptions {
        viewport: viewport
            .with_title("Notkara")
            .with_app_id("notkara")
            .with_inner_size([420.0, 560.0])
            .with_min_inner_size([320.0, 300.0]),
        // Window size and position are kept between runs (eframe persistence).
        persist_window: true,
        ..Default::default()
    };
    eframe::run_native("Notkara", options, Box::new(|cc| Ok(Box::new(app::NotkaraApp::new(cc)))))
}
