//! Notkara, the desktop app: watches for your audio recorder and turns its recordings
//! into a daily journal (audio, transcript, notes, PDF). eframe/egui 0.37, English and Polish.
//!
//! Modules:
//! - [`app`]: the window (status line, journal, settings sheet) and the engine connection
//! - [`settings`]: the settings sheet
//! - [`model`]: the view model (status line from events, journal grouped by day), unit-tested
//! - [`i18n`]: catalogs in `i18n/*.toml`, `tr!`, CLDR plurals
//! - [`demo`]: `NOTKARA_DEMO=1` plays a fake session to show every state
//! - [`style`]: fonts, spacing and colours
//! - [`devshot`]: `NOTKARA_SCREENSHOT` saves pictures of the window (development aid)
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod demo;
mod devshot;
mod i18n;
mod model;
mod settings;
mod style;

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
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
