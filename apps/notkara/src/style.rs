//! The look: Inter (OFL, bundled) with egui's default fonts as fallback for the icons, a
//! compact spacing scale, one warm accent colour, light and dark following the system.

use std::sync::Arc;

use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, FontId, TextStyle, Theme, ThemePreference};

/// Inter SemiBold, for headings: `FontId::new(size, style::semibold())`.
pub fn semibold() -> FontFamily {
    FontFamily::Name("semibold".into())
}

/// Inter first; egui's defaults stay behind it for the symbols Inter lacks (⚙ 🔊 📄 …).
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "Inter-Regular".into(),
        Arc::new(FontData::from_static(include_bytes!("../assets/fonts/Inter-Regular.ttf"))),
    );
    fonts.font_data.insert(
        "Inter-SemiBold".into(),
        Arc::new(FontData::from_static(include_bytes!("../assets/fonts/Inter-SemiBold.ttf"))),
    );
    let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let with = |first: &str| std::iter::once(first.to_owned()).chain(fallback.iter().cloned()).collect::<Vec<_>>();
    fonts.families.insert(FontFamily::Proportional, with("Inter-Regular"));
    fonts.families.insert(semibold(), with("Inter-SemiBold"));
    ctx.set_fonts(fonts);
}

/// The accent: an ink-like terracotta, lighter in dark mode.
pub fn accent(theme: Theme) -> Color32 {
    match theme {
        Theme::Light => Color32::from_rgb(0xB0, 0x52, 0x2C),
        Theme::Dark => Color32::from_rgb(0xE6, 0x95, 0x6A),
    }
}

/// Reading text in the notes viewer: a warm near-black (near-white in dark mode), darker than
/// egui's grey labels and softer than pure black.
pub fn ink(theme: Theme) -> Color32 {
    match theme {
        Theme::Light => Color32::from_rgb(0x2C, 0x28, 0x24),
        Theme::Dark => Color32::from_rgb(0xDE, 0xD9, 0xD1),
    }
}

/// Amber for warnings.
pub fn warning(theme: Theme) -> Color32 {
    match theme {
        Theme::Light => Color32::from_rgb(0xB7, 0x79, 0x00),
        Theme::Dark => Color32::from_rgb(0xF0, 0xB4, 0x3C),
    }
}

/// Green for "connected".
pub fn ok(theme: Theme) -> Color32 {
    match theme {
        Theme::Light => Color32::from_rgb(0x2E, 0x8B, 0x57),
        Theme::Dark => Color32::from_rgb(0x6C, 0xC9, 0x8E),
    }
}

pub fn setup(ctx: &egui::Context) {
    install_fonts(ctx);
    ctx.set_theme(ThemePreference::System);
    for theme in [Theme::Light, Theme::Dark] {
        ctx.style_mut_of(theme, |style| {
            style.text_styles = [
                (TextStyle::Small, FontId::new(11.0, FontFamily::Proportional)),
                (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
                (TextStyle::Button, FontId::new(13.0, FontFamily::Proportional)),
                (TextStyle::Heading, FontId::new(16.0, semibold())),
                (TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace)),
            ]
            .into();
            let s = &mut style.spacing;
            s.item_spacing = egui::vec2(6.0, 5.0);
            s.button_padding = egui::vec2(7.0, 2.0);
            s.interact_size.y = 20.0;
            s.combo_width = 150.0;
            s.window_margin = egui::Margin::same(10);

            let v = &mut style.visuals;
            let a = accent(theme);
            v.selection.bg_fill = a.gamma_multiply(if theme == Theme::Dark { 0.55 } else { 0.85 });
            v.selection.stroke.color = Color32::WHITE;
            v.hyperlink_color = a;
            v.widgets.hovered.corner_radius = egui::CornerRadius::same(5);
            v.widgets.inactive.corner_radius = egui::CornerRadius::same(5);
            v.widgets.active.corner_radius = egui::CornerRadius::same(5);
            v.widgets.open.corner_radius = egui::CornerRadius::same(5);
            v.widgets.noninteractive.corner_radius = egui::CornerRadius::same(5);
            if theme == Theme::Light {
                v.panel_fill = Color32::from_rgb(0xFA, 0xF8, 0xF5);
                v.window_fill = Color32::from_rgb(0xFA, 0xF8, 0xF5);
                v.extreme_bg_color = Color32::WHITE;
                v.faint_bg_color = Color32::from_rgb(0xF2, 0xEE, 0xE8);
            } else {
                v.panel_fill = Color32::from_rgb(0x1E, 0x1D, 0x1B);
                v.window_fill = Color32::from_rgb(0x24, 0x23, 0x21);
                v.faint_bg_color = Color32::from_rgb(0x29, 0x27, 0x25);
            }
        });
    }
}
