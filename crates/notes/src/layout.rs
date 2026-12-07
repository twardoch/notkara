//! Page geometry and the title-block metadata line, shared by the HTML and PDF writers.

use chrono::{Datelike, NaiveDateTime, Timelike};
use notkara_core::{NoteStyle, Orientation, Theme};

use crate::NoteMeta;

const PT_PER_MM: f32 = 72.0 / 25.4;

/// Type size and measure of a theme at full-size paper.
struct Metrics {
    /// Body size in points on A4, Letter and Legal (A5 uses 90 %).
    size_pt: f32,
    /// Line length in ems (≈ 65–72 characters of running text in the theme's face).
    measure_em: f32,
}

fn metrics(theme: Theme) -> Metrics {
    match theme {
        // EB Garamond is small on the body; 12 pt reads like 10.5 pt of most faces.
        Theme::Renaissance => Metrics { size_pt: 12.0, measure_em: 29.0 },
        Theme::Textbook => Metrics { size_pt: 10.5, measure_em: 32.0 },
        Theme::Modern => Metrics { size_pt: 10.0, measure_em: 34.0 },
    }
}

/// Page size, margins (all in millimetres), columns and body size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    pub width: f32,
    pub height: f32,
    pub top: f32,
    pub bottom: f32,
    /// Left and right margin (the notes are one-sided).
    pub side: f32,
    pub columns: u8,
    pub gutter: f32,
    pub size_pt: f32,
}

impl Geometry {
    /// Margins in classical proportion: the measure fixes the text width, so the sides take
    /// what is left; the foot margin is about 1.4× the head margin.
    pub fn new(style: &NoteStyle) -> Self {
        let (pw, ph) = style.paper.size_mm();
        let (width, height) = match style.orientation {
            Orientation::Portrait => (pw, ph),
            Orientation::Landscape => (ph, pw),
        };
        let m = metrics(style.theme);
        let small = width.min(height) < 160.0;
        let size_pt = if small { m.size_pt * 0.9 } else { m.size_pt };
        let measure = m.measure_em * size_pt / PT_PER_MM;
        let (columns, gutter, side) = if width >= 250.0 {
            // Wide landscape pages: two columns rather than overlong lines.
            let gutter = 2.0 * size_pt / PT_PER_MM;
            let side = ((width - 2.0 * measure - gutter) / 2.0).max(width * 0.07);
            (2, gutter, side)
        } else {
            let side = ((width - measure) / 2.0).max(width * if small { 0.1 } else { 0.11 });
            (1, 0.0, side)
        };
        Geometry {
            width,
            height,
            top: (height * 0.095).max(16.0),
            bottom: (height * 0.135).max(20.0),
            side,
            columns,
            gutter,
            size_pt,
        }
    }
}

/// The pieces of the quiet line under the title: date and time, duration, source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MetaLine {
    pub date: Option<String>,
    /// ISO 8601 for `<time datetime>`.
    pub iso: Option<String>,
    pub duration: Option<String>,
    pub source: Option<String>,
}

impl MetaLine {
    pub fn new(meta: &NoteMeta, lang: &str) -> Self {
        MetaLine {
            date: meta.recorded_at.map(|t| format_datetime(t, lang)),
            iso: meta.recorded_at.map(|t| t.format("%Y-%m-%dT%H:%M").to_string()),
            duration: meta.duration_secs.filter(|d| d.is_finite() && *d > 0.0).map(format_duration),
            source: Some(meta.source.trim().to_string()).filter(|s| !s.is_empty()),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.date.is_none() && self.duration.is_none() && self.source.is_none()
    }
}

/// `7 grudnia 2026, 14:35` / `7 December 2026, 14:35` / ISO for other languages.
pub fn format_datetime(t: NaiveDateTime, lang: &str) -> String {
    const PL: [&str; 12] = [
        "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca", "sierpnia",
        "września", "października", "listopada", "grudnia",
    ];
    const EN: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ];
    let m = t.month0() as usize;
    let time = format!("{}:{:02}", t.hour(), t.minute());
    match lang {
        "pl" => format!("{}\u{a0}{} {}, {time}", t.day(), PL[m], t.year()),
        "en" => format!("{}\u{a0}{} {}, {time}", t.day(), EN[m], t.year()),
        _ => t.format("%Y-%m-%d %H:%M").to_string(),
    }
}

/// `42 min`, `1 h 05 min`, `38 s`.
pub fn format_duration(secs: f64) -> String {
    let s = secs.round() as u64;
    if s < 60 {
        format!("{s}\u{a0}s")
    } else if s < 3600 {
        format!("{}\u{a0}min", (s + 30) / 60)
    } else {
        let m = (s + 30) / 60;
        format!("{}\u{a0}h {:02}\u{a0}min", m / 60, m % 60)
    }
}

/// A usable `lang` tag: the lower-cased ISO 639 code, or `en`.
pub fn lang_code(language: &str) -> String {
    let l = language.trim().split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
    if (2..=3).contains(&l.len()) && l.chars().all(|c| c.is_ascii_lowercase()) { l } else { "en".into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use notkara_core::Paper;

    #[test]
    fn formats() {
        let t = chrono::NaiveDate::from_ymd_opt(2026, 12, 7).unwrap().and_hms_opt(14, 5, 0).unwrap();
        assert_eq!(format_datetime(t, "pl"), "7\u{a0}grudnia 2026, 14:05");
        assert_eq!(format_datetime(t, "en"), "7\u{a0}December 2026, 14:05");
        assert_eq!(format_duration(38.2), "38\u{a0}s");
        assert_eq!(format_duration(2530.0), "42\u{a0}min");
        assert_eq!(format_duration(3900.0), "1\u{a0}h 05\u{a0}min");
        assert_eq!(lang_code("pl-PL"), "pl");
        assert_eq!(lang_code(""), "en");
    }

    #[test]
    fn geometry_is_classical() {
        for theme in Theme::ALL {
            for paper in Paper::ALL {
                for orientation in [Orientation::Portrait, Orientation::Landscape] {
                    let g = Geometry::new(&NoteStyle { theme, paper, orientation });
                    assert!(g.top < g.bottom, "{g:?}");
                    let text = g.width - 2.0 * g.side;
                    assert!(text > 0.4 * g.width && text < 0.9 * g.width, "{g:?}");
                }
            }
        }
    }
}
