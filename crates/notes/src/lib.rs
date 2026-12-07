//! Notes typesetting: Markdown notes (as produced by the prettify step) become a standalone,
//! print-aware HTML document and a PDF typeset with Typst.
//!
//! CONTRACT: `NoteMeta`, `render_html` and `render_pdf` are used by `notkara-engine`.
//!
//! Both outputs share one pipeline: the Markdown is parsed into a small document model
//! ([`doc`]), its text gets language-aware micro-typography ([`typo`]: quotation marks,
//! dashes, Polish no-break spaces after one-letter words), and the page geometry is derived
//! from the theme's type size and measure ([`layout`]). The HTML writer ([`html`]) embeds
//! the theme's fonts as WOFF2 and carries `@page` rules for printing; the PDF writer
//! ([`pdf`]) turns the model into Typst markup under a per-theme template and compiles it
//! in memory with the bundled fonts ([`fonts`]).
//!
//! The title: the note's leading `# Heading` is the title block's title (it is not repeated
//! in the body); `NoteMeta::title` is the running head (falling back to the heading, and the
//! heading falls back to it).

mod doc;
mod fonts;
mod html;
mod layout;
mod pdf;
mod typo;

use anyhow::Result;
use chrono::NaiveDateTime;
use notkara_core::NoteStyle;

pub use layout::{format_datetime, format_duration};

/// What the running heads and the title block show.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NoteMeta {
    pub title: String,
    pub recorded_at: Option<NaiveDateTime>,
    /// Recorder volume name.
    pub source: String,
    pub duration_secs: Option<f64>,
    /// ISO 639-1; sets `lang` (hyphenation, quotes, date words) — `"pl"` or `"en"` at least.
    pub language: String,
}

/// A standalone HTML document (CSS inline, print-aware `@page` rules with running header
/// and footer, the theme's fonts embedded as WOFF2).
pub fn render_html(markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> String {
    html::render(&Note::new(markdown, meta, style))
}

/// The PDF bytes.
pub fn render_pdf(markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> Result<Vec<u8>> {
    pdf::render(&Note::new(markdown, meta, style))
}

/// The Typst source `render_pdf` compiles (for debugging and tests).
pub fn render_typst_source(markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> String {
    pdf::source(&Note::new(markdown, meta, style))
}

/// Everything a writer needs, prepared once.
pub(crate) struct Note {
    pub doc: doc::Doc,
    pub lang: String,
    /// Title-block title.
    pub title: String,
    /// Running-head title.
    pub running_title: String,
    pub meta: layout::MetaLine,
    pub recorded_at: Option<NaiveDateTime>,
    pub style: NoteStyle,
    pub geometry: layout::Geometry,
}

impl Note {
    fn new(markdown: &str, meta: &NoteMeta, style: &NoteStyle) -> Self {
        let lang = layout::lang_code(&meta.language);
        let doc = doc::Doc::parse(markdown, &lang);
        let meta_title = Some(typo::Typo::new(&lang).run(meta.title.trim())).filter(|t| !t.is_empty());
        let fallback = || if lang == "pl" { "Notatki".to_string() } else { "Notes".to_string() };
        let title = doc.title.clone().or_else(|| meta_title.clone()).unwrap_or_else(fallback);
        let running_title = meta_title.or_else(|| doc.title.clone()).unwrap_or_else(fallback);
        Note {
            meta: layout::MetaLine::new(meta, &lang),
            recorded_at: meta.recorded_at,
            geometry: layout::Geometry::new(style),
            style: *style,
            doc,
            lang,
            title,
            running_title,
        }
    }
}
