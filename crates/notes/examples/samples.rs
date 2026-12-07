//! Renders the sample notes into `crates/notes/samples/` (PDF and HTML) for visual review:
//! `cargo run -p notkara-notes --example samples`.

use std::path::Path;

use anyhow::{Context, Result};
use notkara_core::{NoteStyle, Orientation, Paper, Theme};
use notkara_notes::{NoteMeta, render_html, render_pdf};

fn main() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = dir.join("samples");
    std::fs::create_dir_all(&out)?;
    let pl = std::fs::read_to_string(dir.join("tests/fixtures/notes-pl.md"))?;
    let en = std::fs::read_to_string(dir.join("tests/fixtures/notes-en.md"))?;
    let at = chrono::NaiveDate::from_ymd_opt(2026, 12, 7).unwrap().and_hms_opt(14, 35, 0);
    let meta = |title: &str, lang: &str| NoteMeta {
        title: title.into(),
        recorded_at: at,
        source: "INSTAMIC".into(),
        duration_secs: Some(2537.0),
        language: lang.into(),
    };
    let jobs: Vec<(&str, &str, NoteMeta, NoteStyle)> = vec![
        ("pl", &pl, meta("Projekt wydawniczy", "pl"), NoteStyle::default()),
        ("en", &en, meta("Garden planning", "en"), NoteStyle::default()),
    ];
    let mut all = vec![];
    for theme in Theme::ALL {
        for (lang, md, meta, _) in &jobs {
            all.push((format!("{}-{lang}-a4", name(theme)), *md, meta.clone(), NoteStyle { theme, ..Default::default() }));
        }
        all.push((format!("{}-pl-a5", name(theme)), &pl, jobs[0].2.clone(),
            NoteStyle { theme, paper: Paper::A5, orientation: Orientation::Portrait }));
        all.push((format!("{}-en-letter-landscape", name(theme)), &en, jobs[1].2.clone(),
            NoteStyle { theme, paper: Paper::Letter, orientation: Orientation::Landscape }));
    }
    for (stem, md, meta, style) in all {
        let t = std::time::Instant::now();
        let pdf = render_pdf(md, &meta, &style).with_context(|| stem.clone())?;
        std::fs::write(out.join(format!("{stem}.pdf")), &pdf)?;
        println!("{stem}.pdf  {} KB  {:?}", pdf.len() / 1024, t.elapsed());
        if stem.ends_with("-pl-a4") {
            std::fs::write(out.join(format!("{stem}.html")), render_html(md, &meta, &style))?;
        }
    }
    Ok(())
}

fn name(t: Theme) -> &'static str {
    match t {
        Theme::Renaissance => "renaissance",
        Theme::Textbook => "textbook",
        Theme::Modern => "modern",
    }
}
