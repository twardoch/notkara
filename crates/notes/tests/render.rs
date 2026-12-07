//! End-to-end rendering: every theme × paper × orientation gives a valid PDF of the right
//! size; the HTML is complete and escaped; hostile Markdown cannot break the Typst source.

use notkara_core::{NoteStyle, Orientation, Paper, Theme};
use notkara_notes::{NoteMeta, render_html, render_pdf, render_typst_source};

const PL: &str = include_str!("fixtures/notes-pl.md");
const EN: &str = include_str!("fixtures/notes-en.md");

fn meta(lang: &str) -> NoteMeta {
    NoteMeta {
        title: "Projekt wydawniczy".into(),
        recorded_at: chrono::NaiveDate::from_ymd_opt(2026, 12, 7).unwrap().and_hms_opt(14, 35, 0),
        source: "INSTAMIC".into(),
        duration_secs: Some(2537.0),
        language: lang.into(),
    }
}

/// `/MediaBox [0 0 w h]` of the first page object, in points.
fn media_box(pdf: &[u8]) -> (f64, f64) {
    let s = String::from_utf8_lossy(pdf);
    let i = s.find("/MediaBox").expect("a MediaBox");
    let rest = &s[i..];
    let open = rest.find('[').unwrap();
    let close = rest.find(']').unwrap();
    let nums: Vec<f64> = rest[open + 1..close].split_whitespace().map(|n| n.parse().unwrap()).collect();
    (nums[2] - nums[0], nums[3] - nums[1])
}

#[test]
fn every_style_renders_a_pdf_of_the_right_size() {
    for theme in Theme::ALL {
        for paper in Paper::ALL {
            for orientation in [Orientation::Portrait, Orientation::Landscape] {
                let style = NoteStyle { theme, paper, orientation };
                let pdf = render_pdf(EN, &meta("en"), &style).unwrap_or_else(|e| panic!("{style:?}: {e:#}"));
                assert!(pdf.starts_with(b"%PDF"), "{style:?}");
                assert!(pdf.len() > 5_000 && pdf.len() < 400_000, "{style:?}: {} bytes", pdf.len());
                let (w, h) = media_box(&pdf);
                let (pw, ph) = paper.size_mm();
                let (pw, ph) = (pw as f64 * 72.0 / 25.4, ph as f64 * 72.0 / 25.4);
                let (ew, eh) = if orientation == Orientation::Portrait { (pw, ph) } else { (ph, pw) };
                assert!((w - ew).abs() < 1.0 && (h - eh).abs() < 1.0, "{style:?}: {w}×{h}, want {ew}×{eh}");
            }
        }
    }
}

#[test]
fn polish_note_renders_in_every_theme() {
    for theme in Theme::ALL {
        let pdf = render_pdf(PL, &meta("pl"), &NoteStyle { theme, ..Default::default() }).unwrap();
        assert!(pdf.starts_with(b"%PDF"));
    }
}

#[test]
fn pdfinfo_agrees_when_available() {
    let Ok(out) = std::process::Command::new("pdfinfo").arg("-v").output() else { return };
    if !out.status.success() && out.stderr.is_empty() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("notes-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let style = NoteStyle { theme: Theme::Textbook, paper: Paper::Letter, orientation: Orientation::Landscape };
    let path = dir.join("t.pdf");
    std::fs::write(&path, render_pdf(PL, &meta("pl"), &style).unwrap()).unwrap();
    let info = std::process::Command::new("pdfinfo").arg(&path).output().unwrap();
    let info = String::from_utf8_lossy(&info.stdout);
    assert!(info.contains("792 x 612"), "{info}");
    assert!(info.contains("Creator:") && info.contains("Notkara"), "{info}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hostile_markdown_is_escaped() {
    let md = "# T #set page(width: 1pt) $x$\n\n\
              Text with #emph[x], $math$, `code`, <tag>, @ref, [br]ackets, \\, ~, // comment, /* c */, \
              = h, - item, + item, 1. one, *a*, _b_, 'q', \"qq\", ---, http://x.y?a=1&b=2\n\n\
              1\\. not a list\n\n\
              | a#b | c] |\n|---|---|\n| [d | e\\\\ |\n\n\
              ```\n#panic()\n\"quoted\" \\ end\n```\n\n\
              [link\"text](https://ex.com/\"a\\b) <script>alert(1)</script>\n";
    for theme in Theme::ALL {
        let style = NoteStyle { theme, ..Default::default() };
        let pdf = render_pdf(md, &meta("en"), &style).unwrap_or_else(|e| panic!("{theme:?}: {e:#}\n{}", render_typst_source(md, &meta("en"), &style)));
        assert!(pdf.starts_with(b"%PDF"));
        let html = render_html(md, &meta("en"), &style);
        assert!(!html.contains("<script>alert"), "script tag leaked");
        assert!(html.contains("&lt;script&gt;"));
        assert!(html.contains("&lt;tag&gt;"));
    }
}

#[test]
fn html_document_is_complete() {
    let style = NoteStyle { theme: notkara_core::Theme::Renaissance, ..NoteStyle::default() };
    let html = render_html(PL, &meta("pl"), &style);
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("<html lang=\"pl\">"));
    assert!(html.contains("<meta name=\"generator\" content=\"Notkara\">"));
    assert!(html.contains("@font-face { font-family: \"EB Garamond\""));
    assert!(html.contains("size: 210.0mm 297.0mm"));
    assert!(html.contains("@top-center { content: \"Projekt wydawniczy\""));
    assert!(html.contains("@page :first"));
    assert!(html.contains("<h1>Przegląd projektu wydawniczego</h1>"));
    assert!(html.contains("<time datetime=\"2026-12-07T14:35\">"));
    assert!(html.contains("<table>") && html.contains("<blockquote>"));
    // Polish micro-typography made it through.
    assert!(html.contains("„pośpiech jest złym doradcą”"));
    assert!(html.contains("w\u{a0}siedzibie"));
    assert!(html.ends_with("</html>\n"));
}

#[test]
fn empty_and_untitled_notes_render() {
    let m = NoteMeta { language: "pl".into(), ..Default::default() };
    for md in ["", "Just one line.", "## Only a subheading"] {
        let pdf = render_pdf(md, &m, &NoteStyle::default()).unwrap();
        assert!(pdf.starts_with(b"%PDF"));
        assert!(render_html(md, &m, &NoteStyle::default()).contains("<h1>Notatki</h1>"));
    }
}
