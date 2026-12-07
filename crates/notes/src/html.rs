//! The standalone HTML document: semantic HTML5, inline CSS with screen and print styles,
//! the theme's fonts embedded as WOFF2 `@font-face` data URIs.

use std::fmt::Write as _;

use base64::Engine as _;
use notkara_core::Theme;

use crate::Note;
use crate::doc::{Align, Block, Inline};
use crate::fonts;

/// Renders the whole document.
pub fn render(note: &Note) -> String {
    let mut out = String::with_capacity(512 * 1024);
    let lang = &note.lang;
    let _ = write!(
        out,
        "<!DOCTYPE html>\n<html lang=\"{lang}\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <meta name=\"generator\" content=\"Notkara\">\n<title>{}</title>\n<style>\n",
        esc(&note.title)
    );
    font_faces(&mut out, note.style.theme);
    out.push_str(&css(note));
    out.push_str("</style>\n</head>\n");
    let _ = write!(out, "<body class=\"{}\">\n<article class=\"note\">\n", theme_class(note.style.theme));

    // Title block.
    out.push_str("<header class=\"title-block\">\n");
    let _ = writeln!(out, "<h1>{}</h1>", esc(&note.title));
    if !note.meta.is_empty() {
        let mut parts: Vec<String> = vec![];
        if let (Some(d), Some(iso)) = (&note.meta.date, &note.meta.iso) {
            parts.push(format!("<time datetime=\"{iso}\">{}</time>", esc(d)));
        }
        if let Some(d) = &note.meta.duration {
            parts.push(format!("<span class=\"duration\">{}</span>", esc(d)));
        }
        if let Some(s) = &note.meta.source {
            parts.push(format!("<span class=\"source\">{}</span>", esc(s)));
        }
        let _ = writeln!(out, "<p class=\"meta\">{}</p>", parts.join("<span class=\"sep\"> · </span>"));
    }
    out.push_str("</header>\n<div class=\"note-body\">\n");
    blocks(&mut out, &note.doc.blocks);
    out.push_str("</div>\n</article>\n</body>\n</html>\n");
    out
}

fn theme_class(theme: Theme) -> &'static str {
    match theme {
        Theme::Renaissance => "theme-renaissance",
        Theme::Textbook => "theme-textbook",
        Theme::Modern => "theme-modern",
    }
}

fn font_faces(out: &mut String, theme: Theme) {
    let b64 = base64::engine::general_purpose::STANDARD;
    for f in fonts::faces(theme) {
        let _ = writeln!(
            out,
            "@font-face {{ font-family: \"{}\"; font-weight: {}; font-style: {}; font-display: swap; \
             src: url(data:font/woff2;base64,{}) format(\"woff2\"); }}",
            f.family,
            f.weight,
            if f.italic { "italic" } else { "normal" },
            b64.encode(f.woff2)
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Body

fn blocks(out: &mut String, v: &[Block]) {
    for b in v {
        block(out, b);
    }
}

fn block(out: &mut String, b: &Block) {
    match b {
        Block::Heading { level, body } => {
            let _ = write!(out, "<h{level}>");
            inlines(out, body);
            let _ = writeln!(out, "</h{level}>");
        }
        Block::Para(body) => {
            out.push_str("<p>");
            inlines(out, body);
            out.push_str("</p>\n");
        }
        Block::List { start, tight, items } => {
            let tag = if start.is_some() { "ol" } else { "ul" };
            let class = if *tight { "" } else { " class=\"loose\"" };
            match start {
                Some(n) if *n != 1 => {
                    let _ = writeln!(out, "<ol start=\"{n}\"{class}>");
                }
                _ => {
                    let _ = writeln!(out, "<{tag}{class}>");
                }
            }
            for item in items {
                out.push_str("<li>");
                match item.as_slice() {
                    [Block::Para(body)] if *tight => inlines(out, body),
                    _ => blocks(out, item),
                }
                out.push_str("</li>\n");
            }
            let _ = writeln!(out, "</{tag}>");
        }
        Block::Quote(c) => {
            out.push_str("<blockquote>\n");
            blocks(out, c);
            out.push_str("</blockquote>\n");
        }
        Block::Code { lang, text } => {
            let class = if lang.is_empty() { String::new() } else { format!(" class=\"language-{}\"", esc(lang)) };
            let _ = writeln!(out, "<pre><code{class}>{}</code></pre>", esc(text));
        }
        Block::Rule => out.push_str("<hr>\n"),
        Block::Table { aligns, head, rows } => {
            let ncols = head.len().max(rows.iter().map(Vec::len).max().unwrap_or(0));
            let style = |i: usize| match aligns.get(i).copied().unwrap_or(Align::Auto) {
                Align::Auto => "",
                Align::Left => " style=\"text-align:left\"",
                Align::Center => " style=\"text-align:center\"",
                Align::Right => " style=\"text-align:right\"",
            };
            out.push_str("<table>\n");
            if !head.is_empty() {
                out.push_str("<thead><tr>");
                for i in 0..ncols {
                    let _ = write!(out, "<th{}>", style(i));
                    if let Some(c) = head.get(i) {
                        inlines(out, c);
                    }
                    out.push_str("</th>");
                }
                out.push_str("</tr></thead>\n");
            }
            out.push_str("<tbody>\n");
            for row in rows {
                out.push_str("<tr>");
                for i in 0..ncols {
                    let _ = write!(out, "<td{}>", style(i));
                    if let Some(c) = row.get(i) {
                        inlines(out, c);
                    }
                    out.push_str("</td>");
                }
                out.push_str("</tr>\n");
            }
            out.push_str("</tbody>\n</table>\n");
        }
    }
}

fn inlines(out: &mut String, v: &[Inline]) {
    for i in v {
        match i {
            Inline::Text(t) => out.push_str(&esc(t)),
            Inline::Code(t) => {
                let _ = write!(out, "<code>{}</code>", esc(t));
            }
            Inline::Emph(c) => wrap(out, "em", c),
            Inline::Strong(c) => wrap(out, "strong", c),
            Inline::Strike(c) => wrap(out, "s", c),
            Inline::Link { url, body } => {
                if safe_url(url) {
                    let _ = write!(out, "<a href=\"{}\">", esc(url));
                    inlines(out, body);
                    out.push_str("</a>");
                } else {
                    inlines(out, body);
                }
            }
            Inline::SoftBreak => out.push('\n'),
            Inline::HardBreak => out.push_str("<br>\n"),
        }
    }
}

fn wrap(out: &mut String, tag: &str, c: &[Inline]) {
    let _ = write!(out, "<{tag}>");
    inlines(out, c);
    let _ = write!(out, "</{tag}>");
}

/// Links to `javascript:`/`data:`/`vbscript:` are dropped (the text stays).
fn safe_url(url: &str) -> bool {
    let u: String = url.trim().chars().filter(|c| !c.is_whitespace() && !c.is_control()).collect();
    let u = u.to_ascii_lowercase();
    !(u.starts_with("javascript:") || u.starts_with("data:") || u.starts_with("vbscript:"))
}

/// Escapes text for HTML content and attribute values.
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            _ => o.push(c),
        }
    }
    o
}

/// Escapes text for a CSS string literal (`content: "…"`).
pub fn css_string(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '<' => o.push_str("\\3C "),
            '\n' | '\r' => o.push_str("\\A "),
            c if c.is_control() => {}
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

// ---------------------------------------------------------------------------------------------
// Styles

const BASE_CSS: &str = r#"
html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
body { margin: 0; background: #ebe8e2; color: var(--ink); }
.note {
  box-sizing: content-box; max-width: var(--measure); margin: 3rem auto 4rem; padding: 4.5rem 4.5rem 5rem;
  background: var(--paper); box-shadow: 0 1px 2px rgba(0,0,0,.06), 0 10px 40px rgba(0,0,0,.07);
  font-family: var(--body-font); font-size: var(--screen-size); line-height: var(--line);
  font-kerning: normal; font-variant-ligatures: common-ligatures;
}
.note-body > :first-child { margin-top: 0; }
p { margin: 0; hyphens: auto; -webkit-hyphens: auto; orphans: 3; widows: 3; text-wrap: pretty; }
h1, h2, h3, h4 { hyphens: manual; text-wrap: balance; break-after: avoid; page-break-after: avoid; }
h2 + p, h3 + p, h4 + p { text-indent: 0 !important; }
.title-block p { text-align: inherit !important; text-indent: 0 !important; hyphens: manual; }
strong { font-weight: 600; }
ul, ol { margin: .6em 0; padding-left: 1.4em; }
li { margin: 0; }
ul.loose > li, ol.loose > li { margin: .45em 0; }
li > p + p { margin-top: .4em; text-indent: 0; }
blockquote { margin: .9em 1.6em; }
table { border-collapse: collapse; margin: 1.1em auto; font-variant-numeric: tabular-nums; break-inside: avoid; }
th, td { padding: .22em .7em; vertical-align: top; text-align: left; hyphens: manual; }
code { font-family: ui-monospace, "SF Mono", Menlo, Consolas, "DejaVu Sans Mono", monospace; font-size: .84em; }
pre { margin: .9em 0; padding: .7em 1em; background: var(--tint); border-radius: 3px; white-space: pre-wrap; break-inside: avoid; line-height: 1.4; }
a { color: inherit; text-decoration-line: underline; text-decoration-thickness: .06em; text-decoration-color: var(--muted); text-underline-offset: .16em; }
hr { border: 0; margin: 1.3em 0; text-align: center; }
.meta .sep { color: var(--muted); }
@media (max-width: 760px) { .note { margin: 0; padding: 2rem 1.4rem 3rem; box-shadow: none; } }
@media print {
  body { background: none; }
  .note { max-width: none; margin: 0; padding: 0; box-shadow: none; background: none; font-size: var(--print-size); }
  pre, blockquote, table, li { break-inside: avoid; }
  a { text-decoration: none; }
}
"#;

const RENAISSANCE_CSS: &str = r#"
.theme-renaissance { --ink: #1f1b17; --muted: #7a6f63; --accent: #9b3426; --paper: #fffdf8; --tint: #f5f0e6; --line: 1.36; --body-font: "EB Garamond", Garamond, "Times New Roman", serif; }
.theme-renaissance .note { font-variant-numeric: oldstyle-nums proportional-nums; }
.theme-renaissance p { text-align: justify; }
.theme-renaissance p + p { text-indent: 1.3em; }
.theme-renaissance .title-block { text-align: center; margin-bottom: 2.6em; }
.theme-renaissance h1 { font-weight: 400; font-size: 2.05em; line-height: 1.15; letter-spacing: .01em; margin: 0 0 .55em; }
.theme-renaissance .meta { margin: 0; font-style: italic; color: var(--muted); font-size: .95em; }
.theme-renaissance .source { font-style: normal; font-variant-caps: all-small-caps; letter-spacing: .07em; }
.theme-renaissance h2 { font-weight: 400; font-size: 1em; text-align: center; font-variant-caps: all-small-caps; letter-spacing: .12em; margin: 2.1em 0 1em; }
.theme-renaissance h3 { font-weight: 400; font-style: italic; font-size: 1.06em; margin: 1.5em 0 .45em; }
.theme-renaissance h4 { font-weight: 400; font-style: italic; font-size: 1em; margin: 1.2em 0 .3em; }
.theme-renaissance ul { list-style-type: "–\2002"; }
.theme-renaissance li::marker { color: var(--muted); }
.theme-renaissance blockquote { font-style: italic; }
.theme-renaissance blockquote em { font-style: normal; }
.theme-renaissance table { font-variant-numeric: oldstyle-nums tabular-nums; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--ink); font-size: .94em; }
.theme-renaissance thead th { font-weight: 400; font-variant-caps: all-small-caps; letter-spacing: .06em; border-bottom: .5px solid var(--ink); }
.theme-renaissance hr::after { content: "❧"; color: var(--accent); font-size: 1.25em; }
"#;

const TEXTBOOK_CSS: &str = r#"
.theme-textbook { --ink: #1c1f23; --muted: #6a7078; --accent: #2b4c6f; --paper: #ffffff; --tint: #f2f4f6; --line: 1.42; --body-font: "Source Serif 4", Georgia, serif; --sans: "Source Sans 3", "Helvetica Neue", Arial, sans-serif; }
.theme-textbook .note { font-variant-numeric: oldstyle-nums proportional-nums; }
.theme-textbook p { text-align: justify; }
.theme-textbook p + p { text-indent: 1.2em; }
.theme-textbook .title-block { margin-bottom: 2.2em; padding-bottom: .9em; border-bottom: .75pt solid var(--accent); }
.theme-textbook h1 { font-family: var(--sans); font-weight: 600; font-size: 2em; line-height: 1.12; margin: 0 0 .35em; }
.theme-textbook .meta { margin: 0; font-family: var(--sans); font-size: .86em; color: var(--muted); font-variant-numeric: lining-nums; }
.theme-textbook .source { font-variant-caps: all-small-caps; letter-spacing: .06em; }
.theme-textbook h2 { font-family: var(--sans); font-weight: 600; font-size: 1.28em; line-height: 1.2; color: var(--accent); margin: 1.8em 0 .55em; }
.theme-textbook h3 { font-family: var(--sans); font-weight: 600; font-size: 1.06em; margin: 1.4em 0 .4em; }
.theme-textbook h4 { font-weight: 400; font-style: italic; font-size: 1em; margin: 1.1em 0 .3em; }
.theme-textbook ul { list-style-type: "•\2002"; }
.theme-textbook li::marker { color: var(--accent); font-family: var(--sans); font-weight: 600; }
.theme-textbook blockquote { margin-left: 0; padding-left: 1em; border-left: 2px solid var(--accent); color: #33383e; }
.theme-textbook table { font-family: var(--sans); font-size: .9em; border-top: 1px solid var(--accent); border-bottom: 1px solid var(--accent); font-variant-numeric: lining-nums tabular-nums; }
.theme-textbook thead th { font-weight: 600; border-bottom: .5px solid var(--accent); }
.theme-textbook tbody tr + tr td { border-top: .5px solid #dde1e6; }
.theme-textbook hr { width: 4em; margin: 1.6em auto; border-top: .75pt solid var(--accent); }
"#;

const MODERN_CSS: &str = r#"
.theme-modern { --ink: #1d1d1f; --muted: #6e6e73; --accent: #1d1d1f; --paper: #ffffff; --tint: #f4f4f5; --line: 1.55; --body-font: "Inter", "Helvetica Neue", Arial, sans-serif; }
.theme-modern p + p { margin-top: .85em; }
.theme-modern .title-block { margin-bottom: 2.6em; }
.theme-modern h1 { font-weight: 600; font-size: 2.15em; line-height: 1.1; letter-spacing: -.022em; margin: 0 0 .45em; }
.theme-modern .meta { margin: 0; font-size: .86em; color: var(--muted); }
.theme-modern h2 { font-weight: 600; font-size: 1.32em; line-height: 1.25; letter-spacing: -.012em; margin: 2em 0 .55em; }
.theme-modern h3 { font-weight: 600; font-size: 1.06em; margin: 1.5em 0 .4em; }
.theme-modern h4 { font-weight: 600; font-size: 1em; color: var(--muted); margin: 1.2em 0 .3em; }
.theme-modern ul, .theme-modern ol { margin: .85em 0; }
.theme-modern li::marker { color: var(--muted); }
.theme-modern blockquote { margin-left: 0; padding-left: 1.1em; border-left: 2px solid #d9d9de; color: #48484d; }
.theme-modern table { font-size: .92em; }
.theme-modern thead th { font-weight: 600; border-bottom: 1px solid var(--ink); }
.theme-modern td { border-bottom: .5px solid #e3e3e8; }
.theme-modern hr { border-top: 1px solid #e3e3e8; margin: 1.8em 0; }
"#;

fn css(note: &Note) -> String {
    let g = &note.geometry;
    let theme = note.style.theme;
    let (measure_em, screen_px) = match theme {
        Theme::Renaissance => (29.0, 19.5),
        Theme::Textbook => (32.0, 17.5),
        Theme::Modern => (34.0, 16.0),
    };
    let mut s = String::new();
    let _ = writeln!(
        s,
        ":root {{ --measure: {measure_em}em; --screen-size: {screen_px}px; --print-size: {:.2}pt; }}",
        g.size_pt
    );
    s.push_str(BASE_CSS);
    s.push_str(match theme {
        Theme::Renaissance => RENAISSANCE_CSS,
        Theme::Textbook => TEXTBOOK_CSS,
        Theme::Modern => MODERN_CSS,
    });

    // Paged media: size, margins, running heads. Browsers that support margin boxes (Chrome
    // 131+, WeasyPrint, Prince, Paged.js) print the title and the folio; page 1 has neither.
    let title = css_string(&note.running_title);
    let (head_font, head_style, folio_style) = match theme {
        Theme::Renaissance => (
            "\"EB Garamond\", serif",
            "font-size: 7.6pt; text-transform: uppercase; letter-spacing: .18em; color: #6f655b;",
            "font-size: 10pt; font-variant-numeric: oldstyle-nums;",
        ),
        Theme::Textbook => (
            "\"Source Sans 3\", sans-serif",
            "font-size: 6.8pt; text-transform: uppercase; letter-spacing: .12em; color: #6a7078;",
            "font-size: 8.5pt; font-weight: 600; color: #2b4c6f;",
        ),
        Theme::Modern => (
            "\"Inter\", sans-serif",
            "font-size: 6.8pt; text-transform: uppercase; letter-spacing: .12em; color: #8e8e93;",
            "font-size: 7.5pt; color: #6e6e73;",
        ),
    };
    let (head_box, folio_box) = match theme {
        Theme::Renaissance => ("top-center", "bottom-center"),
        Theme::Textbook => ("top-left", "top-right"),
        Theme::Modern => ("top-left", "bottom-right"),
    };
    let _ = write!(
        s,
        "\n@page {{\n  size: {w:.1}mm {h:.1}mm;\n  margin: {t:.1}mm {sd:.1}mm {b:.1}mm {sd:.1}mm;\n  \
         @{head_box} {{ content: {title}; font-family: {head_font}; {head_style} vertical-align: bottom; padding-bottom: 5mm; }}\n  \
         @{folio_box} {{ content: counter(page); font-family: {head_font}; {folio_style} }}\n}}\n\
         @page :first {{ @{head_box} {{ content: none; }} @{folio_box} {{ content: none; }} }}\n",
        w = g.width,
        h = g.height,
        t = g.top,
        b = g.bottom,
        sd = g.side,
    );
    if g.columns > 1 {
        let _ = writeln!(
            s,
            "@media print {{ .note-body {{ column-count: {}; column-gap: {:.1}mm; }} }}",
            g.columns, g.gutter
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaping() {
        assert_eq!(esc("<a href=\"x\">&'"), "&lt;a href=&quot;x&quot;&gt;&amp;&#39;");
        assert_eq!(css_string("a\"b\\c</style>"), "\"a\\\"b\\\\c\\3C /style>\"");
        assert!(!safe_url(" JavaScript:alert(1)"));
        assert!(safe_url("https://example.com"));
    }
}
