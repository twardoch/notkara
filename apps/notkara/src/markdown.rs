//! Markdown → a flat list of styled blocks for the notes viewer. Pure (no egui), so it is
//! unit-tested; [`crate::viewer`] lays the blocks out once per width and paints only what is
//! on screen.
//!
//! Covered: headings, paragraphs, bold/italic/strikethrough, inline code, links, bullet,
//! numbered and task lists (nested), block quotes (nested), code blocks, rules and tables.
//! Images show their alt text; HTML is dropped (a `<br>` becomes a line break).

use pulldown_cmark::{Alignment, Event, HeadingLevel, Options, Parser, Tag, TagEnd};

/// A piece of text with one style.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Run {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub strike: bool,
    pub code: bool,
    /// The link target, when the run is (part of) a link.
    pub link: Option<String>,
}

impl Run {
    fn same_style(&self, other: &Run) -> bool {
        self.bold == other.bold
            && self.italic == other.italic
            && self.strike == other.strike
            && self.code == other.code
            && self.link == other.link
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Heading { level: u8, runs: Vec<Run> },
    /// `depth`: list nesting; `quote`: block-quote nesting; `marker`: the bullet or number of
    /// the list item this paragraph starts.
    Paragraph { runs: Vec<Run>, depth: u8, quote: u8, marker: Option<String> },
    Code { text: String, depth: u8, quote: u8 },
    Rule,
    Table { align: Vec<Align>, header: Vec<Vec<Run>>, rows: Vec<Vec<Vec<Run>>> },
}

/// The text of some runs without styles.
#[cfg(test)]
pub fn plain(runs: &[Run]) -> String {
    runs.iter().map(|r| r.text.as_str()).collect()
}

/// True when a paragraph starts with a bold speaker label: `**Anna:** …` or `**Anna**: …`.
pub fn starts_with_speaker(runs: &[Run]) -> bool {
    let Some(first) = runs.first() else { return false };
    if !first.bold || first.code || first.text.trim().is_empty() {
        return false;
    }
    let label = first.text.trim_end();
    // A label is short: a name, not a bold sentence.
    let short = label.chars().count() <= 40;
    short && (label.ends_with(':') || runs.get(1).is_some_and(|r| !r.bold && r.text.starts_with(':')))
}

/// Bullets by nesting level.
const BULLETS: [&str; 3] = ["•", "◦", "▪"];

#[derive(Default)]
struct Builder {
    blocks: Vec<Block>,
    /// The inline content being collected (a paragraph or heading).
    runs: Option<Vec<Run>>,
    heading: Option<u8>,
    bold: u32,
    italic: u32,
    strike: u32,
    links: Vec<String>,
    /// One entry per open list: the next number (`None` for bullets).
    lists: Vec<Option<u64>>,
    /// The marker for the next block (a list item just started).
    marker: Option<String>,
    quote: u8,
    code: Option<String>,
    table: Option<TableBuild>,
}

#[derive(Default)]
struct TableBuild {
    align: Vec<Align>,
    header: Vec<Vec<Run>>,
    rows: Vec<Vec<Vec<Run>>>,
    row: Vec<Vec<Run>>,
    cell: Option<Vec<Run>>,
}

fn push_run(runs: &mut Vec<Run>, run: Run) {
    if run.text.is_empty() {
        return;
    }
    match runs.last_mut() {
        Some(last) if last.same_style(&run) => last.text.push_str(&run.text),
        _ => runs.push(run),
    }
}

impl Builder {
    fn depth(&self) -> u8 {
        self.lists.len().min(u8::MAX as usize) as u8
    }

    fn styled(&self, text: &str, code: bool) -> Run {
        Run {
            text: text.to_owned(),
            bold: self.bold > 0,
            italic: self.italic > 0,
            strike: self.strike > 0,
            code,
            link: self.links.last().cloned(),
        }
    }

    fn text(&mut self, text: &str, code: bool) {
        if let Some(c) = &mut self.code {
            c.push_str(text);
            return;
        }
        let run = self.styled(text, code);
        if let Some(t) = &mut self.table {
            if let Some(cell) = &mut t.cell {
                push_run(cell, run);
            }
            return;
        }
        // Text straight inside a (tight) list item has no paragraph around it.
        push_run(self.runs.get_or_insert_with(Vec::new), run);
    }

    /// End the paragraph or heading being collected.
    fn flush(&mut self) {
        let Some(mut runs) = self.runs.take() else { return };
        // Drop the spaces a soft break left at the end.
        if let Some(last) = runs.last_mut() {
            let trimmed = last.text.trim_end().len();
            last.text.truncate(trimmed);
        }
        runs.retain(|r| !r.text.is_empty());
        if let Some(level) = self.heading {
            if !runs.is_empty() {
                self.blocks.push(Block::Heading { level, runs });
            }
            return;
        }
        let marker = self.marker.take();
        if runs.is_empty() && marker.is_none() {
            return;
        }
        self.blocks.push(Block::Paragraph { runs, depth: self.depth(), quote: self.quote, marker });
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => {
                self.flush();
                self.runs = Some(Vec::new());
            }
            Tag::Heading { level, .. } => {
                self.flush();
                self.heading = Some(heading_level(level));
                self.runs = Some(Vec::new());
            }
            Tag::BlockQuote(_) => {
                self.flush();
                self.quote = self.quote.saturating_add(1);
            }
            Tag::CodeBlock(_) => {
                self.flush();
                self.code = Some(String::new());
            }
            Tag::List(start) => {
                self.flush();
                self.lists.push(start);
            }
            Tag::Item => {
                self.flush();
                let level = self.lists.len().saturating_sub(1);
                self.marker = Some(match self.lists.last_mut() {
                    Some(Some(n)) => {
                        let m = format!("{n}.");
                        *n += 1;
                        m
                    }
                    _ => BULLETS[level % BULLETS.len()].to_owned(),
                });
            }
            Tag::Table(align) => {
                self.flush();
                let align = align
                    .into_iter()
                    .map(|a| match a {
                        Alignment::Center => Align::Center,
                        Alignment::Right => Align::Right,
                        Alignment::Left | Alignment::None => Align::Left,
                    })
                    .collect();
                self.table = Some(TableBuild { align, ..TableBuild::default() });
            }
            Tag::TableHead | Tag::TableRow => {
                if let Some(t) = &mut self.table {
                    t.row.clear();
                }
            }
            Tag::TableCell => {
                if let Some(t) = &mut self.table {
                    t.cell = Some(Vec::new());
                }
            }
            Tag::Emphasis | Tag::Image { .. } => self.italic += 1,
            Tag::Strong => self.bold += 1,
            Tag::Strikethrough => self.strike += 1,
            Tag::Link { dest_url, .. } => self.links.push(dest_url.to_string()),
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph | TagEnd::Item => self.flush(),
            TagEnd::Heading(_) => {
                self.flush();
                self.heading = None;
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.quote = self.quote.saturating_sub(1);
            }
            TagEnd::CodeBlock => {
                if let Some(mut text) = self.code.take() {
                    while text.ends_with('\n') {
                        text.pop();
                    }
                    // A code block may be the first thing in a list item.
                    self.marker = None;
                    self.blocks.push(Block::Code { text, depth: self.depth(), quote: self.quote });
                }
            }
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
            }
            TagEnd::TableCell => {
                if let Some(t) = &mut self.table
                    && let Some(cell) = t.cell.take()
                {
                    t.row.push(cell);
                }
            }
            TagEnd::TableHead => {
                if let Some(t) = &mut self.table {
                    t.header = std::mem::take(&mut t.row);
                }
            }
            TagEnd::TableRow => {
                if let Some(t) = &mut self.table {
                    let row = std::mem::take(&mut t.row);
                    t.rows.push(row);
                }
            }
            TagEnd::Table => {
                if let Some(t) = self.table.take() {
                    self.blocks.push(Block::Table { align: t.align, header: t.header, rows: t.rows });
                }
            }
            TagEnd::Emphasis | TagEnd::Image => self.italic = self.italic.saturating_sub(1),
            TagEnd::Strong => self.bold = self.bold.saturating_sub(1),
            TagEnd::Strikethrough => self.strike = self.strike.saturating_sub(1),
            TagEnd::Link => {
                self.links.pop();
            }
            _ => {}
        }
    }
}

fn heading_level(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

/// Parse Markdown into blocks.
pub fn parse(src: &str) -> Vec<Block> {
    let options = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let mut b = Builder::default();
    for event in Parser::new_ext(src, options) {
        match event {
            Event::Start(tag) => b.start(tag),
            Event::End(tag) => b.end(tag),
            Event::Text(t) => b.text(&t, false),
            Event::Code(t) => b.text(&t, true),
            Event::InlineMath(t) | Event::DisplayMath(t) => b.text(&t, true),
            Event::SoftBreak => b.text(" ", false),
            Event::HardBreak => b.text("\n", false),
            Event::InlineHtml(t) | Event::Html(t) => {
                if t.trim().trim_end_matches('>').trim_end_matches('/').trim().eq_ignore_ascii_case("<br") {
                    b.text("\n", false);
                }
            }
            Event::FootnoteReference(t) => b.text(&format!("[{t}]"), false),
            Event::TaskListMarker(done) => b.marker = Some(if done { "☑" } else { "☐" }.to_owned()),
            Event::Rule => {
                b.flush();
                b.blocks.push(Block::Rule);
            }
        }
    }
    b.flush();
    b.blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn para(block: &Block) -> (&[Run], u8, u8, Option<&str>) {
        match block {
            Block::Paragraph { runs, depth, quote, marker } => (runs, *depth, *quote, marker.as_deref()),
            other => panic!("not a paragraph: {other:?}"),
        }
    }

    #[test]
    fn headings_and_inline_styles() {
        let blocks = parse("# Spotkanie\n\nZwykły **gruby** i *pochyły* `kod` ~~nie~~ [link](https://example.com).\n");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], Block::Heading { level: 1, runs: vec![Run { text: "Spotkanie".into(), ..Run::default() }] });
        let (runs, depth, quote, marker) = para(&blocks[1]);
        assert_eq!((depth, quote, marker), (0, 0, None));
        assert_eq!(plain(runs), "Zwykły gruby i pochyły kod nie link.");
        assert!(runs.iter().any(|r| r.bold && r.text == "gruby"));
        assert!(runs.iter().any(|r| r.italic && r.text == "pochyły"));
        assert!(runs.iter().any(|r| r.code && r.text == "kod"));
        assert!(runs.iter().any(|r| r.strike && r.text == "nie"));
        assert!(runs.iter().any(|r| r.link.as_deref() == Some("https://example.com") && r.text == "link"));
    }

    #[test]
    fn soft_breaks_join_lines_and_hard_breaks_keep_them() {
        let blocks = parse("jeden\ndwa  \ntrzy\n");
        assert_eq!(plain(para(&blocks[0]).0), "jeden dwa\ntrzy");
    }

    #[test]
    fn lists_nest_and_number() {
        let blocks = parse("- a\n- b\n  1. x\n  2. y\n- c\n\n3. three\n4. four\n");
        let items: Vec<_> = blocks.iter().map(para).map(|(r, d, _, m)| (plain(r), d, m.map(str::to_owned))).collect();
        assert_eq!(
            items,
            vec![
                ("a".into(), 1, Some("•".into())),
                ("b".into(), 1, Some("•".into())),
                ("x".into(), 2, Some("1.".into())),
                ("y".into(), 2, Some("2.".into())),
                ("c".into(), 1, Some("•".into())),
                ("three".into(), 1, Some("3.".into())),
                ("four".into(), 1, Some("4.".into())),
            ]
        );
    }

    #[test]
    fn loose_items_mark_only_their_first_paragraph() {
        let blocks = parse("- first\n\n  more\n\n- second\n");
        let markers: Vec<_> = blocks.iter().map(|b| para(b).3.map(str::to_owned)).collect();
        assert_eq!(markers, vec![Some("•".into()), None, Some("•".into())]);
    }

    #[test]
    fn tasks_quotes_code_rules() {
        let blocks = parse("- [x] zrobione\n- [ ] do zrobienia\n\n> cytat\n> > głębiej\n\n```\nlet a = 1;\n```\n\n---\n");
        assert_eq!(para(&blocks[0]).3, Some("☑"));
        assert_eq!(para(&blocks[1]).3, Some("☐"));
        assert_eq!(para(&blocks[2]).2, 1);
        assert_eq!(para(&blocks[3]).2, 2);
        assert_eq!(blocks[4], Block::Code { text: "let a = 1;".into(), depth: 0, quote: 0 });
        assert_eq!(blocks[5], Block::Rule);
    }

    #[test]
    fn tables() {
        let blocks = parse("| Kto | Co |\n|:----|---:|\n| Anna | budżet |\n| Piotr | **termin** |\n");
        let Block::Table { align, header, rows } = &blocks[0] else { panic!("no table: {blocks:?}") };
        assert_eq!(align, &[Align::Left, Align::Right]);
        assert_eq!(header.iter().map(|c| plain(c)).collect::<Vec<_>>(), ["Kto", "Co"]);
        assert_eq!(rows.len(), 2);
        assert!(rows[1][1][0].bold);
    }

    #[test]
    fn speaker_labels() {
        let label = |src: &str| starts_with_speaker(para(&parse(src)[0]).0);
        assert!(label("**Anna:** Dzień dobry."));
        assert!(label("**Anna**: Dzień dobry."));
        assert!(!label("Anna: Dzień dobry."));
        assert!(!label("**To jest bardzo ważne zdanie, które jest pogrubione w całości i długie:** tak"));
        assert!(!label("**Uwaga** to nie etykieta"));
    }

    #[test]
    fn html_is_dropped_but_br_breaks() {
        let blocks = parse("a<br>b <span>c</span>\n");
        assert_eq!(plain(para(&blocks[0]).0), "a\nb c");
    }
}
