//! A small document model built from Markdown, shared by the HTML and the Typst writers.
//!
//! Notes come from an LLM, so the model covers what such notes contain: headings, paragraphs,
//! lists, block quotes, tables, code, rules and the usual inline markup. Anything exotic
//! (raw HTML, images, footnotes) degrades to plain text.

use pulldown_cmark::{Alignment, CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};

use crate::typo::Typo;

/// Inline content.
#[derive(Debug, Clone, PartialEq)]
pub enum Inline {
    Text(String),
    Code(String),
    Emph(Vec<Inline>),
    Strong(Vec<Inline>),
    Strike(Vec<Inline>),
    Link { url: String, body: Vec<Inline> },
    SoftBreak,
    HardBreak,
}

/// Column alignment of a table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Auto,
    Left,
    Center,
    Right,
}

/// Block content.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// Level 2..=4 (level 1 is the title; further level-1 headings are demoted to 2).
    Heading { level: u8, body: Vec<Inline> },
    Para(Vec<Inline>),
    List { start: Option<u64>, tight: bool, items: Vec<Vec<Block>> },
    Quote(Vec<Block>),
    Code { lang: String, text: String },
    Rule,
    Table { aligns: Vec<Align>, head: Vec<Vec<Inline>>, rows: Vec<Vec<Vec<Inline>>> },
}

/// A parsed note: the leading `# Title` (if any) and the body.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Doc {
    pub title: Option<String>,
    pub blocks: Vec<Block>,
}

impl Doc {
    /// Parses Markdown and applies language-aware typography (quotes, dashes, non-breaking
    /// spaces) to all text.
    pub fn parse(markdown: &str, lang: &str) -> Doc {
        let mut blocks = build(markdown);
        let mut title = None;
        if let Some(Block::Heading { level: 1, body }) = blocks.first() {
            let t = plain_text(body);
            let t = t.trim();
            if !t.is_empty() {
                title = Some(t.to_string());
            }
            blocks.remove(0);
        }
        for b in &mut blocks {
            demote(b);
        }
        let mut doc = Doc { title, blocks };
        doc.typeset(lang);
        doc
    }

    fn typeset(&mut self, lang: &str) {
        if let Some(t) = &self.title {
            self.title = Some(Typo::new(lang).run(t));
        }
        for b in &mut self.blocks {
            typeset_block(b, lang);
        }
    }
}

/// Concatenated text of inline content (for titles and alt texts).
pub fn plain_text(inlines: &[Inline]) -> String {
    let mut s = String::new();
    fn walk(v: &[Inline], s: &mut String) {
        for i in v {
            match i {
                Inline::Text(t) | Inline::Code(t) => s.push_str(t),
                Inline::Emph(c) | Inline::Strong(c) | Inline::Strike(c) => walk(c, s),
                Inline::Link { body, .. } => walk(body, s),
                Inline::SoftBreak | Inline::HardBreak => s.push(' '),
            }
        }
    }
    walk(inlines, &mut s);
    s
}

fn demote(b: &mut Block) {
    match b {
        Block::Heading { level, .. } => *level = (*level).clamp(2, 4),
        Block::List { items, .. } => items.iter_mut().flatten().for_each(demote),
        Block::Quote(c) => c.iter_mut().for_each(demote),
        _ => {}
    }
}

fn typeset_block(b: &mut Block, lang: &str) {
    match b {
        Block::Heading { body, .. } | Block::Para(body) => typeset_inlines(body, &mut Typo::new(lang)),
        Block::List { items, .. } => items.iter_mut().flatten().for_each(|b| typeset_block(b, lang)),
        Block::Quote(c) => c.iter_mut().for_each(|b| typeset_block(b, lang)),
        Block::Table { head, rows, .. } => {
            for cell in head.iter_mut().chain(rows.iter_mut().flatten()) {
                typeset_inlines(cell, &mut Typo::new(lang));
            }
        }
        Block::Code { .. } | Block::Rule => {}
    }
}

fn typeset_inlines(v: &mut [Inline], typo: &mut Typo) {
    for i in v {
        match i {
            Inline::Text(t) => *t = typo.run(t),
            Inline::Code(_) => typo.note('x'),
            Inline::Emph(c) | Inline::Strong(c) | Inline::Strike(c) => typeset_inlines(c, typo),
            Inline::Link { body, .. } => typeset_inlines(body, typo),
            Inline::SoftBreak | Inline::HardBreak => typo.note(' '),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Event stream → tree

enum Frame {
    /// The document, a list item or a block quote: collects blocks (and loose inlines of
    /// tight list items, which become an implicit paragraph).
    Blocks { blocks: Vec<Block>, inlines: Vec<Inline>, explicit_par: bool },
    Para(Vec<Inline>),
    Heading(u8, Vec<Inline>),
    Emph(Vec<Inline>),
    Strong(Vec<Inline>),
    Strike(Vec<Inline>),
    Link(String, Vec<Inline>),
    /// Images keep only their alt text (in italics).
    Image(Vec<Inline>),
    Code(String, String),
    List { start: Option<u64>, items: Vec<Vec<Block>>, tight: bool },
    Table { aligns: Vec<Align>, head: Vec<Vec<Inline>>, rows: Vec<Vec<Vec<Inline>>> },
    Row(Vec<Vec<Inline>>),
    Cell(Vec<Inline>),
    /// Containers whose content is flattened into the parent (footnote definitions, HTML
    /// blocks, definition lists, metadata).
    Transparent,
}

enum Node {
    Inline(Inline),
    Block(Block),
    None,
}

fn build(markdown: &str) -> Vec<Block> {
    let opts = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH;
    let mut stack: Vec<Frame> = vec![Frame::Blocks { blocks: vec![], inlines: vec![], explicit_par: false }];

    for ev in Parser::new_ext(markdown, opts) {
        match ev {
            Event::Start(tag) => stack.push(match tag {
                Tag::Paragraph => Frame::Para(vec![]),
                Tag::Heading { level, .. } => Frame::Heading(heading_level(level), vec![]),
                Tag::BlockQuote(_) | Tag::Item => {
                    Frame::Blocks { blocks: vec![], inlines: vec![], explicit_par: false }
                }
                Tag::CodeBlock(kind) => {
                    let lang = match kind {
                        CodeBlockKind::Fenced(l) => l.split_whitespace().next().unwrap_or("").to_string(),
                        CodeBlockKind::Indented => String::new(),
                    };
                    Frame::Code(lang, String::new())
                }
                Tag::List(start) => Frame::List { start, items: vec![], tight: true },
                Tag::Table(aligns) => Frame::Table {
                    aligns: aligns
                        .into_iter()
                        .map(|a| match a {
                            Alignment::None => Align::Auto,
                            Alignment::Left => Align::Left,
                            Alignment::Center => Align::Center,
                            Alignment::Right => Align::Right,
                        })
                        .collect(),
                    head: vec![],
                    rows: vec![],
                },
                Tag::TableHead | Tag::TableRow => Frame::Row(vec![]),
                Tag::TableCell => Frame::Cell(vec![]),
                Tag::Emphasis => Frame::Emph(vec![]),
                Tag::Strong => Frame::Strong(vec![]),
                Tag::Strikethrough => Frame::Strike(vec![]),
                Tag::Link { dest_url, .. } => Frame::Link(dest_url.to_string(), vec![]),
                Tag::Image { .. } => Frame::Image(vec![]),
                _ => Frame::Transparent,
            }),
            Event::End(end) => {
                let frame = stack.pop().expect("unbalanced Markdown events");
                let node = finish(frame, &end, &mut stack);
                attach(&mut stack, node);
            }
            Event::Text(t) => push_text(&mut stack, &t),
            Event::Code(t) => attach(&mut stack, Node::Inline(Inline::Code(t.to_string()))),
            Event::InlineMath(t) | Event::DisplayMath(t) => push_text(&mut stack, &t),
            Event::Html(t) | Event::InlineHtml(t) => push_text(&mut stack, &t),
            Event::FootnoteReference(l) => push_text(&mut stack, &format!("[{l}]")),
            Event::SoftBreak => attach(&mut stack, Node::Inline(Inline::SoftBreak)),
            Event::HardBreak => attach(&mut stack, Node::Inline(Inline::HardBreak)),
            Event::Rule => attach(&mut stack, Node::Block(Block::Rule)),
            Event::TaskListMarker(done) => push_text(&mut stack, if done { "☑ " } else { "☐ " }),
        }
    }
    // Close anything left open (pulldown-cmark balances events, so normally just the root).
    while stack.len() > 1 {
        let frame = stack.pop().unwrap();
        let node = finish(frame, &TagEnd::Paragraph, &mut stack);
        attach(&mut stack, node);
    }
    match stack.pop() {
        Some(Frame::Blocks { mut blocks, inlines, .. }) => {
            if !inlines.is_empty() {
                blocks.push(Block::Para(inlines));
            }
            blocks
        }
        _ => vec![],
    }
}

fn heading_level(l: HeadingLevel) -> u8 {
    match l {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        _ => 4,
    }
}

fn push_text(stack: &mut [Frame], t: &str) {
    if let Some(Frame::Code(_, buf)) = stack.last_mut() {
        buf.push_str(t);
        return;
    }
    attach(stack, Node::Inline(Inline::Text(t.to_string())));
}

fn finish(frame: Frame, _end: &TagEnd, stack: &mut [Frame]) -> Node {
    match frame {
        Frame::Para(v) => {
            // Inside a list item: remember the item has real paragraphs (a loose list).
            if let Some(Frame::Blocks { explicit_par, .. }) = stack.last_mut() {
                *explicit_par = true;
            }
            if v.is_empty() { Node::None } else { Node::Block(Block::Para(v)) }
        }
        Frame::Heading(level, body) => Node::Block(Block::Heading { level, body }),
        Frame::Emph(v) => Node::Inline(Inline::Emph(v)),
        Frame::Strong(v) => Node::Inline(Inline::Strong(v)),
        Frame::Strike(v) => Node::Inline(Inline::Strike(v)),
        Frame::Link(url, body) => Node::Inline(Inline::Link { url, body }),
        Frame::Image(alt) => Node::Inline(Inline::Emph(alt)),
        Frame::Code(lang, mut text) => {
            if text.ends_with('\n') {
                text.pop();
            }
            Node::Block(Block::Code { lang, text })
        }
        Frame::Blocks { mut blocks, inlines, explicit_par } => {
            if !inlines.is_empty() {
                blocks.push(Block::Para(inlines));
            }
            match stack.last_mut() {
                Some(Frame::List { items, tight, .. }) => {
                    if explicit_par {
                        *tight = false;
                    }
                    items.push(blocks);
                    Node::None
                }
                _ => Node::Block(Block::Quote(blocks)),
            }
        }
        Frame::List { start, items, tight } => Node::Block(Block::List { start, tight, items }),
        Frame::Table { aligns, head, rows } => Node::Block(Block::Table { aligns, head, rows }),
        Frame::Row(cells) => {
            if let Some(Frame::Table { head, rows, .. }) = stack.last_mut() {
                if head.is_empty() && rows.is_empty() && matches!(_end, TagEnd::TableHead) {
                    *head = cells;
                } else {
                    rows.push(cells);
                }
            }
            Node::None
        }
        Frame::Cell(v) => {
            if let Some(Frame::Row(cells)) = stack.last_mut() {
                cells.push(v);
            }
            Node::None
        }
        Frame::Transparent => Node::None,
    }
}

fn attach(stack: &mut [Frame], node: Node) {
    let Some(top) = stack.last_mut() else { return };
    match node {
        Node::None => {}
        Node::Inline(i) => match top {
            Frame::Blocks { inlines, .. } => inlines.push(i),
            Frame::Para(v)
            | Frame::Heading(_, v)
            | Frame::Emph(v)
            | Frame::Strong(v)
            | Frame::Strike(v)
            | Frame::Link(_, v)
            | Frame::Image(v)
            | Frame::Cell(v) => v.push(i),
            Frame::Code(_, buf) => {
                if let Inline::Text(t) = i {
                    buf.push_str(&t)
                }
            }
            Frame::List { .. } | Frame::Table { .. } | Frame::Row(_) | Frame::Transparent => {}
        },
        Node::Block(b) => match top {
            Frame::Blocks { blocks, inlines, .. } => {
                if !inlines.is_empty() {
                    blocks.push(Block::Para(std::mem::take(inlines)));
                }
                blocks.push(b);
            }
            // A block inside a transparent container (e.g. a footnote definition): hand it to
            // the nearest block container below.
            _ => {
                let n = stack.len();
                if n >= 2 {
                    attach(&mut stack[..n - 1], Node::Block(b));
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_is_extracted_and_headings_demoted() {
        let d = Doc::parse("# Hello\n\nText.\n\n# Again\n\n##### Deep", "en");
        assert_eq!(d.title.as_deref(), Some("Hello"));
        assert!(matches!(d.blocks[1], Block::Heading { level: 2, .. }));
        assert!(matches!(d.blocks[2], Block::Heading { level: 4, .. }));
    }

    #[test]
    fn tight_and_loose_lists() {
        let d = Doc::parse("- a\n- b\n", "en");
        assert!(matches!(&d.blocks[0], Block::List { tight: true, items, .. } if items.len() == 2));
        let d = Doc::parse("1. a\n\n2. b\n", "en");
        assert!(matches!(&d.blocks[0], Block::List { tight: false, start: Some(1), .. }));
    }

    #[test]
    fn tables_parse() {
        let d = Doc::parse("| a | b |\n|:--|--:|\n| 1 | 2 |\n| 3 | 4 |\n", "en");
        match &d.blocks[0] {
            Block::Table { aligns, head, rows } => {
                assert_eq!(aligns, &[Align::Left, Align::Right]);
                assert_eq!(head.len(), 2);
                assert_eq!(rows.len(), 2);
            }
            b => panic!("not a table: {b:?}"),
        }
    }
}
