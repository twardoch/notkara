//! The notes viewer: the Markdown notes of one entry, typeset in the window in place of the
//! journal (like the settings sheet).
//!
//! The file is parsed once ([`crate::markdown`]); the blocks are laid out once per width
//! (and theme and scale) into positioned text jobs, and each frame only the blocks inside the
//! viewport are drawn, so a two-hour meeting (≈15k words) scrolls smoothly. egui's galley cache
//! makes re-laying out the visible jobs nearly free.

use crate::markdown::{self, Align as CellAlign, Block, Run};
use crate::style;
use crate::tr;
use eframe::egui::{self, Color32, FontFamily, FontId, Key, RichText, Stroke, TextFormat, Theme, Vec2, pos2, vec2};
use egui::text::LayoutJob;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The longest line: about 75 characters of body text.
const MEASURE: f32 = 600.0;
const BODY: f32 = 14.0;
const BODY_LEADING: f32 = 22.5;
const LIST_INDENT: f32 = 22.0;
const QUOTE_INDENT: f32 = 16.0;
const SIDE: f32 = 18.0;

/// What the header asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewerAction {
    Back,
}

pub struct NoteView {
    pub entry_id: String,
    /// The Markdown file shown.
    pub path: PathBuf,
    title: String,
    subtitle: String,
    modified: Option<SystemTime>,
    doc: Result<Vec<Block>, String>,
    layout: Option<DocLayout>,
    /// The scroll position and viewport height of the last frame (for the keys).
    offset: f32,
    viewport: f32,
    /// A scroll position to go to on the next frame.
    jump: Option<f32>,
}

impl NoteView {
    pub fn open(entry_id: &str, path: PathBuf, title: String, subtitle: String) -> NoteView {
        let mut v = NoteView {
            entry_id: entry_id.to_owned(),
            path,
            title,
            subtitle,
            modified: None,
            doc: Ok(Vec::new()),
            layout: None,
            offset: 0.0,
            viewport: 0.0,
            jump: None,
        };
        v.load();
        v
    }

    fn load(&mut self) {
        self.modified = modified(&self.path);
        self.doc = std::fs::read_to_string(&self.path).map(|s| markdown::parse(&s)).map_err(|e| e.to_string());
        self.layout = None;
    }

    /// The entry changed: follow a renamed file or a rewritten one, and the new title.
    pub fn refresh(&mut self, path: PathBuf, title: String, subtitle: String) {
        self.title = title;
        self.subtitle = subtitle;
        if path != self.path || modified(&path) != self.modified {
            self.path = path;
            self.load();
        }
    }

    /// Scroll to the bottom on the next frame.
    pub fn scroll_to_end(&mut self) {
        self.jump = Some(f32::INFINITY);
    }

    pub fn show(&mut self, ui: &mut egui::Ui) -> Option<ViewerAction> {
        let mut action = None;
        self.header(ui, &mut action);
        ui.add_space(2.0);
        let line = ui.visuals().widgets.noninteractive.bg_stroke;
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), egui::Sense::hover());
        ui.painter().hline(rect.x_range(), rect.center().y, line);
        match &self.doc {
            Err(e) => {
                ui.add_space(20.0);
                let text = tr!("viewer.read_failed", error = e);
                ui.vertical_centered(|ui| ui.label(RichText::new(text).color(ui.visuals().weak_text_color())));
            }
            Ok(_) => self.body(ui),
        }
        action
    }

    fn header(&mut self, ui: &mut egui::Ui, action: &mut Option<ViewerAction>) {
        egui::Sides::new().shrink_left().height(36.0).show(
            ui,
            |ui| {
                let back = ui
                    .add(egui::Button::new(RichText::new("←").size(17.0)).frame(false))
                    .on_hover_text(format!("{} (Esc)", tr!("viewer.back")));
                if back.clicked() {
                    *action = Some(ViewerAction::Back);
                }
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    ui.add(egui::Label::new(RichText::new(&self.title).family(style::semibold()).size(14.0).color(ui.visuals().strong_text_color())).truncate());
                    if !self.subtitle.is_empty() {
                        ui.add(
                            egui::Label::new(RichText::new(&self.subtitle).size(11.0).color(ui.visuals().weak_text_color()))
                                .truncate(),
                        );
                    }
                });
            },
            |ui| {
                let icon = |ui: &mut egui::Ui, s: &str| ui.add(egui::Button::new(RichText::new(s).size(14.0)).frame(false));
                if icon(ui, "🗀").on_hover_text(tr!("journal.open_folder")).clicked() {
                    crate::app::reveal(&self.path, true);
                }
                if icon(ui, "↗").on_hover_text(tr!("viewer.open_app")).clicked() {
                    crate::app::reveal(&self.path, false);
                }
            },
        );
    }

    fn body(&mut self, ui: &mut egui::Ui) {
        let Ok(blocks) = &self.doc else { return };
        let width = (ui.available_width() - 2.0 * SIDE).clamp(120.0, MEASURE);
        let theme = ui.ctx().theme();
        let key = LayoutKey { width: width.round() as i32, dark: theme == Theme::Dark, ppp: (ui.ctx().pixels_per_point() * 100.0) as i32 };
        if self.layout.as_ref().is_none_or(|l| l.key != key) {
            let palette = Palette::new(ui.visuals(), theme);
            self.layout = Some(DocLayout::new(ui, blocks, width, key, &palette));
        }
        let Some(layout) = &self.layout else { return };

        // Keys scroll the page when nothing else wants them.
        let max = (layout.height - self.viewport).max(0.0);
        let mut jump = self.jump.take().map(|y| y.clamp(0.0, max));
        if !ui.ctx().egui_wants_keyboard_input() {
            let page = (self.viewport - 40.0).max(40.0);
            ui.input(|i| {
                let step = if i.key_pressed(Key::PageDown) || (i.key_pressed(Key::Space) && !i.modifiers.shift) {
                    Some(page)
                } else if i.key_pressed(Key::PageUp) || (i.key_pressed(Key::Space) && i.modifiers.shift) {
                    Some(-page)
                } else if i.key_pressed(Key::ArrowDown) {
                    Some(48.0)
                } else if i.key_pressed(Key::ArrowUp) {
                    Some(-48.0)
                } else {
                    None
                };
                if let Some(step) = step {
                    jump = Some((self.offset + step).clamp(0.0, max));
                } else if i.key_pressed(Key::Home) {
                    jump = Some(0.0);
                } else if i.key_pressed(Key::End) {
                    jump = Some(max);
                }
            });
        }

        let mut area = egui::ScrollArea::vertical().id_salt(("note", &self.entry_id)).auto_shrink(false);
        if let Some(y) = jump {
            area = area.vertical_scroll_offset(y);
        }
        let out = area.show_viewport(ui, |ui, viewport| {
            ui.set_height(layout.height);
            let origin = ui.max_rect().min;
            let x0 = ((ui.available_width() - layout.width) / 2.0).max(SIDE).floor();
            let origin = origin + vec2(x0, 0.0);
            let first = layout.blocks.partition_point(|b| b.top + b.height < viewport.min.y);
            for block in layout.blocks[first..].iter().take_while(|b| b.top <= viewport.max.y) {
                block.paint(ui, origin + vec2(0.0, block.top));
            }
        });
        self.offset = out.state.clamped_offset().y;
        self.viewport = out.inner_rect.height();
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

// ---------------------------------------------------------------------------------------------
// Layout

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayoutKey {
    width: i32,
    dark: bool,
    ppp: i32,
}

struct Palette {
    ink: Color32,
    strong: Color32,
    weak: Color32,
    faint: Color32,
    accent: Color32,
    link: Color32,
    code_bg: Color32,
    line: Color32,
}

impl Palette {
    fn new(v: &egui::Visuals, theme: Theme) -> Palette {
        Palette {
            ink: style::ink(theme),
            strong: v.strong_text_color(),
            weak: v.weak_text_color(),
            faint: v.weak_text_color().gamma_multiply(0.5),
            accent: style::accent(theme),
            link: v.hyperlink_color,
            code_bg: v.faint_bg_color,
            line: v.widgets.noninteractive.bg_stroke.color,
        }
    }
}

/// The base style of a block's text.
#[derive(Clone)]
struct Base {
    size: f32,
    leading: f32,
    bold: bool,
    color: Color32,
}

/// One text job at a position within its block.
struct Piece {
    at: Vec2,
    job: LayoutJob,
    /// Character ranges that are links, with their targets.
    links: Vec<(Range<usize>, String)>,
    /// Body text can be selected and copied; markers cannot.
    selectable: bool,
}

enum Deco {
    /// A vertical bar of a block quote (x, from the block's top to its bottom).
    QuoteBar(f32),
    /// A horizontal hairline at y, from x0 to x1.
    Line { y: f32, x0: f32, x1: f32 },
    /// A rounded background.
    Panel(egui::Rect),
}

struct Placed {
    top: f32,
    height: f32,
    pieces: Vec<Piece>,
    decos: Vec<Deco>,
    palette_line: Color32,
    palette_quote: Color32,
    palette_panel: Color32,
}

struct DocLayout {
    key: LayoutKey,
    width: f32,
    height: f32,
    blocks: Vec<Placed>,
}

/// A text job of runs. Bold runs use Inter SemiBold; a leading speaker label takes the accent.
fn runs_job(runs: &[Run], base: &Base, width: f32, p: &Palette) -> (LayoutJob, Vec<(Range<usize>, String)>) {
    let mut job = LayoutJob::default();
    job.wrap.max_width = width;
    let mut links = Vec::new();
    let mut chars = 0;
    let speaker = markdown::starts_with_speaker(runs);
    for (i, run) in runs.iter().enumerate() {
        let family = if run.code {
            FontFamily::Monospace
        } else if run.bold || base.bold {
            style::semibold()
        } else {
            FontFamily::Proportional
        };
        let size = if run.code { base.size * 0.88 } else { base.size };
        let mut color = if run.bold && !base.bold { p.strong } else { base.color };
        if speaker && i == 0 {
            color = p.accent;
        }
        if run.link.is_some() {
            color = p.link;
        }
        let mut format = TextFormat {
            font_id: FontId::new(size, family),
            color,
            italics: run.italic,
            line_height: Some(base.leading),
            valign: egui::Align::Center,
            ..TextFormat::default()
        };
        if run.code {
            format.background = p.code_bg;
        }
        if run.strike {
            format.strikethrough = Stroke::new(1.0, color);
        }
        let n = run.text.chars().count();
        if let Some(url) = &run.link {
            format.underline = Stroke::new(1.0, color.gamma_multiply(0.5));
            links.push((chars..chars + n, url.clone()));
        }
        chars += n;
        job.append(&run.text, 0.0, format);
    }
    (job, links)
}

fn plain_job(text: &str, font: FontId, color: Color32, leading: f32, width: f32) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = width;
    job.append(text, 0.0, TextFormat { font_id: font, color, line_height: Some(leading), ..TextFormat::default() });
    job
}

fn measure(ui: &egui::Ui, job: &LayoutJob) -> Vec2 {
    ui.fonts_mut(|f| f.layout_job(job.clone())).size()
}

impl DocLayout {
    fn new(ui: &egui::Ui, blocks: &[Block], width: f32, key: LayoutKey, p: &Palette) -> DocLayout {
        let mut placed = Vec::with_capacity(blocks.len());
        let mut y = 14.0;
        let mut prev: Option<&Block> = None;
        for block in blocks {
            y += gap(prev, block);
            let mut b = Placed {
                top: y,
                height: 0.0,
                pieces: Vec::new(),
                decos: Vec::new(),
                palette_line: p.line,
                palette_quote: p.faint,
                palette_panel: p.code_bg,
            };
            match block {
                Block::Heading { level, runs } => {
                    let (size, leading, color) = match level {
                        1 => (22.0, 29.0, p.strong),
                        2 => (17.0, 23.0, p.strong),
                        3 => (15.0, 21.0, p.strong),
                        _ => (BODY, BODY_LEADING, p.ink),
                    };
                    let base = Base { size, leading, bold: true, color };
                    let (job, links) = runs_job(runs, &base, width, p);
                    b.height = measure(ui, &job).y;
                    b.pieces.push(Piece { at: Vec2::ZERO, job, links, selectable: true });
                }
                Block::Paragraph { runs, depth, quote, marker } => {
                    let indent = *depth as f32 * LIST_INDENT + *quote as f32 * QUOTE_INDENT;
                    let color = if *quote > 0 { p.ink.gamma_multiply(0.8) } else { p.ink };
                    let base = Base { size: BODY, leading: BODY_LEADING, bold: false, color };
                    let (job, links) = runs_job(runs, &base, (width - indent).max(60.0), p);
                    b.height = measure(ui, &job).y.max(BODY_LEADING);
                    if let Some(m) = marker {
                        let bullet = !m.ends_with('.');
                        let font = FontId::new(if bullet { BODY } else { BODY - 0.5 }, FontFamily::Proportional);
                        let mjob = plain_job(m, font, if bullet { p.weak } else { p.ink }, BODY_LEADING, f32::INFINITY);
                        let w = measure(ui, &mjob).x;
                        b.pieces.push(Piece { at: vec2(indent - 7.0 - w, 0.0), job: mjob, links: Vec::new(), selectable: false });
                    }
                    b.pieces.push(Piece { at: vec2(indent, 0.0), job, links, selectable: true });
                    for q in 0..*quote {
                        b.decos.push(Deco::QuoteBar(*depth as f32 * LIST_INDENT + q as f32 * QUOTE_INDENT + 1.0));
                    }
                }
                Block::Code { text, depth, quote } => {
                    let indent = *depth as f32 * LIST_INDENT + *quote as f32 * QUOTE_INDENT;
                    let pad = vec2(10.0, 8.0);
                    let job = plain_job(text, FontId::monospace(12.5), p.ink, 18.0, (width - indent - 2.0 * pad.x).max(60.0));
                    let size = measure(ui, &job);
                    b.height = size.y + 2.0 * pad.y;
                    let rect = egui::Rect::from_min_size(pos2(indent, 0.0), vec2(width - indent, b.height));
                    b.decos.push(Deco::Panel(rect));
                    b.pieces.push(Piece { at: vec2(indent, 0.0) + pad, job, links: Vec::new(), selectable: true });
                    for q in 0..*quote {
                        b.decos.push(Deco::QuoteBar(*depth as f32 * LIST_INDENT + q as f32 * QUOTE_INDENT + 1.0));
                    }
                }
                Block::Rule => {
                    b.height = 12.0;
                    let w = width.min(120.0);
                    b.decos.push(Deco::Line { y: 6.0, x0: (width - w) / 2.0, x1: (width + w) / 2.0 });
                }
                Block::Table { align, header, rows } => layout_table(ui, &mut b, align, header, rows, width, p),
            }
            y += b.height;
            placed.push(b);
            prev = Some(block);
        }
        DocLayout { key, width, height: y + 40.0, blocks: placed }
    }
}

/// Space above a block, by what came before it.
fn gap(prev: Option<&Block>, block: &Block) -> f32 {
    let Some(prev) = prev else { return 0.0 };
    match (prev, block) {
        (_, Block::Heading { level: 1, .. }) => 26.0,
        (_, Block::Heading { level: 2, .. }) => 22.0,
        (_, Block::Heading { .. }) => 16.0,
        (Block::Heading { level, .. }, _) => {
            if *level <= 2 {
                8.0
            } else {
                5.0
            }
        }
        // Consecutive list items sit close together.
        (Block::Paragraph { depth: a, .. }, Block::Paragraph { depth: b, marker: Some(_), .. }) if *a > 0 && *b > 0 => 4.0,
        (_, Block::Rule) | (Block::Rule, _) => 14.0,
        _ => 11.0,
    }
}

fn layout_table(
    ui: &egui::Ui,
    b: &mut Placed,
    align: &[CellAlign],
    header: &[Vec<Run>],
    rows: &[Vec<Vec<Run>>],
    width: f32,
    p: &Palette,
) {
    let cols = header.len().max(rows.iter().map(Vec::len).max().unwrap_or(0)).max(1);
    let pad = vec2(6.0, 4.0);
    let col_w = width / cols as f32;
    let mut y = 0.0;
    let all = std::iter::once((true, header)).chain(rows.iter().map(|r| (false, r.as_slice())));
    for (is_header, row) in all {
        if row.is_empty() {
            continue;
        }
        let base = Base { size: BODY - 0.5, leading: 20.0, bold: is_header, color: if is_header { p.strong } else { p.ink } };
        let mut row_h: f32 = 0.0;
        let mut cells = Vec::new();
        for (c, cell) in row.iter().enumerate().take(cols) {
            let inner = col_w - 2.0 * pad.x;
            let (job, links) = runs_job(cell, &base, inner, p);
            let size = measure(ui, &job);
            row_h = row_h.max(size.y);
            // Jobs stay left-aligned (a Label places them by their top-left); align by offset.
            let x = c as f32 * col_w
                + pad.x
                + match align.get(c) {
                    Some(CellAlign::Center) => ((inner - size.x) / 2.0).max(0.0),
                    Some(CellAlign::Right) => (inner - size.x).max(0.0),
                    _ => 0.0,
                };
            cells.push(Piece { at: vec2(x, y + pad.y), job, links, selectable: true });
        }
        b.pieces.extend(cells);
        y += row_h + 2.0 * pad.y;
        b.decos.push(Deco::Line { y, x0: 0.0, x1: width });
    }
    b.height = y;
}

impl Placed {
    fn paint(&self, ui: &mut egui::Ui, origin: egui::Pos2) {
        let painter = ui.painter().clone();
        for deco in &self.decos {
            match deco {
                Deco::QuoteBar(x) => {
                    let x = origin.x + x;
                    painter.vline(x, origin.y..=origin.y + self.height, Stroke::new(2.0, self.palette_quote));
                }
                Deco::Line { y, x0, x1 } => {
                    painter.hline(origin.x + x0..=origin.x + x1, origin.y + y, Stroke::new(1.0, self.palette_line));
                }
                Deco::Panel(rect) => {
                    painter.rect_filled(rect.translate(origin.to_vec2()), 6.0, self.palette_panel);
                }
            }
        }
        for piece in &self.pieces {
            let galley = ui.fonts_mut(|f| f.layout_job(piece.job.clone()));
            let anchor = origin + piece.at;
            let rect = egui::Rect::from_min_size(anchor, galley.size());
            if !piece.selectable {
                painter.galley(anchor, galley, Color32::PLACEHOLDER);
                continue;
            }
            let response = ui.put(rect, egui::Label::new(galley.clone()).selectable(true));
            if piece.links.is_empty() {
                continue;
            }
            if let Some(pos) = response.hover_pos() {
                let index = galley.cursor_from_pos(pos - rect.min).index.0;
                if let Some((_, url)) = piece.links.iter().find(|(r, _)| r.contains(&index)) {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    if response.clicked() {
                        ui.ctx().open_url(egui::OpenUrl::new_tab(url));
                    }
                }
            }
        }
    }
}
