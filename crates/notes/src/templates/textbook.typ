
// ---- Textbook -------------------------------------------------------------------------------
// Source Serif 4 text with old-style figures, Source Sans 3 headings; running head flush left
// with the folio at the outer edge over a hairline rule; one muted slate-blue accent.

#let sans = "Source Sans 3"
#let ink = rgb("#1c1f23")
#let muted = rgb("#6a7078")
#let accent = rgb("#2b4c6f")
#let hair = rgb("#d9dde2")
#let tint = rgb("#f2f4f6")

#set page(
  header-ascent: 36%,
  footer-descent: 36%,
  header: context if not first-page() {
    set text(font: sans, size: 0.76em, number-type: "lining")
    block(width: 100%, inset: (bottom: 0.45em), stroke: (bottom: 0.4pt + muted), grid(
      columns: (1fr, auto),
      align: (left + bottom, right + bottom),
      text(tracking: 0.1em, fill: muted, smallcaps(all: true, running-title)),
      text(weight: "semibold", fill: accent, counter(page).display("1")),
    ))
  },
  footer: none,
)
#set text(
  font: "Source Serif 4",
  size: base-size,
  lang: note-lang,
  hyphenate: true,
  number-type: "old-style",
  fill: ink,
  costs: (hyphenation: 90%, runt: 120%),
)
#set par(justify: true, leading: 0.72em, spacing: 0.72em, first-line-indent: 1.2em, linebreaks: "optimized")
#set strong(delta: 200)
#set list(marker: text(font: sans, fill: accent)[•], indent: 0pt, body-indent: 0.6em)
#set enum(indent: 0pt, body-indent: 0.5em,
  numbering: n => text(font: sans, weight: "semibold", fill: accent, number-type: "lining")[#n.])
#set block(spacing: 1em)
#show list: it => block(above: 0.85em, below: 0.85em, it)
#show enum: it => block(above: 0.85em, below: 0.85em, it)
#set footnote.entry(separator: line(length: 25%, stroke: 0.4pt + muted), gap: 0.4em)
#show footnote.entry: set text(size: 0.84em)
#show raw: set text(font: sans, size: 1.1em)
#show raw.where(block: true): it => block(
  width: 100%, fill: tint, inset: (x: 0.9em, y: 0.65em), radius: 2pt, above: 1em, below: 1em,
  text(size: 0.88em, it),
)

#show heading: set text(font: sans, weight: "semibold", hyphenate: false, number-type: "lining")
#show heading: set par(justify: false)
#show heading.where(level: 2): it => block(above: 1.9em, below: 0.75em, sticky: true,
  text(size: 1.28em, fill: accent, it.body))
#show heading.where(level: 3): it => block(above: 1.45em, below: 0.55em, sticky: true,
  text(size: 1.06em, it.body))
#show heading.where(level: 4): it => block(above: 1.25em, below: 0.45em, sticky: true,
  text(font: "Source Serif 4", weight: "regular", style: "italic", it.body))

#show quote.where(block: true): it => block(above: 1em, below: 1em,
  inset: (left: 1em, y: 0.2em), stroke: (left: 1.5pt + accent),
  text(fill: rgb("#33383e"), it.body))

#let section-break() = block(above: 1.4em, below: 1.4em, width: 100%,
  align(center, line(length: 4em, stroke: 0.6pt + accent)))

#let note-table(aligns, head, ..rows) = align(center, block(above: 1.3em, below: 1.3em, breakable: rows.pos().len() > 12, {
  set par(justify: false)
  set text(font: sans, size: 0.9em, number-type: "lining", number-width: "tabular", hyphenate: false)
  let first-body = if head != none { 2 } else { 1 }
  table(
    columns: aligns.len(),
    align: aligns,
    stroke: (_, y) => if y >= first-body { (top: 0.35pt + hair) } else { none },
    inset: (x: 0.65em, y: 0.38em),
    table.hline(stroke: 0.8pt + accent),
    ..if head != none {
      (table.header(..head.map(c => text(weight: "semibold", c))), table.hline(stroke: 0.4pt + accent))
    } else { () },
    ..rows.pos().flatten(),
    table.hline(stroke: 0.8pt + accent),
  )
}))

#let meta-parts = (
  note-date,
  note-duration,
  if note-source != none { text(tracking: 0.06em, smallcaps(all: true, note-source)) },
).filter(x => x != none)

#let title-block-body = {
  set par(justify: false, first-line-indent: 0pt)
  block(width: 100%, inset: (bottom: 0.9em), stroke: (bottom: 0.75pt + accent), {
    block(below: 0.95em, text(font: sans, weight: "semibold", size: 2em, hyphenate: false, note-title))
    if meta-parts.len() > 0 {
      text(font: sans, fill: muted, size: 0.86em, number-type: "lining", meta-parts.join[ #h(0.2em)·#h(0.2em) ])
    }
  })
}

#let title-block = if n-cols > 1 {
  place(top, float: true, scope: "parent", clearance: 2.2em, title-block-body)
} else {
  block(width: 100%, below: 2.3em, title-block-body)
}
