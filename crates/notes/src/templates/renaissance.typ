
// ---- Renaissance ----------------------------------------------------------------------------
// EB Garamond with old-style figures; centred running head in letterspaced small caps; centred
// folio; justified text with indented paragraphs; rubric fleurons for section breaks.

#let ink = rgb("#1f1b17")
#let muted = rgb("#6f655b")
#let rubric = rgb("#9b3426")
#let tint = rgb("#f5f0e6")

#set page(
  header-ascent: 38%,
  footer-descent: 38%,
  header: context if not first-page() {
    align(center, text(size: 0.74em, tracking: 0.16em, fill: muted, smallcaps(all: true, running-title)))
  },
  footer: context if not first-page() {
    align(center, text(size: 0.88em, fill: ink, counter(page).display("1")))
  },
)
#set text(
  font: "EB Garamond",
  size: base-size,
  lang: note-lang,
  hyphenate: true,
  number-type: "old-style",
  fill: ink,
  costs: (hyphenation: 90%, runt: 120%, widow: 100%, orphan: 100%),
)
#set par(justify: true, leading: 0.66em, spacing: 0.66em, first-line-indent: 1.3em, linebreaks: "optimized")
#set strong(delta: 200)
#set list(marker: text(fill: muted)[–], indent: 0pt, body-indent: 0.55em)
#set enum(indent: 0pt, body-indent: 0.5em)
#set block(spacing: 1em)
#show list: it => block(above: 0.8em, below: 0.8em, it)
#show enum: it => block(above: 0.8em, below: 0.8em, it)
#set footnote.entry(separator: line(length: 22%, stroke: 0.4pt + muted), gap: 0.4em)
#show footnote.entry: set text(size: 0.84em)
#show raw: set text(font: "EB Garamond", size: 1.12em)
#show raw.where(block: true): it => block(
  width: 100%, fill: tint, inset: (x: 0.9em, y: 0.65em), radius: 1.5pt, above: 1em, below: 1em,
  text(size: 0.9em, it),
)

#show heading: set text(weight: "regular", size: 1em, hyphenate: false)
#show heading: set par(justify: false)
#show heading.where(level: 2): it => block(above: 2.1em, below: 1.05em, sticky: true, width: 100%,
  align(center, text(tracking: 0.13em, smallcaps(all: true, it.body))))
#show heading.where(level: 3): it => block(above: 1.55em, below: 0.6em, sticky: true,
  text(style: "italic", size: 1.06em, it.body))
#show heading.where(level: 4): it => block(above: 1.3em, below: 0.5em, sticky: true,
  text(style: "italic", it.body))

#show quote.where(block: true): it => block(above: 1em, below: 1em, inset: (x: 1.6em),
  text(style: "italic", it.body))

#let section-break() = block(above: 1.1em, below: 1.25em, width: 100%,
  align(center, text(fill: rubric, size: 1.3em)[❧]))

#let note-table(aligns, head, ..rows) = align(center, block(above: 1.3em, below: 1.3em, breakable: rows.pos().len() > 12, {
  set par(justify: false)
  set text(size: 0.94em, number-width: "tabular", hyphenate: false)
  let heavy = 0.7pt + ink
  table(
    columns: aligns.len(),
    align: aligns,
    stroke: none,
    inset: (x: 0.65em, y: 0.34em),
    table.hline(stroke: heavy),
    ..if head != none {
      (table.header(..head.map(c => text(tracking: 0.07em, smallcaps(all: true, c)))), table.hline(stroke: 0.35pt + ink))
    } else { () },
    ..rows.pos().flatten(),
    table.hline(stroke: heavy),
  )
}))

#let meta-parts = (
  note-date,
  note-duration,
  if note-source != none { text(style: "normal", tracking: 0.08em, smallcaps(all: true, note-source)) },
).filter(x => x != none)

#let title-block-body = {
  set par(justify: false, first-line-indent: 0pt)
  align(center, {
    block(below: 1em, text(size: 2.05em, hyphenate: false, tracking: 0.01em, note-title))
    if meta-parts.len() > 0 {
      text(style: "italic", fill: muted, size: 0.95em, meta-parts.join[ #h(0.15em)·#h(0.15em) ])
    }
  })
}

#let title-block = if n-cols > 1 {
  place(top + center, float: true, scope: "parent", clearance: 2.6em, block(width: 100%, title-block-body))
} else {
  block(width: 100%, below: 2.7em, title-block-body)
}
