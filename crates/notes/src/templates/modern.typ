
// ---- Modern ---------------------------------------------------------------------------------
// Inter, ragged right, block paragraphs with open spacing; quiet grey running head and folio;
// no accent colour.

#let ink = rgb("#1d1d1f")
#let muted = rgb("#6e6e73")
#let faint = rgb("#8e8e93")
#let hair = rgb("#e3e3e8")
#let tint = rgb("#f4f4f5")

#set page(
  header-ascent: 38%,
  footer-descent: 38%,
  header: context if not first-page() {
    text(size: 0.66em, tracking: 0.13em, fill: faint, upper(running-title))
  },
  footer: context if not first-page() {
    align(right, text(size: 0.74em, fill: muted, counter(page).display("1")))
  },
)
#set text(
  font: "Inter",
  size: base-size,
  lang: note-lang,
  hyphenate: true,
  fill: ink,
  costs: (hyphenation: 160%, runt: 120%),
)
#set par(justify: false, leading: 0.82em, spacing: 1.15em, first-line-indent: 0pt, linebreaks: "optimized")
#set strong(delta: 200)
#set list(marker: text(fill: faint)[•], indent: 0pt, body-indent: 0.65em)
#set enum(indent: 0pt, body-indent: 0.55em, numbering: n => text(fill: muted)[#n.])
#set block(spacing: 1.15em)
#set footnote.entry(separator: line(length: 20%, stroke: 0.4pt + faint), gap: 0.5em)
#show footnote.entry: set text(size: 0.82em)
#show raw: set text(font: "Inter", size: 1.1em)
#show raw.where(block: true): it => block(
  width: 100%, fill: tint, inset: (x: 1em, y: 0.75em), radius: 3pt, above: 1.15em, below: 1.15em,
  text(size: 0.88em, it),
)

#show heading: set text(weight: "semibold", hyphenate: false)
#show heading.where(level: 2): it => block(above: 2.1em, below: 0.75em, sticky: true,
  text(size: 1.32em, tracking: -0.012em, it.body))
#show heading.where(level: 3): it => block(above: 1.6em, below: 0.6em, sticky: true,
  text(size: 1.06em, it.body))
#show heading.where(level: 4): it => block(above: 1.35em, below: 0.5em, sticky: true,
  text(fill: muted, it.body))

#show quote.where(block: true): it => block(above: 1.2em, below: 1.2em,
  inset: (left: 1.1em, y: 0.15em), stroke: (left: 2pt + hair),
  text(fill: rgb("#48484d"), it.body))

#let section-break() = block(above: 1.8em, below: 1.8em, line(length: 100%, stroke: 0.6pt + hair))

#let note-table(aligns, head, ..rows) = block(above: 1.4em, below: 1.4em, breakable: rows.pos().len() > 12, {
  set text(size: 0.92em, number-width: "tabular", hyphenate: false)
  let first-body = if head != none { 1 } else { 0 }
  table(
    columns: aligns.len(),
    align: aligns,
    stroke: (_, y) => if y >= first-body { (bottom: 0.4pt + hair) } else { none },
    inset: (x: 0.7em, y: 0.45em),
    ..if head != none {
      (table.header(..head.map(c => text(weight: "semibold", c))), table.hline(stroke: 0.7pt + ink))
    } else { () },
    ..rows.pos().flatten(),
  )
})

#let meta-parts = (note-date, note-duration, note-source).filter(x => x != none)

#let title-block-body = {
  set par(justify: false, first-line-indent: 0pt)
  block(below: 1.2em, text(size: 2.15em, weight: "semibold", tracking: -0.022em, hyphenate: false,
    par(leading: 0.35em, note-title)))
  if meta-parts.len() > 0 {
    text(fill: muted, size: 0.86em, meta-parts.join[ #h(0.2em)·#h(0.2em) ])
  }
}

#let title-block = if n-cols > 1 {
  place(top, float: true, scope: "parent", clearance: 2.4em, title-block-body)
} else {
  block(width: 100%, below: 2.8em, title-block-body)
}
