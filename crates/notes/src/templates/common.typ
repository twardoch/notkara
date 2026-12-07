
// ---- common ---------------------------------------------------------------------------------
// Variables defined above by the generator: page-w, page-h, m-top, m-bottom, m-side, n-cols,
// gutter, base-size, note-lang, note-title, running-title, note-date, note-duration,
// note-source, note-datetime. A theme defines: title-block, section-break(), note-table().

#let first-page() = counter(page).get().first() == 1
#set document(title: running-title, date: note-datetime)
#set page(
  width: page-w,
  height: page-h,
  margin: (top: m-top, bottom: m-bottom, left: m-side, right: m-side),
  columns: n-cols,
)
#set columns(gutter: gutter)
#set heading(numbering: none, outlined: false)
#set raw(theme: none)
#show raw.where(block: false): box
