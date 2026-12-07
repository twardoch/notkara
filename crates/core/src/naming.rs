//! File and folder names. All names are ASCII-safe on every OS.
//!
//! - daily folder: `YYYY-MM-DD-VOLUMENAME`
//! - audio basename (before a title is known): `YYYY-MM-DD-HHMMSS-VOLUMENAME`
//! - titled basename (prettify on): `YYYY-MM-DD-slugified-title`

use chrono::{NaiveDate, NaiveDateTime};
use std::path::Path;

/// `2026-12-07-INSTAMIC`.
pub fn daily_folder_name(date: NaiveDate, volume: &str) -> String {
    format!("{}-{}", date.format("%Y-%m-%d"), safe_component(volume))
}

/// `2026-12-07-114601-INSTAMIC`.
pub fn audio_basename(recorded_at: NaiveDateTime, volume: &str) -> String {
    format!("{}-{}", recorded_at.format("%Y-%m-%d-%H%M%S"), safe_component(volume))
}

/// `2026-12-07-weekly-team-sync`.
pub fn titled_basename(date: NaiveDate, title: &str) -> String {
    format!("{}-{}", date.format("%Y-%m-%d"), slugify(title))
}

/// Most words a slug keeps.
pub const SLUG_MAX_WORDS: usize = 4;
/// Most bytes a slug keeps.
pub const SLUG_MAX_BYTES: usize = 60;

/// Transliterate one character to ASCII.
///
/// ASCII passes through. Polish letters get an explicit table (ą→a, ć→c, ę→e, ł→l, ń→n, ó→o,
/// ś→s, ź→z, ż→z, and capitals); every other letter or digit goes through `deunicode`, which
/// strips diacritics (é→e, č→c, ř→r, ő→o), expands ligatures (ß→ss, æ→ae, œ→oe) and romanizes
/// other scripts (Cyrillic, Greek, CJK). German umlauts become the bare vowel (ä→a, ö→o, ü→u),
/// not `ae`/`oe`/`ue`: simpler and consistent with the other languages. Anything that is not a
/// letter or digit (punctuation, symbols, emoji) yields `None`.
fn transliterate(c: char) -> Option<std::borrow::Cow<'static, str>> {
    use std::borrow::Cow;
    if c.is_ascii() {
        return Some(Cow::Owned(c.to_string()));
    }
    let polish = match c {
        'ą' => "a",
        'ć' => "c",
        'ę' => "e",
        'ł' => "l",
        'ń' => "n",
        'ó' => "o",
        'ś' => "s",
        'ź' | 'ż' => "z",
        'Ą' => "A",
        'Ć' => "C",
        'Ę' => "E",
        'Ł' => "L",
        'Ń' => "N",
        'Ó' => "O",
        'Ś' => "S",
        'Ź' | 'Ż' => "Z",
        _ => "",
    };
    if !polish.is_empty() {
        return Some(Cow::Borrowed(polish));
    }
    if !c.is_alphanumeric() {
        return None;
    }
    deunicode::deunicode_char(c).map(|s| Cow::Owned(s.trim().to_string()))
}

/// ASCII rendering of `text`: letters and digits transliterated, other non-ASCII characters
/// replaced by a space.
fn to_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match transliterate(c) {
            Some(s) => out.push_str(&s),
            None => out.push(' '),
        }
    }
    out
}

/// Lowercase ASCII slug: Polish (and other) diacritics transliterated, apostrophes dropped
/// (`don't` → `dont`), every other run of non-alphanumerics a single `-`; at most
/// [`SLUG_MAX_WORDS`] words and [`SLUG_MAX_BYTES`] bytes; `"untitled"` when nothing is left.
///
/// `"Zażółć gęślą jaźń — spotkanie"` → `"zazolc-gesla-jazn-spotkanie"`.
pub fn slugify(title: &str) -> String {
    let cleaned: String = title.chars().filter(|c| !matches!(c, '\'' | '’' | 'ʼ' | '`')).collect();
    let ascii = to_ascii(&cleaned).to_ascii_lowercase();
    let mut slug = String::new();
    for word in ascii.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).take(SLUG_MAX_WORDS) {
        if slug.is_empty() {
            // A single over-long word is cut (all ASCII, so any byte index is a char boundary).
            slug.push_str(&word[..word.len().min(SLUG_MAX_BYTES)]);
        } else if slug.len() + 1 + word.len() <= SLUG_MAX_BYTES {
            slug.push('-');
            slug.push_str(word);
        } else {
            break;
        }
    }
    if slug.is_empty() { "untitled".into() } else { slug }
}

/// A file-name-safe ASCII version of `name` (e.g. a volume name), case kept: letters
/// transliterated like [`slugify`], `-` and `_` kept, everything else `_`. `"unnamed"` when empty.
///
/// `"NO NAME"` → `"NO_NAME"`, `"Nagrania Łódź"` → `"Nagrania_Lodz"`.
pub fn safe_component(name: &str) -> String {
    let out: String = to_ascii(name)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if out.is_empty() { "unnamed".into() } else { out }
}

/// `base` if no file `dir/base.<ext>` exists for any of `exts`, else `base-2`, `base-3`, …
pub fn unique_basename(dir: &Path, base: &str, exts: &[&str]) -> String {
    let taken = |b: &str| exts.iter().any(|e| dir.join(format!("{b}.{e}")).exists());
    if !taken(base) {
        return base.to_string();
    }
    (2..).map(|n| format!("{base}-{n}")).find(|b| !taken(b)).unwrap_or_else(|| base.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    #[test]
    fn slugify_polish() {
        assert_eq!(slugify("Zażółć gęślą jaźń — spotkanie"), "zazolc-gesla-jazn-spotkanie");
        assert_eq!(slugify("ŻÓŁTA ŁÓDŹ"), "zolta-lodz");
        assert_eq!(slugify("Spotkanie zespołu, środa"), "spotkanie-zespolu-sroda");
    }

    #[test]
    fn slugify_other_latin() {
        assert_eq!(slugify("Straße Größe"), "strasse-grosse");
        assert_eq!(slugify("Ärger über Öl"), "arger-uber-ol");
        assert_eq!(slugify("Café crème brûlée"), "cafe-creme-brulee");
        assert_eq!(slugify("Příliš žluťoučký kůň"), "prilis-zlutoucky-kun");
        assert_eq!(slugify("Don't panic!"), "dont-panic");
    }

    #[test]
    fn slugify_caps_words_and_bytes() {
        assert_eq!(slugify("one two three four five six"), "one-two-three-four");
        let long = "a".repeat(100);
        assert_eq!(slugify(&long).len(), SLUG_MAX_BYTES);
        let s = slugify(&format!("{} {} xyz", "b".repeat(40), "c".repeat(30)));
        assert_eq!(s, "b".repeat(40));
        assert!(slugify("wordy wordier wordiest wordiestest").len() <= SLUG_MAX_BYTES);
    }

    #[test]
    fn slugify_empty() {
        assert_eq!(slugify(""), "untitled");
        assert_eq!(slugify("  — !!! ?? "), "untitled");
        assert_eq!(slugify("🎉🎉"), "untitled");
        assert_eq!(slugify("Q3 2026 plan 🎉"), "q3-2026-plan");
    }

    #[test]
    fn safe_component_ascii() {
        assert_eq!(safe_component("INSTAMIC"), "INSTAMIC");
        assert_eq!(safe_component("NO NAME"), "NO_NAME");
        assert_eq!(safe_component("Nagrania Łódź"), "Nagrania_Lodz");
        assert_eq!(safe_component("a/b:c"), "a_b_c");
        assert_eq!(safe_component(""), "unnamed");
    }

    #[test]
    fn name_formats() {
        let d = NaiveDate::from_ymd_opt(2026, 12, 7).unwrap();
        let t = d.and_hms_opt(11, 46, 1).unwrap();
        assert_eq!(daily_folder_name(d, "INSTAMIC"), "2026-12-07-INSTAMIC");
        assert_eq!(audio_basename(t, "INSTAMIC"), "2026-12-07-114601-INSTAMIC");
        assert_eq!(titled_basename(d, "Weekly team sync"), "2026-12-07-weekly-team-sync");
        assert_eq!(titled_basename(d, ""), "2026-12-07-untitled");
    }

    #[test]
    fn unique_basename_counts_up() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        assert_eq!(unique_basename(p, "x", &["wav", "txt"]), "x");
        std::fs::write(p.join("x.txt"), "").unwrap();
        assert_eq!(unique_basename(p, "x", &["wav", "txt"]), "x-2");
        std::fs::write(p.join("x-2.wav"), "").unwrap();
        assert_eq!(unique_basename(p, "x", &["wav", "txt"]), "x-3");
        assert_eq!(unique_basename(p, "x", &["md"]), "x");
    }
}
