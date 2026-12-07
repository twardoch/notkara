//! Small text helpers: the heading of notes built from a plain transcript.

use chrono::{Datelike, NaiveDateTime, Timelike};

const PL_MONTHS: [&str; 12] =
    ["stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca", "sierpnia", "września", "października", "listopada", "grudnia"];
const EN_MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/// `7 grudnia 2026, 11:46` (pl) or `December 7, 2026, 11:46` (any other language).
pub(crate) fn format_recorded_at(at: NaiveDateTime, language: &str) -> String {
    let m = at.month0() as usize;
    if language.eq_ignore_ascii_case("pl") {
        format!("{} {} {}, {:02}:{:02}", at.day(), PL_MONTHS[m], at.year(), at.hour(), at.minute())
    } else {
        format!("{} {}, {}, {:02}:{:02}", EN_MONTHS[m], at.day(), at.year(), at.hour(), at.minute())
    }
}

/// Markdown for notes when the transcript was not prettified: `# heading`, then the
/// transcript's paragraphs. Line starts that Markdown would read as markup are escaped.
pub(crate) fn transcript_markdown(heading: &str, transcript: &str) -> String {
    let mut out = format!("# {heading}\n");
    for para in transcript.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        out.push('\n');
        let joined = para.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ");
        out.push_str(&escape_line_start(&joined));
        out.push('\n');
    }
    out
}

/// `Mówca 2` (pl) or `Speaker 2` (any other language): the label of a diarized speaker.
pub(crate) fn speaker_label(language: &str, n: u32) -> String {
    if language.eq_ignore_ascii_case("pl") { format!("Mówca {n}") } else { format!("Speaker {n}") }
}

fn escape_line_start(line: &str) -> String {
    let first = line.chars().next().unwrap_or(' ');
    if matches!(first, '#' | '>' | '-' | '+' | '*' | '=' | '|' | '`' | '~') {
        return format!("\\{line}");
    }
    // `12. something` / `12) something` would become a list item.
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && matches!(line[digits..].chars().next(), Some('.' | ')')) {
        return format!("{}\\{}", &line[..digits], &line[digits..]);
    }
    line.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    fn at() -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 12, 7).unwrap().and_hms_opt(11, 46, 1).unwrap()
    }

    #[test]
    fn dates() {
        assert_eq!(format_recorded_at(at(), "pl"), "7 grudnia 2026, 11:46");
        assert_eq!(format_recorded_at(at(), "en"), "December 7, 2026, 11:46");
        assert_eq!(format_recorded_at(at(), "de"), "December 7, 2026, 11:46");
    }

    #[test]
    fn speakers() {
        assert_eq!(speaker_label("pl", 2), "Mówca 2");
        assert_eq!(speaker_label("en", 1), "Speaker 1");
    }

    #[test]
    fn markdown() {
        let md = transcript_markdown("7 grudnia 2026, 11:46", "Pierwszy akapit\ndalej.\n\n# nie nagłówek\n\n1. nie lista\n");
        assert_eq!(md, "# 7 grudnia 2026, 11:46\n\nPierwszy akapit dalej.\n\n\\# nie nagłówek\n\n1\\. nie lista\n");
    }
}
