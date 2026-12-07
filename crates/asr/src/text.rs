//! Turning Whisper segments into the plain-text transcript.

use crate::Segment;

/// A pause at least this long starts a new paragraph.
const PARAGRAPH_GAP_SECS: f64 = 2.0;
/// At a sentence end, a paragraph with this many sentences is closed…
const PARAGRAPH_MAX_SENTENCES: usize = 6;
/// …or with this many words.
const PARAGRAPH_MAX_WORDS: usize = 120;
/// A line repeated this many times in a row is a decoding loop; only one copy is kept.
const LOOP_RUN: usize = 3;

/// Segments → paragraphs; see [`crate::Transcript::to_text`].
pub(crate) fn to_text(segments: &[Segment]) -> String {
    finish(paragraphs(&kept_lines(segments)))
}

/// Segments labelled by speaker → `Label: …` paragraphs; see
/// [`crate::Transcript::to_text_with_speakers`].
pub(crate) fn to_text_with_speakers(segments: &[Segment], label: &dyn Fn(u32) -> String) -> String {
    let lines = kept_lines(segments);
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        // A run of lines by one speaker (an unlabelled line stays with the current speaker).
        let speaker = segments[lines[i].idx].speaker;
        let mut j = i + 1;
        while j < lines.len() && segments[lines[j].idx].speaker.is_none_or(|s| Some(s) == speaker) {
            j += 1;
        }
        let mut paras = paragraphs(&lines[i..j]);
        if let (Some(n), Some(first)) = (speaker, paras.first_mut()) {
            *first = format!("{}: {first}", label(n));
        }
        out.extend(paras);
        i = j;
    }
    finish(out)
}

/// Cleaned segments with junk and decoding loops dropped.
pub(crate) fn kept_lines(segments: &[Segment]) -> Vec<Line> {
    drop_loops(segments.iter().enumerate().filter_map(|(i, s)| clean(i, s)).collect())
}

fn finish(paragraphs: Vec<String>) -> String {
    if paragraphs.is_empty() {
        return String::new();
    }
    paragraphs.join("\n\n") + "\n"
}

/// Lines → paragraphs: a new paragraph after a pause of [`PARAGRAPH_GAP_SECS`], or at a
/// sentence end once a paragraph is long.
fn paragraphs(lines: &[Line]) -> Vec<String> {
    let mut paragraphs: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut prev_end: Option<f64> = None;
    for Line { start, end, text, .. } in lines {
        let gap = prev_end.is_some_and(|prev| start - prev >= PARAGRAPH_GAP_SECS);
        let full = ends_sentence(&current)
            && (count_sentences(&current) >= PARAGRAPH_MAX_SENTENCES
                || current.split_whitespace().count() >= PARAGRAPH_MAX_WORDS);
        if !current.is_empty() && (gap || full) {
            paragraphs.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(text);
        prev_end = Some(*end);
    }
    if !current.is_empty() {
        paragraphs.push(current);
    }
    paragraphs
}

/// A cleaned segment; `idx` is its index in the input.
#[derive(Debug, Clone)]
pub(crate) struct Line {
    pub(crate) idx: usize,
    start: f64,
    end: f64,
    text: String,
}

/// Trimmed, whitespace-collapsed text of a segment, or `None` for junk.
fn clean(idx: usize, seg: &Segment) -> Option<Line> {
    let text = seg.text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!is_junk(&text)).then_some(Line { idx, start: seg.start_secs, end: seg.end_secs, text })
}

/// Non-speech markers and well-known Whisper hallucinations.
fn is_junk(text: &str) -> bool {
    if !text.chars().any(char::is_alphanumeric) {
        return true; // empty, "...", "♪ ♪", "-"
    }
    if is_only_markers(text) {
        return true; // [BLANK_AUDIO], (music), [Muzyka], *laughs*, ♪ la la ♪
    }
    let lower = text.to_lowercase();
    // Subtitle credits Whisper learned from its training data and emits on silence or noise.
    const CREDITS: &[&str] = &[
        "amara.org",
        "napisy stworzone przez",
        "napisy wykonane przez",
        "napisy wykonał",
        "subtitles by the amara",
        "untertitel im auftrag",
        "untertitel der amara",
        "sous-titres réalisés par",
    ];
    CREDITS.iter().any(|c| lower.contains(c))
}

/// True when the text consists solely of bracketed groups: `[…]`, `(…)`, `*…*`, `♪…♪`.
fn is_only_markers(text: &str) -> bool {
    let mut rest = text.trim();
    if rest.is_empty() {
        return false;
    }
    while !rest.is_empty() {
        let open = rest.chars().next().unwrap();
        let close = match open {
            '[' => ']',
            '(' => ')',
            '*' => '*',
            '♪' | '♫' => open,
            _ => return false,
        };
        let after = &rest[open.len_utf8()..];
        match after.find(close) {
            Some(i) => rest = after[i + close.len_utf8()..].trim_start(),
            None => return false,
        }
    }
    true
}

/// Collapse runs of ≥ [`LOOP_RUN`] identical (case/punctuation-insensitive) lines to one.
fn drop_loops(items: Vec<Line>) -> Vec<Line> {
    let mut out: Vec<Line> = Vec::with_capacity(items.len());
    let mut i = 0;
    while i < items.len() {
        let key = normalize(&items[i].text);
        let mut j = i + 1;
        while j < items.len() && normalize(&items[j].text) == key {
            j += 1;
        }
        if j - i >= LOOP_RUN {
            // A decoding loop: keep one copy spanning the run, so the removed copies do not
            // read as a pause.
            out.push(Line { end: items[j - 1].end, ..items[i].clone() });
        } else {
            out.extend(items[i..j].iter().cloned());
        }
        i = j;
    }
    out
}

fn normalize(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

pub(crate) fn is_sentence_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// Ends with sentence punctuation, possibly followed by closing quotes or brackets.
pub(crate) fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .trim_end_matches(['"', '\'', '”', '’', '»', ')', ']'])
        .chars()
        .last()
        .is_some_and(is_sentence_end)
}

/// Number of sentence ends (runs like `?!` or `...` count once).
fn count_sentences(text: &str) -> usize {
    let mut count = 0;
    let mut in_run = false;
    for c in text.chars() {
        let end = is_sentence_end(c);
        if end && !in_run {
            count += 1;
        }
        in_run = end;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f64, end: f64, text: &str) -> Segment {
        Segment::new(start, end, text)
    }

    #[test]
    fn speaker_paragraphs() {
        let lab = |start, end, text: &str, speaker| Segment { speaker: Some(speaker), ..seg(start, end, text) };
        let s = [
            lab(0.0, 2.0, "Dzień dobry.", 1),
            seg(2.0, 2.5, "[BLANK_AUDIO]"),
            lab(2.5, 4.0, "Cześć, co słychać?", 2),
            lab(4.0, 9.0, "Wszystko dobrze.", 1),
            // Same speaker after a long pause: a continuation paragraph without a label.
            lab(12.0, 13.0, "A u ciebie?", 1),
        ];
        assert_eq!(
            to_text_with_speakers(&s, &|n| format!("Mówca {n}")),
            "Mówca 1: Dzień dobry.\n\nMówca 2: Cześć, co słychać?\n\nMówca 1: Wszystko dobrze.\n\nA u ciebie?\n"
        );
    }

    #[test]
    fn empty() {
        assert_eq!(to_text(&[]), "");
        assert_eq!(to_text(&[seg(0.0, 1.0, " [BLANK_AUDIO]")]), "");
    }

    #[test]
    fn joins_and_collapses_whitespace() {
        let s = [seg(0.0, 1.0, "  Dzień   dobry,"), seg(1.2, 2.0, " to jest\ttest.")];
        assert_eq!(to_text(&s), "Dzień dobry, to jest test.\n");
    }

    #[test]
    fn pause_starts_paragraph() {
        let s = [seg(0.0, 1.0, "One."), seg(1.5, 2.0, "Two."), seg(4.0, 5.0, "Three")];
        assert_eq!(to_text(&s), "One. Two.\n\nThree\n");
        // 1.9 s is not enough.
        let s = [seg(0.0, 1.0, "One."), seg(2.9, 3.0, "Two.")];
        assert_eq!(to_text(&s), "One. Two.\n");
    }

    #[test]
    fn long_paragraph_breaks_at_sentence_end() {
        let s: Vec<_> = (0..8).map(|i| seg(i as f64, i as f64 + 0.9, &format!("Sentence {i}."))).collect();
        assert_eq!(
            to_text(&s),
            "Sentence 0. Sentence 1. Sentence 2. Sentence 3. Sentence 4. Sentence 5.\n\nSentence 6. Sentence 7.\n"
        );
        // Never in the middle of a sentence, even when it is long.
        let words = "word ".repeat(130);
        let s = [seg(0.0, 1.0, &words), seg(1.0, 2.0, "still the same sentence."), seg(2.0, 3.0, "Next.")];
        let out = to_text(&s);
        assert_eq!(out.matches("\n\n").count(), 1);
        assert!(out.contains("same sentence.\n\nNext.\n"));
    }

    #[test]
    fn drops_markers_and_credits() {
        let s = [
            seg(0.0, 1.0, "[BLANK_AUDIO]"),
            seg(1.0, 2.0, "(music)"),
            seg(2.0, 3.0, " [Muzyka]"),
            seg(3.0, 4.0, "*śmiech* (oklaski)"),
            seg(4.0, 5.0, "♪ la la ♪"),
            seg(5.0, 6.0, "..."),
            seg(6.0, 7.0, "Napisy stworzone przez społeczność Amara.org"),
            seg(7.0, 8.0, "Real speech (with a remark) here."),
        ];
        assert_eq!(to_text(&s), "Real speech (with a remark) here.\n");
    }

    #[test]
    fn collapses_loops_of_three_or_more() {
        let s = [
            seg(0.0, 1.0, "Hello."),
            seg(1.0, 2.0, "Thank you."),
            seg(2.0, 3.0, "thank you"),
            seg(3.0, 4.0, "Thank you."),
            seg(4.0, 5.0, "Thank you!"),
            seg(5.0, 6.0, "Bye."),
            seg(6.0, 7.0, "Bye."),
        ];
        assert_eq!(to_text(&s), "Hello. Thank you. Bye. Bye.\n");
    }

    #[test]
    fn sentence_helpers() {
        assert!(ends_sentence("Tak?\" "));
        assert!(ends_sentence("Koniec…"));
        assert!(!ends_sentence("i dalej,"));
        assert_eq!(count_sentences("A. B?! C... d"), 3);
    }
}
