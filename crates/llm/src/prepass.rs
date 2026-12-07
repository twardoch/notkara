//! Deterministic clean-up before the LLM (and the fallback text when the LLM's output fails the
//! faithfulness guard): speaker labels become `**Mówca N:**` paragraphs, filler sounds go,
//! accidental stutters collapse, sentence starts are capitalized.
//!
//! Small models copy fillers and stutters faithfully, so removing them here is both safer and
//! more exact than asking the model to (see `docs/research/transcript-cleanup.md`).

/// Runs the whole pre-pass. `language` is the transcript's ISO 639-1 code (a few fillers are
/// language-specific).
pub fn prepass(text: &str, language: &str) -> String {
    let english = language.trim().to_ascii_lowercase().starts_with("en");
    let mut lines: Vec<String> = Vec::new();
    for raw in text.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let (label, rest) = split_label(raw);
        let continues = rest.trim_start().chars().next().is_some_and(char::is_lowercase);
        let mut rest = clean_line(rest, english);
        match label {
            Some(label) => {
                // A turn that starts mid-sentence (the other speaker cut in, or diarization split
                // a sentence) is marked with the usual transcript ellipsis, `Dobra, nie ma…` /
                // `…problemu, bo`, instead of a capital that would read as a new sentence.
                if continues
                    && let Some(prev) = lines.iter_mut().rev().find(|l| !l.is_empty())
                    && !prev.trim_end().ends_with(['.', '?', '!', '…', ':'])
                {
                    let trimmed = prev.trim_end().trim_end_matches([',', ';', ' ']).to_string();
                    *prev = format!("{trimmed}…");
                    rest = format!("…{}", lower_first(&rest));
                }
                // A labelled turn is its own paragraph.
                if lines.last().is_some_and(|l| !l.is_empty()) {
                    lines.push(String::new());
                }
                lines.push(if rest.is_empty() { label } else { format!("{label} {rest}") });
            }
            None => lines.push(rest),
        }
    }
    // Collapse runs of blank lines to one; trim the ends.
    let mut out: Vec<String> = Vec::new();
    for line in lines {
        if line.is_empty() && out.last().is_none_or(|l| l.is_empty()) {
            continue;
        }
        out.push(line);
    }
    while out.last().is_some_and(|l| l.is_empty()) {
        out.pop();
    }
    out.join("\n")
}

/// Whether the (pre-passed) text has a bold speaker label (`**…:**`) at a paragraph start.
pub fn has_speaker_labels(text: &str) -> bool {
    text.lines().any(|l| bold_label_len(l.trim_start()).is_some())
}

/// Byte length of a leading `**Label:**` (label ≤ 40 bytes), if `s` starts with one.
pub(crate) fn bold_label_len(s: &str) -> Option<usize> {
    let rest = s.strip_prefix("**")?;
    let end = rest.find(":**")?;
    (end > 0 && end <= 40 && !rest[..end].contains('*') && !rest[..end].contains('\n')).then_some(2 + end + 3)
}

/// Splits a leading speaker label off a line, returning it as `**Label:**`. Recognised forms:
/// `**Label:**` (kept as is), `[S1]` / `[SPEAKER_00]` / `[Mówca 1]` (optionally followed by a
/// colon), and `Mówca 1:` / `Speaker 1:` / `Rozmówca 1:` / `SPEAKER_00:`.
fn split_label(line: &str) -> (Option<String>, &str) {
    let s = line.trim_start();
    if let Some(n) = bold_label_len(s) {
        return (Some(s[..n].to_string()), s[n..].trim_start());
    }
    if let Some(inner) = s.strip_prefix('[')
        && let Some(end) = inner.find(']')
    {
        let label = inner[..end].trim();
        if label_like(label) {
            let rest = inner[end + 1..].trim_start();
            let rest = rest.strip_prefix(':').unwrap_or(rest).trim_start();
            return (Some(format!("**{label}:**")), rest);
        }
    }
    // `Mówca 1:`, `Speaker_2 :`, `SPEAKER_00:`.
    for word in ["Mówca", "Rozmówca", "Speaker", "SPEAKER", "mówca", "rozmówca", "speaker"] {
        let Some(after) = s.strip_prefix(word) else { continue };
        let after_sep = after.strip_prefix([' ', '_']).unwrap_or(after);
        let digits = after_sep.chars().take_while(char::is_ascii_digit).count();
        if !(1..=2).contains(&digits) {
            continue;
        }
        let tail = after_sep[digits..].trim_start();
        if let Some(rest) = tail.strip_prefix(':') {
            let label = &s[..s.len() - tail.len()].trim_end();
            return (Some(format!("**{label}:**")), rest.trim_start());
        }
    }
    (None, line)
}

/// `S1`, `SPEAKER_00`, `Mówca 1`, `Speaker 2`: letters, an optional space or underscore, 1–2
/// digits. (Bracketed annotations such as `[śmiech]` are not labels.)
fn label_like(s: &str) -> bool {
    let letters = s.chars().take_while(|c| c.is_alphabetic()).count();
    if letters == 0 || letters > 20 {
        return false;
    }
    let rest: String = s.chars().skip(letters).collect();
    let rest = rest.strip_prefix([' ', '_']).unwrap_or(&rest);
    (1..=2).contains(&rest.len()) && rest.chars().all(|c| c.is_ascii_digit())
}

/// A word and the non-word text after it.
#[derive(Debug, Clone)]
struct Tok {
    word: String,
    sep: String,
}

/// Splits a line into a non-word lead and (word, separator) pairs. A word is a run of
/// alphanumerics and `_`, with inner apostrophes or hyphens (`we're`, `biało-czerwony`).
fn tokenize(line: &str) -> (String, Vec<Tok>) {
    let chars: Vec<char> = line.chars().collect();
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut lead = String::new();
    let mut toks: Vec<Tok> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if is_word(chars[i]) {
            let mut word = String::new();
            while i < chars.len() {
                let c = chars[i];
                let joiner = matches!(c, '\'' | '’' | '-')
                    && !word.is_empty()
                    && chars.get(i + 1).is_some_and(|&n| is_word(n));
                if is_word(c) || joiner {
                    word.push(c);
                    i += 1;
                } else {
                    break;
                }
            }
            toks.push(Tok { word, sep: String::new() });
        } else {
            match toks.last_mut() {
                Some(t) => t.sep.push(chars[i]),
                None => lead.push(chars[i]),
            }
            i += 1;
        }
    }
    (lead, toks)
}

/// Pure filler sounds: `eee`, `yyy`, `hmm`, `mhm`, `um`, `uh`, `erm`, `ehm` (and `er` in
/// English).
fn is_filler(word: &str, english: bool) -> bool {
    let w = word.to_lowercase();
    let all = |s: &str, c: char| !s.is_empty() && s.chars().all(|x| x == c);
    let run2 = |a: char, b: char| {
        // a+ b+
        let n = w.chars().take_while(|&c| c == a).count();
        n > 0 && all(&w[a.len_utf8() * n..], b)
    };
    (w.chars().count() >= 2 && (all(&w, 'e') || all(&w, 'y')))
        || (w.starts_with('h') && all(&w[1..], 'm'))
        || w == "mhm"
        || w == "erm"
        || w == "ehm"
        || run2('u', 'm')
        || run2('u', 'h')
        || (english && w == "er")
}

/// Abbreviations after which a period does not end the sentence.
fn is_abbreviation(word: &str) -> bool {
    const ABBR: &[&str] = &[
        "np", "tzn", "tj", "itd", "itp", "godz", "ul", "al", "pl", "nr", "str", "tel", "ww", "dr", "prof",
        "mgr", "inż", "św", "wg", "zob", "por", "r", "w", "m", "etc", "mr", "mrs", "ms", "vs", "approx",
    ];
    ABBR.contains(&word.to_lowercase().as_str())
}

/// Fillers out, stutters collapsed, sentence starts capitalized (one line, no label).
fn clean_line(line: &str, english: bool) -> String {
    let (mut lead, toks) = tokenize(line.trim());
    if toks.is_empty() {
        return line.trim().to_string();
    }

    // 1. Fillers.
    let mut kept: Vec<Tok> = Vec::with_capacity(toks.len());
    let count = toks.len();
    for (index, tok) in toks.into_iter().enumerate() {
        if !is_filler(&tok.word, english) {
            kept.push(tok);
            continue;
        }
        let sep = tok.sep.trim_start();
        let soft = sep.starts_with(',') || sep.starts_with('…') || sep.starts_with("...");
        let terminal = !soft && sep.starts_with(['.', '?', '!']);
        if terminal {
            // `tak eee.` → `tak.`; a line-initial `Eee. Dobra` → `Dobra`.
            let punct: String = sep.chars().take_while(|c| matches!(c, '.' | '?' | '!')).collect();
            let after = &sep[punct.len()..];
            match kept.last_mut() {
                Some(prev) => {
                    let trimmed = prev.sep.trim_end().trim_end_matches(',').trim_end().to_string();
                    // `Ciekawe. Mhm. Dobrze` → `Ciekawe. Dobrze` (no doubled period).
                    let punct = if trimmed.ends_with(['.', '?', '!', '…']) { "" } else { punct.as_str() };
                    prev.sep = format!("{trimmed}{punct}{after}");
                }
                None => lead = lead.trim_end().to_string(),
            }
        } else if sep.is_empty() && index + 1 == count {
            // Line-final filler: `tak, eee` → `tak`.
            if let Some(prev) = kept.last_mut() {
                prev.sep = prev.sep.trim_end().trim_end_matches(',').trim_end().to_string();
            }
        }
        // Otherwise (`bo yyy Marek`, `tak, eee, no`): the previous separator stays.
    }
    if kept.is_empty() {
        return String::new();
    }

    // 2. Stutters: an immediate repeat of one or two words with only single spaces between
    // them (`ja ja`, `że za że za`). Repeats with punctuation (`nie, nie, nie`) are emphatic and
    // stay; numbers are never collapsed.
    let same = |a: &Tok, b: &Tok| {
        !a.word.chars().any(|c| c.is_ascii_digit()) && a.word.to_lowercase() == b.word.to_lowercase()
    };
    let mut i = 0;
    while i < kept.len() {
        if i + 1 < kept.len() && kept[i].sep == " " && same(&kept[i], &kept[i + 1]) {
            let next = kept.remove(i + 1);
            kept[i].sep = next.sep;
            continue;
        }
        if i + 3 < kept.len()
            && kept[i].sep == " "
            && kept[i + 1].sep == " "
            && kept[i + 2].sep == " "
            && same(&kept[i], &kept[i + 2])
            && same(&kept[i + 1], &kept[i + 3])
        {
            let last = kept.remove(i + 3);
            kept.remove(i + 2);
            kept[i + 1].sep = last.sep;
            continue;
        }
        i += 1;
    }

    // 3. Capitalize the line start and sentence starts.
    // (Not after an opening bracket: `[śmiech]` is an annotation.)
    let mut sentence_start = !lead.chars().any(|c| c.is_alphanumeric() || c == '[' || c == '(');
    let mut out = lead;
    for (k, tok) in kept.iter().enumerate() {
        if sentence_start {
            out.push_str(&capitalize(&tok.word));
        } else {
            out.push_str(&tok.word);
        }
        out.push_str(&tok.sep);
        let sep_end = tok.sep.trim_end();
        sentence_start = sep_end.len() < tok.sep.len()
            && sep_end.ends_with(['.', '?', '!', '…'])
            && !(sep_end == "." && is_abbreviation(&tok.word))
            && k + 1 < kept.len();
    }
    out.trim_end().to_string()
}

/// Undo the line-start capital `clean_line` gave a continuation.
fn lower_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_uppercase() && chars.clone().next().is_some_and(char::is_lowercase) => {
            c.to_lowercase().chain(chars).collect()
        }
        _ => s.to_string(),
    }
}

fn capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(c) if c.is_lowercase() => c.to_uppercase().chain(chars).collect(),
        _ => word.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pl(s: &str) -> String {
        prepass(s, "pl")
    }

    #[test]
    fn removes_polish_fillers() {
        assert_eq!(pl("no więc eee jutro jedziemy"), "No więc jutro jedziemy");
        assert_eq!(pl("bo yyy Marek mówił"), "Bo Marek mówił");
        assert_eq!(pl("tak, eee, no dobrze"), "Tak, no dobrze");
        assert_eq!(pl("Eee. Dobra, zaczynamy."), "Dobra, zaczynamy.");
        assert_eq!(pl("hotel jest już eee zarezerwowany"), "Hotel jest już zarezerwowany");
        assert_eq!(pl("to jest tak eee."), "To jest tak.");
        assert_eq!(pl("to jest tak, yyy"), "To jest tak");
        assert_eq!(pl("Hmm, ciekawe. Mhm. Dobrze"), "Ciekawe. Dobrze");
        assert_eq!(pl("Yyyy... no nie wiem"), "No nie wiem");
        assert_eq!(pl("eee"), "");
    }

    #[test]
    fn keeps_words_that_look_like_fillers() {
        // `e` alone, `y`, `ehe`, `hej`, `um` inside words.
        assert_eq!(pl("A e-mail wysłałem, hej. Umowa jest."), "A e-mail wysłałem, hej. Umowa jest.");
        assert_eq!(pl("pociąg humoru"), "Pociąg humoru");
    }

    #[test]
    fn removes_english_fillers() {
        assert_eq!(prepass("so um tomorrow uh we leave, er, at eight", "en"), "So tomorrow we leave, at eight");
        assert_eq!(prepass("Umm, I think so. Erm.", "en"), "I think so.");
        // `er` is only a filler in English.
        assert_eq!(pl("er jest"), "Er jest");
    }

    #[test]
    fn collapses_stutters_but_keeps_emphasis() {
        assert_eq!(pl("ja ja dzisiaj rano byłem w w urzędzie"), "Ja dzisiaj rano byłem w urzędzie");
        assert_eq!(pl("powiedzieli że za że za miesiąc"), "Powiedzieli że za miesiąc");
        assert_eq!(pl("mamy mamy mamy dwadzieścia tysięcy"), "Mamy dwadzieścia tysięcy");
        assert_eq!(pl("Ale nie, nie, nie, z jakiejś firmy?"), "Ale nie, nie, nie, z jakiejś firmy?");
        assert_eq!(pl("to jest, to jest problem"), "To jest, to jest problem");
        // A stutter around a removed filler.
        assert_eq!(pl("chyba o eee o siedemnastej"), "Chyba o siedemnastej");
        // Case-insensitive, first form kept.
        assert_eq!(pl("Do do Krakowa"), "Do Krakowa");
        // Numbers are never collapsed.
        assert_eq!(pl("numer 500 500 100"), "Numer 500 500 100");
    }

    #[test]
    fn marks_turns_that_continue_a_sentence() {
        let out = prepass("Mówca 2: Dobra,\n\nMówca 1: nie ma żadnego\n\nMówca 2: problemu, bo dzisiaj.\n\nMówca 1: tak.", "pl");
        assert_eq!(
            out,
            "**Mówca 2:** Dobra…\n\n**Mówca 1:** …nie ma żadnego…\n\n**Mówca 2:** …problemu, bo dzisiaj.\n\n**Mówca 1:** Tak."
        );
    }

    #[test]
    fn capitalizes_sentence_starts() {
        assert_eq!(pl("a o której? o ósmej. dobra"), "A o której? O ósmej. Dobra");
        assert_eq!(pl("kupimy np. laptopy"), "Kupimy np. laptopy");
        assert_eq!(pl("„cytat” na start"), "„Cytat” na start");
    }

    #[test]
    fn speaker_labels_become_bold_paragraphs() {
        let input = "Mówca 1: Dzień dobry, eee, mówi Agnieszka.\nMówca 2: a pani dzwoni skąd?\n\nDalej mówi drugi.";
        assert_eq!(
            pl(input),
            "**Mówca 1:** Dzień dobry, mówi Agnieszka.\n\n**Mówca 2:** A pani dzwoni skąd?\n\nDalej mówi drugi."
        );
        assert_eq!(pl("[S1] Dzień dobry.\n[S2] Cześć."), "**S1:** Dzień dobry.\n\n**S2:** Cześć.");
        assert_eq!(prepass("Speaker 2: hello there", "en"), "**Speaker 2:** Hello there");
        assert_eq!(prepass("SPEAKER_00: ok", "en"), "**SPEAKER_00:** Ok");
        assert_eq!(pl("**Mówca 3:** już pogrubione"), "**Mówca 3:** Już pogrubione");
        // Not labels.
        assert_eq!(pl("[śmiech] no tak"), "[śmiech] no tak");
        assert_eq!(pl("Mówca powiedział: tak"), "Mówca powiedział: tak");
        assert!(has_speaker_labels(&pl("Mówca 1: tak")));
        assert!(!has_speaker_labels(&pl("Zwykły tekst: bez etykiet.")));
    }

    #[test]
    fn whitespace_is_normalized() {
        assert_eq!(pl("  pierwszy\r\n\r\n\r\n\r\ndrugi  \n\n"), "Pierwszy\n\nDrugi");
    }

    #[test]
    fn research_sample() {
        let raw = "no to tak, ja ja dzisiaj rano byłem w w urzędzie i znaczy chciałem załatwić ten, ten wniosek o dowód. \
                   poszedłem do tego fotografa na na Długiej, wiesz. aha i jeszcze jedno, bo bo musisz pamiętać.";
        assert_eq!(
            pl(raw),
            "No to tak, ja dzisiaj rano byłem w urzędzie i znaczy chciałem załatwić ten, ten wniosek o dowód. \
             Poszedłem do tego fotografa na Długiej, wiesz. Aha i jeszcze jedno, bo musisz pamiętać."
        );
    }
}
