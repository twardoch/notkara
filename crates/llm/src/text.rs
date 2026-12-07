//! Backend-independent text work: prompts, chunking, output and title cleanup, assembly.

/// English name of a language for the prompt, from an ISO 639-1 code (`None` if unknown).
pub fn language_name(code: &str) -> Option<&'static str> {
    let code = code.trim().to_ascii_lowercase();
    let code = code.split(['-', '_']).next().unwrap_or("");
    Some(match code {
        "pl" => "Polish",
        "en" => "English",
        "de" => "German",
        "fr" => "French",
        "es" => "Spanish",
        "it" => "Italian",
        "pt" => "Portuguese",
        "nl" => "Dutch",
        "cs" => "Czech",
        "sk" => "Slovak",
        "uk" => "Ukrainian",
        "ru" => "Russian",
        "sv" => "Swedish",
        "da" => "Danish",
        "no" | "nb" | "nn" => "Norwegian",
        "fi" => "Finnish",
        "hu" => "Hungarian",
        "ro" => "Romanian",
        "lt" => "Lithuanian",
        "lv" => "Latvian",
        "et" => "Estonian",
        "el" => "Greek",
        "tr" => "Turkish",
        "ja" => "Japanese",
        "zh" => "Chinese",
        "ko" => "Korean",
        _ => return None,
    })
}

/// "Write in Polish, the language of the transcript" or a generic variant.
fn language_rule(language: &str) -> String {
    match language_name(language) {
        Some(name) => format!(
            "Write in {name}, the language of the transcript. Do not translate. If the speakers switch languages, keep each part in the language it was spoken in."
        ),
        None => "Write in the same language as the transcript. Do not translate.".to_string(),
    }
}

/// System instructions for turning a transcript (or part of one) into Markdown notes.
pub fn notes_instructions(language: &str) -> String {
    format!(
        "You are a careful editor. You turn a raw speech transcript into clean, well-structured Markdown notes.\n\
         Rules:\n\
         - {}\n\
         - Keep every fact, name, number, date, decision and action item. Do not invent anything (no dates, months, names or details that were not said) and do not add your own comments.\n\
         - Remove filler words, false starts and repetitions. Fix obvious speech-recognition errors only when you are certain.\n\
         - Structure: `##` headings for the topics, short paragraphs, bullet lists for lists of items, decisions and action items.\n\
         - Output only the Markdown notes: no title line, no preamble, no closing remarks, no code fences.",
        language_rule(language)
    )
}

/// The user message carrying one chunk of the transcript.
pub fn notes_prompt(chunk: &str, part: usize, parts: usize) -> String {
    if parts <= 1 {
        format!("Turn this transcript into Markdown notes.\n\nTranscript:\n\n{chunk}")
    } else {
        format!(
            "This is part {part} of {parts} of a longer transcript. Turn this part into Markdown notes; \
             another part continues {where_}, so do not add an introduction or a summary of the whole.\n\n\
             Transcript, part {part} of {parts}:\n\n{chunk}",
            where_ = if part < parts { "after it" } else { "before it" }
        )
    }
}

/// System instructions for the title call.
pub fn title_instructions(language: &str) -> String {
    let lang = language_name(language).map_or_else(|| "the language of the notes".to_string(), |n| n.to_string());
    format!(
        "You write very short titles. Reply with the title only: at most 4 words, in {lang}, \
         no quotes, no Markdown, no punctuation at the end."
    )
}

/// The user message for the title call.
pub fn title_prompt(notes_excerpt: &str) -> String {
    format!("Write a title of at most 4 words for these notes:\n\n{notes_excerpt}\n\nTitle:")
}

/// Splits `text` into chunks of at most `max` units as measured by `measure`, on paragraph
/// boundaries where possible, then on sentence and finally on word boundaries. Paragraphs within
/// a chunk are separated by a blank line.
pub fn chunk_text(text: &str, max: usize, measure: &dyn Fn(&str) -> usize) -> Vec<String> {
    let max = max.max(1);
    let mut pieces: Vec<String> = Vec::new();
    for para in paragraphs(text) {
        if measure(&para) <= max {
            pieces.push(para);
            continue;
        }
        // Too long: pack its sentences (and over-long sentences' words) into pieces.
        let mut units: Vec<String> = Vec::new();
        for sentence in sentences(&para) {
            if measure(&sentence) <= max {
                units.push(sentence);
            } else {
                units.extend(pack(sentence.split_whitespace().map(str::to_string), max, " ", measure));
            }
        }
        pieces.extend(pack(units.into_iter(), max, " ", measure));
    }
    pack(pieces.into_iter(), max, "\n\n", measure)
}

/// Greedily joins `units` with `sep` while the result stays within `max`.
fn pack(units: impl Iterator<Item = String>, max: usize, sep: &str, measure: &dyn Fn(&str) -> usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for u in units {
        if cur.is_empty() {
            cur = u;
            continue;
        }
        let candidate = format!("{cur}{sep}{u}");
        if measure(&candidate) <= max {
            cur = candidate;
        } else {
            out.push(std::mem::replace(&mut cur, u));
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// Paragraphs: blocks separated by blank lines, inner line breaks folded to spaces.
fn paragraphs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                out.push(cur.join(" "));
                cur.clear();
            }
        } else {
            cur.push(line.trim());
        }
    }
    if !cur.is_empty() {
        out.push(cur.join(" "));
    }
    out
}

/// Sentences: split after `.`, `!`, `?` or `…` followed by whitespace.
fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '…') && chars.peek().is_some_and(|n| n.is_whitespace()) {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Removes reasoning blocks (`<think>…</think>`), including a dangling closing tag (template
/// opened the block) or an unclosed opening tag (generation cut off while thinking).
pub fn strip_think(s: &str) -> String {
    let mut s = s.to_string();
    while let Some(start) = s.find("<think>") {
        match s[start..].find("</think>") {
            Some(end) => s.replace_range(start..start + end + "</think>".len(), ""),
            None => {
                s.truncate(start);
                break;
            }
        }
    }
    if let Some(end) = s.rfind("</think>") {
        s = s[end + "</think>".len()..].to_string();
    }
    s
}

/// Cleans one model answer into a Markdown body: no reasoning, no wrapping code fence, no
/// level-1 headings (demoted to `##`; the document title is added by [`assemble`]), no runs of
/// blank lines, no trailing spaces.
pub fn clean_output(raw: &str) -> String {
    let s = strip_think(raw);
    let s = strip_fence(s.trim());
    let mut out: Vec<String> = Vec::new();
    for line in s.lines() {
        let line = line.trim_end();
        let line = if let Some(rest) = line.strip_prefix("# ") { format!("## {}", rest.trim()) } else { line.to_string() };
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

/// Removes a code fence wrapping the whole text (```` ```markdown … ``` ````); also a lone
/// opening fence when the closing one was cut off.
fn strip_fence(s: &str) -> String {
    let Some(first) = s.lines().next() else { return String::new() };
    if !first.trim_start().starts_with("```") {
        return s.to_string();
    }
    let mut lines: Vec<&str> = s.lines().skip(1).collect();
    if lines.last().is_some_and(|l| l.trim() == "```") {
        lines.pop();
    }
    lines.join("\n").trim().to_string()
}

/// Cleans a model's title answer: first line, no reasoning, labels, quotes, Markdown or trailing
/// punctuation; at most 4 words. `None` if nothing is left.
pub fn clean_title(raw: &str) -> Option<String> {
    let s = strip_think(raw);
    let line = s.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("```"))?;
    let mut t = line.trim_start_matches(['#', '*', '_', '-', '>', ' ']).trim().to_string();
    for label in ["title:", "tytuł:", "tytul:", "titel:", "titre:", "título:", "titolo:"] {
        if t.to_lowercase().starts_with(label) {
            t = t[label.len()..].trim().to_string();
        }
    }
    let strip: &[char] = &['"', '\'', '„', '”', '“', '‘', '’', '«', '»', '`', '*', '_', '#', '[', ']', '(', ')'];
    let words: Vec<String> = t
        .split_whitespace()
        .map(|w| w.trim_matches(strip).to_string())
        .filter(|w| !w.is_empty() && w.chars().any(char::is_alphanumeric))
        .take(4)
        .collect();
    let mut title = words.join(" ");
    title = title.trim_end_matches(['.', ',', ':', ';', '!', '?', '…', '-', '–', '—']).trim().to_string();
    (!title.is_empty()).then_some(title)
}

/// A title when the model gives none: the first heading of the notes, else the first words of
/// the transcript, else a generic word.
pub fn fallback_title(notes: &str, transcript: &str, language: &str) -> String {
    let heading = notes.lines().find_map(|l| l.trim().strip_prefix('#').map(|h| h.trim_start_matches('#').to_string()));
    heading
        .and_then(|h| clean_title(&h))
        .or_else(|| clean_title(transcript))
        .unwrap_or_else(|| if language.starts_with("pl") { "Notatka".to_string() } else { "Notes".to_string() })
}

/// Lowercase alphanumerics only, for comparing a heading with the title.
fn normalized(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Final Markdown: `# {title}`, a blank line, then the body without a leading heading that just
/// repeats the title.
pub fn assemble(title: &str, body: &str) -> String {
    let body = body.trim();
    let mut lines = body.lines();
    let rest = match lines.next() {
        Some(first) if first.starts_with('#') && normalized(first.trim_start_matches('#')) == normalized(title) => {
            lines.collect::<Vec<_>>().join("\n").trim().to_string()
        }
        _ => body.to_string(),
    };
    if rest.is_empty() { format!("# {title}\n") } else { format!("# {title}\n\n{rest}\n") }
}

/// The beginning of `notes`, cut at a line boundary, at most `max_chars` characters.
pub fn excerpt(notes: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for line in notes.lines() {
        if out.chars().count() + line.chars().count() + 1 > max_chars {
            if out.is_empty() {
                out = line.chars().take(max_chars).collect();
            }
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> usize {
        s.split_whitespace().count()
    }

    #[test]
    fn chunking_keeps_paragraphs_together() {
        let text = "one two three\n\nfour five\nsix\n\nseven eight nine ten";
        let chunks = chunk_text(text, 6, &words);
        assert_eq!(chunks, vec!["one two three\n\nfour five six", "seven eight nine ten"]);
    }

    #[test]
    fn chunking_splits_long_paragraphs_by_sentence_then_word() {
        let text = "Ala ma kota. Kot ma Alę! A b c d e f g h i j k l.";
        let chunks = chunk_text(text, 5, &words);
        assert!(chunks.iter().all(|c| words(c) <= 5), "{chunks:?}");
        assert_eq!(chunks[0], "Ala ma kota.");
        assert_eq!(chunks.join(" ").split_whitespace().count(), words(text));
    }

    #[test]
    fn chunking_small_text_is_one_chunk() {
        assert_eq!(chunk_text("a\n\nb", 100, &words), vec!["a\n\nb"]);
        assert!(chunk_text("  \n\n ", 100, &words).is_empty());
    }

    #[test]
    fn think_tags_are_removed() {
        assert_eq!(strip_think("<think>\nhmm\n</think>\n\nAnswer"), "\n\nAnswer");
        assert_eq!(strip_think("reasoning</think>Answer"), "Answer");
        assert_eq!(strip_think("Answer<think>cut off"), "Answer");
    }

    #[test]
    fn output_cleanup() {
        let raw = "<think></think>\n```markdown\n# Spotkanie\n\n\n## Ustalenia  \n- jeden\n```\n";
        assert_eq!(clean_output(raw), "## Spotkanie\n\n## Ustalenia\n- jeden");
        assert_eq!(clean_output("```\ntext"), "text");
        assert_eq!(clean_output("plain\n\n\n\npara"), "plain\n\npara");
    }

    #[test]
    fn title_cleanup() {
        assert_eq!(clean_title("\"Plan wyjazdu do Krakowa.\"").as_deref(), Some("Plan wyjazdu do Krakowa"));
        assert_eq!(clean_title("Tytuł: **Budżet na rok 2027 i dalej**").as_deref(), Some("Budżet na rok 2027"));
        assert_eq!(clean_title("<think>x</think>\n# Quarterly planning!\nMore").as_deref(), Some("Quarterly planning"));
        assert_eq!(clean_title("„Spotkanie zespołu” — notatki").as_deref(), Some("Spotkanie zespołu notatki"));
        assert_eq!(clean_title("  \n...\n"), None);
    }

    #[test]
    fn assemble_drops_duplicate_heading() {
        assert_eq!(assemble("Plan wyjazdu", "## Plan wyjazdu\n\nTekst"), "# Plan wyjazdu\n\nTekst\n");
        assert_eq!(assemble("Plan", "## Inne\n\nTekst"), "# Plan\n\n## Inne\n\nTekst\n");
    }

    #[test]
    fn fallback_title_uses_heading() {
        assert_eq!(fallback_title("## Budżet i plany na wiosnę\n\nx", "", "pl"), "Budżet i plany na");
        assert_eq!(fallback_title("", "", "pl"), "Notatka");
    }

    #[test]
    fn excerpt_cuts_on_lines() {
        assert_eq!(excerpt("abc\ndef\nghi", 8), "abc\ndef");
        assert_eq!(excerpt("abcdefghij", 4), "abcd");
    }

    #[test]
    fn language_names() {
        assert_eq!(language_name("pl"), Some("Polish"));
        assert_eq!(language_name("en-US"), Some("English"));
        assert_eq!(language_name(""), None);
        assert!(notes_instructions("pl").contains("Polish"));
    }
}
