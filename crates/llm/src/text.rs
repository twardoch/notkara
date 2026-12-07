//! Backend-independent text work: prompts, output, heading and title cleanup, assembly.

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

/// The language name used in the prompts: "Polish", "English", … or a generic phrase.
fn prompt_language(language: &str) -> String {
    language_name(language).map_or_else(|| "the language of the transcript".to_string(), str::to_string)
}

fn is_polish(language: &str) -> bool {
    language.trim().to_ascii_lowercase().starts_with("pl")
}

const EXAMPLE_IN_PL: &str = "no więc eee jutro jutro jedziemy do do Krakowa na tą konferencje. a o której wyjeżdżamy? znaczy wyjeżdżamy o ósmej bo yyy Marek mówił że pociąg jest o, pociąg jest o dziewiątej piętnaście. a co z hotelem? hotel jest już eee zarezerwowany na dwie noce. dobra a druga sprawa to budżet. mamy mamy dwadzieścia tysięcy na ten kwartał. ja bym, znaczy my byśmy chcieli kupić dwa laptopy.";

const EXAMPLE_OUT_PL: &str = "## Wyjazd do Krakowa

No więc jutro jedziemy do Krakowa na tą konferencję.

A o której wyjeżdżamy?

Znaczy, wyjeżdżamy o ósmej, bo Marek mówił, że pociąg jest o dziewiątej piętnaście.

A co z hotelem?

Hotel jest już zarezerwowany na dwie noce.

## Budżet

Dobra, a druga sprawa to budżet. Mamy dwadzieścia tysięcy na ten kwartał. My byśmy chcieli kupić dwa laptopy.";

const EXAMPLE_IN_EN: &str = "so um tomorrow tomorrow we're driving to to Boston for the the conference. when do we leave? I mean we leave at eight because uh Mark said the train is at, the train is at nine fifteen. what about the hotel? the hotel is uh booked for two nights. okay the second thing is the budget. we have we have twenty thousand for this quarter. I would, I mean we would like to buy two laptops.";

const EXAMPLE_OUT_EN: &str = "## Trip to Boston

So tomorrow we're driving to Boston for the conference.

When do we leave?

I mean, we leave at eight, because Mark said the train is at nine fifteen.

What about the hotel?

The hotel is booked for two nights.

## Budget

Okay, the second thing is the budget. We have twenty thousand for this quarter. We would like to buy two laptops.";

/// System instructions for the clean-verbatim pass. The speaker-label rule is included only
/// when the text has labels (otherwise some models invent them).
pub fn cleanup_instructions(language: &str, labels: bool) -> String {
    let l = prompt_language(language);
    let (example_in, example_out, label) = if is_polish(language) {
        (EXAMPLE_IN_PL, EXAMPLE_OUT_PL, "**Mówca 1:**")
    } else {
        (EXAMPLE_IN_EN, EXAMPLE_OUT_EN, "**Speaker 1:**")
    };
    let label_rule = if labels {
        format!(
            "- Keep speaker labels such as {label} exactly as they are, each at the start of its own paragraph. Never add a label that is not in the input.\n"
        )
    } else {
        String::new()
    };
    format!(
        "You are a transcript editor. You get a raw speech-recognition transcript and return the SAME transcript, cleaned up (\"clean verbatim\"). This is NOT a summary: the output has about as many words as the input.

Do:
- Keep every sentence and every statement, in the original order and in the speaker's own words.
- Fix punctuation, capitalization and obvious spelling errors.
- Delete only filler sounds (like eee, yyy, um, uh), stutters, words repeated by accident, and false starts the speaker abandons and says again.
- Fix a misrecognized word only when the right word is obvious. Keep names and numbers exactly as written.
- Split the text into short paragraphs of 1-4 sentences. In a conversation, start a new paragraph at every change of speaker: a question and its answer are separate paragraphs.
- Add a `## ` heading of 2-5 words, in {l}, only where the topic clearly changes (about one heading per 150-300 words). Never repeat a heading.
{label_rule}
Do not:
- Do not summarize, shorten, paraphrase, explain or comment. Do not add anything that was not said.
- Do not turn speech into bullet points.
- Do not translate: write in {l}.

Example input:
{example_in}

Example output:
{example_out}

Output only the cleaned transcript in Markdown, nothing else. Every sentence of the input MUST appear in the output."
    )
}

/// The user message for one chunk. `last_heading` is the current section heading from earlier
/// chunks (never their text: models echo it).
pub fn cleanup_prompt(chunk: &str, last_heading: Option<&str>) -> String {
    let hint = match last_heading {
        Some(h) => format!(
            "This is the next part of a longer transcript. The current section heading is \"{h}\": add a heading at the start only if this part begins a new topic.\n\n"
        ),
        None => String::new(),
    };
    format!("{hint}Clean up this transcript:\n\"\"\"\n{chunk}\n\"\"\"")
}

/// Appended to the user message for the guard's greedy retry.
pub const RETRY_REMINDER: &str = "\n\nRemember: keep every sentence; do not summarize, do not add anything.";

/// System instructions for the title call.
pub fn title_instructions(language: &str) -> String {
    format!(
        "You write very short titles. Reply with the title only: at most 4 words, in {}, naming the main topic. No quotes, no Markdown, no punctuation at the end.",
        prompt_language(language)
    )
}

/// The user message for the title call.
pub fn title_prompt(excerpt: &str) -> String {
    format!("Write a title of at most 4 words for this transcript:\n\"\"\"\n{excerpt}\n\"\"\"\n\nTitle:")
}

/// The text of a Markdown heading line (`## Budżet` → `Budżet`), or `None`.
pub fn heading_text(line: &str) -> Option<&str> {
    let t = line.trim();
    let hashes = t.chars().take_while(|&c| c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &t[hashes..];
    (rest.starts_with(' ') && !rest.trim().is_empty()).then(|| rest.trim().trim_end_matches('#').trim())
}

/// The last heading in `text`, if any.
pub fn last_heading(text: &str) -> Option<String> {
    text.lines().rev().find_map(heading_text).map(str::to_string)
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

/// Cleans one cleanup answer: no reasoning, no wrapping code fence or `"""`, no level-1
/// headings (demoted to `##`), no leading heading that only repeats `context_heading`, no runs
/// of blank lines, no trailing spaces.
pub fn clean_output(raw: &str, context_heading: Option<&str>) -> String {
    let s = strip_think(raw);
    let s = strip_fence(s.trim());
    let s = strip_quotes(&s);
    let mut out: Vec<String> = Vec::new();
    for line in s.lines() {
        let line = line.trim_end();
        let line = if let Some(rest) = line.strip_prefix("# ") { format!("## {}", rest.trim()) } else { line.to_string() };
        if line.is_empty() && out.last().is_none_or(|l| l.is_empty()) {
            continue;
        }
        if out.is_empty()
            && let (Some(h), Some(ctx)) = (heading_text(&line), context_heading)
            && normalized(h) == normalized(ctx)
        {
            continue;
        }
        out.push(line);
    }
    while out.last().is_some_and(|l| l.is_empty()) {
        out.pop();
    }
    out.join("\n")
}

/// Removes the `"""` delimiters (or plain `"` wrapping the whole text) a model may echo.
fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let before = t;
        if let Some(r) = t.strip_prefix("\"\"\"") {
            t = r.trim_start();
        }
        if let Some(r) = t.strip_suffix("\"\"\"") {
            t = r.trim_end();
        }
        if t == before {
            break;
        }
    }
    // A single `"` around everything, or an unbalanced one at either end.
    let quotes = t.matches('"').count();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') && !t[1..t.len() - 1].contains('"') {
        t = &t[1..t.len() - 1];
    } else if quotes % 2 == 1 {
        if let Some(r) = t.strip_prefix('"') {
            t = r;
        } else if let Some(r) = t.strip_suffix('"') {
            t = r;
        }
    }
    t.trim().to_string()
}

/// Heading rules over the joined body: every heading becomes `## `; a heading is dropped when it
/// repeats the previous one, has more than 6 words, follows the previous heading by fewer than
/// 60 words, or has no text after it.
pub fn tidy_headings(body: &str) -> String {
    let lines: Vec<&str> = body.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut prev_heading: Option<String> = None;
    let mut words_since: Option<usize> = None; // None: no heading yet
    for (i, line) in lines.iter().enumerate() {
        let Some(h) = heading_text(line) else {
            if let Some(w) = words_since.as_mut() {
                *w += line.split_whitespace().count();
            }
            out.push(line.trim_end().to_string());
            continue;
        };
        let repeated = prev_heading.as_deref().is_some_and(|p| normalized(p) == normalized(h));
        let too_long = h.split_whitespace().count() > 6;
        let too_close = words_since.is_some_and(|w| w < 60);
        let nothing_after = lines[i + 1..].iter().all(|l| l.trim().is_empty() || heading_text(l).is_some());
        if repeated || too_long || too_close || nothing_after {
            log::debug!("dropping heading {h:?}");
            continue;
        }
        out.push(format!("## {h}"));
        prev_heading = Some(h.to_string());
        words_since = Some(0);
    }
    // Collapse blank-line runs left by dropped headings.
    let mut tidy: Vec<String> = Vec::new();
    for line in out {
        if line.is_empty() && tidy.last().is_none_or(|l| l.is_empty()) {
            continue;
        }
        tidy.push(line);
    }
    while tidy.last().is_some_and(|l| l.is_empty()) {
        tidy.pop();
    }
    tidy.join("\n")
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

    #[test]
    fn think_tags_are_removed() {
        assert_eq!(strip_think("<think>\nhmm\n</think>\n\nAnswer"), "\n\nAnswer");
        assert_eq!(strip_think("reasoning</think>Answer"), "Answer");
        assert_eq!(strip_think("Answer<think>cut off"), "Answer");
    }

    #[test]
    fn output_cleanup() {
        let raw = "<think></think>\n```markdown\n# Spotkanie\n\n\n## Ustalenia  \nTekst.\n```\n";
        assert_eq!(clean_output(raw, None), "## Spotkanie\n\n## Ustalenia\nTekst.");
        assert_eq!(clean_output("```\ntext", None), "text");
        assert_eq!(clean_output("plain\n\n\n\npara", None), "plain\n\npara");
        // Echoed delimiters.
        assert_eq!(clean_output("\"\"\"\nTak, to prawda.\n\"\"\"", None), "Tak, to prawda.");
        assert_eq!(clean_output("Tak, to prawda.\n\"\"\"", None), "Tak, to prawda.");
        assert_eq!(clean_output("\"Tak, to prawda.\"", None), "Tak, to prawda.");
        assert_eq!(clean_output("Powiedział \"tak\" i wyszedł.", None), "Powiedział \"tak\" i wyszedł.");
        // A leading heading that repeats the context hint goes.
        assert_eq!(clean_output("## Budżet\n\nDalej.", Some("Budżet")), "Dalej.");
        assert_eq!(clean_output("## Inny temat\n\nDalej.", Some("Budżet")), "## Inny temat\n\nDalej.");
    }

    #[test]
    fn cleanup_prompts() {
        let pl = cleanup_instructions("pl", false);
        assert!(pl.contains("in Polish, only where the topic clearly changes"));
        assert!(pl.contains("Do not translate: write in Polish."));
        assert!(pl.contains("## Wyjazd do Krakowa"));
        assert!(!pl.contains("speaker labels"));
        assert!(pl.contains("Never repeat a heading.\n\nDo not:"));
        let pl = cleanup_instructions("pl", true);
        assert!(pl.contains("- Keep speaker labels such as **Mówca 1:** exactly as they are"));
        assert!(pl.contains("not in the input.\n\nDo not:"));
        let en = cleanup_instructions("en", true);
        assert!(en.contains("**Speaker 1:**") && en.contains("## Trip to Boston") && en.contains("write in English."));
        let xx = cleanup_instructions("xx", false);
        assert!(xx.contains("write in the language of the transcript.") && xx.contains("Boston"));

        assert_eq!(cleanup_prompt("tekst", None), "Clean up this transcript:\n\"\"\"\ntekst\n\"\"\"");
        let p = cleanup_prompt("tekst", Some("Budżet"));
        assert!(p.starts_with("This is the next part of a longer transcript. The current section heading is \"Budżet\""));
        assert!(p.ends_with("Clean up this transcript:\n\"\"\"\ntekst\n\"\"\""));
        assert!(title_instructions("pl").contains("in Polish, naming the main topic"));
        assert!(title_prompt("x").ends_with("\"\"\"\nx\n\"\"\"\n\nTitle:"));
    }

    #[test]
    fn headings_are_tidied() {
        let words = |n: usize| (0..n).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
        let body = format!(
            "### Początek\n\n{}\n\n## Początek\n\n{}\n\n## Bardzo długi nagłówek który ma za dużo słów\n\n{}\n\n## Drugi temat\n\n{}\n\n# Za blisko\n\n{}\n\n## Pusty",
            words(70),
            words(10),
            words(70),
            words(20),
            words(5)
        );
        let tidy = tidy_headings(&body);
        let heads: Vec<&str> = tidy.lines().filter(|l| l.starts_with('#')).collect();
        assert_eq!(heads, vec!["## Początek", "## Drugi temat"], "{tidy}");
        assert!(!tidy.contains("\n\n\n"));
        assert_eq!(tidy.split_whitespace().filter(|w| w.starts_with('w')).count(), 175);
    }

    #[test]
    fn heading_helpers() {
        assert_eq!(heading_text("## Budżet ##"), Some("Budżet"));
        assert_eq!(heading_text("#hashtag"), None);
        assert_eq!(heading_text("**Mówca 1:** tak"), None);
        assert_eq!(last_heading("## A\n\nx\n\n## B\n\ny").as_deref(), Some("B"));
        assert_eq!(last_heading("x"), None);
    }

    #[test]
    fn title_cleanup() {
        assert_eq!(clean_title("\"Plan wyjazdu do Krakowa.\"").as_deref(), Some("Plan wyjazdu do Krakowa"));
        assert_eq!(clean_title("Tytuł: **Budżet na rok 2027 i dalej**").as_deref(), Some("Budżet na rok 2027"));
        assert_eq!(clean_title("<think>x</think>\n# Quarterly planning!\nMore").as_deref(), Some("Quarterly planning"));
        assert_eq!(clean_title("„Spotkanie zespołu” — notatki").as_deref(), Some("Spotkanie zespołu notatki"));
        assert_eq!(clean_title("  \n...\n"), None);
        // An unclosed reasoning block (LFM3) counts as no answer.
        assert_eq!(clean_title("<think>\nThe user wants a title"), None);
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
    }
}
