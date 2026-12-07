//! Language-aware micro-typography applied to the text of a note before it is typeset.
//!
//! - straight quotes become the language's quotation marks (Polish „…” with «…» inside,
//!   English “…” with ‘…’, German/Czech/Slovak „…“ with ‚…‘) and apostrophes become ’;
//! - `...` becomes …, `--` becomes –, `---` becomes —, and a hyphen between spaces becomes a
//!   spaced en dash tied to the preceding word (a dash never starts a line);
//! - in Polish, Czech and Slovak a one-letter word (`w`, `i`, `z`, `o`, `a`, `u`…) is tied
//!   to the following word with a no-break space so it never ends a line.
//!
//! The state carries over between the text pieces of one paragraph (`run` / `note`), so a
//! quote that opens before `**bold**` text closes correctly after it.

/// No-break space.
pub const NBSP: char = '\u{a0}';

#[derive(Debug, Clone)]
pub struct Typo {
    quotes: [char; 4],
    tie_single_letters: bool,
    /// A single quote was opened and not yet closed.
    single_open: bool,
    /// The last two characters written (most recent first); spaces at the start.
    p1: char,
    p2: char,
}

impl Typo {
    pub fn new(lang: &str) -> Self {
        let quotes = match lang {
            "pl" => ['„', '”', '«', '»'],
            "de" | "cs" | "sk" => ['„', '“', '‚', '‘'],
            _ => ['“', '”', '‘', '’'],
        };
        Self { quotes, tie_single_letters: matches!(lang, "pl" | "cs" | "sk"), single_open: false, p1: ' ', p2: ' ' }
    }

    /// Records that a non-text item (code, a line break) came between text pieces.
    pub fn note(&mut self, c: char) {
        self.p2 = self.p1;
        self.p1 = c;
    }

    /// Typesets one piece of text, continuing from the state of the previous piece.
    pub fn run(&mut self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len() + 8);
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            let next = chars.get(i + 1).copied();
            match c {
                '"' => {
                    let q = if opens(self.p1) { self.quotes[0] } else { self.quotes[1] };
                    self.push(&mut out, q);
                }
                '\'' => {
                    // Inside a word it is an apostrophe; after a word it closes an open
                    // single quote (or is an apostrophe: `the Joneses'`).
                    let q = if self.p1.is_alphanumeric() && next.is_some_and(char::is_alphanumeric) {
                        '’'
                    } else if opens(self.p1) {
                        self.single_open = true;
                        self.quotes[2]
                    } else if self.single_open {
                        self.single_open = false;
                        self.quotes[3]
                    } else {
                        '’'
                    };
                    self.push(&mut out, q);
                }
                '.' if next == Some('.') && chars.get(i + 2) == Some(&'.') => {
                    self.push(&mut out, '…');
                    i += 2;
                }
                '-' if next == Some('-') => {
                    if chars.get(i + 2) == Some(&'-') {
                        self.push(&mut out, '—');
                        i += 2;
                    } else {
                        self.dash(&mut out, '–');
                        i += 1;
                    }
                }
                '-' if self.p1.is_whitespace() && next.is_none_or(char::is_whitespace) => {
                    self.dash(&mut out, '–');
                }
                '–' if self.p1.is_whitespace() => self.dash(&mut out, '–'),
                ' ' if self.tie_single_letters
                    && self.p1.is_alphabetic()
                    && !(self.p2.is_alphanumeric() || matches!(self.p2, '’' | '\'' | '-' | '.' | '@' | '&')) =>
                {
                    self.push(&mut out, NBSP);
                }
                // A number keeps a short word after it (units, `pm`, `egz.`) on its line.
                // …and digit groups (`24 600`) stay together.
                ' ' if self.p1.is_ascii_digit()
                    && (short_word_follows(&chars[i + 1..]) || next.is_some_and(|c| c.is_ascii_digit())) =>
                {
                    self.push(&mut out, NBSP);
                }
                _ => self.push(&mut out, c),
            }
            i += 1;
        }
        out
    }

    fn push(&mut self, out: &mut String, c: char) {
        out.push(c);
        self.p2 = self.p1;
        self.p1 = c;
    }

    /// Writes a dash; a spaced dash is tied to the word before it.
    fn dash(&mut self, out: &mut String, d: char) {
        if out.ends_with(' ') {
            out.pop();
            out.push(NBSP);
        }
        self.push(out, d);
    }
}

/// Whether `rest` starts with a word of at most three letters (`kg`, `pm`, `egz.`, `min`).
fn short_word_follows(rest: &[char]) -> bool {
    let n = rest.iter().take_while(|c| c.is_alphabetic()).count();
    (1..=3).contains(&n) && rest.get(n).is_none_or(|c| !c.is_alphanumeric())
}

/// Whether a quote after `prev` is an opening one.
fn opens(prev: char) -> bool {
    prev.is_whitespace() || matches!(prev, '(' | '[' | '{' | '—' | '–' | '/' | '„' | '“' | '‘' | '‚' | '«' | '»')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pl(s: &str) -> String {
        Typo::new("pl").run(s)
    }

    #[test]
    fn polish_single_letter_words_are_tied() {
        assert_eq!(pl("byłem w domu i z kotem"), "byłem w\u{a0}domu i\u{a0}z\u{a0}kotem");
        assert_eq!(pl("A potem o tym"), "A\u{a0}potem o\u{a0}tym");
        // Not inside words, initials or after an apostrophe.
        assert_eq!(pl("kawa z mlekiem, J. Kowalski"), "kawa z\u{a0}mlekiem, J. Kowalski");
        assert_eq!(pl("rock'n'roll a"), "rock’n’roll a");
        // English is left alone.
        assert_eq!(Typo::new("en").run("a cat"), "a cat");
    }

    #[test]
    fn quotes_follow_the_language() {
        assert_eq!(pl("Powiedział \"tak\" i 'nie'."), "Powiedział „tak” i\u{a0}«nie».");
        assert_eq!(Typo::new("en").run("He said \"yes\", it's 'fine'."), "He said “yes”, it’s ‘fine’.");
    }

    #[test]
    fn quotes_span_pieces() {
        let mut t = Typo::new("pl");
        let a = t.run("Hasło \"");
        let b = t.run("ważne");
        let c = t.run("\" zostało");
        assert_eq!(format!("{a}{b}{c}"), "Hasło „ważne” zostało");
    }

    #[test]
    fn dashes_and_ellipses() {
        assert_eq!(Typo::new("en").run("wait... ok - fine -- yes---no"), "wait… ok\u{a0}– fine\u{a0}– yes—no");
        assert_eq!(Typo::new("en").run("well-known 2024-12-07"), "well-known 2024-12-07");
        assert_eq!(Typo::new("en").run("at 7 pm, 45 kg, 3 beds"), "at 7\u{a0}pm, 45\u{a0}kg, 3 beds");
        assert_eq!(Typo::new("pl").run("24 600 zł"), "24\u{a0}600\u{a0}zł");
    }
}
