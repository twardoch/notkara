//! Faithfulness guard: compares a cleaned chunk with its (pre-passed) input and rejects
//! summaries, dropped passages, duplications, additions and lost numbers.
//!
//! Words are `\w+` runs, lowercased, ignoring heading lines (`#…`) and bold speaker labels
//! (`**Mówca 1:**`). Matching is a longest-common-subsequence alignment, so `recall` is the share
//! of input words kept *in order* and `novel` the share of output words that align with nothing.

use crate::prepass::bold_label_len;

pub const RATIO_MIN: f32 = 0.75;
pub const RATIO_MAX: f32 = 1.15;
pub const RECALL_MIN: f32 = 0.85;
pub const NOVEL_MAX: f32 = 0.10;

#[derive(Debug, Clone, PartialEq)]
pub struct Metrics {
    pub input_words: usize,
    pub output_words: usize,
    /// Output words / input words.
    pub ratio: f32,
    /// LCS-matched words / input words.
    pub recall: f32,
    /// 1 − matched / output words.
    pub novel: f32,
    /// Digit runs of the input that the output lacks.
    pub numbers_lost: Vec<String>,
}

impl Metrics {
    /// Whether the output is an acceptable clean-verbatim version of the input.
    pub fn passes(&self) -> bool {
        if self.input_words == 0 {
            return self.output_words <= 5;
        }
        (RATIO_MIN..=RATIO_MAX).contains(&self.ratio)
            && self.recall >= RECALL_MIN
            && self.novel <= NOVEL_MAX
            && self.numbers_lost.is_empty()
    }
}

impl std::fmt::Display for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "words {}→{}, ratio {:.2}, recall {:.3}, novel {:.3}",
            self.input_words, self.output_words, self.ratio, self.recall, self.novel
        )?;
        if !self.numbers_lost.is_empty() {
            write!(f, ", numbers lost {:?}", self.numbers_lost)?;
        }
        Ok(())
    }
}

/// Measures `output` against `input`.
pub fn measure(input: &str, output: &str) -> Metrics {
    let a = words(input);
    let b = words(output);
    let matched = lcs_len(&a, &b);
    let (n, m) = (a.len(), b.len());
    let out_numbers = numbers(output);
    let mut numbers_lost: Vec<String> = numbers(input).into_iter().filter(|d| !out_numbers.contains(d)).collect();
    numbers_lost.dedup();
    Metrics {
        input_words: n,
        output_words: m,
        ratio: if n == 0 { 0.0 } else { m as f32 / n as f32 },
        recall: if n == 0 { 1.0 } else { matched as f32 / n as f32 },
        novel: if m == 0 { 0.0 } else { 1.0 - matched as f32 / m as f32 },
        numbers_lost,
    }
}

/// Text the guard looks at: no heading lines, no bold speaker labels.
fn content(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with('#') {
            continue;
        }
        // Labels can appear anywhere if a model merges paragraphs; remove every `**X:**`.
        let mut rest = t;
        while let Some(pos) = rest.find("**") {
            match bold_label_len(&rest[pos..]) {
                Some(len) => {
                    out.push_str(&rest[..pos]);
                    out.push(' ');
                    rest = &rest[pos + len..];
                }
                None => {
                    out.push_str(&rest[..pos + 2]);
                    rest = &rest[pos + 2..];
                }
            }
        }
        out.push_str(rest);
        out.push('\n');
    }
    out
}

/// Lowercased `\w+` runs.
pub fn words(text: &str) -> Vec<String> {
    content(text)
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// ASCII digit runs, in order.
fn numbers(text: &str) -> Vec<String> {
    content(text)
        .split(|c: char| !c.is_ascii_digit())
        .filter(|d| !d.is_empty())
        .map(str::to_string)
        .collect()
}

/// Length of the longest common subsequence (O(n·m) time, O(m) memory; chunks are ≤ ~1000
/// words).
fn lcs_len<'x>(a: &'x [String], b: &'x [String]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    // Intern to integers for cheap comparisons.
    let mut ids: std::collections::HashMap<&'x str, u32> = std::collections::HashMap::new();
    let mut id = |s: &'x str| {
        let n = ids.len() as u32;
        *ids.entry(s).or_insert(n)
    };
    let xs: Vec<u32> = a.iter().map(|s| id(s)).collect();
    let ys: Vec<u32> = b.iter().map(|s| id(s)).collect();
    let mut prev = vec![0u32; ys.len() + 1];
    let mut cur = vec![0u32; ys.len() + 1];
    for &x in &xs {
        for (j, &y) in ys.iter().enumerate() {
            cur[j + 1] = if x == y { prev[j] + 1 } else { cur[j].max(prev[j + 1]) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[ys.len()] as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_text_passes() {
        let t = "**Mówca 1:** Dzień dobry, mam 2 pytania.\n\n## Temat\n\nTak.";
        let m = measure(t, t);
        assert_eq!((m.input_words, m.ratio, m.recall, m.novel), (6, 1.0, 1.0, 0.0));
        assert!(m.passes(), "{m}");
    }

    #[test]
    fn clean_edit_passes() {
        let input = "no więc jutro jedziemy do Krakowa na tą konferencje a o której wyjeżdżamy";
        let output = "## Wyjazd do Krakowa\n\nNo więc jutro jedziemy do Krakowa na tą konferencję.\n\nA o której wyjeżdżamy?";
        let m = measure(input, output);
        assert!(m.passes(), "{m}");
        assert!(m.recall > 0.85 && m.novel < 0.2);
    }

    #[test]
    fn summary_fails() {
        let input = "Dzień dobry, mówi Agnieszka. Dzwonię w sprawie drutu kolczastego na ulicy Hallera, \
                     bo tam jest na 30 metrach potrójny drut na wysokości mniejszej niż 2,20.";
        let output = "- Rozmowa o drucie kolczastym przy ulicy Hallera.";
        let m = measure(input, output);
        assert!(!m.passes(), "{m}");
        assert_eq!(m.numbers_lost, vec!["30", "2", "20"]);
    }

    #[test]
    fn duplication_fails() {
        let input = "Raz dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć.";
        let m = measure(input, &format!("{input}\n\n{input}"));
        assert!(m.ratio > 1.9 && !m.passes(), "{m}");
    }

    #[test]
    fn additions_fail() {
        let input = "a b c d e f g h i j k l m n o p q r s t";
        let output = "a b c d e f g h i j k l m n o p q r s t u v w";
        let m = measure(input, output);
        assert!((m.novel - 3.0 / 23.0).abs() < 1e-6 && !m.passes(), "{m}");
    }

    #[test]
    fn lost_number_fails() {
        let m = measure("Pociąg jest o 9:15 z peronu 3.", "Pociąg jest o 9:15 z peronu trzeciego.");
        assert_eq!(m.numbers_lost, vec!["3"]);
        assert!(!m.passes());
    }

    #[test]
    fn labels_and_headings_are_ignored() {
        assert_eq!(words("## Nagłówek\n**Mówca 1:** Tak, **ważne** słowo"), vec!["tak", "ważne", "słowo"]);
    }

    #[test]
    fn lcs() {
        let w = |s: &str| s.split(' ').map(str::to_string).collect::<Vec<_>>();
        assert_eq!(lcs_len(&w("a b c d"), &w("a c d e")), 3);
        assert_eq!(lcs_len(&w("a"), &w("b")), 0);
    }
}
