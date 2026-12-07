//! Merging diarization turns into a transcript at word level.
//!
//! 1. Every word goes to the turn it overlaps most; failing that, to the turn whose edge is
//!    nearest (within [`NEAREST_MAX_SECS`]); failing that, to the previous word's speaker.
//! 2. Smoothing: a run of fewer than [`JITTER_MAX_WORDS`] words, shorter than
//!    [`JITTER_MAX_SECS`], between two runs of the same speaker is timing jitter and joins them.
//! 3. A speaker change within [`SNAP_WORDS`] words of sentence punctuation moves to it.
//! 4. One speaker left: the transcript stays as it was (no labels). Otherwise segments are cut
//!    where the speaker changes and speakers renumbered 1, 2, … by first appearance.

use crate::text::{ends_sentence, kept_lines};
use crate::{Segment, SpeakerTurn, Transcript, Word};

/// A word no turn overlaps goes to a turn whose edge is at most this far away.
const NEAREST_MAX_SECS: f64 = 0.5;
/// A run of fewer words than this…
const JITTER_MAX_WORDS: usize = 4;
/// …and shorter than this, between two runs of one speaker, is relabelled to that speaker.
const JITTER_MAX_SECS: f64 = 1.5;
/// A speaker change this many words or fewer from sentence punctuation snaps to it.
const SNAP_WORDS: usize = 4;
/// Words shorter than this are widened around their centre for overlap tests (whisper.cpp
/// often gives a token zero duration).
const MIN_WORD_SECS: f64 = 0.02;

/// A word with the index of the segment it came from.
#[derive(Debug, Clone)]
struct SegWord {
    seg: usize,
    word: Word,
}

/// Label the transcript's speech by speaker using diarization `turns` (any order; speaker
/// numbers need not be contiguous).
///
/// With two or more speakers after smoothing, `t.segments` is rebuilt: each original segment
/// is cut where the speaker changes, every piece gets `speaker: Some(n)` (1-based, by first
/// appearance) and its own `words`; consecutive pieces with the same speaker form one turn.
/// Junk segments and decoding loops (see [`Transcript::to_text`]) are dropped first. Segments
/// without word timing are split into words with times spread by length.
///
/// With no turns, or one speaker left, the segments are left as they are with `speaker: None`
/// (so [`Transcript::to_text_with_speakers`] renders exactly like [`Transcript::to_text`]).
pub fn assign_speakers(t: &mut Transcript, turns: &[SpeakerTurn]) {
    for seg in &mut t.segments {
        seg.speaker = None;
    }
    let mut turns: Vec<SpeakerTurn> =
        turns.iter().filter(|x| x.start.is_finite() && x.end.is_finite() && x.end > x.start).copied().collect();
    turns.sort_by(|a, b| a.start.total_cmp(&b.start));
    if turns.is_empty() {
        return;
    }

    let words: Vec<SegWord> = kept_lines(&t.segments)
        .into_iter()
        .flat_map(|line| {
            let seg = &t.segments[line.idx];
            let words = if seg.words.is_empty() { spread_words(seg) } else { seg.words.clone() };
            words.into_iter().map(move |word| SegWord { seg: line.idx, word })
        })
        .collect();
    if words.is_empty() {
        return;
    }

    let mut labels: Vec<Option<u32>> = words.iter().map(|w| speaker_of(&w.word, &turns)).collect();
    // Unmatched words: the previous word's speaker; leading ones take the first known.
    let mut prev = None;
    for l in labels.iter_mut() {
        if l.is_none() {
            *l = prev;
        }
        prev = *l;
    }
    let Some(first) = labels.iter().flatten().next().copied() else { return };
    let mut labels: Vec<u32> = labels.into_iter().map(|l| l.unwrap_or(first)).collect();

    let times: Vec<(f64, f64)> = words.iter().map(|w| (w.word.start, w.word.end)).collect();
    let texts: Vec<&str> = words.iter().map(|w| w.word.text.as_str()).collect();
    smooth(&mut labels, &times, &texts);
    let mut distinct = labels.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() < 2 {
        return;
    }
    snap_to_sentences(&mut labels, &texts);
    renumber(&mut labels);

    t.segments = regroup(&t.segments, words, &labels);
}

/// The speaker of `w`: largest overlap, else nearest turn edge within [`NEAREST_MAX_SECS`].
fn speaker_of(w: &Word, turns: &[SpeakerTurn]) -> Option<u32> {
    let (mut start, mut end) = (w.start.min(w.end), w.end.max(w.start));
    if end - start < MIN_WORD_SECS {
        let mid = (start + end) / 2.0;
        (start, end) = (mid - MIN_WORD_SECS / 2.0, mid + MIN_WORD_SECS / 2.0);
    }
    let mut best: Option<(u32, f64)> = None;
    let mut nearest: Option<(u32, f64)> = None;
    for t in turns {
        let overlap = end.min(t.end) - start.max(t.start);
        if overlap > 0.0 {
            if best.is_none_or(|(_, o)| overlap > o) {
                best = Some((t.speaker, overlap));
            }
        } else {
            let gap = -overlap;
            if gap <= NEAREST_MAX_SECS && nearest.is_none_or(|(_, g)| gap < g) {
                nearest = Some((t.speaker, gap));
            }
        }
    }
    best.or(nearest).map(|(s, _)| s)
}

/// Runs of equal labels as `(label, first, end_exclusive)`.
fn runs(labels: &[u32]) -> Vec<(u32, usize, usize)> {
    let mut out: Vec<(u32, usize, usize)> = Vec::new();
    for (i, &l) in labels.iter().enumerate() {
        match out.last_mut() {
            Some((last, _, end)) if *last == l => *end = i + 1,
            _ => out.push((l, i, i + 1)),
        }
    }
    out
}

/// Relabel short runs sandwiched between runs of one speaker (repeated until stable).
fn smooth(labels: &mut [u32], times: &[(f64, f64)], texts: &[&str]) {
    loop {
        let rs = runs(labels);
        let mut changed = false;
        for k in 1..rs.len().saturating_sub(1) {
            let (l, a, b) = rs[k];
            let (before, after) = (rs[k - 1].0, rs[k + 1].0);
            // A short run that ends its own sentence (`Tak, jasne.`) is a real reply, not jitter.
            if before == after
                && before != l
                && b - a < JITTER_MAX_WORDS
                && times[b - 1].1 - times[a].0 < JITTER_MAX_SECS
                && !ends_sentence(texts[b - 1])
            {
                labels[a..b].fill(before);
                changed = true;
                break; // runs changed; recompute
            }
        }
        if !changed {
            return;
        }
    }
}

/// Move each speaker change that sits within [`SNAP_WORDS`] words of sentence punctuation to
/// right after that punctuation, never emptying a turn. Prefers moving fewer words; on a tie,
/// moves the boundary back (a new speaker usually starts a new sentence).
fn snap_to_sentences(labels: &mut [u32], texts: &[&str]) {
    let n = labels.len();
    let mut b = 1;
    while b < n {
        if labels[b] == labels[b - 1] || ends_sentence(texts[b - 1]) {
            b += 1;
            continue;
        }
        let (left, right) = (labels[b - 1], labels[b]);
        // Back: words k+1..b go to the right speaker, k ends a sentence and stays left.
        let back = (1..=SNAP_WORDS).find_map(|moved| {
            let k = b.checked_sub(moved + 1)?;
            if labels[k..b].iter().any(|&l| l != left) {
                return None;
            }
            if texts[k + 1..b - 1].iter().any(|t| ends_sentence(t)) {
                return None;
            }
            ends_sentence(texts[k]).then_some((moved, k + 1))
        });
        // Forward: words b..=k go to the left speaker, k ends a sentence; the right turn keeps
        // at least the word after k.
        let forward = (1..=SNAP_WORDS).find_map(|moved| {
            let k = b + moved - 1;
            if k + 1 >= n || labels[b..=k + 1].iter().any(|&l| l != right) {
                return None;
            }
            if texts[b..k].iter().any(|t| ends_sentence(t)) {
                return None;
            }
            ends_sentence(texts[k]).then_some((moved, k + 1))
        });
        let new_b = match (back, forward) {
            (Some((mb, nb)), Some((mf, _))) if mb <= mf => nb,
            (_, Some((_, nf))) => nf,
            (Some((_, nb)), None) => nb,
            (None, None) => b,
        };
        if new_b < b {
            labels[new_b..b].fill(right);
        } else if new_b > b {
            labels[b..new_b].fill(left);
        }
        b = new_b.max(b) + 1;
    }
}

/// Speakers 1, 2, … in order of first appearance.
fn renumber(labels: &mut [u32]) {
    let mut order: Vec<u32> = Vec::new();
    for l in labels.iter_mut() {
        let n = match order.iter().position(|o| o == l) {
            Some(i) => i + 1,
            None => {
                order.push(*l);
                order.len()
            }
        };
        *l = n as u32;
    }
}

/// Cut segments where the speaker changes; drop segments that had no words (junk).
fn regroup(segments: &[Segment], words: Vec<SegWord>, labels: &[u32]) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    let mut current: Option<(usize, u32)> = None;
    for (w, &speaker) in words.into_iter().zip(labels) {
        if current != Some((w.seg, speaker)) {
            let src = &segments[w.seg];
            out.push(Segment {
                start_secs: w.word.start,
                end_secs: w.word.end,
                text: String::new(),
                words: Vec::new(),
                speaker: Some(speaker),
            });
            // A piece that starts or ends its source segment keeps that segment's edge.
            if current.is_none_or(|(s, _)| s != w.seg) {
                out.last_mut().unwrap().start_secs = src.start_secs.min(w.word.start);
            }
            current = Some((w.seg, speaker));
        }
        let seg = out.last_mut().unwrap();
        if !seg.text.is_empty() {
            seg.text.push(' ');
        }
        seg.text.push_str(&w.word.text);
        seg.end_secs = seg.end_secs.max(w.word.end);
        seg.words.push(w.word);
    }
    out
}

/// Words for a segment without word timing: split on whitespace, time spread by length.
fn spread_words(seg: &Segment) -> Vec<Word> {
    let parts: Vec<&str> = seg.text.split_whitespace().collect();
    let total: usize = parts.iter().map(|p| p.chars().count() + 1).sum();
    let span = (seg.end_secs - seg.start_secs).max(0.0);
    let mut at = seg.start_secs;
    parts
        .into_iter()
        .map(|p| {
            let len = span * (p.chars().count() + 1) as f64 / total.max(1) as f64;
            let w = Word { start: at, end: at + len, text: p.to_string() };
            at += len;
            w
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(start: f64, end: f64, speaker: u32) -> SpeakerTurn {
        SpeakerTurn { start, end, speaker }
    }

    /// A segment whose words are `text` split on spaces, `secs` each, from `start`.
    fn seg(start: f64, secs: f64, text: &str) -> Segment {
        let words: Vec<Word> = text
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| Word { start: start + i as f64 * secs, end: start + (i + 1) as f64 * secs, text: w.into() })
            .collect();
        let end = words.last().map_or(start, |w| w.end);
        Segment { words, ..Segment::new(start, end, text) }
    }

    fn transcript(segments: Vec<Segment>) -> Transcript {
        Transcript { language: "pl".into(), segments }
    }

    fn labelled(t: &Transcript) -> Vec<(Option<u32>, &str)> {
        t.segments.iter().map(|s| (s.speaker, s.text.as_str())).collect()
    }

    #[test]
    fn no_turns_or_one_speaker_leaves_transcript_alone() {
        let original = transcript(vec![seg(0.0, 0.5, "Dzień dobry wszystkim."), seg(2.0, 0.5, "To jest test.")]);
        let mut t = original.clone();
        assign_speakers(&mut t, &[]);
        assert_eq!(t, original);
        assign_speakers(&mut t, &[turn(0.0, 1.0, 7), turn(1.0, 4.0, 7)]);
        assert_eq!(t, original);
        assert!(!t.has_speakers());
        assert_eq!(t.to_text_with_speakers(|n| format!("S{n}")), t.to_text());
    }

    #[test]
    fn splits_a_segment_at_a_speaker_change() {
        // One whisper segment spanning a change of speaker at 2.0 s.
        let mut t = transcript(vec![seg(0.0, 0.5, "Jak się masz? Dobrze, dziękuję bardzo.")]);
        assign_speakers(&mut t, &[turn(0.0, 1.5, 4), turn(1.5, 3.0, 9)]);
        assert_eq!(labelled(&t), [(Some(1), "Jak się masz?"), (Some(2), "Dobrze, dziękuję bardzo.")]);
        assert_eq!(t.segments[1].words.len(), 3);
        assert_eq!(t.segments[1].start_secs, 1.5);
        assert_eq!(
            t.to_text_with_speakers(|n| format!("Mówca {n}")),
            "Mówca 1: Jak się masz?\n\nMówca 2: Dobrze, dziękuję bardzo.\n"
        );
    }

    #[test]
    fn snaps_to_sentence_punctuation() {
        // Diarization switches 1 word late: "Dobrze," still counted as speaker A.
        let mut t = transcript(vec![seg(0.0, 0.5, "Jak się masz? Dobrze, dziękuję bardzo.")]);
        assign_speakers(&mut t, &[turn(0.0, 2.0, 0), turn(2.0, 3.0, 1)]);
        assert_eq!(labelled(&t), [(Some(1), "Jak się masz?"), (Some(2), "Dobrze, dziękuję bardzo.")]);
        // …and 2 words early: "się masz?" counted as B.
        let mut t = transcript(vec![seg(0.0, 0.5, "No to jak się masz? Dobrze, dziękuję bardzo.")]);
        assign_speakers(&mut t, &[turn(0.0, 1.5, 0), turn(1.5, 5.0, 1)]);
        assert_eq!(labelled(&t), [(Some(1), "No to jak się masz?"), (Some(2), "Dobrze, dziękuję bardzo.")]);
        // Too far from punctuation: left where diarization put it.
        let mut t = transcript(vec![seg(0.0, 0.5, "Raz dwa trzy cztery pięć sześć siedem osiem.")]);
        assign_speakers(&mut t, &[turn(0.0, 2.0, 0), turn(2.0, 4.0, 1)]);
        assert_eq!(labelled(&t), [(Some(1), "Raz dwa trzy cztery"), (Some(2), "pięć sześć siedem osiem.")]);
    }

    #[test]
    fn short_reply_is_not_snapped_away() {
        // B's whole turn is "Tak, jasne." — it must survive.
        let mut t = transcript(vec![seg(0.0, 0.6, "Czy to jest jasne Tak, jasne. A więc dalej.")]);
        assign_speakers(&mut t, &[turn(0.0, 2.4, 0), turn(2.4, 3.6, 1), turn(3.6, 6.0, 0)]);
        assert_eq!(
            labelled(&t),
            [(Some(1), "Czy to jest jasne"), (Some(2), "Tak, jasne."), (Some(1), "A więc dalej.")]
        );
    }

    #[test]
    fn smooths_jitter_between_runs_of_one_speaker() {
        // One word wrongly given to speaker 2 in the middle of speaker 1, and a 2-word blip.
        let mut t = transcript(vec![
            seg(0.0, 0.3, "To jest dłuższa wypowiedź pierwszej osoby która mówi dalej"),
            seg(4.0, 0.5, "A teraz mówi ktoś inny przez dłuższą chwilę."),
        ]);
        let turns = [turn(0.0, 0.9, 1), turn(0.9, 1.2, 2), turn(1.2, 1.7, 1), turn(1.7, 2.3, 2), turn(2.3, 3.5, 1), turn(4.0, 9.0, 2)];
        assign_speakers(&mut t, &turns);
        assert_eq!(
            labelled(&t),
            [
                (Some(1), "To jest dłuższa wypowiedź pierwszej osoby która mówi dalej"),
                (Some(2), "A teraz mówi ktoś inny przez dłuższą chwilę.")
            ]
        );
        // A long enough run (3 words) is a real interjection and stays.
        let mut t = transcript(vec![seg(0.0, 0.5, "Raz dwa trzy cztery pięć sześć siedem osiem dziewięć")]);
        assign_speakers(&mut t, &[turn(0.0, 1.5, 1), turn(1.5, 3.0, 2), turn(3.0, 5.0, 1)]);
        assert_eq!(
            labelled(&t),
            [(Some(1), "Raz dwa trzy"), (Some(2), "cztery pięć sześć"), (Some(1), "siedem osiem dziewięć")]
        );
    }

    #[test]
    fn unmatched_words_follow_nearest_then_previous() {
        let mut t = transcript(vec![
            seg(0.0, 0.5, "Pierwsza osoba mówi."),
            // 0.3 s after speaker 2's turn ends: nearest edge.
            seg(5.3, 0.4, "Druga."),
            // Far from any turn: previous word's speaker.
            seg(20.0, 0.5, "Dalej druga osoba."),
        ]);
        assign_speakers(&mut t, &[turn(0.0, 1.5, 3), turn(2.0, 5.0, 8)]);
        assert_eq!(
            labelled(&t),
            [(Some(1), "Pierwsza osoba mówi."), (Some(2), "Druga."), (Some(2), "Dalej druga osoba.")]
        );
        assert_eq!(
            t.to_text_with_speakers(|n| format!("Speaker {n}")),
            "Speaker 1: Pierwsza osoba mówi.\n\nSpeaker 2: Druga.\n\nDalej druga osoba.\n"
        );
    }

    #[test]
    fn junk_is_dropped_and_words_are_synthesized() {
        let mut t = transcript(vec![
            Segment::new(0.0, 2.0, "Ala ma kota."),
            Segment::new(2.0, 3.0, "[BLANK_AUDIO]"),
            Segment::new(3.0, 5.0, "Kot ma Alę."),
        ]);
        assign_speakers(&mut t, &[turn(0.0, 2.5, 0), turn(2.5, 5.0, 1)]);
        assert_eq!(labelled(&t), [(Some(1), "Ala ma kota."), (Some(2), "Kot ma Alę.")]);
        assert_eq!(t.segments[0].words.len(), 3);
        assert!((t.segments[0].words[2].end - 2.0).abs() < 1e-9);
    }

    #[test]
    fn zero_length_words_and_unsorted_turns() {
        let w = |s: f64, text: &str| Word { start: s, end: s, text: text.into() };
        let mut seg = Segment::new(0.0, 4.0, "Tak. Nie.");
        seg.words = vec![w(1.0, "Tak."), w(3.0, "Nie.")];
        let mut t = transcript(vec![seg]);
        assign_speakers(&mut t, &[turn(2.0, 4.0, 5), turn(0.0, 2.0, 2)]);
        assert_eq!(labelled(&t), [(Some(1), "Tak."), (Some(2), "Nie.")]);
    }

    #[test]
    fn snap_helper_edges() {
        let mut l = vec![1, 2];
        snap_to_sentences(&mut l, &["a", "b."]);
        assert_eq!(l, [1, 2]);
        let mut l = vec![1, 1, 2, 2];
        snap_to_sentences(&mut l, &["a.", "b", "c", "d"]);
        assert_eq!(l, [1, 2, 2, 2]);
    }
}
