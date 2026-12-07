# Transcript cleanup: faithful "clean verbatim" Markdown with small local LLMs

Status: research report (2026-12-07). Scope: crate `notkara-llm`, which today turns a transcript into *notes*. This document specifies a faithful transcript cleanup that replaces that step. Experiments ran on an M2 with 24 GB of memory; scratch code is listed at the end.

## TL;DR

- **The summaries come from the prompt, not the models.** The current prompt asks for "Markdown notes" with "bullet lists for … decisions and action items". With the same model (Qwen3-4B), the current prompt produced the following; the new prompt kept recall ≥ 0.99 on every file:

  | File | Words kept (output/input) | Input words kept in order (recall) |
  |---|---|---|
  | 206-word phone call | 76 of 209 (ratio 0.36) | 0.19 |
  | 913-word call | — (ratio 0.73) | 0.36 |

- **Recipe** (details in the Recommendation section):
  1. **Deterministic pre-pass:** remove fillers, collapse stutters, format speaker labels.
  2. **Split with `text-splitter`:** 500–900 tokens per chunk, no overlap, paragraph and speaker-turn boundaries first.
  3. **Cleanup pass per chunk:** one "clean verbatim" prompt with explicit Do / Do not lists and one short example in the target language. Pass only the previous chunk's last heading as context, never its text.
  4. **Low temperature, repeat penalty off.**
  5. **Per-chunk faithfulness guard:** check word ratio, ordered-word recall, novel words and numbers. On failure, retry once greedy; if that also fails, fall back to the pre-passed raw chunk.
  6. **Heading clean-up in code**, then the existing title call on the cleaned text.
- **Measured with the final prompt (v4):** Apple FM, Qwen3-4B and Nemotron produced word ratio 0.98–1.02, recall ≥ 0.98, novel words ≤ 0.01, and no lost numbers on all 7 test files. LFM3 needed the guard: it fell back on 2 of 14 chunks.

## 1. text-splitter (benbrandt/text-splitter)

- **Version:** 0.33.6, the latest on docs.rs. A clone is in `_private/text-splitter`, at the 2026-12-07 commit.
- **API:** `TextSplitter::new(ChunkConfig::new(min..max).with_sizer(S).with_overlap(n)?.with_trim(true)).chunks(text)` yields `&str` slices.
  - **Capacity:** either a single number or a range. With a range, a chunk is emitted once its size falls inside the range.
  - **Overlap:** `with_overlap` returns an error if the overlap is ≥ capacity.
  - **Trimming:** on by default.
  - **Offsets:** `chunk_indices` and `chunk_char_indices` also give offsets.
- **Sizers:**
  - Characters, the default.
  - `tokenizers` (HF `Tokenizer`, feature `tokenizers`; call `with_truncation(None)` first).
  - `tiktoken-rs` (`CoreBPE`).
  - Any type implementing `ChunkSizer { fn size(&self, &str) -> usize }`.
  - **Notkara should use the last option:** a newtype that wraps `Backend::count_tokens`, which is exact for both backends (llama.cpp vocab tokenize; Apple `tokenCount(for:)` on 26.4+). That avoids pulling in `tokenizers` or `tiktoken`. Closures are not sizers, so it has to be a small struct.
- **Semantic levels for plain text, coarsest first:**
  1. Runs of newlines, where more newlines rank higher, so a blank line outranks a single line break. Source: `src/splitter/text.rs`, `LineBreaks(count)`.
  2. Sentences, via ICU segmentation.
  3. Words.
  4. Graphemes.
  5. Characters.

  It never splits inside a word unless a single word exceeds the capacity.
  - Consequence: **one speaker turn per paragraph** (blank line between turns) makes turns the preferred split points automatically.
  - Whisper paragraphs (our ASR output already uses blank lines) are the next preference, then sentences.
  - On the 913-word transcript, the range 1500..2400 chars produced chunks of 1812, 1547, 1542 and 111 chars, all on paragraph boundaries.
- **Tiny tail chunk:** text-splitter can leave a small last chunk (the 111 chars above). Merge it into the previous chunk when it is smaller than a third of the minimum size.
- **Overlap: do not use it** for a rewrite task. Overlapping input is cleaned twice and duplicated in the output. Continuity comes from the previous-heading hint instead (§2).
- **Chunk sizes:**
  - Polish ≈ 2.9 chars/token on Qwen3 and ≈ 3.2 on Apple; English ≈ 4.3.
  - The output is about as long as the input plus a few heading tokens.
  - **Apple FM (4096-token context):** the PL system prompt is 402 tokens and the user framing about 60. Budget = system + framing + input + 1.15 × input + 64 ≤ 4096, so input ≤ ~1600. Use a **500..900-token** range: quality and speed are better in that range, and the guard retry still fits.
  - **GGUF:** use the same **500..900 tokens**, with the context sized per request as today (`n_ctx` ≈ prompt + 1.3 × input + 256; ≤ 4096 is enough). Larger chunks only increase the risk of drift and give no quality gain. Throughput on the M2 is about 60–70 s per 300 Polish words for Qwen3-4B.

## 2. Prompting: what the literature says and what we observed

### Literature (abbreviated)

- **Generative error correction (GER) degrades strong ASR output.** HyPoradise (arXiv 2309.15701) introduced the GER benchmark. "Revisiting ASR Error Correction with Specialized Models" (arXiv 2405.15216) found that prompted LLMs made 2–5 % WER much worse, with 3–11 % of output words hallucinated. Few-shot prompting even hurt.
- **Over-correction is the main risk.**
  - Conservative-filtering work (arXiv 2407.13300) treats over-correction as the core problem.
  - Chain-of-Correction (arXiv 2504.01519) corrects segment by segment, anchored on the original text.
  - "Fewer Hallucinations, More Verification" (arXiv 2505.24347) adds a verify-against-source step.
- **DRES, a disfluency-removal benchmark (arXiv 2509.20321):**
  - Segmenting the input helps.
  - More few-shot examples can make models over-edit.
  - Reasoning models over-delete.
  - Qwen models are high-precision and low-recall: they rarely delete.
  - It aligns output words to input words to compute precision, recall and F1. Our guard does the same.
- **Clean verbatim** (Rev, GoTranscript) removes fillers, stutters, false starts and accidental repetitions. It keeps every content word and the speaker's own wording, with no paraphrase.
- **Repeat penalty works against copying.** A copy-edit task must reproduce the input tokens, which is exactly what a repeat penalty punishes. Set it to 1.0; in llama.cpp the penalties sampler is a no-op at 1.0/0/0, or drop it from the chain.
- **Qwen3 model card:** non-thinking mode uses temperature 0.7, top_p 0.8, top_k 20, min_p 0. It warns against pure greedy decoding because of endless repetition. Thinking is turned off with `enable_thinking=false`, which `gguf.rs` already does.
- **LFM3 card:** temperature 0.1, top_k 50, repeat penalty 1.1; we override the penalty to 1.0.
- **Nemotron 3.5 Bolt card:** temperature 1.0, top_p 0.95, thinking on by default (turn it off with `enable_thinking=false`).
- **Apple Foundation Models:**
  - Instructions take priority over the prompt, so the transcript belongs in the prompt, never in the instructions.
  - `.permissiveContentTransformations` guardrails are meant for transforming user content, and only apply to String output, not `@Generable`.
  - The context window is 4096 tokens.
  - Apple's prompting guidance: few short examples, imperative MUST / DO NOT, and build conditional rules in code rather than as if/else text.
- **Polish is not supported by Apple FM.** It is not in Apple's supported-language list for 26/27, and `supportedLanguages` on this Mac returns da, de, en, es, fr, it, ja, ko, nb, nl, pt, sv, tr, vi and zh. It nevertheless cleans Polish faithfully in practice, with occasional misspellings (see §5).

### Failure modes found experimentally (each one drove a prompt change)

1. **"Notes" framing leads to summaries and bullets.** Seen with the current prompt. Fix: "return the SAME transcript … NOT a summary … about as many words".
2. **Passing the previous cleaned text as context makes Apple FM echo it.** With the previous ~400 characters given as context, Apple FM repeated that text, and in one chunk dropped 41 % of its own content (chunk ratios 0.72 and 1.32, recall 0.59). Fix: pass **only the last heading** as context. The final prompt had no echoes on any backend.
3. **Mentioning speaker labels when there are none makes Apple FM invent `[S1]`/`[S2]` alternation.** That puts wrong speaker attributions on every line. Fix: **include the label rule only when the input actually has labels**, decided in code.
4. **Delimiters leak.** Apple sometimes echoed the closing `"""`. Fix: strip surrounding quotes and fences in code.
5. **Headings appear on every input paragraph** (Qwen v2: 9 headings in 913 words, several repeated). Fix: "only where the topic clearly changes (about one heading per 150-300 words). Never repeat a heading." Also post-process in code.
6. **A separate heading pass over numbered paragraphs was worse** than inline headings:
   - Qwen and Nemotron gave 10–22 headings, about one per paragraph.
   - Apple returned whole sentences as headings, or nothing.

   Keep headings inline in the cleanup pass.
7. **The models do not remove fillers or stutters reliably.** At temperature 0.2, Qwen copies even "ja ja", "na na" and "Eee". Fix: do it **deterministically before the LLM**, which is safe and exact (§Recommendation).
8. **LFM3 leaks the few-shot example and appends extra content.** It copied the example sentence "a co z hotelem…" into the output, appended an English rewrite of note_en with bullets (ratio 1.68), and re-emitted a whole chunk (ratio 1.43–1.80). Its title answer starts with an unclosed `<think>` even with `enable_thinking=false`. The guard catches these cases; treat LFM3 as the least reliable model.

### Sampling

| Backend | Params used in the final runs | Notes |
|---|---|---|
| Apple FM | `sampling: .greedy` (`samplingMode` in the 27 SDK) | Greedy and temperature 0.3 gave identical metrics; greedy is deterministic. |
| Qwen3-4B | temp 0.2, top_k 20, top_p 0.8, min_p 0, **no repeat penalty** | Temperature 0.7 (card default) gave the same faithfulness, so 0.2–0.3 is fine. No repetition loops seen at 0.2. |
| Nemotron Bolt E2B | temp 0.3, top_p 0.95, no repeat penalty | Faithful and fast. |
| LFM3-1.7B | temp 0.1, top_k 50, no repeat penalty | Unstable even so (see above). |

**Max output tokens:** 1.5 × input tokens + 200. This leaves room for headings and labels, and a runaway duplicate fails the guard rather than the context.

## 3. Faithfulness guard

All metrics are computed per chunk against the **pre-passed input chunk** (fillers and stutters already removed):

- **Word tokenization:** `\w+`, lowercased, ignoring lines that start with `#` and ignoring speaker labels (`**…:**`).
- **ratio** = output words / input words.
- **recall** = LCS-aligned matched words / input words: the share of the input kept, in order. Use Python's `difflib.SequenceMatcher` in experiments. In Rust, the `similar` crate or a plain O(n·m) LCS is enough for chunks of ≤ 1000 words.
- **novel** = 1 − matched / output words: added material.
- **nums_lost**: digit sequences in the input that are missing from the output.

Observed values:

| Case | ratio | recall | novel |
|---|---|---|---|
| Good outputs (all final runs, all backends except the LFM3 outliers) | 0.97–1.02 | 0.97–1.00 | 0.00–0.03 |
| Summaries (current prompt) | 0.36–0.73 | 0.19–0.38 | 0.40–0.51 |
| Dropping content (Apple with text context) | 0.72 | 0.59 | 0.18 |
| Duplication / additions (Apple echo, LFM3) | 1.32–1.80 | ~1.0 | 0.24–0.42 |

**Accept a chunk if** `0.75 ≤ ratio ≤ 1.15` **and** `recall ≥ 0.85` **and** `novel ≤ 0.10` **and** no digit sequence is lost. Otherwise:

1. **Retry once:** same prompt, greedy decoding (temperature 0), with the user message suffixed by `\n\nRemember: keep every sentence; do not summarize, do not add anything.`
2. **If it still fails:** use the **pre-passed input chunk** verbatim as that chunk's output, keeping its paragraphs. Log a warning. The rest of the document still uses the LLM output.
3. **If more than half of the chunks fell back:** the model is unsuitable for this transcript. Log it, but still write the document.

In the final run the guard triggered only for LFM3, on 2 of 14 chunks. Both retries failed and fell back. There were no false positives on the other three models.

The thresholds leave room for genuine clean-verbatim deletions (false starts, ≈ 5–10 %): fillers and stutters are already removed before the ratio is measured. If a future model cleans more aggressively, relax the lower bounds to 0.70 / 0.80.

## 4. Headings and title

- **Headings:** generate them inline in the cleanup pass. Then post-process in code:
  - normalize all heading levels to `## `;
  - drop a heading identical to the previous one;
  - drop headings longer than 6 words;
  - drop a heading that comes fewer than 60 words after the previous one.

  Results:
  - Qwen and Apple gave 1–4 sensible headings per file.
  - Nemotron gives none. That is acceptable: the document is still a clean transcript.
- **Title:** keep the separate short call after cleanup, on the first ~1500 characters of the cleaned body, and keep `clean_title` / `fallback_title` as they are. Titles from the final runs: "Wyjazd do Zakopanego", "Wniosek o dowód", "Drut kolczasty przepisy", "Mruganie światełka". Two things to watch:
  - LFM3 returned an unclosed `<think>…` title for English. Treat a title that starts with `<think>` as empty, which means the fallback title is used.
  - Qwen once wrote "Druć kolczasty" (a typo).

## 5. Experiment results (final prompt v4 + pre-pass + guard)

Test files:
- 3 real Instamic transcripts: 85, 206 and 913 words.
- The fixtures `meeting_pl.txt` (318 words) and `note_en.txt` (91 words).
- `diar_pl` (the 206-word call with speaker labels).
- `disfl_pl` (a 113-word synthetic text with heavy stutters).

Time is the total for the 913-word transcript (3 chunks plus title) on the M2.

| Model | ratio range | min recall | max novel | Guard actions | 913-word time | Edits vs input (sample) |
|---|---|---|---|---|---|---|
| Apple FM (greedy) | 0.99–1.00 | 0.989 | 0.003 | 0 | 55 s | Real punctuation fixes (commas). PL misspellings: "Sławomirem→Sławemirem", "rezerwujemy→rezerwowujemy", "dziesięć→dziesiątą" (v4) |
| Qwen3-4B | 1.00 | 0.990 | 0.010 | 0 | ~240 s | Very conservative, close to a copy; "dzięki→dziękuję" (twice), "kolczasty→kolczastym" (correct fix) |
| Nemotron Bolt E2B | 0.98–1.02 | 0.981 | 0.032 | 0 | 98 s | Good turn paragraphs, no headings, few commas added |
| LFM3-1.7B | 0.97–1.00 after guard | 0.970 | 0.010 | 2 fallbacks | 116 s | Without the guard: duplicated chunks, leaked example, extra English bullets |

Earlier iterations, Qwen3-4B on the 913-word file:

| Iteration | ratio | recall | Outcome |
|---|---|---|---|
| Current notes prompt | 0.73–0.84 | 0.36–0.46 | Nondeterministic: summarized one chunk, copied the others |
| v1 (clean verbatim) | 1.00 | — | — |
| v2 (+ turn paragraphs) | 1.00 | 1.00 | 9 headings, several repeated |
| v3 (heading-only context, conditional labels, pre-pass) | 1.00 | 0.999 | 3 headings |
| v4 (+ false-start example, paragraphs of 1–4 sentences) | 1.00 | 0.999 | 1 heading |

Sample (Apple FM, `disfl_pl`, after pre-pass; the raw input was "no to tak, ja ja dzisiaj rano byłem w w urzędzie … fotografa na na Długiej …"):

```
## Wniosek o dowód

No, to tak, ja dzisiaj rano byłem w urzędzie i znaczy chciałem załatwić ten, ten wniosek o dowód, ale okazało się, że trzeba mieć zdjęcie. A nie miałeś zdjęcia? No, nie miałem, bo myślałem, że oni robią na miejscu.

To gdzie zrobiłeś?

Poszedłem do tego fotografa na Długiej, wiesz, obok apteki, i on mi zrobił w dziesięć minut, kosztowało trzydzieści pięć złotych.
```

Sample (Nemotron, same input, v4): one paragraph per turn, with stutters already removed by the pre-pass. It adds no commas: "No nie miałem, bo myślałem że oni robią na miejscu."

**Per-model notes**

- **Apple Foundation Models.**
  - Fastest, with good punctuation repair.
  - Polish is officially unsupported. It works, but introduces about 1 misspelling per 300 words.
  - Must not see speaker-label rules or previous text when they are not needed.
  - Recommended default for English. Acceptable for Polish if the user accepts occasional typos.
- **Qwen3-4B.**
  - Most faithful and best Polish, but slowest (about 4× Apple).
  - Close to a copy-edit: relies on the pre-pass for disfluency removal.
  - Recommended default GGUF model for Polish.
- **Nemotron 3.5 Bolt E2B.**
  - Faithful, about 2.5× faster than Qwen, best at paragraphing by speaker turn.
  - Never adds headings and adds little punctuation.
  - A good "fast" GGUF choice.
- **LFM3-1.7B.**
  - Not trustworthy for faithful rewriting. It leaks the example, duplicates content, appends extra text and emits stray `<think>`.
  - Usable only with the guard. Consider dropping it from the menu or labelling it "fast, less accurate".

## Recommendation (implementer spec)

### A. Pipeline (replace `run()` in `crates/llm/src/lib.rs`)

1. **Pre-pass (deterministic; also the fallback text).** Apply in this order:
   - **Speaker labels.** A paragraph or line that starts with `Mówca N:`, `Speaker N:`, `[S1]` or `SPEAKER_00:` becomes its own paragraph starting with `**Mówca N:** ` (keep the label text, minus brackets).
     - Regex, applied per line: `(?m)^\s*(?:\[([^\]]{1,30})\]|((?:Mówca|Speaker|Rozmówca|SPEAKER)[ _]?\d{1,2})\s*:)\s*`, replaced by `\n**$1$2:** `.
     - Labels that are already bold are left unchanged.
   - **Fillers.** Remove pure filler tokens with the trailing comma or period and the following whitespace: `(?i)(?<!\w)(?:e+e|y+y|hm+|mhm|u+m+|u+h+|erm)(?!\w)[,.…]?\s*`.
     - The Rust `regex` crate has no look-around, so use `\b` plus a check that the token is a whole word.
   - **Stutters.** Collapse immediate repeats of one or two words *with no punctuation between them*: `(?i)\b(\w+(?: \w+)?)(?: \1\b)+` → `$1`. "ja ja" becomes "ja" and "że za że za" becomes "że za", but "nie, nie, nie" is kept.
     - The `regex` crate has no back-references, so do this with a token loop: compare word[i..i+k] with word[i+k..i+2k] for k = 1, 2, separators being a single space.
   - **Capitalization.** Upper-case the first letter after `^` or `[.?!] `.
   - **Whitespace.** Collapse three or more newlines to a blank line.
2. **Chunk** with `text_splitter::TextSplitter` and `ChunkConfig::new(500..900).with_sizer(BackendTokens(&backend))`, no overlap, trim on. Merge a last chunk smaller than 170 tokens into the previous one. On `ContextExceeded`, keep the existing halving.
3. **Clean each chunk** (prompts below), with `max_tokens = 1.5 × input_tokens + 200` and the per-backend sampling below.
4. **Post-process each chunk output:**
   - strip `<think>…</think>` and an unclosed `<think>`;
   - strip a wrapping code fence;
   - strip leading or trailing `"""` or `"`;
   - demote `# ` to `## `;
   - remove a leading line that repeats the context hint.
5. **Run the guard** (§3) and retry or fall back per chunk.
6. **Join chunks** with a blank line, then apply the heading rules (§4).
7. **Title:** run the title call on the first 1500 characters, then `clean_title`, and fall back as today. Assemble `# {title}\n\n{body}`.

### B. Sampling

| Backend | Settings |
|---|---|
| Apple FM | `GenerationOptions(sampling: .greedy, maximumResponseTokens: n)`. Keep `SystemLanguageModel(useCase: .general, guardrails: .permissiveContentTransformations)`. Plain `String` response, no `@Generable`. New session per chunk. |
| Qwen3-4B | Chain `top_k(20)`, `top_p(0.8)`, `min_p(0.0)`, `temp(0.2)`, `dist(seed)`. **Remove `penalties(…1.08…)`**. Keep `enable_thinking=false`. |
| Nemotron Bolt E2B | `top_p(0.95)`, `temp(0.3)`, no penalties. |
| LFM3 | `top_k(50)`, `temp(0.1)`, no penalties. |
| Guard retry (all GGUF) | `LlamaSampler::greedy()`. |

Sampling becomes per-model, so add the params to `GgufModel` or pass them to `Gguf::generate`.

### C. Cleanup system prompt (instructions), verbatim

Build it in code from the language name `{L}`: "Polish" or "English", else the English name from `language_name`, else "the language of the transcript". The bracketed line `[LABELS]` is included **only if** the pre-passed text contains a `**…:**` label at a paragraph start; otherwise it is omitted entirely. The example is chosen by language: the Polish example for `pl`, the English example for everything else.

```
You are a transcript editor. You get a raw speech-recognition transcript and return the SAME transcript, cleaned up ("clean verbatim"). This is NOT a summary: the output has about as many words as the input.

Do:
- Keep every sentence and every statement, in the original order and in the speaker's own words.
- Fix punctuation, capitalization and obvious spelling errors.
- Delete only filler sounds (like eee, yyy, um, uh), stutters, words repeated by accident, and false starts the speaker abandons and says again.
- Fix a misrecognized word only when the right word is obvious. Keep names and numbers exactly as written.
- Split the text into short paragraphs of 1-4 sentences. In a conversation, start a new paragraph at every change of speaker: a question and its answer are separate paragraphs.
- Add a `## ` heading of 2-5 words, in {L}, only where the topic clearly changes (about one heading per 150-300 words). Never repeat a heading.
[LABELS]- Keep speaker labels such as **Mówca 1:** exactly as they are, each at the start of its own paragraph. Never add a label that is not in the input.

Do not:
- Do not summarize, shorten, paraphrase, explain or comment. Do not add anything that was not said.
- Do not turn speech into bullet points.
- Do not translate: write in {L}.

Example input:
{EXAMPLE_IN}

Example output:
{EXAMPLE_OUT}

Output only the cleaned transcript in Markdown, nothing else. Every sentence of the input MUST appear in the output.
```

The label wording in the tested prompt was "such as **S1:**". For the English example, use `**Speaker 1:**` in that line. "Never add a label that is not in the input" is a protective addition.

**Polish example** (`{EXAMPLE_IN}` / `{EXAMPLE_OUT}`):

```
no więc eee jutro jutro jedziemy do do Krakowa na tą konferencje. a o której wyjeżdżamy? znaczy wyjeżdżamy o ósmej bo yyy Marek mówił że pociąg jest o, pociąg jest o dziewiątej piętnaście. a co z hotelem? hotel jest już eee zarezerwowany na dwie noce. dobra a druga sprawa to budżet. mamy mamy dwadzieścia tysięcy na ten kwartał. ja bym, znaczy my byśmy chcieli kupić dwa laptopy.
```

```
## Wyjazd do Krakowa

No więc jutro jedziemy do Krakowa na tą konferencję.

A o której wyjeżdżamy?

Znaczy, wyjeżdżamy o ósmej, bo Marek mówił, że pociąg jest o dziewiątej piętnaście.

A co z hotelem?

Hotel jest już zarezerwowany na dwie noce.

## Budżet

Dobra, a druga sprawa to budżet. Mamy dwadzieścia tysięcy na ten kwartał. My byśmy chcieli kupić dwa laptopy.
```

**English example:**

```
so um tomorrow tomorrow we're driving to to Boston for the the conference. when do we leave? I mean we leave at eight because uh Mark said the train is at, the train is at nine fifteen. what about the hotel? the hotel is uh booked for two nights. okay the second thing is the budget. we have we have twenty thousand for this quarter. I would, I mean we would like to buy two laptops.
```

```
## Trip to Boston

So tomorrow we're driving to Boston for the conference.

When do we leave?

I mean, we leave at eight, because Mark said the train is at nine fifteen.

What about the hotel?

The hotel is booked for two nights.

## Budget

Okay, the second thing is the budget. We have twenty thousand for this quarter. We would like to buy two laptops.
```

Instructions stay in English for both languages: small models follow English instructions best, and the example plus "write in {L}" sets the output language. Keep the example short. Longer or more numerous examples increased copying and leakage (LFM3) and are known to cause over-editing (DRES).

### D. Cleanup user prompt (one per chunk), verbatim

For chunk 2 and later, when the previous chunk output has a heading (otherwise carry over the last heading seen so far):

```
This is the next part of a longer transcript. The current section heading is "{LAST_HEADING}": add a heading at the start only if this part begins a new topic.

```

Always:

```
Clean up this transcript:
"""
{CHUNK}
"""
```

Do **not** pass the previous chunk's text (see failure mode 2). For the guard retry, append `\n\nRemember: keep every sentence; do not summarize, do not add anything.`

### E. Title prompt, verbatim

System:

```
You write very short titles. Reply with the title only: at most 4 words, in {L}, naming the main topic. No quotes, no Markdown, no punctuation at the end.
```

User:

```
Write a title of at most 4 words for this transcript:
"""
{FIRST_1500_CHARS_OF_CLEANED_BODY}
"""

Title:
```

Use `max_tokens` 30 with the same sampling as the cleanup. Post-process with the existing `clean_title`, treating an answer that starts with `<think>` and has no `</think>` as empty, and fall back to `fallback_title`.

### F. Guard constants

```
RATIO_MIN = 0.75; RATIO_MAX = 1.15; RECALL_MIN = 0.85; NOVEL_MAX = 0.10; numbers: all input digit-runs present
```

Words are `\w+` lowercased, excluding `#` lines and `**label:**` tokens; LCS alignment. Accept, else one greedy retry, else the pre-passed chunk verbatim. Log the per-chunk ratio, recall, novel and action at `info` level.

### G. Model menu advice

- **Polish:** Qwen3-4B (best), Nemotron (fast), Apple FM (fastest, occasional misspellings, officially unsupported language).
- **English:** Apple FM.
- **LFM3:** guard-dependent; mark it "less accurate" or remove it.

## Scratch materials (not in the repo)

- Harness: `/private/tmp/claude-502/s/868102007433/scratchpad/tc/`, containing:
  - `harness.py`: chunk, clean, guard, title, metrics;
  - `prompts.py`: variants `current`, v1–v4;
  - `chunker/`: Rust text-splitter CLI;
  - `fm.swift`: Apple FM CLI;
  - `headings.py`, `subs.py`;
  - `out/`: every output `.md` and per-chunk logs.
- GGUF models were served with `llama-server --jinja -c 8192` and `chat_template_kwargs: {"enable_thinking": false}`.
- text-splitter source: `/Users/bliki/Music/Notkara/_private/text-splitter`.
