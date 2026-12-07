# Notkara — implementation plan

The spec is `../README.md` (in the parent folder, `/Users/bliki/Music/Notkara/README.md`).
This file records the research outcome, the architecture, the pipeline and the work split.

## Research outcome

- **Foundation.** `storytold/craft-anything` is an eframe/egui app that pulls a few small crates from
  `storytold/craft-libs`. We do the same: egui/eframe **0.37** (the version craft-libs' pinned
  commit uses) plus `craft-settings` (config.toml, migrations, backups), `craft-atomic` (crash-safe
  writes for `notkara.json`) and `craft-quit` (macOS quit without the AppKit crash), all
  pinned to craft-libs `af7e51721d25d6d899af9672077de4423c025f5b`. Clones for reading are in
  `../_private/`.
- **Transcription.** `whisper-rs` 0.16 (whisper.cpp; Metal on Apple Silicon, CPU elsewhere).
  craft-asr's candle Whisper is CPU-only and slower; whisper.cpp with `large-v3-turbo` is the
  well-regarded local multilingual choice (Polish works well). Models are the ggml files of
  `ggerganov/whisper.cpp` on Hugging Face, fetched with the `hf-hub` crate into the **standard
  hub cache** (`HF_HUB_CACHE` / `HF_HOME/hub` / `~/.cache/huggingface/hub` — the same location
  on every OS, as huggingface_hub uses). User choice: Small, Large v3 Turbo (default), Large v3.
- **Prettify LLM.** `llama-cpp-2` (llama.cpp; Metal on macOS) for the GGUF choices
  `LiquidAI/LFM3-1.7B-GGUF` (`LFM3-1.7B-Q4_K_M.gguf`), `Qwen/Qwen3-4B-GGUF`
  (`Qwen3-4B-Q4_K_M.gguf`), `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB`
  (`Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf`) — all verified on the Hub. Apple Foundation Models via a
  small Swift bridge compiled by `build.rs` (macOS only, runtime-checked availability).
  - **llama.cpp runs out of process.** whisper-rs and llama-cpp-2 each bundle their own, different
    ggml, which cannot be linked into one binary. The `llama` feature of `notkara-llm` is used
    only by `apps/notkara-llm-worker`; the app and CLI start that worker (JSON on stdin, JSON lines
    of progress and the result on stdout) and kill it to cancel. Apple FM stays in process.
  - llama-cpp-2 is pinned to a git commit (0.1.162) because LFM3 needs a newer llama.cpp than the
    crates.io release; chat templates are rendered with minijinja, thinking disabled.
  - The Swift runtime is linked against patched SDK `.tbd` stubs that point at `/usr/lib/swift`
    (the stock stubs give `@rpath` install names below macOS 12), so binaries need no rpath.
- **Exit.** ggml's Metal backend aborts in its static destructors if a model is still loaded.
  whisper and llama contexts are freed by an `atexit` hook registered after the first load; the GUI
  calls `Engine::shutdown()` on close, and the worker frees its model and `_exit`s.
- **UI font.** Inter (OFL), bundled; egui's default fonts behind it for the few icons.
- **Notes.** Markdown → (a) standalone HTML with print CSS (`@page` margin boxes for running
  header/footer) and (b) PDF typeset with **Typst** as a library (0.15; running heads, folios,
  paper size and orientation, hyphenation for pl/en). Bundled OFL fonts per theme.
- **Audio.** symphonia decode, rubato resampling to 16 kHz mono, LAME (`mp3lame-encoder`) VBR for
  MP3, BWF `bext` for the recording time.
- **Volumes.** Polling the mount list every 2 s works the same on macOS, Windows and Linux and needs
  no OS notifications.

## Architecture

```
apps/notkara       GUI (eframe 0.37), en + pl, settings sheet, journal list
apps/notkara-cli   headless: process, file, watch, volumes, models, download
apps/notkara-llm-worker  runs a GGUF model (llama.cpp) for one prettify request
crates/engine           worker thread, volume watcher → pipeline → notkara.json, Events
crates/core             Config, naming, Toc (notkara.json), volumes, shared enums
crates/audio            probe, recording_time, copy, MP3, decode to 16 kHz mono
crates/asr              whisper.cpp, model download into the HF hub cache
crates/llm              prettify + title: llama.cpp GGUF, Apple Foundation Models
crates/notes            Markdown → HTML and PDF, themes, paper, orientation
```

The public API of every crate is fixed in its `src/lib.rs` (look for `CONTRACT`). Additive changes
are fine; changing a signature means updating every caller and this file.

## Pipeline (per recording, in `crates/engine`)

1. `SourceRef { volume, path (relative), size, modified }`. Skip it if `notkara.json` has an
   entry for it whose enabled steps are all `Done` ("yet-unprocessed" = not in the ToC).
   The recorder is read-only except for the opt-in "Remove from recorder" (step 11).
2. `recorded_at` = `audio::recording_time` or else the file's mtime in local time.
3. Daily folder = data folder / `YYYY-MM-DD-VOLUMENAME` (date of the recording). Create it.
4. `basename` = `unique_basename(YYYY-MM-DD-HHMMSS-VOLUMENAME)`; `id` = that first basename.
5. **Audio** (if on): Original → `copy_original` to `<basename>.<ext>`; MP3 → `convert_to_mp3`.
6. **Transcript** (if on): decode (from the copy when there is one, else the source),
   `asr::ensure_model`, `asr::transcribe` → `<basename>.txt`.
7. **Prettify** (if on and the transcript exists): `llm::prettify` → title + Markdown. New basename
   `unique_basename(YYYY-MM-DD-slugified-title)`; rename the audio and the `.txt`; write `.md`;
   set the MP3 title tag.
8. **PDF notes** (if on): Markdown = the prettified one, or (no prettify) one built from the
   transcript (`# <date time> · <volume>` + paragraphs). Write `<basename>.html` and `.pdf`.
9. **Share** (if on): copy the PDF to `share_dir` (unique name, never overwrite).
10. After every step: update the entry, save `notkara.json` atomically, send `EntryUpdated`.
    A failed step marks `Failed`, records the error and the steps depending on it are skipped; the
    job continues with the next recording. `Redo` re-runs failed / newly enabled steps.
11. **Remove from recorder** (opt-in, `audio.remove_from_recorder`): only after every enabled step
    of the entry is `Done` and nothing was cancelled, and only when the imported copy verifies
    (same-format copy: size + BLAKE3; MP3: probes with a duration) and the source still matches
    the recorded size/mtime, with no symlinks and the path inside the mounted volume. Sidecar
    files stay. Rules in `crates/engine/src/remove.rs`.

The transcript step cleans the audio (`TranscriptAction.clean_audio`: loudness to −20 LUFS,
gentle speech leveler, denoise only when the recording is noisy, −1 dBFS limiter; see
`docs/research/audio-preprocessing.md`) and tells speakers apart (`speakers`: speakrs /
pyannote community-1, words assigned to speaker turns; see `docs/research/diarization.md`).
Diarization gets the un-denoised signal. A diarization failure only drops the labels.

`MakeNotes(id)` (the GUI's PDF click when the PDF is missing) runs transcript (if needed),
prettify (if the `.md` is missing) and PDF, regardless of the on/off switches.

**Reconcile** (on startup and when the data folder changes; `notkara-cli check [--dry-run]`):
compares `notkara.json`, the daily folders and the mounted recorders. Missing derived files are
re-made (names kept, only what is missing, only for enabled steps, only when audio or a
transcript is available); entries with no local file and no source on a mounted recorder are
pruned; unreferenced audio in daily folders is adopted. Rules in `crates/engine/src/reconcile.rs`.

Models are loaded once and reused across the recordings of a job (the asr and llm crates cache
the loaded model keyed by path).

## Work split (sub-agents)

| Agent | Owns | TODO |
|---|---|---|
| A core | `crates/core` | craft-settings `load_config`/`save_config` (APP_ID `notkara`); full `slugify` (Polish + Latin transliteration, ≤4 words); `Toc::load`/`save` (craft-atomic, damaged-file handling); `list_volumes` per OS, `VolumeWatcher`, `scan_recordings`; unit tests |
| B audio | `crates/audio` | symphonia decode, rubato 16 kHz mono, LAME VBR MP3 + ID3, BWF `bext` recording time, copy with progress; tests on a copy of `/Volumes/INSTAMIC/BLIK_005.wav` |
| C asr | `crates/asr` | whisper-rs (Metal), hf-hub download into the standard cache with progress, context cache, segments → paragraphs `to_text`; test on the sample WAV (Polish/English) |
| D llm | `crates/llm` | llama-cpp-2 backend for the 3 GGUFs, Apple Foundation Models Swift bridge, chunked prompting (map → merge), title ≤4 words, Qwen3 no-think; verify each model actually loads |
| E notes | `crates/notes` | Markdown → HTML (3 themes, print CSS, running heads), Markdown → Typst → PDF (fonts bundled, A4/A5/Letter/Legal, portrait/landscape); golden tests, sample PDFs |
| F ui | `apps/notkara` | eframe 0.37 UI: status line, recorders, journal list, settings sheet; en/pl catalogs (`i18n/*.toml`), system language; craft-quit |
| G engine | `crates/engine`, `apps/notkara-cli` | the pipeline above, the worker, events, Redo; the CLI; end-to-end test in a temp data folder |

Shared rules: each agent edits only its own folders; builds with `cargo check -p <crate>` /
`cargo test -p <crate>`; no git commits; never writes to `/Volumes/*`.
