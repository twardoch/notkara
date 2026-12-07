# Notkara

Plug in your audio recorder; get a daily journal.

Notkara is a small, native, cross-platform desktop app (Rust, egui) built on the foundations
of [craft-anything](https://github.com/storytold/craft-anything) and
[craft-libs](https://github.com/storytold/craft-libs). When you connect a recorder you've told it
about (say a Zoom Instamic that mounts as `/Volumes/INSTAMIC`), it picks up the recordings it
hasn't seen yet and, depending on your settings:

- **Import audio** — copies each recording into the day's folder as
  `YYYY-MM-DD-HHMMSS-VOLUME.*`: either the **Original** file, or (the default) a **Clean** MP3 of
  the cleaned-up sound: denoised (DeepFilterNet), loudness-normalized, gently leveled. Optionally
  **removes it from the recorder** once it's imported, verified and every step is done.
- **Transcript** — transcribes it locally with Whisper (whisper.cpp) into a `.txt`. Multilingual;
  Polish and English work well. The model is downloaded on first use into the standard Hugging
  Face cache (`~/.cache/huggingface/hub`, or `HF_HOME` / `HF_HUB_CACHE`). Before transcribing it
  can **clean up the sound** (loudness, leveling, denoising only when the recording is noisy) and
  **tell speakers apart** (pyannote community-1 via speakrs), labelling turns `Speaker 1:` /
  `Mówca 1:`.
  - **Prettify** — a small local LLM turns the transcript into structured Markdown (`.md`) and
    gives it a short title (up to four words). The recording's files are then renamed
    `YYYY-MM-DD-short-title.*`. Choose a GGUF model run with llama.cpp: Qwen3 4B (2.5 GB, the
    default and the most faithful), LFM3 1.7B (1.1 GB, fastest, but tends to invent details) or
    Nemotron 3.5 Bolt E2B (4.1 GB, slowest); or, on macOS 26+, Apple's on-device Foundation Model
    (quick, but it may change words and does not support Polish). GGUF models run in a
    separate helper, `notkara-llm-worker`, which must sit next to the app.
- **PDF notes** — typesets the notes as a book-like PDF and a print-ready HTML page: three themes
  (Textbook, the default; Renaissance; Modern), A4/A5/Letter/Legal, portrait or landscape, running heads and
  folios.
  - **Share PDF** — also copies the PDF to a folder of your choice (e.g. Dropbox).

Nothing leaves your computer. The recorder is only read, unless you turn on "Remove from
recorder".

On startup Notkara checks `notkara.json` against the daily folders and the connected recorders:
it re-makes derived files you deleted (only those, and only if the audio is there), adopts audio
it finds in daily folders, and forgets entries that are gone everywhere. "Open notes" shows the
Markdown right in the app; the PDF icon opens the PDF, or makes it first if it's missing.

## Where things go

By default everything lives in `~/Music/Notkara` (your Music folder on Windows and Linux,
too); you can pick another folder.

```
~/Music/Notkara/
├── notkara.json                 the table of contents: every recording processed
└── 2026-12-07-INSTAMIC/              one folder per day and recorder
    ├── 2026-12-07-team-sync.wav
    ├── 2026-12-07-team-sync.txt      transcript
    ├── 2026-12-07-team-sync.md       prettified notes
    ├── 2026-12-07-team-sync.html
    └── 2026-12-07-team-sync.pdf
```

The day is the day of the recording. A recording counts as processed once it is in
`notkara.json`; delete its entry to have it processed again.

## Use

Start **Notkara**, connect the recorder and click **Use** when it asks whether that volume
is a recorder. From then on it works by itself whenever the recorder is connected (or waits for
**Process**, if you turn automatic processing off). The gear opens the few settings there are.
The interface speaks English and Polish and follows your system language.

`notkara-cli` does the same without a window:

```bash
notkara-cli volumes                       # mounted volumes, recorders marked
notkara-cli process INSTAMIC              # process a recorder now
notkara-cli file ~/rec.wav --volume DESK  # process one file
notkara-cli models                        # models and whether they're downloaded
notkara-cli watch                         # run headless
```

## Build

Requires Rust 1.95+, CMake and a C/C++ toolchain (whisper.cpp and llama.cpp are built from
source); on macOS, Xcode (Swift, for the Apple Foundation Models bridge, and Metal).

Python 3.11+ runs the build scripts; releases also need [uv](https://docs.astral.sh/uv/) (for
`uvx gitnextver`) and the GitHub CLI `gh`.

```bash
./build.py                 # dist/Notkara.app and Notkara-VERSION-macos-arm64.dmg (on macOS)
./build.py --test          # run the tests first
./install.py               # build, then install into /Applications (+ ~/.local/bin/notkara-cli)
./install.py --uninstall   # remove it again (your journal and models stay)
./release.py               # build, tag the next vN.N.N, publish a GitHub release
```

| Script | macOS | Windows | Linux |
|---|---|---|---|
| `build.py` | `Notkara.app`, `.dmg` | `dist/Notkara/*.exe`, `.zip` (`--windows`) | `dist/notkara/`, `.tar.gz` |
| `install.py` | `/Applications` (`--user`: `~/Applications`) | `%LOCALAPPDATA%\Programs\Notkara`, Start menu, `PATH` | `~/.local/lib/notkara`, `~/.local/bin`, `.desktop` |

Each platform builds on itself: whisper.cpp and llama.cpp need that platform's C++ toolchain.
`./build.py --windows` on a Mac works only with `cargo-xwin` set up; otherwise take the Windows
build from GitHub Actions (`gh run download --name notkara-windows`).

`release.py` builds and tests, sets `Cargo.toml` to the next version from `uvx gitnextver`,
lets gitnextver commit, tag and push, builds the deliverables from the tagged tree and puts them
on a new GitHub release. The `Release` workflow then adds the Windows and Linux builds to the same
release. The macOS app is signed ad-hoc; set `NOTKARA_CODESIGN_IDENTITY` (and
`NOTKARA_NOTARY_PROFILE`) to sign and notarize it for other Macs.

On a base M2, transcription takes about 0.3× the recording's length with Large v3 Turbo, and
tidying up a 5-minute recording takes 5–20 s. The first llama.cpp run after a build compiles Metal
shaders (about half a minute); macOS caches them afterwards.

## Layout

| Path | What |
|---|---|
| `apps/notkara` | the desktop app (eframe), English + Polish |
| `apps/notkara-cli` | headless CLI |
| `build.py`, `install.py`, `release.py` | build, install, release (see above) |
| `.github/workflows` | CI on every push; Release on every `vN.N.N` tag |
| `apps/notkara-llm-worker` | runs GGUF models out of process (llama.cpp and whisper.cpp bundle different ggml versions) |
| `crates/engine` | recorder watching and the pipeline |
| `crates/core` | settings, naming, `notkara.json`, volumes |
| `crates/audio` | copy, MP3, recording time, decoding, sound cleanup (loudness, leveler, denoise) |
| `crates/asr` | Whisper transcription, word timing, speaker assignment, model cache |
| `crates/diarize` | telling speakers apart (speakrs) |
| `crates/llm` | prettify and title (llama.cpp, Apple Foundation Models) |
| `crates/notes` | Markdown → HTML and PDF (Typst), themes |

The design notes are in [docs/PLAN.md](docs/PLAN.md).

## License

Apache-2.0. Bundled fonts are under the SIL Open Font License: Inter for the interface
(`apps/notkara/assets/fonts`); EB Garamond, Source Serif 4, Source Sans 3 and Inter for the notes
(`crates/notes/assets/fonts`). The speaker models (`avencera/speakrs-models`, pyannote
segmentation and WeSpeaker embeddings) are CC-BY-4.0 / MIT; DeepFilterNet is MIT/Apache-2.0.
