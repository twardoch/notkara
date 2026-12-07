# Speaker diarization for Notkara: research notes

Status: research, December 2026. Nothing here is implemented yet.

Goal: label who spoke when in recorder files (mostly Polish, some English; 30 s to about 2 h;
48 kHz mono WAV from a Zoom Instamic; usually 1 to 4 speakers). Then merge the labels into the
whisper.cpp transcript produced by `crates/asr`.

Sources were read locally, cloned into `../_private/` (`speakrs`, `sherpa-onnx`, `pyannote-rs`,
`sherpa-rs`, `parakeet-rs`, `ort`), plus the whisper-rs 0.16.0, whisper-rs-sys 0.15.0 and
hf-hub 1.0.0 sources in `~/.cargo/registry`. Model repos were checked on the Hugging Face Hub.
Crate versions come from crates.io on 2026-12-07.

---

## 1. Options

### 1.1 Summary table

| | **speakrs 0.8.1** | **sherpa-onnx 2.0.3** (official Rust API) | **parakeet-rs 0.4.4** + Nemotron-3-Diarization | **pyannote-rs 0.3.4** | whisper.cpp tinydiarize |
|---|---|---|---|---|---|
| Pipeline | Full pyannote **community-1**: segmentation-3.0 (powerset, overlap-aware), 1 s sliding windows, masked WeSpeaker ResNet34 embeddings per (window, local speaker), AHC init, **PLDA + VBx**, overlap-add reconstruction | pyannote **3.x style**: segmentation-3.0, embeddings per (chunk, local speaker), **complete-linkage AHC on cosine distance only**, no PLDA/VBx | End-to-end Sortformer v3 (100M-param transformer), up to 8 speakers, arrival-ordered | segmentation-3.0 reduced to VAD on non-overlapping 10 s windows, one embedding per speech run, **online greedy cosine matching** | `[SPEAKER_TURN]` token; English `small.en-tdrz` model only |
| DER (published) | VoxConverse dev 7.0–7.1 %, VoxConverse test 11.1 %, AMI IHM 17.0 %, AMI SDM 19.7 %, AISHELL-4 11.1 % (project's own benchmarks, the same as pyannote community-1) | None published. Expect about pyannote 3.1 or a bit worse (3.1: VoxConverse 11.2, AMI IHM 18.8, DIHARD3 21.4), because the cosine-AHC clustering is simpler | DIHARD III 12.7 % (community-1: 20.2), CALLHOME-2 9.1 % (collar 0.25; not comparable with pyannote's 26.7 at collar 0). NVIDIA's numbers | speakrs measured 80 % DER on the 33 VoxConverse files it produced output for, and no output on 183 of 216 files | English only, not a real diarizer |
| Speed | M4 Pro CoreML: 529× real time (1 h ≈ 7 s). CPU mode: no published figure | 1 h ≈ about 1 min CPU (thousands of embedding runs); single-threaded by default | ONNX fp32, 400 MB; roughly real-time-fraction on CPU, faster with CoreML EP | "1 h in < 1 min CPU" (README) | n/a |
| Runtime / build | **Pure Rust** (`cpu`) or **native CoreML** via objc2 (`coreml`). No ONNX Runtime, no C++ build, no build-time download | Downloads a **prebuilt static** `sherpa-onnx` + `onnxruntime` archive from GitHub releases at **build time** (`sherpa-onnx-sys/build.rs`; `SHERPA_ONNX_LIB_DIR` / `SHERPA_ONNX_ARCHIVE_DIR` to go offline). Windows archives are `static-MT` (see risks) | `ort` 2.0.0-rc.15 (pre-release) or `burn` backend | `ort` 2.0.0-rc.10 + `knf-rs` (C++ via cmake) | already linked |
| Code licence | Apache-2.0 | Apache-2.0 | MIT OR Apache-2.0 | MIT | MIT |
| Model licence | CC-BY-4.0 (community-1 PLDA, WeSpeaker), MIT (segmentation-3.0) | segmentation-3.0 MIT; embedding models vary (3D-Speaker Apache-2.0, WeSpeaker CC-BY-4.0, NeMo TitaNet CC-BY-4.0) | OpenMDW-1.1 (permissive, commercial OK) | as sherpa | MIT |
| Public HF repo (not gated) | **`avencera/speakrs-models`**, pinned revision `67f963b6a1d94fcd4678948237b3cc8bd69bf1d8` | `csukuangfj/sherpa-onnx-pyannote-segmentation-3-0` (`model.onnx` 6.0 MB, `model.int8.onnx` 1.5 MB), `csukuangfj/speaker-embedding-models` (e.g. `wespeaker_en_voxceleb_resnet34_LM.onnx` 26.5 MB) | `altunenes/parakeet-rs` → `nemotron-3-diarization/nemotron3_diar_v3.onnx` (402 MB) | same as sherpa, or `onnx-community/pyannote-segmentation-3.0` | n/a |
| Number of speakers | Automatic (VBx). **No** `num_speakers`, `min_speakers` or `max_speakers` knob | `FastClusteringConfig { num_clusters: -1 (auto) or N, threshold: 0.5 }` | Automatic, at most 8 | `max_speakers` cap only | n/a |
| Overlap | Yes, plus `exclusive_segments` (one speaker at a time) | Yes | Yes | No | No |
| Progress / cancel | Neither; `run(&[f32])` blocks | Progress callback; return value ignored, so no cancel | Chunked API | Iterator | n/a |

The original pyannote repos `pyannote/segmentation-3.0` (MIT) and
`pyannote/speaker-diarization-community-1` (CC-BY-4.0) are **gated** on the Hub: they need a
token and accepted terms. The licences allow redistribution, so the public mirrors above are
legitimate. `pyannote/wespeaker-voxceleb-resnet34-LM` (CC-BY-4.0) is not gated.

### 1.2 Notes per option

**speakrs** (`github.com/avencera/speakrs`, Praveen Perera; crates.io 0.8.1, 2026-11-23)
- A faithful Rust port of pyannote community-1, with numerical parity tests against pyannote
  fixtures. Its PLDA + VBx clustering is what makes community-1 better than 3.1 at counting
  speakers.
- Features: `cpu` (native Rust operators: rustfft, safetensors, rayon, ndarray 0.17), `coreml`
  (objc2-core-ml; precompiled `.mlmodelc` bundles, no on-device compile), `cuda`, `migraphx`.
  The default feature `online` adds `hf-fetch`, a blocking rustls client that writes the standard
  HF cache (`models--avencera--speakrs-models/snapshots/<rev>/…`).
- Downloads per mode (summed from the Hub listing):
  - `cpu`: about 33 MB (`segmentation-3.0.safetensors` 5.9 MB,
    `wespeaker-multimask-tail.safetensors` 26.5 MB, the `plda_*.npy` files,
    `wespeaker-voxceleb-resnet34.min_num_samples.txt`).
  - `coreml`: about 130 MB of shared `.mlmodelc` bundles plus `wespeaker-chunk-emb-p1s-w*.mlmodelc`
    for the chunk ladder (up to about 140 MB more).
  - The exact list is `speakrs::models::required_model_files(mode)`.
- Memory (doc comment in `src/inference.rs`): on an M2 Pro, CoreML peak RSS on AMI meetings
  (≈ 35–50 min) is **3.7–4.6 GB with the default `Batch64`**. With
  `CoreMlSegmentationBatch::Single` it is **1.4–1.6 GB**, at about the same speed and the same DER.
- MSRV 1.96, edition 2024. Notkara declares `rust-version = "1.95"`, so this needs a one-line bump
  (the local toolchain is 1.100).
- Maturity: young and fast-moving (0.5 → 0.8 in five months, breaking changes in each minor
  version), single maintainer, and about 12.8 k downloads. Pin the exact version.
- Do not use FP16 CoreML: ADR 001 measured FP16 embeddings at 27 % DER against 6.8 % for FP32.
  The default `ExecutionMode::CoreMl` is FP32 with a 1 s step.

**sherpa-onnx** (`k2-fsa/sherpa-onnx`, official crate `sherpa-onnx` 2.0.3; replaces the
deprecated `sherpa-rs`)
- API (verified in `sherpa-onnx/rust/sherpa-onnx/src/offline_speaker_diarization.rs`):
  `OfflineSpeakerDiarization::create(&OfflineSpeakerDiarizationConfig) -> Option<Self>`,
  `.sample_rate() -> i32` (16000), `.process(&[f32]) -> Option<Result>`,
  `.process_with_callback(&[f32], FnMut(i32,i32))`, `result.sort_by_start_time() ->
  Vec<OfflineSpeakerDiarizationSegment{start,end,speaker,confidence}>`. Config defaults:
  `window_shift_ratio 0.1`, `min_duration_on 0.3`, `min_duration_off 0.5`, clustering
  `threshold 0.5`, `num_clusters -1`, `num_threads 1`, `provider "cpu"`.
- Clustering (`csrc/fast-clustering.cc`): complete-linkage `hclust` on the full condensed cosine
  distance matrix. The matrix is O(N²) doubles. A 2 h file with about 10–15 k (chunk, speaker)
  embeddings needs 0.4–0.9 GB just for the matrix.
- Build: by default `sherpa-onnx-sys/build.rs` downloads
  `sherpa-onnx-v2.0.3-osx-arm64-static-lib.tar.bz2` (or the `linux-x64-static-lib` /
  `win-x64-static-MT-Release-lib` archive) at build time and links it statically, onnxruntime
  included, with `c++` and Foundation. That is a large C++ blob added to the binary. The Windows
  `/MT` static CRT will clash with whisper-rs-sys/cmake objects built with `/MD` (LNK2038),
  unless the `shared` feature is used, which ships DLLs.

**parakeet-rs + Nemotron-3-Diarization**: the most accurate local model in 2026 (Sortformer v3,
trained on 10 kh of real and 83 kh of simulated speech, partly multilingual). But it has three
problems:
- `ort` is still a pre-release. With default features it downloads a prebuilt onnxruntime from
  `cdn.pyke.io` at build time, linked statically.
- The model is 400 MB fp32.
- NVIDIA lists only English, Mandarin and Indic data, so Polish is untested.

NVIDIA also ships `Nemotron-3-Diarization.q8_0.gguf` (107 MB) for **NeMo-Speech.cpp**, a ggml
runtime. If Rust bindings appear, this becomes the natural upgrade path because it shares ggml
with whisper.cpp. Watch it; don't adopt it now.

**pyannote-rs**: rejected. Read `src/segment.rs` and `src/identify.rs`: it does argmax-VAD on
non-overlapping 10 s windows, one embedding per contiguous speech run, and greedy online
threshold matching (`EmbeddingManager::search_speaker(emb, 0.5)`). Speaker changes without a
pause are never detected. It was last released in 2025-09.

**Others**:
- tinydiarize: English `small.en-tdrz` only; whisper-rs exposes `set_tdrz_enable` and
  `WhisperSegment::next_segment_speaker_turn()`. Not usable for Polish or for speaker identity.
- DiariZen: Python/PyTorch, and its models are CC-BY-NC-4.0, so it is excluded.
- Revai reverb-diarization: gated, non-commercial "other" licence. Excluded.

### 1.3 ONNX Runtime and ggml together

`ort` 2.x (default `download-binaries`) fetches a prebuilt static onnxruntime per target from
`cdn.pyke.io` (`ort-sys/build/download/dist.tsv`, ms@1.31.0). Use `load-dynamic` to dlopen a
shipped `libonnxruntime` instead. Symbol clashes with ggml are not a known problem; they use
different namespaces. Still, ORT adds about 20–40 MB to the binary, a pre-release dependency and
a build-time network fetch. speakrs avoids all of this with `cpu`/`coreml`, which is a big reason
to choose it.

---

## 2. Recommendation: speakrs (community-1 pipeline)

Why speakrs:
- Best published accuracy of the permissively licensed options: it matches pyannote community-1.
- No C++ or ONNX Runtime added to a build that already carries whisper.cpp and llama.cpp.
- CoreML on macOS and pure Rust on Windows and Linux.
- Models come from a public, non-gated, pinned HF repo into the standard cache.
- It already offers `exclusive_segments`, which is designed for aligning with ASR.

### 2.1 Dependency

```toml
# crates/diarize/Cargo.toml (new crate, or a module in crates/asr)
[target.'cfg(target_os = "macos")'.dependencies]
speakrs = { version = "=0.8.1", default-features = false, features = ["coreml", "cpu"] }
[target.'cfg(not(target_os = "macos"))'.dependencies]
speakrs = { version = "=0.8.1", default-features = false, features = ["cpu"] }
```

`default-features = false` turns off `online` (hf-fetch). Notkara downloads the files itself with
hf-hub 1.x, so it keeps one downloader with the existing progress and cancel UI. Bump the
workspace `rust-version` to 1.96.

### 2.2 Models

- Repo `avencera/speakrs-models` at revision
  `speakrs::models::MODEL_REVISION` (`67f963b6…`). The repo id is `speakrs::models::MODEL_REPOSITORY`.
- File list: `speakrs::models::required_model_files(ExecutionMode::CoreMl)` on macOS, or
  `(ExecutionMode::Cpu)` elsewhere. CoreML bundles are listed file by file
  (`…mlmodelc/model.mil`, `coremldata.bin`, `weights/weight.bin`, `analytics/coremldata.bin`).
- Download each file with the same hf-hub code as `crates/asr/src/model.rs`, adding
  `.revision(MODEL_REVISION)`:
  `repo.download_file().filename(f).revision(rev).progress(..).send()`. They all land in
  `~/.cache/huggingface/hub/models--avencera--speakrs-models/snapshots/67f963b6…/`, and that
  snapshot directory is the `models_dir`.
- Attribution: the models are CC-BY-4.0, so add a line to the About box and the README
  ("speaker diarization models © pyannote / CNRS, WeSpeaker, CC-BY-4.0").

### 2.3 Calls

```rust
use speakrs::{ExecutionMode, OwnedDiarizationPipeline, PipelineBuilder, PipelineConfig,
              RuntimeConfig, CoreMlSegmentationBatch};

let mode = if cfg!(target_os = "macos") { ExecutionMode::CoreMl } else { ExecutionMode::Cpu };
let mut runtime = RuntimeConfig::default();
#[cfg(target_os = "macos")]
{ runtime.coreml_segmentation_batch = CoreMlSegmentationBatch::Single; } // 1.5 GB instead of 4 GB peak
let mut pipeline = PipelineBuilder::from_dir(&models_dir, mode)?
    .runtime(runtime)
    .pipeline(PipelineConfig::for_mode(mode))
    .build()?;                                   // -> OwnedDiarizationPipeline
let result = pipeline.run(&samples_16k_mono)?;   // &[f32], 16 kHz mono, [-1, 1]
let turns: &[speakrs::Segment] = &result.exclusive_segments; // {start: f64, end: f64, speaker: "SPEAKER_00"}
let centroids = result.speaker_centroids();      // label, embedding, chunk_count, speech_seconds
```

- Input: the same 16 kHz mono f32 buffer that `notkara-audio` already produces for whisper. No
  second decode is needed.
- Output: use `exclusive_segments` (at most one speaker at a time) to label transcripts. Keep
  `segments` (with overlap) if overlap markers are wanted later.
- Clustering defaults are pyannote's: AHC threshold 0.6, VBx `fa 0.07`, `fb 0.8`, 20 iterations,
  speaker keep threshold 1e-7. Don't tune these without labelled Polish data. The number of
  speakers is estimated by VBx, so recordings with an unknown speaker count need no input.
- If a "number of speakers" setting is ever wanted (speakrs has none), post-merge: repeatedly
  merge the two labels whose `speaker_centroids()` have the highest cosine similarity until N
  remain, then relabel the segments.
- Threading: `run` blocks and can't be cancelled. Run it on the worker thread **after** whisper
  finishes (or concurrently: CoreML uses the ANE/GPU while whisper uses Metal, though memory
  peaks add up). Check the cancel flag before and after the call. It takes seconds on Apple
  Silicon, so a non-interruptible call is acceptable.
- Cache the built pipeline the way `crates/asr` caches the whisper context (in a `static`), and
  drop it at exit.

### 2.4 Expected cost for 1 h on an Apple M2 (estimates, not measured here)

A local build to benchmark was not permitted in this session. The figures below are
extrapolated from speakrs's own data:
- Published: M4 Pro CoreML 529× real time. A base M2 has a 16-core ANE (older generation) and
  half the GPU cores, so expect roughly 150–300× real time. **1 h takes about 12–25 s.** That is
  negligible next to whisper large-v3-turbo on the same hour (several minutes).
- Peak RSS: about 1.5 GB with `CoreMlSegmentationBatch::Single`, about 4 GB with the default
  `Batch64`. Audio input is 230 MB of f32 per hour (already in memory for whisper).
- CPU mode (Windows/Linux): no published figures. The ResNet34 embedding over about 3.6 k windows
  × up to 3 local speakers dominates. Expect tens of seconds to a few minutes per hour on a modern
  8-core CPU. **Benchmark this before shipping**, e.g. `cargo run --release --features cpu
  --example print_turns` in `_private/speakrs`.

---

## 3. Merging with whisper output

### 3.1 Getting word timing from whisper-rs 0.16 (verified in source)

Segment-level timestamps alone are too coarse: one beam-search segment can span 23 s across a
speaker change. Options, in order of preference:

1. **Token timestamps (cheap, works with flash attention).** Call
   `params.set_token_timestamps(true)` on `FullParams`. whisper.cpp then runs
   `whisper_exp_compute_token_level_timestamps` per segment (thresholds `set_thold_pt(0.01)` and
   `set_thold_ptsum(0.01)` by default). Read the results:
   ```rust
   for seg in state.as_iter() {
       for i in 0..seg.n_tokens() {
           let tok = seg.get_token(i).unwrap();
           let d = tok.token_data();          // whisper_token_data { id, tid, p, plog, pt, ptsum, t0, t1, t_dtw, vlen }
           if d.id >= ctx.token_eot() { continue; } // skip [_BEG_], timestamps, EOT
           let bytes = tok.to_bytes()?;       // NOT to_str(): Polish diacritics can be split across tokens
           // d.t0, d.t1 in 10 ms units (centiseconds)
       }
   }
   ```
   Build words by concatenating token **bytes** and starting a new word when a token's bytes begin
   with a space. Decode each word with `String::from_utf8_lossy` only at the end. Word time =
   [first token t0, last token t1].
2. **DTW token timestamps (more accurate, costs flash attention).**
   ```rust
   let ctx_params = WhisperContextParameters {
       flash_attn: false,   // whisper.cpp line 3708: DTW is silently disabled when flash_attn is on
       dtw_parameters: DtwParameters {
           mode: DtwMode::ModelPreset { model_preset: DtwModelPreset::LargeV3Turbo },
           dtw_mem_size: 1024 * 1024 * 128,
       },
       ..Default::default()
   };
   ```
   The presets must match the model: `AsrModel::Small` → `DtwModelPreset::Small`, `LargeV3Turbo`
   → `LargeV3Turbo` (heads `{2,4},{2,11},{3,3},{3,6},{3,11},{3,14}`), `LargeV3` → `LargeV3`.
   Read `token_data().t_dtw`: one time per token (onset, centiseconds). Use word start = first
   token's `t_dtw`, and word end = next word's start (capped at the segment's `t1`).
   - This disables flash attention for the whole transcription (slower on Metal) and is marked
     EXPERIMENTAL. `crates/asr/src/whisper.rs` deliberately sets `flash_attn: true` today.
   - Make DTW a follow-up only if token timestamps prove too loose.
3. **`set_max_len(1)` + `set_split_on_word(true)`** (needs `set_token_timestamps(true)`): whisper.cpp
   wraps each segment into one segment per word (`whisper_wrap_segment`), so it is option 1 done
   in C++. It loses the natural sentence segments. Prefer option 1, which keeps them.

`set_max_tokens(n)` or `set_max_len(n)` with `n > 1` only shortens segments; they still cut
mid-utterance. Don't rely on them for speaker boundaries.

### 3.2 Assigning speakers

1. Make a `Vec<Word { start, end, text, seg_idx }>` from the tokens (§3.1).
2. For each word, pick the `exclusive_segments` turn with the **largest overlap** with
   `[start, end]`. If nothing overlaps (whisper timing drift, or diarization missed the speech),
   use the turn whose edge is nearest, within 0.5 s. Failing that, use the previous word's
   speaker.
3. **Smooth.** A run of fewer than 3 words **and** shorter than 1.0 s that sits between two runs
   with the same speaker is a timing jitter artefact, so relabel it to the surrounding speaker.
4. **Regroup into turns.** Consecutive words with the same speaker form one turn. Turn start is
   the first word's start and turn end the last word's end. If a speaker change falls within 2
   words of sentence punctuation (`.?!`), move the boundary to the punctuation.
5. Write the `.txt` as paragraphs, `Speaker 1: …` / `Mówca 1: …` (localised, numbered by first
   appearance, not `SPEAKER_00`).
   - With one speaker after merging, omit the labels entirely so dictation looks as it does today.
   - Hand the labelled text to the prettify LLM, with an instruction to keep the speaker labels
     and to rename them only if the speakers introduce themselves.

Proposed `Transcript` extension: add `speaker: Option<u16>` to `Segment` (one segment per turn
after regrouping) and an optional `words: Vec<Word>` for debugging.

---

## 4. Risks and mitigations

- **False speaker switches in single-speaker dictation.** This is the main user-visible risk.
  VBx is good at counting speakers, but long recordings with changes in distance or voice (a
  laugh, a cough, moving the recorder) can still split into 2 clusters. Mitigations:
  - Use `speaker_centroids()` after the run.
  - If a speaker has less than **8 %** of the total speech or less than **20 s** of speech, merge
    it into the most similar centroid.
  - If two centroids have cosine similarity above about **0.75**, merge them. (This needs
    calibration on our own recordings; keep it a constant and log the values.)
  - If one speaker remains, write the transcript without labels.
- **Minimum speech duration.** Community-1's defaults keep very short activity
  (`ActivityCleanup::default()` is all zeros; the fast modes use 3 frames, about 50 ms).
  Notkara's own smoothing at word level (§3.2 step 3) handles this better than frame cleanup. Use
  `merge_gap` (in `PipelineConfig`, default 0.0 s), e.g. 0.3 s, to merge same-speaker turns
  separated by short pauses.
- **Overlap** (phone on speaker, cross-talk): the exclusive output gives overlapped speech to the
  louder or more active speaker. Whisper usually transcribes only the dominant voice anyway, so
  this matches. Interjections ("tak", "mhm") during someone else's turn may be lost or attached
  to the main speaker. That is acceptable for notes.
- **Phone call on speakerphone**: the far end is band-limited and comes through a loudspeaker
  into the same mic. WeSpeaker separates near and far voices easily, but two far-end voices on
  one call merge more easily. No action needed.
- **Polish.** segmentation-3.0 and WeSpeaker ResNet34 are language-agnostic acoustic models
  (trained on VoxCeleb, AMI, DIHARD and others, which include many languages). Language matters
  little for "who", unlike "what". No Polish DER benchmark exists. Validate on 5–10 real
  recordings with hand-made RTTMs before enabling diarization by default.
- **Whisper timestamp drift.** Token timestamps can be off by 0.2–0.5 s, especially at segment
  ends and after silences. Hallucinated segments over silence have no diarization turn and fall
  back to the previous speaker. Max-overlap assignment plus smoothing absorbs most of this. DTW
  (§3.1 option 2) is the fix if it isn't enough.
- **Dependency risk**: speakrs is young, single-maintainer and breaks its API often. Pin
  `=0.8.1` and the model revision. Isolate it behind a tiny `notkara-diarize` crate
  (`fn diarize(samples: &[f32], models_dir: &Path) -> Result<Vec<Turn>>`) so it could be swapped
  for sherpa-onnx (cosine AHC, `num_clusters` available) or a future ggml Nemotron runtime
  without touching the engine.
- **Memory on 8 GB Macs**: whisper large-v3-turbo (about 1 GB) plus diarization (1.5 GB with
  `Single` batch) plus a GGUF LLM for prettify (2.5 GB) all fit if run one after the other. Run
  diarization after whisper, not concurrently, and drop the pipeline before the LLM loads.
- **Windows CPU speed** is unmeasured. If it is too slow, try speakrs `migraphx`/ONNX (AMD only),
  or sherpa-onnx with the `shared` feature to avoid the `/MT` CRT clash.

---

## Recommendation

- **Crate**: `speakrs = "=0.8.1"`, `default-features = false`, features `["coreml", "cpu"]` on
  macOS and `["cpu"]` elsewhere. Pure Rust plus native CoreML: no ONNX Runtime, no build-time
  download, no C++. Apache-2.0. Bump workspace `rust-version` to 1.96.
- **Models**: HF repo `avencera/speakrs-models` (public, not gated, CC-BY-4.0 / MIT), revision
  `67f963b6a1d94fcd4678948237b3cc8bd69bf1d8`.
  - Files: `speakrs::models::required_model_files(mode)`. CPU mode: `segmentation-3.0.safetensors`,
    `wespeaker-multimask-tail.safetensors`, the `plda_*.npy` files and
    `wespeaker-voxceleb-resnet34.min_num_samples.txt` (about 33 MB). CoreML mode: the
    `*.mlmodelc` bundles (about 130–270 MB).
  - Download them with hf-hub 1.x (`download_file().filename(f).revision(MODEL_REVISION)`) into
    the standard cache, and pass the snapshot dir to `PipelineBuilder::from_dir`.
- **Calls**:
  - `PipelineBuilder::from_dir(dir, ExecutionMode::CoreMl | Cpu)?.runtime(RuntimeConfig {
    coreml_segmentation_batch: CoreMlSegmentationBatch::Single, .. }).pipeline(PipelineConfig::for_mode(mode)).build()?`
  - then `pipeline.run(&samples_16k_mono_f32)?.exclusive_segments`
  - plus `result.speaker_centroids()` for the single-speaker guard.
- **Speakers**: automatic (VBx). There is no count input. Post-merge on centroids handles the
  single-speaker case and an optional fixed N.
- **Whisper**: add `params.set_token_timestamps(true)`. Build words from `seg.get_token(i)`, using
  `token_data().t0/t1` and `to_bytes()` and skipping ids `>= ctx.token_eot()`. Keep
  `flash_attn: true`. DTW (`DtwModelPreset::LargeV3Turbo` / `LargeV3` / `Small`, with
  `flash_attn: false`) is an optional later accuracy upgrade.
- **Merge**: max-overlap word→turn assignment, then smoothing (fewer than 3 words and under 1 s
  between same-speaker runs is relabelled), then regrouping into turns snapped to punctuation.
  Omit labels when one speaker remains.
- **Estimated cost on an M2**: 1 h of audio in about 12–25 s at about 1.5 GB peak. Extrapolated
  from speakrs's M4 Pro and M2 Pro data, not measured. Benchmark CPU mode on Windows and Linux
  before shipping.
- **Watch**: Nemotron-3-Diarization (OpenMDW, best DER, 107 MB q8_0 GGUF for the ggml-based
  NeMo-Speech.cpp). Revisit when a Rust binding exists.
