# Audio preprocessing for ASR and diarization: denoising and loudness

Status: research, December 2026. Nothing here is implemented yet.

Goal: an easy-to-use cleanup step between `notkara-audio` decoding and the whisper.cpp
(large-v3-turbo) + diarization (speakrs / pyannote community-1, see `diarization.md`) stages.
Input: Zoom Instamic WAV, 48 kHz mono, often 32-bit float; Polish speech, speakerphone calls,
reverberant rooms, wind/street noise, very quiet or very loud; 30 s to about 2 h.

Sources: crate sources downloaded into `../_private/crates/` (nnnoiseless 0.5.2, ebur128 0.1.11,
biquad 0.6.0, deep_filter 0.2.5 from crates.io), the DeepFilterNet repo cloned into
`../_private/DeepFilterNet` (HEAD `7b14b895fe7fc42cab72b4a4c1e49c982bd6404b`, 2026-11-06),
whisper-rs-sys 0.15.0 (whisper.cpp) in `~/.cargo/registry`, the pyannote-audio and WeSpeaker
sources on GitHub, plus papers and issues listed at the end. Benchmarks were run on an Apple M2
(8 cores) that was heavily loaded by other builds at the time (load average 11–24), so the numbers
are upper bounds.

---

## 0. A problem found on the way: float recordings above 0 dBFS are hard-clipped today

The three Instamic recordings in `../2026-12-07-INSTAMIC/` are 32-bit float WAVs. Two of them have
samples far above full scale (the recorder stores float with headroom):

| file | peak | samples with \|x\| > 1.0 | RMS | integrated loudness |
|---|---|---|---|---|
| `…-problemy-ogrodzenia.wav` (2:02) | 10.97 (+20.8 dBFS) | 0.35 % | −14.4 dBFS | −13.9 LUFS, LRA 22 LU |
| `…-usuniecie-drutu.wav` (6:29) | 6.23 (+15.9 dBFS) | **2.84 %** | −9.0 dBFS | −7.0 LUFS |
| `…-zmiana-widzenia.wav` (0:27) | 0.15 (−16.2 dBFS) | 0 | −38.7 dBFS | −38.1 LUFS |

`load_mono_16k` ends with `s.clamp(-1.0, 1.0)` (`crates/audio/src/lib.rs:182`), so whisper
currently gets a hard-clipped signal for loud float files (and the quiet file is ~30 dB below
typical levels). Any loudness step must apply its gain in float **before** clamping; with the gain
in place, the clamp only catches what the limiter missed. (The MP3 path should be checked for the
same problem; it is outside this report.)

---

## 1. Does denoising help Whisper and diarization?

### 1.1 Whisper: mostly no, often harmful at full strength

- **Iwamoto et al., "How bad are artifacts?" (Interspeech 2022, arXiv 2201.06685).** They split
  enhancement error into residual noise and *artifacts*, and found the artifacts are what hurts ASR.
  Residual noise hurts much less. Adding back a scaled copy of the noisy input
  ("observation adding") raises the signal-to-artifact ratio monotonically and improved WER on
  simulated and real recordings.
- **DeepFilterNet issue #483 (Dec 2023).** Whisper v1/v2/v3 and Seamless on FLEURS, clean and
  noise-augmented: DeepFilterNet (full strength) raised WER by "about 20 %" in **both** cases.
  The reporter's view is that it removes useful speech bands along with the noise.
- **Mawalim et al., Interspeech 2024.** DeepFilterNet3 and other recent enhancers, scored with
  Whisper medium.en: enhanced speech sometimes scores no better than the noisy input.
- **"When De-noising Hurts" (arXiv 2512.17562, Dec 2025).** MetricGAN+ before Whisper, Parakeet,
  Gemini and another ASR, 500 medical recordings × 9 noise conditions: enhancement made WER
  **worse in every condition and for every model**, and Whisper was the most sensitive.
- **"When Denoising Hinders" (arXiv 2603.04710, Mar 2026).** SAM-Audio before Whisper:
  WER/CER go up, and **more so for larger Whisper models**. The authors put this down to
  enhanced audio not matching Whisper's training data.
- Counter-evidence: arXiv 2410.16712 reports gains from denoising before Whisper/NeMo, and a 2026
  DeepFilterNet room-acoustics paper (arXiv 2608.20971) reports 12–24 % relative WER gains, but
  with NeMo, simulated VCTK noise and a retrained model. Gains show up mainly at low SNR and with
  ASR systems that are less noise-robust than Whisper.

Why: Whisper was trained on 680k h of real-world, noisy web audio, so it already models noise well.
It has never seen the musical-noise, smeared-formant and gated-silence artifacts of mask-based
enhancers. Large-v3(-turbo) is the most robust model and so loses the most from enhancement.
Fully suppressed (near-digital) silence also invites Whisper's known silence hallucinations,
which in Polish are typically "Napisy stworzone przez społeczność Amara.org" and similar subtitle
credits (widely reported anecdotally). The real fix for those is VAD: whisper.cpp's Silero VAD
via `FullParams::enable_vad` / `set_vad_model_path` / `set_vad_params` in whisper-rs 0.16. That
belongs to `crates/asr`, not to this step.

### 1.2 Diarization: no benefit expected, possible harm

No controlled study of "enhance before pyannote" turned up. What the code says:
- pyannote segmentation-3.0 (SincNet front end) starts with `nn.InstanceNorm1d` on the waveform
  (`pyannote/audio/models/blocks/sincnet.py:52`), so it ignores input gain per chunk.
- WeSpeaker ResNet34 embeddings use fbank + CMN and were trained with noise + reverb augmentation
  (`aug_prob: 0.6`, `examples/voxceleb/v2/conf/resnet.yaml`). They are robust to noise but
  sensitive to timbre changes, and denoising artifacts change timbre, which pushes the embeddings
  of one speaker apart.

So diarization should get the **non-denoised** signal. Gain/HPF are harmless and only help avoid
clipping.

### 1.3 Loudness: a linear gain is free, and helps quiet files

whisper.cpp's log-mel (`whisper.cpp/src/whisper.cpp:3228-3244`) takes `log10` power, clamps the
floor at `max − 8` (80 dB below the loudest bin of the **whole input**), then maps
`(x + 4) / 4`. The offset is absolute, so a −38 LUFS file feeds features roughly 2.5 log-units
lower than typical training audio. A static gain is a linear operation (no artifacts), so
normalizing to a typical speech level costs nothing and removes that mismatch. It also removes
the clipping in §0. A single click or bump sets the 80 dB floor for the whole file, which is
another reason to high-pass and peak-limit.

### 1.4 Conclusion for defaults

| stage | ASR path | diarization path | default |
|---|---|---|---|
| float decode without clamping, downmix | yes | yes | always |
| DC + 80 Hz high-pass | yes | yes | always |
| EBU R128 static gain to target | yes | yes | always |
| slow speech leveler (AGC) | yes | no | on, gentle |
| peak limiter / safety | yes | yes | always |
| neural denoise | optional | **never** | **Auto** (light, only when the file is noisy), or Off |

Denoise strength: **never** full suppression. Use DeepFilterNet3's attenuation limit (it mixes the
noisy spectrum back in; the code is `spec_enh = (1-lim)·enh + lim·noisy` with
`lim = 10^(−dB/20)`, `libDF/src/tract.rs:626-629`). This is observation adding.
- Light = **12 dB** limit (mix about 25 % original).
- Strong = **18 dB** (about 12.5 %).
- 100 dB (the default) = unlimited; do not use for ASR.

"Auto" applies Light only when the estimated SNR is below ~12 dB (see §3.3). The user should be
able to A/B: keep the setting per entry so Redo with a different setting is possible.

---

## 2. Rust denoisers

### 2.1 nnnoiseless 0.5.2 (RNNoise port), pure Rust, BSD-3-Clause

`nnnoiseless = { version = "0.5.2", default-features = false }` (the default features pull in the
CLI's clap/hound/dasp). The only non-optional deps are `easyfft` and `once_cell`; the model is
built in (`src/weights.rnn`).

```rust
use nnnoiseless::DenoiseState;           // FRAME_SIZE = 480 (10 ms @ 48 kHz)
let mut st = DenoiseState::new();        // Box<DenoiseState<'static>>, Send + Sync
let mut out = [0f32; DenoiseState::FRAME_SIZE];
// input: 480 samples, 48 kHz, scaled to i16 range (x * 32767.0), NOT -1..1
let vad: f32 = st.process_frame(&mut out, &frame_i16_scaled);   // returns voice probability
// discard the first output frame (fade-in); output lags input by about one frame (480 samples)
```

- Only 48 kHz. Scale by 32767 in and back out. It runs its own internal high-pass biquad on
  the input.
- No attenuation limit, so mix manually: `y = a·enh + (1−a)·x_delayed`. Align the delay with
  a unit test using cross-correlation.
- Measured: 778 s of audio in 14 s wall / 8.1 s user, **RSS 2.7 MB** (streaming), so RTF ≈
  0.01–0.02 single thread. 2 h ≈ 1–2 min.
- Quality: 2017-era 22-band GRU. It handles stationary noise (hum, fan, hiss) and does little on
  wind, street noise or reverb. Its per-frame VAD output is a useful by-product.

### 2.2 DeepFilterNet3 (`deep_filter`, lib name `df`), Rust + tract, MIT/Apache-2.0 (code and weights)

- **crates.io is stale:** the latest published `deep_filter` is **0.2.5 (2022-07-28)** and contains
  **no inference code** (no `tract.rs`, no models). Use the git repo (workspace version
  `0.5.7-pre`):
  ```toml
  deep_filter = { git = "https://github.com/Rikorose/DeepFilterNet",
                  rev = "7b14b895fe7fc42cab72b4a4c1e49c982bd6404b",
                  default-features = false, features = ["tract", "default-model"] }
  ndarray = "0.15"   # must match df's ndarray for ArrayView2
  ```
  It pulls in tract-core/onnx/pulse/hir **0.21.4** (current tract is 0.23.x; fine, but old),
  rubato 0.14 (a duplicate of ours, which only bloats the build), flate2 and tar. Pure Rust, no
  ONNX Runtime. A cold release build took ~3 min.
- Model bundling: the `default-model` feature does
  `include_bytes!("../../models/DeepFilterNet3_onnx.tar.gz")`. That file is **7.6 MB**
  (enc 1.95 MB + erb_dec 3.3 MB + df_dec 3.3 MB + config.ini), so it goes inside the binary with
  no download. (`default-model-ll`, the low-latency variant, is 35 MB; not needed offline.) The
  alternative is `DfParams::new(path)` with the tar.gz downloaded via hf-hub.
- Model config: `sr = 48000`, `fft_size = 960`, `hop_size = 480`, `conv_lookahead = df_lookahead = 2`.
  - Delay = `(fft_size − hop_size) + lookahead·hop_size` = 480 + 960 = **1440 samples (30 ms)**,
    as in `enhance_wav.rs:134-135`. Drop the first 1440 output samples and flush 1440 zeros at
    the end to keep timestamps aligned.

API (verified in `libDF/src/tract.rs`):

```rust
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{ArrayView2, ArrayViewMut2};

let rp = RuntimeParams::default_with_ch(1)   // post_filter off, atten_lim 100 (unlimited),
    .with_atten_lim(12.0);                    // min_db_thresh −10, max_erb 30, max_df 20
let mut df = DfTract::new(DfParams::default(), &rp)?;   // DfTract: Clone; one per thread
assert_eq!(df.sr, 48_000);
let hop = df.hop_size;                                   // 480
let mut out = vec![0f32; hop];
for frame in input_48k.chunks_exact(hop) {               // f32 in -1..1 (warns if |x| > 0.9999)
    let noisy = ArrayView2::from_shape((1, hop), frame)?;
    let enh = ArrayViewMut2::from_shape((1, hop), &mut out[..])?;
    let _lsnr_db: f32 = df.process(noisy, enh)?;        // returns the local SNR estimate (dB)
    sink(&out);
}
// df.set_atten_lim(db) can change strength at run time; df.set_pf_beta(beta) for the post-filter.
```

`process` returns the model's **local SNR estimate** per 10 ms frame; that is the input for "Auto"
(§3.3). If 5 frames in a row are digital silence (`rms < 1e-7`), it outputs zeros.

Measured speed (release, one thread, loaded M2):
- 778 s of 48 kHz audio in **72.9 s** (RTF ≈ **0.094**).
- 120 s in 13.6–28 s, depending on machine load.
- So 1 h ≈ 6 min and **2 h ≈ 11–12 min on one core**.
- RSS was 360 MB, but the CLI holds the whole input and output at 48 kHz. Streaming, the model
  and tract plans are only a few tens of MB.
- Running at `-a 12` costs the same, because the network still runs.

Speeding up: split the 48 kHz signal into N segments (N = cores − 1). Give each thread its own
`DfTract` (it is `Clone`) and a 1–2 s pre-roll whose output is thrown away, then crossfade 10 ms
at the joins. Expect 2 h in ~2–3 min on an 8-core M-series. The cost scales with duration, so
show progress per segment.

### 2.3 Others (not recommended now)

- **GTCRN / ULCNet-style tiny models** (16 kHz, <100k params) could run through tract at 16 kHz
  after our resample. Speed would be similar to RNNoise, but no maintained Rust crate exists and
  they share the same artifact problem.
- **ONNX Runtime (`ort`) + DFN3 or Demucs/MossFormer.** Not pure Rust, adds 20–40 MB, and the
  heavier models are slower. They also do no better for Whisper (§1.1).
- **Apple Voice Isolation / AUSoundIsolation.** macOS only, and meant for real-time capture.

Verdict: **DeepFilterNet3 via git + tract** for the optional denoise (far better on non-stationary
noise and wind than RNNoise, MIT/Apache weights, 7.6 MB). nnnoiseless is the lightweight fallback
if the tract dependency becomes a problem.

---

## 3. Loudness normalization and the rest of the chain

### 3.1 Why EBU R128 rather than peak or RMS

- Peak normalization is decided by one click, and the measured files have +21 dBFS peaks.
- RMS counts long silences.
- BS.1770 integrated loudness is K-weighted and gated: the −70 LUFS absolute gate plus the −10 LU
  relative gate ignore pauses. It measures roughly "the speech level", which is what ASR cares
  about. It is cheap and deterministic.

`ebur128 = "0.1.11"` (pure Rust port of libebur128, MIT; deps bitflags/smallvec/dasp_frame/
dasp_sample). Verified API (`src/ebur128.rs`):

```rust
use ebur128::{EbuR128, Mode};
let mut m = EbuR128::new(1, 48_000, Mode::I | Mode::S | Mode::SAMPLE_PEAK | Mode::HISTOGRAM)?;
m.add_frames_f32(&block)?;          // interleaved; call per decoded block (any length)
let lufs = m.loudness_global()?;    // integrated, gated (−inf if all silence)
let st = m.loudness_shortterm()?;   // last 3 s, for the leveler / SNR estimate
let peak = m.sample_peak(0)?;       // linear; true_peak(0) needs Mode::TRUE_PEAK (4× oversampling)
```

- `Mode::HISTOGRAM` keeps memory constant for 2 h files.
- True peak is unnecessary here: everything stays float until the very end, and the final
  limiter works on the 16 kHz output.
- Mono files are measured as one channel (no DualMono +3 dB), which is fine for ASR.

**Target: −20 LUFS integrated.**
- −23 (broadcast) leaves quiet passages low.
- −16 (podcast) runs into the limiter on dynamic room recordings (LRA up to 22 LU here).
- −20 sits in the middle of typical web/YouTube speech, i.e. Whisper's training data.
- Clamp the gain to **−30 … +30 dB**. The −38 LUFS file gets +18 dB and the −7 LUFS file −13 dB,
  which also cures its +16 dBFS overs.
- If `loudness_global` is `-inf` or below −60 LUFS, skip the gain (silence or near silence).

### 3.2 High-pass, leveler, limiter

- **DC + high-pass at 80 Hz.** Use a 2nd-order Butterworth (biquad 0.6.0:
  `DirectForm2Transposed::<f32>::new(Coefficients::<f32>::from_params(Type::HighPass,
  48.khz(), 80.hz(), Q_BUTTERWORTH_F32)?)`, `Biquad::run(x)`), or two in cascade (Q 0.541 and
  1.307) for 4th order.
  - It removes wind/handling rumble and table thumps. These carry a lot of energy, skew the
    loudness reading and the limiter, and whisper's log-mel starts at 0 Hz.
  - 80 Hz is safely below Polish male F0 (~85–155 Hz).
  - Run it before the loudness measurement, so the measurement sees what will be processed. The
    filter is cheap, so run it in both passes.
- **Speech leveler (gentle AGC), ASR path only, default on.** Speakerphone voices are often 10–20
  dB below the person holding the recorder.
  - Every 100 ms, read the 3 s short-term loudness `ST`.
  - If `ST > integrated − 20 LU` (i.e. speech, not pause), set target gain
    `g = clamp(−20 − ST, −6, +10) dB`. Otherwise **hold** the last gain, so noise in pauses is not
    pumped up.
  - Smooth the gain in dB (attack ~0.3 s, release ~1.5 s) and interpolate it per sample.
  - With time constants this long, it acts as a slowly varying gain: no spectral artifacts, unlike
    a fast compressor.
  - The evidence for ASR gains is weak (it is standard broadcast practice), so expose it as a
    switch.
- **Peak limiter at −1 dBFS** on the 16 kHz output, ~40 lines, no crate needed.
  - 5 ms look-ahead, instant attack on the look-ahead max, 50 ms release.
  - After the gain stages it rarely acts. It replaces the hard clamp; keep the clamp only as a
    NaN/inf guard.

### 3.3 "Auto" denoise decision (cheap)

Pass 1 already measures loudness, so derive an SNR estimate there:
- Keep a histogram of 400 ms momentary loudness values (or block RMS after the HPF).
- SNR ≈ P90 − P10 (speech level minus noise floor).
- If SNR < **12 dB**, enable Light denoise (12 dB atten limit). Otherwise skip it.
- Record the estimate in the ToC entry so the UI can show "noisy" and Redo can override.
- (DFN3's per-frame `lsnr` is a better estimate but costs the full model run.)

---

## 4. Speed, memory, streaming, progress

- Integrated loudness needs the whole file before the gain is known, so use **two streaming
  passes** over the local copy (never the recorder, per the PLAN):
  - Pass 1: decode → HPF → ebur128 (+ SNR histogram).
  - Pass 2: decode → HPF → gain → [DFN3] → leveler → resample 16 kHz → limiter → out.
  - Decoding a 2 h 32-bit float WAV (1.38 GB) from SSD takes seconds. Holding 2 h at 48 kHz f32 in
    RAM (1.38 GB) is not acceptable, which is why it is two passes.
- **Output buffers.** 2 h at 16 kHz f32 = **461 MB** per buffer.
  - Today `load_mono_16k` already returns one such buffer, and whisper.cpp then adds the
    whole-file mel (128 bins × 100 fps × 4 B ≈ 370 MB for 2 h).
  - With denoise on, the ASR and diarization paths differ, so do not keep both in memory.
    Produce both in the one pass 2, write the diarization one to a temp file in the daily folder's
    hidden temp area (raw f32 or 16-bit PCM WAV), run diarization from it, delete it, then run ASR.
    Or the reverse order.
  - Without denoise, the paths differ only by the leveler. Simplest: give diarization the
    leveled ASR buffer too (segmentation is gain-normalized per chunk, and embeddings use CMN), so
    one buffer is enough.
- **Cost per 2 h file (M2):**
  - Decode + HPF + R128 + resample: well under 1 min.
  - nnnoiseless: 1–2 min.
  - DFN3: ~12 min on one core, ~2–3 min across 7 threads.
  - All small next to whisper large-v3-turbo on 2 h.
- **Progress.** Report one `Progress` for the "Preparing audio" stage, weighted:
  - pass 1 = 0–0.1 (frames read / total frames);
  - pass 2 = 0.1–1.0 (frames processed, the sum across DFN worker threads).
  - Check `Cancel` every block, as `load_mono_16k` does now.

---

## 5. Save the cleaned audio, or use it only internally?

Use it **internally only.** The imported file stays the untouched original (or the MP3 made from
the original):
- the processed signal is tuned for machines (leveled, high-passed, possibly mask-processed) and
  is not what a listener wants as the archive;
- denoising can remove speech, and that must stay recoverable;
- Redo with other settings must start from the real source;
- storing a second 2 h WAV doubles disk use.

If a listenable "clean" copy is wanted later, add it as a separate optional output
(`<basename>-clean.mp3`). Make it R128 gain + 80 Hz HPF + limiter, and DFN at the user's strength
(listeners usually like 18–24 dB). It must never replace the original. Store the settings used
(target, measured LUFS, gain, SNR estimate, denoise mode) in the ToC entry for reproducibility.

---

## Recommendation

**New function in `crates/audio`** (additive; it does not change the existing contract):
`load_for_analysis(path, &PrepOptions, progress, cancel) -> Prepared { asr_16k: Vec<f32>, diar_16k:
Option<PathBuf or Vec<f32>>, stats: PrepStats }`. It replaces `load_mono_16k` in the engine.

**Chain, in order (48 kHz float, no clamping until the end):**
1. Decode (symphonia) → downmix to mono, keep float values above 1.0.
2. DC removal + **80 Hz Butterworth high-pass** (biquad 0.6.0, 2nd order; 4th order optional).
3. *Pass 1:* **ebur128 0.1.11** `Mode::I | Mode::S | Mode::SAMPLE_PEAK | Mode::HISTOGRAM` →
   integrated LUFS, plus the SNR estimate (P90 − P10 of 400 ms loudness).
4. *Pass 2:* static gain to **−20 LUFS**, clamped to ±30 dB (skip if < −60 LUFS or silent).
5. **Denoise (ASR path only)**: **Auto** by default.
   - DeepFilterNet3 via `deep_filter` git rev `7b14b895…` (`default-features = false`,
     `features = ["tract", "default-model"]`, tract 0.21.4, 7.6 MB model embedded).
   - Strength: atten limit **12 dB** (Light), only when SNR < 12 dB.
   - User options: Off / Auto / Light (12 dB) / Strong (18 dB). Never unlimited.
   - Compensate the 1440-sample delay.
   - Parallel segments with pre-roll for long files.
6. **Speech leveler (ASR path only)**, default **on**: 3 s short-term loudness, ±(−6…+10) dB, hold
   in pauses, 0.3 s / 1.5 s smoothing.
7. Resample to 16 kHz (existing rubato `StreamResampler`), separately for the ASR and diarization
   paths.
8. **Peak limiter at −1 dBFS** (5 ms look-ahead, 50 ms release); the final clamp is only a NaN guard.

**Diarization input:** steps 1–4 + 7 + 8, no denoise. Without denoise, sharing the ASR buffer is
fine.

**Defaults:** HPF on, R128 −20 LUFS on, limiter on (all always on, no UI). Leveler on (one switch).
Denoise Auto (one 4-way choice). The UI needs only "Clean up noise: Off / Auto / Light / Strong"
and maybe "Even out voices". Everything is internal; the imported audio stays original. Store the
stats and settings in the ToC entry.

**Fallback:** `nnnoiseless 0.5.2` (`default-features = false`) if the DFN/tract dependency is
unwanted. It is 48 kHz with 480-sample frames, ×32767 scaling, mixed back at ~25 % original. It is
10× faster but weak on wind, street noise and reverb.

**Also fix:** the `clamp(-1, 1)` in `load_mono_16k`, which today hard-clips loud Instamic float
recordings (2.8 % of samples in one test file).

**Validate before enabling Auto by default.** Hand-correct ~10 min of Polish reference
transcripts across the noise types (speakerphone, wind, reverberant room, quiet). Build an A/B
harness (`notkara-cli`) that computes WER for Off / Light / Strong and DER for diarization. If
Light does not win on the noisy subset, ship with Denoise = Off.

---

## Sources

- Iwamoto et al., *How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on
  ASR*, Interspeech 2022 — https://arxiv.org/abs/2201.06685
- *When De-noising Hurts: A Systematic Study of Speech Enhancement Effects on Modern Medical ASR
  Systems* — https://arxiv.org/abs/2512.17562
- *When Denoising Hinders* (SAM-Audio + Whisper) — https://arxiv.org/abs/2603.04710
- DeepFilterNet issue #483, "Deepfilternet degrades Sound Quality for Speech-to-Text
  Transcription" — https://github.com/Rikorose/DeepFilterNet/issues/483
- Mawalim et al., *Are Recent Deep Learning-Based Speech Enhancement Methods Ready to Confront
  Real-World Noisy Environments?*, Interspeech 2024 —
  https://www.isca-archive.org/interspeech_2024/mawalim24_interspeech.pdf
- Denoising as preprocessing for Whisper/NeMo (positive result) — https://arxiv.org/abs/2410.16712
- DeepFilterNet trained with room-acoustic simulations (NeMo WER) — https://arxiv.org/abs/2608.20971
- DeepFilterNet repo (code, models, licence) — https://github.com/Rikorose/DeepFilterNet
- nnnoiseless — https://github.com/jneem/nnnoiseless ; ebur128 — https://github.com/sdroege/ebur128 ;
  biquad — https://github.com/korken89/biquad-rs
- pyannote SincNet instance norm —
  https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/models/blocks/sincnet.py
- WeSpeaker VoxCeleb ResNet config (noise/reverb augmentation) —
  https://github.com/wenet-e2e/wespeaker/blob/master/examples/voxceleb/v2/conf/resnet.yaml
