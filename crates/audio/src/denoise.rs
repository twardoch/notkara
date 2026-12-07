//! DeepFilterNet3 denoising (pure Rust via tract, model embedded), run in parallel segments.
//!
//! The 48 kHz stream is cut into 30 s segments. Each segment is processed by a fresh copy of
//! the model on a worker thread, with 1 s of pre-roll (output discarded, lets the recurrent
//! state settle) and a 10 ms crossfade into the next segment. The model's 1440-sample delay
//! (STFT 480 + 2 frames look-ahead) is compensated, so output sample `i` matches input `i`.
//! Results are deterministic: they do not depend on thread count or timing.

use crate::fsutil;
use anyhow::{Context, Result, anyhow};
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{ArrayView2, ArrayViewMut2};
use notkara_core::{Cancel, cancelled};
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::thread::JoinHandle;

/// The only sample rate DeepFilterNet3 runs at.
pub(crate) const DF_RATE: u32 = 48_000;
const PREROLL: usize = DF_RATE as usize; // 1 s
const CORE: usize = 30 * DF_RATE as usize; // 30 s
const XFADE: usize = 480; // 10 ms
/// DeepFilterNet3 frame (hop) size at 48 kHz.
const HOP: usize = 480;
/// Model delay: STFT (fft 960 − hop 480) + 2 frames of look-ahead. Checked against the
/// loaded model in every worker.
const DELAY: usize = 1440;

struct Job {
    idx: usize,
    input: Vec<f32>,
    /// Output samples to drop at the start (pre-roll).
    skip: usize,
    /// Output samples to return after the pre-roll.
    keep: usize,
}

type JobResult = (usize, Result<Vec<f32>>);

pub(crate) struct DfEngine {
    work_tx: Option<mpsc::SyncSender<Job>>,
    result_rx: mpsc::Receiver<JobResult>,
    workers: Vec<JoinHandle<()>>,
    delay: usize,
    in_scale: f32,
    /// Gained, scaled 48 kHz signal not yet fully handed out; `buf[0]` is sample `buf_start`.
    buf: Vec<f32>,
    buf_start: usize,
    /// Start of the next segment's core.
    next_core: usize,
    sent: usize,
    next_out: usize,
    ready: BTreeMap<usize, Vec<f32>>,
    tail: Option<Vec<f32>>,
    last_idx: Option<usize>,
    emitted: u64,
}

impl DfEngine {
    /// Load the model and start workers. `in_scale` is applied to the input (to keep it below
    /// full scale) and undone on the output. `total` (48 kHz frames, if known) only limits the
    /// number of threads for short files.
    pub(crate) fn new(atten_db: f32, in_scale: f32, total: Option<u64>, cancel: Cancel) -> Result<Self> {
        // The model is loaded in each worker (tract state is not `Send`), in parallel.
        let params = DfParams::default();
        let (hop, delay) = (HOP, DELAY);
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
        let mut n_workers = cores.saturating_sub(1).clamp(1, 8);
        if let Some(t) = total {
            n_workers = n_workers.min((t as usize).div_ceil(CORE).max(1));
        }
        let (work_tx, work_rx) = mpsc::sync_channel::<Job>(n_workers);
        let work_rx = std::sync::Arc::new(std::sync::Mutex::new(work_rx));
        let (result_tx, result_rx) = mpsc::channel::<JobResult>();
        let mut workers = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            let work_rx = work_rx.clone();
            let result_tx = result_tx.clone();
            let params = params.clone();
            let cancel = cancel.clone();
            let handle = std::thread::Builder::new()
                .name(format!("denoise-{w}"))
                .spawn(move || {
                    let t0 = std::time::Instant::now();
                    let loaded = DfTract::new(params, &runtime(atten_db)).and_then(|t| {
                        let d = t.fft_size - t.hop_size + t.lookahead * t.hop_size;
                        anyhow::ensure!(
                            t.sr == DF_RATE as usize && t.hop_size == HOP && d == DELAY,
                            "unexpected denoiser model (rate {}, hop {}, delay {d})",
                            t.sr,
                            t.hop_size
                        );
                        Ok(t)
                    });
                    log::debug!("denoiser model loaded in {:?}", t0.elapsed());
                    let template = match loaded {
                        Ok(t) => t,
                        Err(e) => {
                            // Report against the first job we get.
                            let job = work_rx.lock().ok().and_then(|rx| rx.recv().ok());
                            if let Some(job) = job {
                                let _ = result_tx.send((job.idx, Err(e.context("cannot load the denoiser model"))));
                            }
                            return;
                        }
                    };
                    loop {
                        let job = match work_rx.lock() {
                            Ok(rx) => match rx.recv() {
                                Ok(j) => j,
                                Err(_) => return,
                            },
                            Err(_) => return,
                        };
                        let res = run_segment(&template, hop, delay, &job, &cancel);
                        if result_tx.send((job.idx, res)).is_err() {
                            return;
                        }
                    }
                })
                .context("cannot start denoiser thread")?;
            workers.push(handle);
        }
        Ok(Self {
            work_tx: Some(work_tx),
            result_rx,
            workers,
            delay,
            in_scale,
            buf: Vec::new(),
            buf_start: 0,
            next_core: 0,
            sent: 0,
            next_out: 0,
            ready: BTreeMap::new(),
            tail: None,
            last_idx: None,
            emitted: 0,
        })
    }

    /// 48 kHz samples written to the sink so far.
    pub(crate) fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Feed 48 kHz samples; denoised samples (in order) go to `sink` as segments complete.
    pub(crate) fn push(&mut self, x: &[f32], sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let s = self.in_scale;
        self.buf.extend(x.iter().map(|v| v * s));
        let need_after_core = CORE + XFADE + self.delay;
        while self.buf_start + self.buf.len() >= self.next_core + need_after_core {
            let from = self.next_core.saturating_sub(PREROLL);
            let to = self.next_core + need_after_core;
            let input = self.buf[from - self.buf_start..to - self.buf_start].to_vec();
            let job = Job { idx: self.sent, input, skip: self.next_core - from, keep: CORE + XFADE };
            self.send(job, sink)?;
            self.next_core += CORE;
            let drop_to = self.next_core.saturating_sub(PREROLL);
            self.buf.drain(..drop_to - self.buf_start);
            self.buf_start = drop_to;
        }
        self.collect(sink)
    }

    /// Process what is left and wait for every segment.
    pub(crate) fn finish(mut self, sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let end = self.buf_start + self.buf.len();
        if end > self.next_core {
            let from = self.next_core.saturating_sub(PREROLL);
            let mut input = self.buf[from - self.buf_start..].to_vec();
            input.extend(std::iter::repeat_n(0.0, self.delay));
            let job = Job { idx: self.sent, input, skip: self.next_core - from, keep: end - self.next_core };
            self.last_idx = Some(job.idx);
            self.send(job, sink)?;
        } else if self.sent > 0 {
            // The signal ended exactly at a segment boundary: the previous one is the last.
            self.last_idx = Some(self.sent - 1);
        }
        self.buf = Vec::new();
        self.work_tx = None; // workers exit once the queue is drained
        while self.next_out < self.sent {
            let (idx, res) = self.result_rx.recv().map_err(|_| anyhow!("denoiser stopped unexpectedly"))?;
            self.ready.insert(idx, res?);
            self.collect(sink)?;
        }
        Ok(())
    }

    fn send(&mut self, job: Job, sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let tx = self.work_tx.clone().context("denoiser already finished")?;
        let mut job = job;
        // Do not block forever on a full queue: keep draining results while waiting.
        loop {
            match tx.try_send(job) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(j)) => {
                    job = j;
                    match self.result_rx.recv_timeout(std::time::Duration::from_millis(50)) {
                        Ok((idx, res)) => {
                            self.ready.insert(idx, res?);
                            self.collect(sink)?;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(anyhow!("denoiser stopped unexpectedly"));
                        }
                    }
                }
                Err(mpsc::TrySendError::Disconnected(_)) => return Err(anyhow!("denoiser stopped unexpectedly")),
            }
        }
        self.sent += 1;
        Ok(())
    }

    /// Emit finished segments in order, crossfading joins.
    fn collect(&mut self, sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        while let Ok((idx, res)) = self.result_rx.try_recv() {
            self.ready.insert(idx, res?);
        }
        while let Some(mut seg) = self.ready.remove(&self.next_out) {
            let last = self.last_idx == Some(self.next_out);
            if let Some(tail) = self.tail.take() {
                let n = tail.len().min(seg.len());
                for i in 0..n {
                    let w = (i as f32 + 0.5) / n as f32;
                    seg[i] = tail[i] * (1.0 - w) + seg[i] * w;
                }
            }
            let inv = 1.0 / self.in_scale;
            let core = if last { seg.len() } else { seg.len().saturating_sub(XFADE) };
            for v in &mut seg {
                *v *= inv;
            }
            sink(&seg[..core])?;
            self.emitted += core as u64;
            if !last {
                self.tail = Some(seg[core..].to_vec());
            }
            self.next_out += 1;
        }
        Ok(())
    }
}

impl Drop for DfEngine {
    fn drop(&mut self) {
        self.work_tx = None;
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn runtime(atten_db: f32) -> RuntimeParams {
    RuntimeParams::default_with_ch(1).with_atten_lim(atten_db)
}

/// Denoise one segment with a fresh model state; returns `keep` samples after `skip`.
fn run_segment(template: &DfTract, hop: usize, delay: usize, job: &Job, cancel: &Cancel) -> Result<Vec<f32>> {
    let mut df = template.clone();
    let mut out = Vec::with_capacity(job.input.len() + hop);
    let mut frame = vec![0f32; hop];
    let mut enh = vec![0f32; hop];
    for (k, chunk) in job.input.chunks(hop).enumerate() {
        if k % 100 == 0 && cancelled(cancel) {
            return Err(fsutil::cancelled_error());
        }
        frame[..chunk.len()].copy_from_slice(chunk);
        frame[chunk.len()..].fill(0.0);
        let noisy = ArrayView2::from_shape((1, hop), &frame[..])?;
        let e = ArrayViewMut2::from_shape((1, hop), &mut enh[..])?;
        df.process(noisy, e)?;
        out.extend_from_slice(&enh);
    }
    let start = (delay + job.skip).min(out.len());
    let mut kept: Vec<f32> = out[start..].iter().copied().take(job.keep).collect();
    kept.resize(job.keep, 0.0);
    Ok(kept)
}

