//! GGUF models in the standard Hugging Face hub cache.
//!
//! Layout (shared with `huggingface_hub` and every other HF client):
//! `<cache>/models--<org>--<name>/{blobs/<etag>, snapshots/<rev>/<file> -> blob, refs/main}`,
//! where `<cache>` is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`
//! (resolved by [`hf_hub::resolve_cache_dir`]). Downloads go through the `hf-hub` crate, which
//! writes exactly that layout (and handles Xet-backed files).

use anyhow::{Context, Result, anyhow, bail};
use notkara_core::{Cancel, GgufModel, cancelled};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The hub cache directory (never touches the network).
pub fn cache_dir() -> PathBuf {
    hf_hub::resolve_cache_dir()
}

/// `models--org--name` folder of a repo inside `cache`.
fn repo_dir(cache: &Path, repo: &str) -> PathBuf {
    cache.join(format!("models--{}", repo.replace('/', "--")))
}

/// Looks the file up in the cache: the snapshot `refs/main` points to first, then any other
/// snapshot that has it (newest first). Only complete files count (a symlink to an existing,
/// non-empty blob). Never touches the network.
pub fn cached_in(cache: &Path, repo: &str, file: &str) -> Option<PathBuf> {
    let dir = repo_dir(cache, repo);
    let usable = |p: &Path| std::fs::metadata(p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false);

    if let Ok(rev) = std::fs::read_to_string(dir.join("refs").join("main")) {
        let p = dir.join("snapshots").join(rev.trim()).join(file);
        if usable(&p) {
            return Some(p);
        }
    }
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir.join("snapshots"))
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path().join(file))
        .filter(|p| usable(p))
        .map(|p| (std::fs::symlink_metadata(&p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), p))
        .collect();
    candidates.sort();
    candidates.pop().map(|(_, p)| p)
}

/// Path of a fully downloaded model in the standard cache.
pub fn cached_model(model: GgufModel) -> Option<PathBuf> {
    cached_in(&cache_dir(), model.repo(), model.file_name())
}

/// Byte counters shared with the `hf-hub` progress handler (which must be `Send + Sync`).
#[derive(Default)]
struct Bytes {
    done: AtomicU64,
    total: AtomicU64,
}

struct Handler {
    file: String,
    bytes: Arc<Bytes>,
}

impl hf_hub::progress::ProgressHandler for Handler {
    fn on_progress(&self, event: &hf_hub::progress::ProgressEvent) {
        use hf_hub::progress::{DownloadEvent, ProgressEvent};
        let ProgressEvent::Download(event) = event else { return };
        match event {
            DownloadEvent::Start { total_bytes, .. } => self.bytes.total.store(*total_bytes, Ordering::Relaxed),
            DownloadEvent::Progress { files } => {
                for f in files.iter().filter(|f| f.filename == self.file) {
                    self.bytes.done.store(f.bytes_completed, Ordering::Relaxed);
                    if f.total_bytes > 0 {
                        self.bytes.total.store(f.total_bytes, Ordering::Relaxed);
                    }
                }
            }
            DownloadEvent::AggregateProgress { bytes_completed, total_bytes, .. } => {
                self.bytes.done.store(*bytes_completed, Ordering::Relaxed);
                if *total_bytes > 0 {
                    self.bytes.total.store(*total_bytes, Ordering::Relaxed);
                }
            }
            DownloadEvent::Complete => {
                let t = self.bytes.total.load(Ordering::Relaxed);
                self.bytes.done.store(t, Ordering::Relaxed);
            }
        }
    }
}

/// Downloads `file` of `repo` into the standard cache (unless it is already there) and returns
/// its snapshot path. `progress` gets the byte fraction; raising `cancel` aborts the transfer
/// (the partial file stays as `*.incomplete` and is resumed or replaced next time).
pub fn ensure(repo: &str, file: &str, progress: &mut dyn FnMut(f32), cancel: &Cancel) -> Result<PathBuf> {
    let cache = cache_dir();
    if let Some(p) = cached_in(&cache, repo, file) {
        progress(1.0);
        return Ok(p);
    }
    let (owner, name) = repo.split_once('/').ok_or_else(|| anyhow!("invalid repo id {repo}"))?;
    log::info!("downloading {repo}/{file} into {}", cache.display());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("starting the download runtime")?;
    let bytes = Arc::new(Bytes::default());
    let handler = Handler { file: file.to_string(), bytes: bytes.clone() };

    let result: Result<PathBuf> = rt.block_on(async {
        let client = hf_hub::HFClient::new().context("creating the Hugging Face client")?;
        let repo_handle = client.model(owner, name);
        let download = repo_handle
            .download_file()
            .filename(file)
            .progress(hf_hub::progress::Progress::new(handler))
            .send();
        tokio::pin!(download);
        loop {
            tokio::select! {
                r = &mut download => {
                    return r.with_context(|| format!("downloading {file} from {repo}"));
                }
                _ = tokio::time::sleep(Duration::from_millis(150)) => {
                    let total = bytes.total.load(Ordering::Relaxed);
                    if total > 0 {
                        progress((bytes.done.load(Ordering::Relaxed) as f64 / total as f64).min(1.0) as f32);
                    }
                    if cancelled(cancel) {
                        bail!("download of {file} cancelled");
                    }
                }
            }
        }
    });
    // Dropping the runtime stops any transfer tasks still running after a cancel.
    rt.shutdown_timeout(Duration::from_secs(2));
    let path = result?;
    progress(1.0);
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_file_through_refs_main_and_other_snapshots() {
        let tmp = std::env::temp_dir().join(format!("nk-llm-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dir = tmp.join("models--org--repo");
        std::fs::create_dir_all(dir.join("snapshots/abc")).unwrap();
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        assert_eq!(cached_in(&tmp, "org/repo", "m.gguf"), None);

        // A snapshot not referenced by refs/main still counts.
        std::fs::write(dir.join("snapshots/abc/m.gguf"), b"gguf").unwrap();
        assert_eq!(cached_in(&tmp, "org/repo", "m.gguf"), Some(dir.join("snapshots/abc/m.gguf")));

        // refs/main wins.
        std::fs::create_dir_all(dir.join("snapshots/def")).unwrap();
        std::fs::write(dir.join("snapshots/def/m.gguf"), b"gguf2").unwrap();
        std::fs::write(dir.join("refs/main"), "def\n").unwrap();
        assert_eq!(cached_in(&tmp, "org/repo", "m.gguf"), Some(dir.join("snapshots/def/m.gguf")));

        // Empty files are incomplete.
        std::fs::write(dir.join("snapshots/def/e.gguf"), b"").unwrap();
        assert_eq!(cached_in(&tmp, "org/repo", "e.gguf"), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
