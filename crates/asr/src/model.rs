//! Whisper model files in the standard Hugging Face hub cache.
//!
//! Layout (identical to Python `huggingface_hub`, which the `hf-hub` crate also writes):
//!
//! ```text
//! <cache>/models--ggerganov--whisper.cpp/
//!     blobs/<etag>                      the bytes
//!     snapshots/<commit>/<file>         symlink to the blob (a copy on Windows)
//!     refs/main                         the commit `main` pointed at
//! ```

use anyhow::{Context, Result, bail};
use notkara_core::{AsrModel, Cancel, Progress, cancelled};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The Hugging Face hub cache directory, resolved like `huggingface_hub` does:
/// `$HF_HUB_CACHE`, `$HUGGINGFACE_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`,
/// else `~/.cache/huggingface/hub` (on every OS, including macOS and Windows).
pub fn hub_cache_dir() -> PathBuf {
    resolve_hub_cache(|k| std::env::var(k).ok().filter(|v| !v.is_empty()), dirs::home_dir())
}

/// [`hub_cache_dir`] with the environment and home directory injected (for tests).
fn resolve_hub_cache(env: impl Fn(&str) -> Option<String>, home: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = env("HF_HUB_CACHE").or_else(|| env("HUGGINGFACE_HUB_CACHE")) {
        return PathBuf::from(dir);
    }
    if let Some(hf_home) = env("HF_HOME") {
        return PathBuf::from(hf_home).join("hub");
    }
    if let Some(xdg) = env("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("huggingface").join("hub");
    }
    home.unwrap_or_else(std::env::temp_dir).join(".cache").join("huggingface").join("hub")
}

/// `<cache>/models--<owner>--<name>`.
fn repo_dir(cache: &Path, repo: &str) -> PathBuf {
    cache.join(format!("models--{}", repo.replace('/', "--")))
}

/// Where the model lives in the standard Hugging Face hub cache (`HF_HUB_CACHE`, `HF_HOME`,
/// else `~/.cache/huggingface/hub`), if it is fully downloaded. Never touches the network.
pub fn cached_model(model: AsrModel) -> Option<PathBuf> {
    find_in_cache(&hub_cache_dir(), AsrModel::REPO, model.file_name())
}

/// Look up `file` of `repo` in `cache`: the snapshot `refs/main` points at first, then any
/// other snapshot that has it (newest first). Partial downloads never appear in `snapshots/`.
fn find_in_cache(cache: &Path, repo: &str, file: &str) -> Option<PathBuf> {
    let repo_dir = repo_dir(cache, repo);
    let snapshots = repo_dir.join("snapshots");
    if let Ok(commit) = std::fs::read_to_string(repo_dir.join("refs").join("main")) {
        let path = snapshots.join(commit.trim()).join(file);
        if is_complete(&path) {
            return Some(path);
        }
    }
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&snapshots)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path().join(file))
        .filter(|p| is_complete(p))
        .map(|p| (std::fs::metadata(&p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), p))
        .collect();
    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    candidates.into_iter().next().map(|(_, p)| p)
}

/// A regular, non-empty file (following the snapshot symlink to its blob).
fn is_complete(path: &Path) -> bool {
    std::fs::metadata(path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

/// Download progress shared between hf-hub's handler (any tokio task) and our poll loop.
#[derive(Default)]
struct DownloadState {
    done: AtomicU64,
    total: AtomicU64,
}

impl DownloadState {
    fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            return 0.0;
        }
        (self.done.load(Ordering::Relaxed) as f64 / total as f64).clamp(0.0, 0.999) as f32
    }
}

impl hf_hub::progress::ProgressHandler for DownloadState {
    fn on_progress(&self, event: &hf_hub::progress::ProgressEvent) {
        use hf_hub::progress::{DownloadEvent, ProgressEvent};
        let ProgressEvent::Download(event) = event else { return };
        match event {
            DownloadEvent::Start { total_bytes, .. } => {
                self.total.store(*total_bytes, Ordering::Relaxed);
            }
            // Per-file bytes are cumulative for that file; we download exactly one file.
            DownloadEvent::Progress { files } => {
                for f in files {
                    self.total.fetch_max(f.total_bytes, Ordering::Relaxed);
                    self.done.fetch_max(f.bytes_completed, Ordering::Relaxed);
                }
            }
            DownloadEvent::AggregateProgress { bytes_completed, total_bytes, .. } => {
                self.total.fetch_max(*total_bytes, Ordering::Relaxed);
                self.done.fetch_max(*bytes_completed, Ordering::Relaxed);
            }
            DownloadEvent::Complete => {}
        }
    }
}

/// Download the model into the hub cache if needed and return its path.
///
/// Reports the fraction of bytes downloaded. Honours `cancel` (checked ~10× a second): the
/// transfer is dropped, its `*.incomplete` blob deleted, and an error returned.
pub fn ensure_model(model: AsrModel, progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
    if let Some(path) = cached_model(model) {
        progress(1.0);
        return Ok(path);
    }
    if cancelled(cancel) {
        bail!("cancelled");
    }
    let cache = hub_cache_dir();
    let file = model.file_name();
    log::info!("downloading {}/{} into {}", AsrModel::REPO, file, cache.display());

    let client = hf_hub::HFClient::builder()
        .cache_dir(&cache)
        .build()
        .context("creating the Hugging Face client")?;
    let (owner, name) = hf_hub::split_id(AsrModel::REPO);
    let repo = client.model(owner, name);
    let state = Arc::new(DownloadState::default());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the download runtime")?;
    progress(0.0);
    let outcome = runtime.block_on(async {
        let download = repo
            .download_file()
            .filename(file)
            .progress(hf_hub::progress::Progress::from(Arc::clone(&state)))
            .send();
        tokio::pin!(download);
        let mut tick = tokio::time::interval(Duration::from_millis(100));
        let mut last = -1.0f32;
        loop {
            tokio::select! {
                result = &mut download => break Some(result),
                _ = tick.tick() => {
                    if cancelled(cancel) {
                        break None;
                    }
                    let f = state.fraction();
                    if f > last {
                        progress(f);
                        last = f;
                    }
                }
            }
        }
    });
    // Dropping the future above aborted any transfer; let background tasks wind down.
    runtime.shutdown_timeout(Duration::from_secs(2));

    match outcome {
        Some(result) => {
            let path = result.with_context(|| {
                format!("downloading {file} from huggingface.co/{} into {}", AsrModel::REPO, cache.display())
            })?;
            progress(1.0);
            Ok(path)
        }
        None => {
            remove_incomplete(&repo_dir(&cache, AsrModel::REPO));
            bail!("cancelled")
        }
    }
}

/// The snapshot directory of `repo` at the commit `revision` if every one of `files` (paths
/// relative to the repo root) is fully downloaded there. Never touches the network.
pub fn cached_snapshot(repo: &str, revision: &str, files: &[String]) -> Option<PathBuf> {
    snapshot_if_complete(&hub_cache_dir(), repo, revision, files)
}

fn snapshot_if_complete(cache: &Path, repo: &str, revision: &str, files: &[String]) -> Option<PathBuf> {
    let dir = repo_dir(cache, repo).join("snapshots").join(revision);
    files.iter().all(|f| is_complete(&dir.join(f))).then_some(dir)
}

/// Download `files` of `repo` at the commit `revision` into the standard hub cache (skipping
/// those already there) and return the snapshot directory `<cache>/models--…/snapshots/<revision>`.
///
/// `revision` should be a full commit hash, so the cached snapshot never changes under us.
/// Files are fetched one at a time: hf-hub's `snapshot_download` deadlocks on its blob locks
/// when a repo holds identical files under several paths (speakrs-models does). Reports the
/// byte fraction across all files (sizes from one `paths-info` request); honours `cancel`
/// like [`ensure_model`].
pub fn download_snapshot(repo: &str, revision: &str, files: &[String], progress: Progress, cancel: &Cancel) -> Result<PathBuf> {
    let cache = hub_cache_dir();
    let snapshot = repo_dir(&cache, repo).join("snapshots").join(revision);
    let missing: Vec<&String> = files.iter().filter(|f| !is_complete(&snapshot.join(f))).collect();
    if missing.is_empty() {
        progress(1.0);
        return Ok(snapshot);
    }
    if cancelled(cancel) {
        bail!("cancelled");
    }
    log::info!("downloading {} of {} files of {repo}@{revision} into {}", missing.len(), files.len(), cache.display());
    let client = hf_hub::HFClient::builder()
        .cache_dir(&cache)
        .build()
        .context("creating the Hugging Face client")?;
    let (owner, name) = hf_hub::split_id(repo);
    let handle = client.model(owner, name);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the download runtime")?;
    progress(0.0);

    // Sizes for byte-weighted progress; without them every file counts the same.
    let sizes: std::collections::HashMap<String, u64> = runtime
        .block_on(
            handle
                .get_paths_info()
                .paths(missing.iter().map(|f| f.to_string()).collect())
                .revision(revision.to_string())
                .send(),
        )
        .map(|entries| {
            entries
                .into_iter()
                .filter_map(|e| match e {
                    hf_hub::repository::RepoTreeEntry::File { path, size, .. } => Some((path, size)),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let weight = |f: &str| sizes.get(f).copied().filter(|&s| s > 0).unwrap_or(if sizes.is_empty() { 1 } else { 1024 });
    let total: u64 = missing.iter().map(|f| weight(f)).sum::<u64>().max(1);

    let mut done: u64 = 0;
    let mut last = -1.0f32;
    for file in missing {
        let state = Arc::new(DownloadState::default());
        let outcome = runtime.block_on(async {
            let download = handle
                .download_file()
                .filename(file.as_str())
                .revision(revision.to_string())
                .progress(hf_hub::progress::Progress::from(Arc::clone(&state)))
                .send();
            tokio::pin!(download);
            let mut tick = tokio::time::interval(Duration::from_millis(100));
            loop {
                tokio::select! {
                    result = &mut download => break Some(result),
                    _ = tick.tick() => {
                        if cancelled(cancel) {
                            break None;
                        }
                        let f = ((done as f64 + state.fraction() as f64 * weight(file) as f64) / total as f64).min(0.999) as f32;
                        if f > last {
                            progress(f);
                            last = f;
                        }
                    }
                }
            }
        });
        match outcome {
            Some(result) => {
                result.with_context(|| format!("downloading {file} from huggingface.co/{repo}@{revision} into {}", cache.display()))?;
            }
            None => {
                runtime.shutdown_timeout(Duration::from_secs(2));
                remove_incomplete(&repo_dir(&cache, repo));
                bail!("cancelled");
            }
        }
        done += weight(file);
    }
    runtime.shutdown_timeout(Duration::from_secs(2));
    let Some(dir) = snapshot_if_complete(&cache, repo, revision, files) else {
        let missing: Vec<&str> = files.iter().filter(|f| !is_complete(&snapshot.join(f))).map(String::as_str).take(5).collect();
        bail!("huggingface.co/{repo}@{revision} is missing {}", missing.join(", "));
    };
    progress(1.0);
    Ok(dir)
}

/// Delete partial blobs (`blobs/*.incomplete`) left by an aborted download.
fn remove_incomplete(repo_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(repo_dir.join("blobs")) else { return };
    for path in entries.filter_map(|e| e.ok()).map(|e| e.path()) {
        if path.extension().is_some_and(|x| x == "incomplete") {
            match std::fs::remove_file(&path) {
                Ok(()) => log::info!("removed partial download {}", path.display()),
                Err(e) => log::warn!("could not remove partial download {}: {e}", path.display()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn cache_dir_precedence() {
        let home = Some(PathBuf::from("/home/u"));
        assert_eq!(resolve_hub_cache(env(&[]), home.clone()), PathBuf::from("/home/u/.cache/huggingface/hub"));
        assert_eq!(resolve_hub_cache(env(&[("XDG_CACHE_HOME", "/x")]), home.clone()), PathBuf::from("/x/huggingface/hub"));
        assert_eq!(
            resolve_hub_cache(env(&[("XDG_CACHE_HOME", "/x"), ("HF_HOME", "/h")]), home.clone()),
            PathBuf::from("/h/hub")
        );
        assert_eq!(
            resolve_hub_cache(env(&[("HF_HOME", "/h"), ("HUGGINGFACE_HUB_CACHE", "/old")]), home.clone()),
            PathBuf::from("/old")
        );
        assert_eq!(
            resolve_hub_cache(env(&[("HF_HOME", "/h"), ("HUGGINGFACE_HUB_CACHE", "/old"), ("HF_HUB_CACHE", "/c")]), home),
            PathBuf::from("/c")
        );
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("notkara-asr-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn finds_snapshot_via_refs_main() {
        let cache = scratch("refs");
        let repo = repo_dir(&cache, "ggerganov/whisper.cpp");
        assert!(repo.ends_with("models--ggerganov--whisper.cpp"));
        assert_eq!(find_in_cache(&cache, "ggerganov/whisper.cpp", "m.bin"), None);

        let snap = repo.join("snapshots").join("abc123");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "abc123").unwrap();
        // An empty file counts as incomplete.
        std::fs::write(snap.join("m.bin"), b"").unwrap();
        assert_eq!(find_in_cache(&cache, "ggerganov/whisper.cpp", "m.bin"), None);
        std::fs::write(snap.join("m.bin"), b"ggml").unwrap();
        assert_eq!(find_in_cache(&cache, "ggerganov/whisper.cpp", "m.bin"), Some(snap.join("m.bin")));

        // Falls back to another snapshot when refs/main points elsewhere.
        std::fs::write(repo.join("refs/main"), "def456\n").unwrap();
        assert_eq!(find_in_cache(&cache, "ggerganov/whisper.cpp", "m.bin"), Some(snap.join("m.bin")));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn snapshot_complete_only_with_every_file() {
        let cache = scratch("snapshot");
        let files = vec!["a.bin".to_string(), "b.mlmodelc/model.mil".to_string()];
        assert_eq!(snapshot_if_complete(&cache, "o/r", "rev1", &files), None);
        let snap = repo_dir(&cache, "o/r").join("snapshots").join("rev1");
        std::fs::create_dir_all(snap.join("b.mlmodelc")).unwrap();
        std::fs::write(snap.join("a.bin"), b"x").unwrap();
        assert_eq!(snapshot_if_complete(&cache, "o/r", "rev1", &files), None);
        std::fs::write(snap.join("b.mlmodelc/model.mil"), b"x").unwrap();
        assert_eq!(snapshot_if_complete(&cache, "o/r", "rev1", &files), Some(snap));
        assert_eq!(snapshot_if_complete(&cache, "o/r", "rev2", &files), None);
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn removes_only_incomplete_blobs() {
        let repo = scratch("incomplete");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("etag1.incomplete"), b"x").unwrap();
        std::fs::write(blobs.join("etag2"), b"x").unwrap();
        remove_incomplete(&repo);
        assert!(!blobs.join("etag1.incomplete").exists());
        assert!(blobs.join("etag2").exists());
        let _ = std::fs::remove_dir_all(&repo);
    }
}
