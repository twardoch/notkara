//! File-system helpers: temporary output files that only become visible on success, and a
//! chunked, cancellable copy.

use anyhow::{Context, Result, bail};
use notkara_core::{Cancel, Progress, cancelled};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Size of one read/write block when copying.
const COPY_BLOCK: usize = 1 << 20;

/// A hidden temporary file beside the final destination. It is deleted on drop unless
/// [`TempOut::commit`] renamed it into place, so a failed or cancelled job never leaves a
/// partial file under the destination name.
pub(crate) struct TempOut {
    path: PathBuf,
    dst: PathBuf,
    committed: bool,
}

impl TempOut {
    /// Reserve a temporary path beside `dst` (same directory, so the final rename is atomic).
    pub(crate) fn beside(dst: &Path) -> Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = match dst.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if !dir.is_dir() {
            bail!("destination folder {} does not exist", dir.display());
        }
        let name = dst
            .file_name()
            .with_context(|| format!("destination {} has no file name", dst.display()))?
            .to_string_lossy();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".{name}.{}-{n}.part", std::process::id()));
        Ok(Self { path, dst: dst.to_path_buf(), committed: false })
    }

    /// The temporary path to write to.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Create (truncate) the temporary file for writing.
    pub(crate) fn create(&self) -> Result<File> {
        File::create(&self.path)
            .with_context(|| format!("cannot create temporary file {}", self.path.display()))
    }

    /// Flush the temporary file to disk and rename it to the destination.
    pub(crate) fn commit(mut self) -> Result<()> {
        // fsync the content (the file may have been rewritten by a tag writer since).
        File::open(&self.path)
            .and_then(|f| f.sync_all())
            .with_context(|| format!("cannot sync {}", self.path.display()))?;
        fs::rename(&self.path, &self.dst).with_context(|| {
            format!("cannot move {} to {}", self.path.display(), self.dst.display())
        })?;
        self.committed = true;
        // Best effort: make the rename itself durable.
        if let Some(dir) = self.dst.parent().filter(|p| !p.as_os_str().is_empty())
            && let Ok(d) = File::open(dir)
        {
            let _ = d.sync_all();
        }
        Ok(())
    }
}

impl Drop for TempOut {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Error used when the user cancelled a job.
pub(crate) fn cancelled_error() -> anyhow::Error {
    anyhow::anyhow!("cancelled")
}

/// Fail early when `src` and `dst` name the same file (we must never overwrite a source).
pub(crate) fn ensure_distinct(src: &Path, dst: &Path) -> Result<()> {
    if src == dst {
        bail!("source and destination are the same file: {}", src.display());
    }
    if let (Ok(a), Ok(b)) = (fs::canonicalize(src), fs::canonicalize(dst))
        && a == b
    {
        bail!("source and destination are the same file: {}", src.display());
    }
    Ok(())
}

/// Copy `src` to `dst` byte for byte via a temporary file; keeps `src`'s modification time.
pub(crate) fn copy_file(src: &Path, dst: &Path, progress: Progress, cancel: &Cancel) -> Result<()> {
    ensure_distinct(src, dst)?;
    let mut input = File::open(src).with_context(|| format!("cannot open {}", src.display()))?;
    let meta = input.metadata().with_context(|| format!("cannot stat {}", src.display()))?;
    if !meta.is_file() {
        bail!("{} is not a regular file", src.display());
    }
    let total = meta.len();
    let tmp = TempOut::beside(dst)?;
    let mut out = tmp.create()?;
    let mut buf = vec![0u8; COPY_BLOCK];
    let mut done: u64 = 0;
    progress(0.0);
    loop {
        if cancelled(cancel) {
            return Err(cancelled_error());
        }
        let n = match input.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).with_context(|| format!("cannot read {}", src.display())),
        };
        out.write_all(&buf[..n])
            .with_context(|| format!("cannot write {}", tmp.path().display()))?;
        done += n as u64;
        if total > 0 {
            progress((done as f64 / total as f64).min(1.0) as f32);
        }
    }
    if done != total {
        log::warn!("{}: copied {done} bytes, expected {total}", src.display());
    }
    if let Ok(mtime) = meta.modified() {
        out.set_modified(mtime).with_context(|| {
            format!("cannot set modification time of {}", tmp.path().display())
        })?;
    }
    out.sync_all().with_context(|| format!("cannot sync {}", tmp.path().display()))?;
    drop(out);
    tmp.commit()?;
    progress(1.0);
    Ok(())
}
