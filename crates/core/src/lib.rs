//! Notkara core: the types every other crate shares, the user's settings, file naming,
//! the `notkara.json` table of contents and recorder volume detection.
//!
//! CONTRACT: the public items in this crate (and in `config`, `naming`, `toc`, `volumes`)
//! are relied on by the other crates. Add freely; do not rename or change signatures without
//! updating `docs/PLAN.md` and every caller.

pub mod config;
pub mod naming;
pub mod toc;
pub mod volumes;

pub use config::*;
pub use toc::{Entry, EntryFiles, SourceRef, StepStatus, Toc};
pub use volumes::{Volume, VolumeEvent, VolumeWatcher};

/// Progress callback: a fraction in `0.0..=1.0`.
pub type Progress<'a> = &'a mut dyn FnMut(f32);

/// Shared cancellation flag, checked between chunks of long work.
pub type Cancel = std::sync::Arc<std::sync::atomic::AtomicBool>;

/// True when `cancel` has been raised.
pub fn cancelled(cancel: &Cancel) -> bool {
    cancel.load(std::sync::atomic::Ordering::Relaxed)
}
