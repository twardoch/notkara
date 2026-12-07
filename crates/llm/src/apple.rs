//! Apple Foundation Models backend (macOS only), through the Swift bridge in
//! `swift/AppleFM.swift` that `build.rs` compiles into a static library.

use crate::{Backend, ContextExceeded, Decoding};
use anyhow::{Result, anyhow, bail};
use notkara_core::Cancel;
use std::ffi::{CStr, CString, c_char};
use std::sync::OnceLock;

unsafe extern "C" {
    fn nk_fm_availability() -> i32;
    fn nk_fm_context_size() -> i64;
    fn nk_fm_supports_language(code: *const c_char) -> i32;
    fn nk_fm_token_count(text: *const c_char) -> i64;
    fn nk_fm_generate(
        instructions: *const c_char,
        prompt: *const c_char,
        temperature: f64,
        max_tokens: i64,
        cancel: *const u8,
        status: *mut i32,
    ) -> *mut c_char;
    fn nk_fm_free(ptr: *mut c_char);
}

/// Why the model cannot be used, or `None` when it can.
pub fn unavailable_reason() -> Option<&'static str> {
    match unsafe { nk_fm_availability() } {
        0 => None,
        1 => Some("this Mac does not support Apple Intelligence"),
        2 => Some("Apple Intelligence is turned off in System Settings"),
        3 => Some("the Apple Intelligence model is still downloading"),
        4 => Some("Apple Foundation Models are unavailable"),
        _ => Some("Apple Foundation Models need macOS 26 or newer"),
    }
}

/// Whether the model supports `language` (ISO 639-1). Unknown counts as supported.
pub fn supports_language(language: &str) -> bool {
    let code = language.split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
    if code.is_empty() {
        return true;
    }
    let Ok(c) = CString::new(code) else { return true };
    unsafe { nk_fm_supports_language(c.as_ptr()) != 0 }
}

/// [`Backend`] over the on-device system model.
pub struct AppleFm;

impl Backend for AppleFm {
    fn context_tokens(&self) -> usize {
        static SIZE: OnceLock<usize> = OnceLock::new();
        *SIZE.get_or_init(|| match unsafe { nk_fm_context_size() } {
            n if n > 0 => n as usize,
            _ => 4096,
        })
    }

    /// Chunking measures characters / 4: the system tokenizer is an async call per measurement
    /// (text-splitter measures many times) and missing before macOS 26.4.
    fn chunk_size(&self, text: &str) -> usize {
        text.chars().count().div_ceil(4)
    }

    fn count_tokens(&self, text: &str) -> usize {
        let n = CString::new(text).map(|c| unsafe { nk_fm_token_count(c.as_ptr()) }).unwrap_or(-1);
        // Systems before 26.4 cannot count; estimate conservatively (Polish ≈ 3 chars/token).
        if n >= 0 { n as usize } else { text.chars().count().div_ceil(3) }
    }

    fn generate(
        &mut self,
        system: &str,
        user: &str,
        max_tokens: usize,
        _decoding: Decoding,
        cancel: &Cancel,
        progress: &mut dyn FnMut(f32),
    ) -> Result<String> {
        let instructions = CString::new(system.replace('\0', ""))?;
        let prompt = CString::new(user.replace('\0', ""))?;
        let mut status = 0i32;
        // Always greedy (deterministic; as faithful as temperature 0.3 in tests). A negative
        // temperature tells the bridge to use greedy sampling.
        // The flag is read (racily but harmlessly, one byte) by the Swift side while it waits.
        let cancel_ptr = cancel.as_ptr() as *const u8;
        let ptr = unsafe {
            nk_fm_generate(instructions.as_ptr(), prompt.as_ptr(), -1.0, max_tokens as i64, cancel_ptr, &mut status)
        };
        if ptr.is_null() {
            bail!("Apple Foundation Models returned nothing");
        }
        let text = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        unsafe { nk_fm_free(ptr) };
        progress(1.0);
        match status {
            0 => Ok(text),
            2 => bail!("cancelled"),
            3 => Err(anyhow::Error::new(ContextExceeded).context(text)),
            4 => Err(anyhow!("Apple Foundation Models do not support this language: {text}")),
            5 => Err(anyhow!("Apple Foundation Models refused the text (guardrails): {text}")),
            6 => Err(anyhow!("Apple Foundation Models are unavailable: {text}")),
            _ => Err(anyhow!("Apple Foundation Models failed: {text}")),
        }
    }
}
