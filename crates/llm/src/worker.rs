//! Out-of-process GGUF prettifying.
//!
//! llama.cpp and whisper.cpp each bundle their own (different) ggml; linked into one binary
//! their symbols clash. So the app runs llama.cpp in a separate `notkara-llm-worker`
//! process (this crate with the `llama` feature) and talks to it over a tiny JSON protocol:
//!
//! * stdin: one [`Request`] as JSON (then EOF);
//! * stdout: JSON lines, `{"progress":0.42}` … then `{"ok":{"title":…,"markdown":…}}` or
//!   `{"error":"…"}`;
//! * stderr: logs.
//!
//! Cancelling kills the worker.

use crate::Prettified;
use anyhow::{Context, Result, anyhow, bail};
use notkara_core::{Cancel, GgufModel, cancelled};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

/// Environment variable naming the worker executable explicitly.
pub const WORKER_ENV: &str = "NOTKARA_LLM_WORKER";
/// File name of the worker executable (without `.exe`).
pub const WORKER_NAME: &str = "notkara-llm-worker";

/// What the worker should do. Give `path` (a GGUF file) or `model` (looked up in, or downloaded
/// into, the hub cache).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<GgufModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    pub transcript: String,
    pub language: String,
}

/// One line of worker output.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Message {
    Progress(f32),
    Ok { title: String, markdown: String },
    Error(String),
}

/// Locates the worker: `$NOTKARA_LLM_WORKER`, next to the current executable (or a few
/// levels up, for test binaries), else on `PATH`.
pub fn worker_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(WORKER_ENV).map(PathBuf::from) {
        return p.is_file().then_some(p);
    }
    let file = format!("{WORKER_NAME}{}", std::env::consts::EXE_SUFFIX);
    // Resolve symlinks (e.g. `~/.local/bin/notkara-cli` → the app bundle) so the worker next to
    // the real binary is found.
    if let Ok(exe) = std::env::current_exe().and_then(|e| e.canonicalize()) {
        // Next to the app first; test binaries live deeper (`target/debug/deps/…` or, with
        // Cargo's build-dir layout, `target/debug/build/<pkg>/<hash>/out/…`), so look a few
        // levels up as well.
        if let Some(p) = exe.ancestors().skip(1).take(5).map(|d| d.join(&file)).find(|p| p.is_file()) {
            return Some(p);
        }
    }
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(&file)).find(|p| p.is_file())
}

/// Runs a request in the worker process, streaming its progress and honouring `cancel`.
pub fn run_in_worker(request: &Request, progress: &mut dyn FnMut(f32), cancel: &Cancel) -> Result<Prettified> {
    let exe = worker_path().ok_or_else(|| {
        anyhow!("the GGUF helper `{WORKER_NAME}` was not found next to the app, on PATH or in ${WORKER_ENV}")
    })?;
    let mut child = Command::new(&exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("starting {}", exe.display()))?;

    {
        let mut stdin = child.stdin.take().context("worker stdin")?;
        serde_json::to_writer(&mut stdin, request).context("sending the request to the worker")?;
        stdin.write_all(b"\n")?;
    } // dropping stdin sends EOF

    let stdout = child.stdout.take().context("worker stdout")?;
    let (tx, rx) = mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });

    let mut outcome: Option<Result<Prettified>> = None;
    loop {
        if cancelled(cancel) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("cancelled");
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => match serde_json::from_str::<Message>(&line) {
                Ok(Message::Progress(f)) => progress(f),
                Ok(Message::Ok { title, markdown }) => outcome = Some(Ok(Prettified { title, markdown })),
                Ok(Message::Error(e)) => outcome = Some(Err(anyhow!("{e}"))),
                Err(_) => log::debug!("worker: {line}"),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait().context("waiting for the worker")?;
    let _ = reader.join();
    match outcome {
        Some(r) => r,
        None => bail!("the GGUF helper exited without a result ({status})"),
    }
}

/// The worker side: reads one [`Request`] from stdin, prettifies in this process (requires the
/// `llama` feature), writes [`Message`] lines to stdout. Returns the process exit code.
#[cfg(feature = "llama")]
pub fn serve_stdio() -> i32 {
    let stdout = std::sync::Mutex::new(std::io::stdout());
    let send = |m: &Message| {
        if let Ok(mut out) = stdout.lock() {
            let _ = serde_json::to_writer(&mut *out, m);
            let _ = out.write_all(b"\n");
            let _ = out.flush();
        }
    };
    let result = (|| -> Result<Prettified> {
        let mut input = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).context("reading the request")?;
        let req: Request = serde_json::from_str(&input).context("parsing the request")?;
        let cancel: Cancel = Default::default(); // the parent kills us to cancel
        let mut last = -1.0f32;
        let mut progress = |f: f32| {
            if f - last >= 0.005 || f >= 1.0 {
                last = f;
                send(&Message::Progress(f));
            }
        };
        match (req.path, req.model) {
            (Some(path), _) => crate::prettify_gguf_file(&path, &req.transcript, &req.language, &mut progress, &cancel),
            (None, Some(model)) => crate::prettify(
                notkara_core::LlmChoice::Gguf(model),
                &req.transcript,
                &req.language,
                &mut progress,
                &cancel,
            ),
            (None, None) => bail!("the request names neither a model nor a path"),
        }
    })();
    let code = match result {
        Ok(p) => {
            send(&Message::Ok { title: p.title, markdown: p.markdown });
            0
        }
        Err(e) => {
            log::error!("{e:#}");
            send(&Message::Error(format!("{e:#}")));
            1
        }
    };
    crate::release_models();
    code
}

/// Ends the worker without running C++ static destructors (ggml's Metal device teardown can
/// abort at exit); call after [`serve_stdio`] once its output is flushed.
#[cfg(feature = "llama")]
pub fn exit_now(code: i32) -> ! {
    unsafe extern "C" {
        fn _exit(code: std::ffi::c_int) -> !;
    }
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe { _exit(code) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_round_trip() {
        let r = Request { model: Some(GgufModel::Qwen3_4B), path: None, transcript: "x".into(), language: "pl".into() };
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains("\"model\""), "{s}");
        let back: Request = serde_json::from_str(&s).unwrap();
        assert_eq!(back.model, Some(GgufModel::Qwen3_4B));

        assert_eq!(serde_json::to_string(&Message::Progress(0.5)).unwrap(), r#"{"progress":0.5}"#);
        assert_eq!(serde_json::to_string(&Message::Error("e".into())).unwrap(), r#"{"error":"e"}"#);
        let ok: Message = serde_json::from_str(r##"{"ok":{"title":"T","markdown":"# T\n"}}"##).unwrap();
        assert!(matches!(ok, Message::Ok { ref title, .. } if title == "T"));
    }
}
