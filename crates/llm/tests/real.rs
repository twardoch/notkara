//! Real runs against the models (ignored by default: they download GB-sized files and take a
//! while).
//!
//! * In-process llama.cpp: `cargo test -p notkara-llm --features llama --test real -- --ignored --nocapture`
//! * Through the worker process (default features): `cargo build -p notkara-llm-worker &&
//!   cargo test -p notkara-llm --test real -- --ignored --nocapture worker`
//! * Apple Foundation Models: either way, test `apple_foundation`.

use notkara_core::{Cancel, GgufModel, LlmChoice};
use notkara_llm::{available, cached_model, prettify, unavailable_reason};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const PL: &str = include_str!("fixtures/meeting_pl.txt");
const EN: &str = include_str!("fixtures/note_en.txt");

fn run(choice: LlmChoice) {
    let _ = env_logger::builder().is_test(true).try_init();
    if !available(choice) {
        panic!("{} unavailable: {:?}", choice.label(), unavailable_reason(choice));
    }
    let cancel: Cancel = Arc::new(AtomicBool::new(false));
    if let LlmChoice::Gguf(m) = choice {
        println!("cached: {:?}", cached_model(m));
    }
    for (lang, text) in [("pl", PL), ("en", EN)] {
        let started = Instant::now();
        let mut last = -1.0f32;
        let p = prettify(choice, text, lang, &mut |f| {
            if f - last >= 0.1 || f >= 1.0 {
                last = f;
                eprint!(" {:.0}%", f * 100.0);
            }
        }, &cancel)
        .unwrap_or_else(|e| panic!("{}: {e:#}", choice.label()));
        eprintln!();
        println!("===== {} [{lang}] {:.1?} =====\nTITLE: {}\n{}", choice.label(), started.elapsed(), p.title, p.markdown);
        assert!(p.markdown.starts_with(&format!("# {}\n", p.title)));
        assert!(!p.title.is_empty() && p.title.split_whitespace().count() <= 4);
        assert!(!p.markdown.contains("<think>") && !p.markdown.contains("```"));
    }
}

#[cfg(feature = "llama")]
#[test]
#[ignore]
fn gguf_lfm3() {
    run(LlmChoice::Gguf(GgufModel::Lfm3_1_7B));
}

#[cfg(feature = "llama")]
#[test]
#[ignore]
fn gguf_qwen3() {
    run(LlmChoice::Gguf(GgufModel::Qwen3_4B));
}

#[cfg(feature = "llama")]
#[test]
#[ignore]
fn gguf_nemotron() {
    run(LlmChoice::Gguf(GgufModel::NemotronBoltE2B));
}

#[test]
#[ignore]
fn apple_foundation() {
    run(LlmChoice::AppleFoundation);
}

/// GGUF through the `notkara-llm-worker` process (build it first).
#[cfg(not(feature = "llama"))]
#[test]
#[ignore]
fn worker_lfm3() {
    assert!(notkara_llm::worker::worker_path().is_some(), "build notkara-llm-worker first");
    run(LlmChoice::Gguf(GgufModel::Lfm3_1_7B));
}

/// Cancelling kills the worker promptly.
#[cfg(not(feature = "llama"))]
#[test]
#[ignore]
fn worker_cancel() {
    let cancel: Cancel = Arc::new(AtomicBool::new(false));
    let c = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(3));
        c.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    let started = Instant::now();
    let r = prettify(LlmChoice::Gguf(GgufModel::Lfm3_1_7B), PL, "pl", &mut |_| {}, &cancel);
    assert!(r.is_err());
    assert!(started.elapsed().as_secs() < 8, "took {:?}", started.elapsed());
}

/// A transcript longer than Apple's context window: exercises chunking on a real model.
#[test]
#[ignore]
fn apple_foundation_long() {
    let _ = env_logger::builder().is_test(true).try_init();
    let choice = LlmChoice::AppleFoundation;
    assert!(available(choice), "{:?}", unavailable_reason(choice));
    let long = [PL; 6].join("\n\n");
    let cancel: Cancel = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    let p = prettify(choice, &long, "pl", &mut |_| {}, &cancel).expect("prettify");
    println!("===== Apple long {:.1?} =====\n{}", started.elapsed(), p.markdown);
    assert!(p.markdown.starts_with(&format!("# {}\n", p.title)));
}
