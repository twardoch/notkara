//! Notkara, headless: process a recorder or a file, re-run steps, make notes, check the journal,
//! watch for recorders, list and download models. Settings come from the app's config.toml; the flags override them for
//! one run only (nothing is saved).

use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, Parser, Subcommand};
use notkara_core::{
    AsrModel, AudioFormat, Config, ConfigStore, Entry, GgufModel, LlmChoice, Orientation, Paper, StepStatus, Theme, Toc, Volume,
};
use notkara_engine::{Command, Engine, Event, Stage};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, RwLock};

#[derive(Parser)]
#[command(name = "notkara-cli", version, about = "Notkara: turn an audio recorder into a daily journal", long_about = None)]
struct Cli {
    #[command(flatten)]
    overrides: Overrides,
    #[command(subcommand)]
    command: Cmd,
}

/// Overrides of the settings for this run only.
#[derive(Args)]
struct Overrides {
    /// Data folder for this run (not saved).
    #[arg(long, global = true, value_name = "DIR")]
    data_dir: Option<PathBuf>,
    /// Do not copy the audio.
    #[arg(long, global = true, conflicts_with_all = ["clean", "original"])]
    no_audio: bool,
    /// Import the audio as an MP3 of the cleaned-up sound (the default).
    #[arg(long, global = true, alias = "mp3", conflicts_with = "original")]
    clean: bool,
    /// Import the recorder's file as it is.
    #[arg(long, global = true)]
    original: bool,
    /// Delete each recording from the recorder once it is imported, verified and every step is
    /// done (never with --no-audio).
    #[arg(long, global = true, conflicts_with = "no_audio")]
    remove_from_recorder: bool,
    /// Do not transcribe (also no notes).
    #[arg(long, global = true)]
    no_transcript: bool,
    /// Transcribe the audio as recorded (no denoising or loudness normalization).
    #[arg(long, global = true)]
    no_clean_audio: bool,
    /// Do not tell speakers apart.
    #[arg(long, global = true)]
    no_speakers: bool,
    /// Do not prettify the transcript.
    #[arg(long, global = true)]
    no_prettify: bool,
    /// Do not typeset PDF notes.
    #[arg(long, global = true)]
    no_pdf: bool,
    /// Prettify with: apple, lfm3-1.7b, qwen3-4b, nemotron-bolt-e2b.
    #[arg(long, global = true, value_name = "ID")]
    llm: Option<String>,
    /// Transcribe with: small, large-v3-turbo, large-v3.
    #[arg(long, global = true, value_name = "ID")]
    asr: Option<String>,
    /// Language of the recordings (ISO 639-1, e.g. pl); default: detect.
    #[arg(long, global = true, value_name = "CODE")]
    language: Option<String>,
    /// Notes theme: renaissance, textbook, modern.
    #[arg(long, global = true)]
    theme: Option<String>,
    /// Paper: a4, a5, letter, legal.
    #[arg(long, global = true)]
    paper: Option<String>,
    /// Landscape pages.
    #[arg(long, global = true)]
    landscape: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// List mounted volumes; configured recorders are marked.
    Volumes,
    /// Process the new recordings on a volume (name or mount path).
    Process { volume: String },
    /// Process one audio file.
    File {
        path: PathBuf,
        /// Source name used in file names (default: the volume the file is on, else FILE).
        #[arg(long, value_name = "NAME")]
        volume: Option<String>,
    },
    /// Re-run the failed or newly enabled steps of an entry.
    Redo { entry_id: String },
    /// Make the notes and PDF of an entry now (transcribes first if needed), even if
    /// prettify or PDF are off.
    Notes { entry_id: String },
    /// Check the data folder against notkara.json: re-create missing files, prune entries with
    /// nothing left, adopt unknown audio in daily folders.
    Check {
        /// Only report what would be done.
        #[arg(long)]
        dry_run: bool,
    },
    /// Wait for recorders and process them per the settings (Ctrl-C to stop).
    Watch,
    /// Show the settings file and the effective settings.
    Config {
        /// Print JSON instead of TOML.
        #[arg(long)]
        json: bool,
    },
    /// List the entries of the journal.
    Toc,
    /// List transcription and prettifying models.
    Models,
    /// Download a model: asr:small|large-v3-turbo|large-v3, llm:lfm3-1.7b|qwen3-4b|nemotron-bolt-e2b.
    Download { model: String },
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    let store = ConfigStore::load();
    let settings_path = store.path().map(Path::to_path_buf);
    let mut config = store.config().clone();
    apply(&cli.overrides, &mut config)?;
    match cli.command {
        Cmd::Volumes => volumes(&config),
        Cmd::Process { volume } => {
            let v = find_volume(&volume)?;
            run_job(config, Command::Process(v))
        }
        Cmd::File { path, volume } => {
            let path = std::path::absolute(&path).with_context(|| format!("bad path {}", path.display()))?;
            if !path.is_file() {
                bail!("{} is not a file", path.display());
            }
            let volume_name = volume.unwrap_or_else(|| {
                notkara_core::volumes::list_volumes()
                    .into_iter()
                    .find(|v| path.starts_with(&v.path))
                    .map(|v| v.name)
                    .unwrap_or_else(|| "FILE".into())
            });
            run_job(config, Command::ProcessFile { path, volume_name })
        }
        Cmd::Redo { entry_id } => run_job(config, Command::Redo { entry_id }),
        Cmd::Notes { entry_id } => run_job(config, Command::MakeNotes { entry_id }),
        Cmd::Check { dry_run } => check(config, dry_run),
        Cmd::Watch => watch(config),
        Cmd::Config { json } => {
            match &settings_path {
                Some(p) => println!("# settings file: {}", p.display()),
                None => println!("# settings are in memory only"),
            }
            println!("# data folder: {}", config.data_dir().display());
            if json {
                println!("{}", serde_json::to_string_pretty(&config)?);
            } else {
                print!("{}", toml::to_string_pretty(&config)?);
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Toc => toc(&config),
        Cmd::Models => models(),
        Cmd::Download { model } => download(&model),
    }
}

/// Parse a kebab-case id of a serde enum from the core settings (`large-v3-turbo`, `a4`, …).
fn parse_id<T: serde::de::DeserializeOwned>(what: &str, id: &str) -> Result<T> {
    serde_json::from_value(serde_json::Value::String(id.trim().to_lowercase())).map_err(|_| anyhow!("unknown {what} `{id}`"))
}

fn parse_llm(id: &str) -> Result<LlmChoice> {
    match id.trim().to_lowercase().as_str() {
        "apple" | "apple-foundation" | "afm" => Ok(LlmChoice::AppleFoundation),
        other => parse_id::<GgufModel>("LLM (apple, lfm3-1.7b, qwen3-4b, nemotron-bolt-e2b)", other).map(LlmChoice::Gguf),
    }
}

fn llm_id(m: GgufModel) -> String {
    serde_json::to_value(m).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn asr_id(m: AsrModel) -> String {
    serde_json::to_value(m).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn apply(o: &Overrides, c: &mut Config) -> Result<()> {
    if let Some(d) = &o.data_dir {
        c.data_dir = Some(std::path::absolute(d)?);
    }
    if o.no_audio {
        c.audio.enabled = false;
    }
    if o.clean {
        c.audio.enabled = true;
        c.audio.format = AudioFormat::Clean;
    }
    if o.original {
        c.audio.enabled = true;
        c.audio.format = AudioFormat::Original;
    }
    if o.remove_from_recorder {
        c.audio.enabled = true;
        c.audio.remove_from_recorder = true;
    }
    if o.no_clean_audio {
        c.transcript.clean_audio = false;
    }
    if o.no_speakers {
        c.transcript.speakers = false;
    }
    if o.no_transcript {
        c.transcript.enabled = false;
    }
    if o.no_prettify {
        c.transcript.prettify = false;
    }
    if o.no_pdf {
        c.pdf.enabled = false;
    }
    if let Some(id) = &o.llm {
        c.transcript.llm = parse_llm(id)?;
    }
    if let Some(id) = &o.asr {
        c.transcript.model = parse_id("ASR model (small, large-v3-turbo, large-v3)", id)?;
    }
    if let Some(l) = &o.language {
        c.transcript.language = (!l.is_empty() && l != "auto").then(|| l.to_lowercase());
    }
    if let Some(t) = &o.theme {
        c.pdf.style.theme = parse_id::<Theme>("theme (renaissance, textbook, modern)", t)?;
    }
    if let Some(p) = &o.paper {
        c.pdf.style.paper = parse_id::<Paper>("paper (a4, a5, letter, legal)", p)?;
    }
    if o.landscape {
        c.pdf.style.orientation = Orientation::Landscape;
    }
    Ok(())
}

/// A volume by mount path, or by name among the mounted volumes.
fn find_volume(arg: &str) -> Result<Volume> {
    let as_path = Path::new(arg);
    if as_path.is_dir() && (as_path.is_absolute() || arg.contains(std::path::MAIN_SEPARATOR) || arg.starts_with('.')) {
        let path = std::path::absolute(as_path)?;
        let mounted = notkara_core::volumes::list_volumes();
        if let Some(v) = mounted.into_iter().find(|v| v.path == path) {
            return Ok(v);
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| arg.to_string());
        return Ok(Volume { name, path });
    }
    let mounted = notkara_core::volumes::list_volumes();
    if let Some(v) = mounted.iter().find(|v| v.name == arg).or_else(|| mounted.iter().find(|v| v.name.eq_ignore_ascii_case(arg))) {
        return Ok(v.clone());
    }
    if cfg!(target_os = "macos") {
        let p = Path::new("/Volumes").join(arg);
        if p.is_dir() {
            return Ok(Volume { name: arg.to_string(), path: p });
        }
    }
    bail!("no mounted volume `{arg}` (see `notkara-cli volumes`)")
}

fn volumes(config: &Config) -> Result<ExitCode> {
    let list = notkara_core::volumes::list_volumes();
    if list.is_empty() {
        println!("No external volumes mounted.");
    }
    for v in list {
        let mark = match config.recorder(&v.name) {
            Some(r) if r.enabled => "  recorder",
            Some(_) => "  recorder (off)",
            None => "",
        };
        println!("{:<20} {}{mark}", v.name, v.path.display());
    }
    Ok(ExitCode::SUCCESS)
}

fn stage_name(s: Stage) -> &'static str {
    match s {
        Stage::Copying => "copying",
        Stage::Converting => "converting to MP3",
        Stage::Decoding => "decoding",
        Stage::Cleaning => "cleaning up the sound",
        Stage::DownloadingDiarizer => "downloading the speaker model",
        Stage::Diarizing => "telling speakers apart",
        Stage::DownloadingAsrModel => "downloading the transcription model",
        Stage::Transcribing => "transcribing",
        Stage::DownloadingLlm => "downloading the language model",
        Stage::Prettifying => "prettifying",
        Stage::Typesetting => "typesetting",
        Stage::Sharing => "sharing",
        Stage::Removing => "removing from the recorder",
    }
}

fn mark(s: StepStatus) -> &'static str {
    match s {
        StepStatus::Off => "-",
        StepStatus::Pending => "…",
        StepStatus::Done => "✓",
        StepStatus::Failed => "✗",
    }
}

fn steps_line(e: &Entry) -> String {
    format!(
        "audio {} transcript {} prettify {} pdf {} share {}",
        mark(e.audio),
        mark(e.transcript),
        mark(e.prettify),
        mark(e.pdf),
        mark(e.share)
    ) + if e.removed_from_recorder_at.is_some() { "  (removed from the recorder)" } else { "" }
}

/// Prints progress to stderr without flooding it: a line per stage, then every 10 %.
#[derive(Default)]
struct ProgressPrinter {
    last: Option<(usize, Stage, u32)>,
}

impl ProgressPrinter {
    fn show(&mut self, index: usize, total: usize, file: &str, stage: Stage, fraction: f32) {
        let tenth = (fraction * 10.0).floor() as u32;
        if self.last == Some((index, stage, tenth)) {
            return;
        }
        let new_stage = !matches!(self.last, Some((i, s, _)) if i == index && s == stage);
        if new_stage || tenth > self.last.map_or(0, |l| l.2) {
            eprintln!("[{}/{}] {file}: {} {:>3.0}%", index + 1, total.max(1), stage_name(stage), fraction * 100.0);
        }
        self.last = Some((index, stage, tenth));
    }
}

/// Run one job and wait for it. Exit code 1 when anything failed.
fn run_job(config: Config, command: Command) -> Result<ExitCode> {
    let data_dir = config.data_dir();
    let (engine, events) = Engine::start(Arc::new(RwLock::new(config)), false);
    engine.send(command);
    let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
    let mut printer = ProgressPrinter::default();
    let mut errors = 0;
    let (done, failed, cancelled) = loop {
        match events.recv() {
            Ok(Event::JobStarted { volume, total }) => {
                eprintln!("{}: {total} recording(s) to process", if volume.name.is_empty() { "redo" } else { &volume.name });
            }
            Ok(Event::Progress { index, total, file, stage, fraction, .. }) => printer.show(index, total, &file, stage, fraction),
            Ok(Event::EntryUpdated(e)) => {
                entries.insert(e.id.clone(), e);
            }
            Ok(Event::Error(msg)) => {
                errors += 1;
                eprintln!("error: {msg}");
            }
            Ok(Event::JobFinished { done, failed, cancelled, .. }) => break (done, failed, cancelled),
            Ok(_) => {}
            Err(_) => bail!("the engine stopped unexpectedly"),
        }
    };
    engine.shutdown();
    let mut out = std::io::stdout().lock();
    for e in entries.values() {
        writeln!(out, "{}  {}", e.id, e.title.as_deref().unwrap_or(""))?;
        writeln!(out, "    {}", steps_line(e))?;
        for f in [&e.files.audio, &e.files.transcript, &e.files.markdown, &e.files.pdf].into_iter().flatten() {
            writeln!(out, "    {}", data_dir.join(f).display())?;
        }
        if let Some(s) = &e.files.shared_pdf {
            writeln!(out, "    shared: {s}")?;
        }
        for err in &e.errors {
            writeln!(out, "    error: {err}")?;
        }
    }
    writeln!(out, "{done} done, {failed} failed{}", if cancelled { ", cancelled" } else { "" })?;
    Ok(if failed > 0 || errors > 0 || cancelled { ExitCode::FAILURE } else { ExitCode::SUCCESS })
}

fn watch(config: Config) -> Result<ExitCode> {
    let recorders: Vec<String> = config.recorders.iter().filter(|r| r.enabled).map(|r| r.volume_name.clone()).collect();
    if recorders.is_empty() {
        eprintln!("No recorders are configured; mounted volumes will only be listed.");
    } else {
        eprintln!("Waiting for {} (Ctrl-C to stop)…", recorders.join(", "));
    }
    let (engine, events) = Engine::start(Arc::new(RwLock::new(config)), true);
    let (stop_tx, stop_rx) = crossbeam_channel::bounded::<()>(1);
    ctrlc::set_handler(move || {
        let _ = stop_tx.try_send(());
    })
    .context("cannot install the Ctrl-C handler")?;
    let mut printer = ProgressPrinter::default();
    loop {
        crossbeam_channel::select! {
            recv(stop_rx) -> _ => break,
            recv(events) -> e => match e {
                Ok(e) => print_event(&mut printer, e),
                Err(_) => break,
            },
        }
    }
    eprintln!("Stopping…");
    engine.shutdown();
    Ok(ExitCode::SUCCESS)
}

fn print_event(printer: &mut ProgressPrinter, e: Event) {
    match e {
        Event::VolumeMounted { volume, is_recorder } => {
            eprintln!("mounted {} ({}){}", volume.name, volume.path.display(), if is_recorder { ", a recorder" } else { "" })
        }
        Event::VolumeUnmounted { volume } => eprintln!("unmounted {}", volume.name),
        Event::Pending { volume, count } => eprintln!("{}: {count} new recording(s)", volume.name),
        Event::JobStarted { volume, total } => eprintln!("{}: processing {total}", volume.name),
        Event::Progress { index, total, file, stage, fraction, .. } => printer.show(index, total, &file, stage, fraction),
        Event::EntryUpdated(_) => {}
        Event::JobFinished { volume, done, failed, cancelled } => {
            println!("{}: {done} done, {failed} failed{}", volume.name, if cancelled { ", cancelled" } else { "" })
        }
        Event::Error(msg) => eprintln!("error: {msg}"),
        Event::Reconciled { regenerate, pruned, adopted } => {
            if regenerate + pruned.len() + adopted > 0 {
                eprintln!("checked the journal: {regenerate} to re-create, {} pruned, {adopted} adopted", pruned.len());
            }
        }
    }
}

/// `check`: reconcile the data folder (or, with `--dry-run`, only report).
fn check(config: Config, dry_run: bool) -> Result<ExitCode> {
    let report = notkara_engine::check(&config)?;
    let mut out = std::io::stdout().lock();
    for f in &report.missing {
        writeln!(out, "missing   {f}")?;
    }
    for id in &report.pruned {
        writeln!(out, "prune     {id}")?;
    }
    for f in &report.adopted {
        writeln!(out, "adopt     {f}")?;
    }
    for id in &report.regenerate {
        writeln!(out, "re-create {id}")?;
    }
    if report.is_empty() {
        writeln!(out, "Everything is in place.")?;
    }
    drop(out);
    if dry_run || report.is_empty() {
        return Ok(ExitCode::SUCCESS);
    }
    let (engine, events) = Engine::start(Arc::new(RwLock::new(config)), false);
    engine.send(Command::Reconcile);
    let mut printer = ProgressPrinter::default();
    let mut ok = true;
    let mut waiting_for_job = false;
    loop {
        match events.recv() {
            Ok(Event::Reconciled { regenerate, pruned, adopted }) => {
                println!("{regenerate} to re-create, {} pruned, {adopted} adopted", pruned.len());
                if regenerate == 0 {
                    break;
                }
                waiting_for_job = true;
            }
            Ok(Event::Progress { index, total, file, stage, fraction, .. }) => printer.show(index, total, &file, stage, fraction),
            Ok(Event::Error(msg)) => {
                ok = false;
                eprintln!("error: {msg}");
            }
            Ok(Event::JobFinished { done, failed, cancelled, .. }) => {
                if !waiting_for_job {
                    ok = false;
                    break;
                }
                println!("{done} done, {failed} failed{}", if cancelled { ", cancelled" } else { "" });
                ok &= failed == 0 && !cancelled;
                break;
            }
            Ok(_) => {}
            Err(_) => bail!("the engine stopped unexpectedly"),
        }
    }
    engine.shutdown();
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn toc(config: &Config) -> Result<ExitCode> {
    let dir = config.data_dir();
    let toc = Toc::load(&dir)?;
    if toc.entries.is_empty() {
        println!("No entries in {}.", Toc::path(&dir).display());
    }
    for e in &toc.entries {
        let when = e.recorded_at.map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_default();
        println!("{when}  {:<32} {}  {}", e.id, steps_line(e), e.title.as_deref().unwrap_or(""));
        for err in &e.errors {
            println!("    error: {err}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn models() -> Result<ExitCode> {
    println!("Transcription (--asr):");
    for m in AsrModel::ALL {
        let have = notkara_asr::cached_model(m).is_some();
        println!("  {} {:<16} {:<24} ~{} MB", if have { "✓" } else { " " }, asr_id(m), m.label(), m.approx_size_mb());
    }
    println!("Prettifying (--llm):");
    let apple = notkara_llm::available(LlmChoice::AppleFoundation);
    println!("  {} {:<16} {}{}", if apple { "✓" } else { " " }, "apple", LlmChoice::AppleFoundation.label(), if apple { "" } else { " (not available here)" });
    for m in GgufModel::ALL {
        let have = notkara_llm::cached_model(m).is_some();
        println!("  {} {:<16} {:<24} {}", if have { "✓" } else { " " }, llm_id(m), m.label(), m.repo());
    }
    Ok(ExitCode::SUCCESS)
}

fn download(spec: &str) -> Result<ExitCode> {
    let (kind, id) = spec.split_once(':').ok_or_else(|| anyhow!("use asr:<id> or llm:<id> (see `notkara-cli models`)"))?;
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut last = -1i32;
    let mut progress = |f: f32| {
        let pct = (f * 100.0) as i32;
        if pct != last {
            last = pct;
            eprint!("\r{pct:>3}%");
        }
    };
    let path = match kind {
        "asr" => notkara_asr::ensure_model(parse_id("ASR model", id)?, &mut progress, &cancel)?,
        "llm" => match parse_llm(id)? {
            LlmChoice::Gguf(m) => notkara_llm::ensure_model(m, &mut progress, &cancel)?,
            LlmChoice::AppleFoundation => bail!("the Apple Foundation Model comes with macOS; nothing to download"),
        },
        _ => bail!("use asr:<id> or llm:<id>"),
    };
    eprintln!();
    println!("{}", path.display());
    Ok(ExitCode::SUCCESS)
}
