//! The user's settings. Stored with `craft-settings` (config.toml in the platform's config
//! folder). Every struct is `#[serde(default)]` so older files always load.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Everything the user can configure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Data folder. `None` = the platform default (`default_data_dir()`).
    pub data_dir: Option<PathBuf>,
    /// Volumes the user marked as audio recorders.
    pub recorders: Vec<RecorderConfig>,
    /// Start processing as soon as a configured recorder is connected.
    pub auto_process: bool,
    pub audio: AudioAction,
    pub transcript: TranscriptAction,
    pub pdf: PdfAction,
    pub ui: UiPrefs,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data_dir: None,
            recorders: Vec::new(),
            auto_process: true,
            audio: AudioAction::default(),
            transcript: TranscriptAction::default(),
            pdf: PdfAction::default(),
            ui: UiPrefs::default(),
        }
    }
}

impl Config {
    /// The data folder in effect.
    pub fn data_dir(&self) -> PathBuf {
        self.data_dir.clone().unwrap_or_else(default_data_dir)
    }

    /// The recorder entry for a volume name, if the user configured it.
    pub fn recorder(&self, volume_name: &str) -> Option<&RecorderConfig> {
        self.recorders.iter().find(|r| r.volume_name == volume_name)
    }
}

/// `HOME/Music/Notkara` (the platform's Music folder on every OS).
pub fn default_data_dir() -> PathBuf {
    dirs::audio_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join("Music")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Notkara")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecorderConfig {
    /// The volume's name as the OS shows it, e.g. `INSTAMIC` (macOS `/Volumes/INSTAMIC`).
    pub volume_name: String,
    pub enabled: bool,
}

impl Default for RecorderConfig {
    fn default() -> Self {
        Self { volume_name: String::new(), enabled: true }
    }
}

/// (a) Copy the audio into the daily folder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioAction {
    /// "Import audio": copy (or convert) the recording into the daily folder.
    pub enabled: bool,
    pub format: AudioFormat,
    pub mp3_quality: Mp3Quality,
    /// Delete the recording from the recorder once it has been imported and verified (and the
    /// entry's other steps are done). Only applies when `enabled`.
    pub remove_from_recorder: bool,
}

impl Default for AudioAction {
    fn default() -> Self {
        Self { enabled: true, format: AudioFormat::Clean, mp3_quality: Mp3Quality::High, remove_from_recorder: false }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum AudioFormat {
    /// The recorder's file, byte for byte.
    Original,
    /// An MP3 of the cleaned-up sound (normalized loudness, gentle leveling, denoised).
    /// Serialized as `"clean"`; older configs said `"mp3"`.
    #[default]
    #[serde(alias = "mp3")]
    Clean,
}

/// LAME VBR presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Mp3Quality {
    /// VBR V4 (~165 kbps stereo, plenty for speech).
    Good,
    /// VBR V2 (~190 kbps).
    #[default]
    High,
    /// VBR V0 (~245 kbps).
    Best,
}

/// (b) Transcribe, optionally prettify into Markdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TranscriptAction {
    pub enabled: bool,
    pub model: AsrModel,
    /// ISO 639-1 code, or `None` to detect the language.
    pub language: Option<String>,
    /// Clean up the sound before transcribing: denoise and normalize loudness. Only the audio fed
    /// to transcription and diarization is cleaned; the imported audio stays as recorded.
    pub clean_audio: bool,
    /// Tell speakers apart (diarization) and label them in the transcript.
    pub speakers: bool,
    pub prettify: bool,
    pub llm: LlmChoice,
}

impl Default for TranscriptAction {
    fn default() -> Self {
        Self {
            enabled: true,
            model: AsrModel::default(),
            language: None,
            clean_audio: true,
            speakers: true,
            prettify: true,
            llm: LlmChoice::default(),
        }
    }
}

/// Whisper models offered to the user (ggml files from `ggerganov/whisper.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum AsrModel {
    /// `ggml-small-q5_1.bin`, ~190 MB. Fast.
    Small,
    /// `ggml-large-v3-turbo-q5_0.bin`, ~570 MB. Recommended.
    #[default]
    LargeV3Turbo,
    /// `ggml-large-v3-q5_0.bin`, ~1.1 GB. Most accurate, slowest.
    LargeV3,
}

impl AsrModel {
    pub const ALL: [AsrModel; 3] = [AsrModel::Small, AsrModel::LargeV3Turbo, AsrModel::LargeV3];
    pub const REPO: &'static str = "ggerganov/whisper.cpp";

    pub fn file_name(self) -> &'static str {
        match self {
            AsrModel::Small => "ggml-small-q5_1.bin",
            AsrModel::LargeV3Turbo => "ggml-large-v3-turbo-q5_0.bin",
            AsrModel::LargeV3 => "ggml-large-v3-q5_0.bin",
        }
    }

    /// Short, untranslated display name.
    pub fn label(self) -> &'static str {
        match self {
            AsrModel::Small => "Whisper Small",
            AsrModel::LargeV3Turbo => "Whisper Large v3 Turbo",
            AsrModel::LargeV3 => "Whisper Large v3",
        }
    }

    pub fn approx_size_mb(self) -> u32 {
        match self {
            AsrModel::Small => 190,
            AsrModel::LargeV3Turbo => 574,
            AsrModel::LargeV3 => 1080,
        }
    }
}

/// Which small LLM prettifies transcripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LlmChoice {
    /// Apple Foundation Models (on-device, macOS 26+ with Apple Intelligence).
    AppleFoundation,
    Gguf(GgufModel),
}

impl Default for LlmChoice {
    /// Qwen3 4B on every platform: it keeps the speakers' words (names, gendered verb forms) far
    /// better than Apple's model, which does not support Polish.
    fn default() -> Self {
        LlmChoice::Gguf(GgufModel::Qwen3_4B)
    }
}

impl LlmChoice {
    pub fn label(self) -> &'static str {
        match self {
            LlmChoice::AppleFoundation => "Apple Foundation Model",
            LlmChoice::Gguf(m) => m.label(),
        }
    }
}

/// GGUF models from Hugging Face, run with llama.cpp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GgufModel {
    /// `LiquidAI/LFM3-1.7B-GGUF`, `LFM3-1.7B-Q4_K_M.gguf`.
    #[serde(rename = "lfm3-1.7b")]
    Lfm3_1_7B,
    /// `Qwen/Qwen3-4B-GGUF`, `Qwen3-4B-Q4_K_M.gguf`.
    #[serde(rename = "qwen3-4b")]
    Qwen3_4B,
    /// `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB`, `Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf`.
    #[serde(rename = "nemotron-bolt-e2b")]
    NemotronBoltE2B,
}

impl GgufModel {
    pub const ALL: [GgufModel; 3] = [GgufModel::Lfm3_1_7B, GgufModel::Qwen3_4B, GgufModel::NemotronBoltE2B];

    pub fn repo(self) -> &'static str {
        match self {
            GgufModel::Lfm3_1_7B => "LiquidAI/LFM3-1.7B-GGUF",
            GgufModel::Qwen3_4B => "Qwen/Qwen3-4B-GGUF",
            GgufModel::NemotronBoltE2B => "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB",
        }
    }

    pub fn file_name(self) -> &'static str {
        match self {
            GgufModel::Lfm3_1_7B => "LFM3-1.7B-Q4_K_M.gguf",
            GgufModel::Qwen3_4B => "Qwen3-4B-Q4_K_M.gguf",
            GgufModel::NemotronBoltE2B => "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GgufModel::Lfm3_1_7B => "LFM3 1.7B",
            GgufModel::Qwen3_4B => "Qwen3 4B",
            GgufModel::NemotronBoltE2B => "Nemotron 3.5 Bolt E2B",
        }
    }

    /// Download size of the GGUF file (Q4_K_M), for the settings.
    pub fn approx_size_mb(self) -> u32 {
        match self {
            GgufModel::Lfm3_1_7B => 1100,
            GgufModel::Qwen3_4B => 2500,
            GgufModel::NemotronBoltE2B => 4100,
        }
    }
}

/// (d) Typeset notes as HTML and PDF, optionally share the PDF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PdfAction {
    pub enabled: bool,
    pub style: NoteStyle,
    pub share: bool,
    /// Folder the PDF is copied to when `share` is on (e.g. a Dropbox folder).
    pub share_dir: Option<PathBuf>,
}

impl PdfAction {
    /// Whether to share: PDF and share on, and a folder chosen. Share on with no folder is a
    /// half-finished setting, not a failure.
    pub fn sharing(&self) -> bool {
        self.enabled && self.share && self.share_dir.is_some()
    }
}

impl Default for PdfAction {
    fn default() -> Self {
        Self { enabled: true, style: NoteStyle::default(), share: false, share_dir: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct NoteStyle {
    pub theme: Theme,
    pub paper: Paper,
    pub orientation: Orientation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Theme {
    /// Old-style serif, centred running heads, generous margins.
    Renaissance,
    /// Textbook: serif body, sans headings, numbered sections feel.
    #[default]
    Textbook,
    /// Clean sans-serif.
    Modern,
}

impl Theme {
    pub const ALL: [Theme; 3] = [Theme::Renaissance, Theme::Textbook, Theme::Modern];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Paper {
    #[default]
    A4,
    A5,
    Letter,
    Legal,
}

impl Paper {
    pub const ALL: [Paper; 4] = [Paper::A4, Paper::A5, Paper::Letter, Paper::Legal];

    /// Portrait width and height in millimetres.
    pub fn size_mm(self) -> (f32, f32) {
        match self {
            Paper::A4 => (210.0, 297.0),
            Paper::A5 => (148.0, 210.0),
            Paper::Letter => (215.9, 279.4),
            Paper::Legal => (215.9, 355.6),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Paper::A4 => "A4",
            Paper::A5 => "A5",
            Paper::Letter => "Letter",
            Paper::Legal => "Legal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Orientation {
    #[default]
    Portrait,
    Landscape,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPrefs {
    /// `"auto"` (system language), `"en"` or `"pl"`.
    pub language: String,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self { language: "auto".into() }
    }
}

impl craft_settings::Settings for Config {
    const APP_ID: &'static str = "notkara";
    const SCHEMA_VERSION: u32 = 1;
}

/// A long-lived settings store for the GUI: in-memory reads, debounced atomic saves
/// (`tick` every frame), `flush` on exit. Wraps `craft_settings::SettingsStore<Config>`.
///
/// The file is `config.toml` in the platform config folder (`~/Library/Application
/// Support/notkara/` on macOS, `%APPDATA%\notkara\` on Windows,
/// `~/.config/notkara/` on Linux). `NOTKARA_CONFIG_DIR` overrides the folder; set
/// but empty, the settings stay in memory only.
#[derive(Debug)]
pub struct ConfigStore {
    store: craft_settings::SettingsStore<Config>,
}

impl ConfigStore {
    /// Open the store in the platform location. Never fails; problems are logged.
    pub fn load() -> ConfigStore {
        Self::open(craft_settings::Location::Auto)
    }

    /// Open the store in a given folder (tests, a `--config-dir` flag).
    pub fn load_from(dir: impl Into<PathBuf>) -> ConfigStore {
        Self::open(craft_settings::Location::Dir(dir.into()))
    }

    /// A store that reads and writes nothing (tests, demos).
    pub fn in_memory() -> ConfigStore {
        Self::open(craft_settings::Location::Memory)
    }

    fn open(location: craft_settings::Location) -> ConfigStore {
        let (store, report) = craft_settings::SettingsStore::<Config>::open(location);
        log_report(&report);
        ConfigStore { store }
    }

    /// The current settings (in memory).
    pub fn config(&self) -> &Config {
        self.store.get()
    }

    /// Replace the settings and write them to disk now.
    pub fn save(&mut self, config: &Config) -> anyhow::Result<()> {
        self.store.set(config.clone());
        self.flush()
    }

    /// Replace the settings; they are written by a later `tick` (debounced) or `flush`.
    /// Returns true when the value changed.
    pub fn set(&mut self, config: Config) -> bool {
        self.store.set(config)
    }

    /// Change the settings in place; saved by a later `tick` or `flush`.
    pub fn update(&mut self, f: impl FnOnce(&mut Config)) -> bool {
        self.store.update(f)
    }

    /// Call regularly (every frame): saves shortly after the last change and retries failures.
    /// Returns when the next call is due, if one is (ask the UI for a repaint then).
    pub fn tick(&mut self) -> Option<std::time::Instant> {
        let result = self.store.tick(std::time::Instant::now());
        if let craft_settings::SaveStatus::Failed(err) = &result.status {
            log::warn!("saving settings failed: {err}");
        }
        result.next_deadline
    }

    /// Write pending changes now (on exit).
    pub fn flush(&mut self) -> anyhow::Result<()> {
        self.store.flush().map_err(|e| anyhow::anyhow!("could not save the settings: {e}"))
    }

    /// The `config.toml` path; `None` when the settings live in memory only.
    pub fn path(&self) -> Option<&std::path::Path> {
        self.store.path()
    }

    /// True when the file cannot be written (newer schema, unwritable folder, …).
    pub fn is_read_only(&self) -> bool {
        self.store.is_read_only()
    }
}

fn log_report(report: &craft_settings::LoadReport) {
    if !report.has_problems() {
        log::debug!("settings loaded from {:?} ({})", report.dir, report.rule);
        return;
    }
    if let Some(w) = &report.warning {
        log::warn!("settings: {w}");
    }
    if let Some(p) = &report.broken_moved_to {
        log::warn!("settings: damaged config.toml moved to {}", p.display());
    }
    for e in &report.section_errors {
        log::warn!("settings: section [{}] reset to defaults: {}", e.section, e.message);
    }
    if let Some(r) = &report.read_only {
        log::warn!("settings are read-only: {r}");
    }
}

/// Load the settings (never fails: defaults on any problem, problems logged).
pub fn load_config() -> Config {
    ConfigStore::load().config().clone()
}

/// Save the settings atomically to the platform location.
pub fn save_config(config: &Config) -> anyhow::Result<()> {
    ConfigStore::load().save(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_in_folder() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config { data_dir: Some(dir.path().join("data")), ..Config::default() };
        cfg.recorders.push(RecorderConfig { volume_name: "INSTAMIC".into(), enabled: true });
        cfg.audio.format = AudioFormat::Original;
        cfg.transcript.language = Some("pl".into());
        cfg.transcript.llm = LlmChoice::Gguf(GgufModel::Lfm3_1_7B);
        cfg.pdf.style.paper = Paper::Letter;
        cfg.pdf.style.orientation = Orientation::Landscape;
        cfg.pdf.share_dir = Some(dir.path().join("Dropbox"));
        cfg.ui.language = "pl".into();

        let mut store = ConfigStore::load_from(dir.path());
        assert_eq!(store.config(), &Config::default());
        store.save(&cfg).unwrap();
        let path = store.path().unwrap().to_path_buf();
        println!("{}", std::fs::read_to_string(&path).unwrap());
        drop(store);

        let again = ConfigStore::load_from(dir.path());
        assert_eq!(again.config(), &cfg);

        // Apple Foundation (a unit variant) round-trips too.
        let mut store = ConfigStore::load_from(dir.path());
        store.update(|c| c.transcript.llm = LlmChoice::AppleFoundation);
        store.flush().unwrap();
        assert_eq!(ConfigStore::load_from(dir.path()).config().transcript.llm, LlmChoice::AppleFoundation);
    }

    #[test]
    fn damaged_file_gives_defaults() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.toml"), "this is = = not toml [").unwrap();
        let store = ConfigStore::load_from(dir.path());
        assert_eq!(store.config(), &Config::default());
    }

    #[test]
    fn memory_store() {
        let mut store = ConfigStore::in_memory();
        assert!(store.path().is_none());
        store.save(&Config { auto_process: false, ..Config::default() }).unwrap();
        assert!(!store.config().auto_process);
    }
}
