//! Multi-engine speech manager: hardware-aware selection, polymorphic loading,
//! dictation-over-meeting turns, lazy second reader, GPU-loss recovery, and model packing.
//!
//! Locks are taken in this order: `Engines::swapping`, `Engines::installing`, the turn on a model (`EngineTurns`),
//! `Shared::starts` of the dictations, `Engines::active`. The others here are held for a moment only, except `on_trial`,
//! which is setup's alone. A picked model waits for the end of the dictation under way while it holds the first two. So the
//! threads "dictation" and "writer", and whatever they wait for, never take those: they ask for a swap in the background.
//! The writer does wait for the processor while that takes over from a card: this waits for no dictation, and says so only
//! once it has the first lock.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock};
use std::time::{Duration, Instant};

use serde_json::{Map, json};
use skryb_core::Core;
use skryb_core::config::Data;
use skryb_core::events::Event;
use skryb_core::models::{
    COHERE, COHERE_NANO, DEFAULT_MODEL, DIARIZER, Engine, EngineDescriptor, Hardware, HardwareKind, HardwareProfile,
    JAIS_ASR, LARGEST_MODEL, Model, NEMOTRON_STREAMING, ROMAN_URDU, SMALL_DIARIZER, SMALLEST_MODEL, label,
    rank_engines,
};
use skryb_core::session::Running;
use skryb_core::settings::{LANGUAGES, Settings, TranscriptionMode};
use skryb_core::{in_words, rounded, text_in_words};
use skryb_engine::cohere_adapter::VoiceDetector;
use skryb_engine::cohere_pack;
use skryb_engine::cpu_cohere::CpuCohereAdapter;
use skryb_engine::cpu_pack_file::{LoadError, PACK_DIRECTORY_NAME, is_readable, packed_once};
use skryb_engine::cpu_parakeet::{CpuParakeetAdapter, engine_threads};
use skryb_engine::cpu_parakeet_pack;
use skryb_engine::cpu_qwen3_asr::{BackgroundDrafter, CpuQwen3AsrAdapter, ExternalDrafter};
use skryb_engine::cpu_qwen3_asr_pack;
use skryb_engine::dll_lookup::{native_cpu_dll, native_engine_dll, native_parakeet_dll, native_tdt_dll};
use skryb_engine::engine_turns::EngineTurns;
use skryb_engine::hardware_files::HardwareFiles;
use skryb_engine::jais_asr_pack;
use skryb_engine::native_cohere::NativeCohereAdapter;
use skryb_engine::native_jais_asr::NativeJaisAsrAdapter;
use skryb_engine::native_parakeet::{self, NativeParakeetAdapter};
use skryb_engine::pack;
use skryb_engine::parakeet_pack::{
    PhononParakeetState, SafetensorsParakeetState, is_npk_packed, load_parakeet_vocab_from_snapshot,
};
use skryb_engine::phonon_weights::phonon_weights;
use skryb_engine::qasr::Library;
use skryb_engine::qwen::{Qwen, SoFar};
use skryb_engine::second_reader::{SecondReader, SecondReaderEngine, has_room_for_cpu_second_reader};
use skryb_engine::speech_engine::{DeviceInfo, SpeechEngine, TranscribeOptions};
use skryb_engine::win32_display_adapters::display_adapter_fingerprint;
use skryb_engine::{EngineError, Result, SAMPLE_RATE, Transcript, speech_level};
use skryb_listen::Silero;
use skryb_listen::cpu_diarizer_pack;
use skryb_openvino::qwen_graph;
use skryb_streaming::{
    LiveStreamingController, NemotronStreamingEngine, ParakeetDecodeOutput, ParakeetDevice, ParakeetFrameDecoder,
    ParakeetStreamingConfig, ParakeetStreamingEngine, StreamingEngine, StreamingError, TokenFrame,
    find_cached_nemotron_nemo,
};
use skryb_text::{MIN_HINT_SECONDS, Term, echoes_hint, hears_arabic, hint_text, hotword_terms, may_be_urdu};

use crate::card::{self, HardwareDetector};
use crate::dictation::Shared;
use crate::openvino_bridge;
use crate::words::Words;
use crate::{VERSION, unpoisoned};

const NOT_LOADED: &str = "The model isn't loaded. Pick one on the Model page.";
pub const ENGINE_LOAD_TIMEOUT: Duration = Duration::from_secs(600);
const WAKE_AFTER_IDLE: f64 = 60.0;
const REST_AFTER_IDLE: f64 = 600.0;
/// Silence of this length takes a woken card up to speed.
const WARM_UP: usize = 2 * SAMPLE_RATE;
const SECOND_TEXT_GPU_SECONDS: f64 = 2.0;
const SECOND_TEXT_CPU_SECONDS: f64 = 3.0;
const PACKED_PARAKEET_ULTRA_BYTES: u64 = 1_250_000_000;
const PACKED_PHONON_BYTES: u64 = 220_000_000;
const PACKED_JAIS_BYTES: u64 = 4_500_000_000;
const PACKED_DIARIZER_CPU_BYTES: u64 = 120_000_000;

/// All 14 engine IDs exposed by this build.
pub const ALL_ENGINES: [Engine; 14] = [
    Engine::NanoParakeet,
    Engine::NemotronStreaming,
    Engine::NativeQwen3Asr,
    Engine::OpenvinoParakeet,
    Engine::NativeParakeet,
    Engine::Qwen3Asr,
    Engine::OpenvinoQwen3Asr,
    Engine::NativeJaisAsr,
    Engine::OpenvinoJaisAsr,
    Engine::CpuParakeet,
    Engine::CpuQwen3Asr,
    Engine::NativeCohere,
    Engine::CpuCohere,
    Engine::OpenvinoCohere,
];

#[cfg(test)]
thread_local! {
    /// The engines this PC has, for the test of this thread.
    pub static TEST_ENGINES: std::cell::RefCell<Option<Vec<EngineDescriptor>>> = const { std::cell::RefCell::new(None) };
}

/// Dynamically probes available DLLs and OpenVINO libraries for all 14 engines.
pub fn descriptors_here(models_dir: &Path) -> Vec<EngineDescriptor> {
    #[cfg(test)]
    if let Some(these) = TEST_ENGINES.with_borrow(Clone::clone) {
        return these;
    }
    let has_qasr_gpu = native_engine_dll(false).is_some() || native_engine_dll(true).is_some();
    let has_npk_gpu = native_parakeet_dll(false).is_some() || native_parakeet_dll(true).is_some();
    let has_tdt = native_tdt_dll().is_some();
    let has_npk_cpu = native_cpu_dll("npk").is_some() && has_tdt;
    let has_qasr_cpu = native_cpu_dll("qasr").is_some();
    let has_ct_cpu = native_cpu_dll("ct").is_some();
    let has_ov = openvino_bridge::has_openvino(models_dir);
    let without_avx2 = has_ct_cpu && !has_qasr_cpu;

    ALL_ENGINES
        .iter()
        .map(|&engine| {
            let mut desc = engine.descriptor();
            match engine {
                Engine::NativeQwen3Asr | Engine::NativeJaisAsr | Engine::NativeCohere => {
                    desc.available = has_qasr_gpu;
                }
                Engine::NativeParakeet => {
                    desc.available = has_npk_gpu;
                    desc.supports_streaming = true;
                }
                Engine::CpuParakeet => {
                    desc.available = has_npk_cpu;
                }
                Engine::CpuQwen3Asr => {
                    desc.available = has_qasr_cpu;
                }
                Engine::CpuCohere => {
                    desc.available = has_ct_cpu;
                }
                Engine::OpenvinoParakeet | Engine::OpenvinoJaisAsr => {
                    desc.available = has_ov;
                    desc.comes_along = true;
                }
                Engine::OpenvinoQwen3Asr => {
                    desc.available = has_ov;
                    desc.comes_along = true;
                    desc.last_resort = without_avx2;
                }
                Engine::OpenvinoCohere => {
                    desc.available = has_ov && has_ct_cpu;
                    desc.comes_along = false;
                }
                Engine::NemotronStreaming => {
                    desc.available = true;
                    desc.requires_torch = false;
                    desc.supports_streaming = true;
                }
                Engine::NanoParakeet | Engine::Qwen3Asr => {
                    desc.available = false;
                    desc.comes_along = false;
                }
            }
            desc
        })
        .collect()
}

/// Active batch speech engine paired with its metadata, turns scheduler, and optional second reader.
#[derive(Clone)]
pub struct ActiveEngine {
    pub model_name: String,
    pub engine_id: Engine,
    pub engine: Arc<dyn SpeechEngine>,
    pub second_reader: Option<Arc<SecondReaderBundle>>,
    pub turns: Arc<EngineTurns>,
    /// Why this isn't on the graphics card it was meant for, for the window and the tray.
    pub fell_back: Option<String>,
}

/// Transcribes `samples` with People terms handed to whichever engine can use them.
///
/// Only engines where [`SpeechEngine::takes_hint`] is true (Qwen3-ASR) receive a text hint in `context`
/// (skipped on clips shorter than `MIN_HINT_SECONDS`, retried once without the hint on empty output or echo)
/// and filter `language` through Qwen's supported `prompt::language_name` table. All other engines receive
/// hotwords, their full language code, and `context: None`, and are never retried on silence or repeated names.
pub fn transcribe_with_terms(
    engine: &dyn SpeechEngine,
    samples: &[f32],
    terms: &[Term],
    language: Option<&str>,
    alternatives: bool,
    so_far: Option<&SoFar>,
) -> Result<Transcript> {
    if engine.takes_hint() {
        let is_long_enough = samples.len() as f64 / SAMPLE_RATE as f64 >= MIN_HINT_SECONDS;
        let hint = if is_long_enough { hint_text(terms) } else { None };
        let qwen_language = language.filter(|code| skryb_engine::prompt::language_name(code).is_some());
        let options = TranscribeOptions {
            context: hint.as_deref(),
            language: qwen_language,
            hotwords: &[],
            clean: false,
            alternatives: false,
            so_far,
        };
        let mut read = engine.transcribe(samples, &options)?;
        let dropped = so_far.is_some_and(SoFar::is_dropped);
        // Nothing, because the hint can make the model sure that nobody speaks where somebody does, only very quietly.
        let is_led_astray = |hint: &String| read.text.is_empty() || echoes_hint(&read.text, hint);
        if !dropped && hint.as_ref().is_some_and(is_led_astray) {
            log::info!("The names hint gave no text of the recording's own; reading it again without.");
            let retry_opts = TranscribeOptions { context: None, ..options };
            read = engine.transcribe(samples, &retry_opts)?;
        }
        return Ok(read);
    }

    let hotwords = hotword_terms(terms);
    engine.set_hotwords(&hotwords);
    let options = TranscribeOptions {
        context: None,
        language,
        hotwords: &hotwords,
        clean: false,
        alternatives: alternatives && engine.device_info().supports_alternatives,
        so_far,
    };
    engine.transcribe(samples, &options)
}

/// Asks `second` (lazy Qwen3-ASR) to re-read `samples` for a doubted or maybe-Urdu `first` transcript.
///
/// Tells Qwen the language of `first`, except when `first` was Arabic (leaving language unset so Qwen can
/// find Urdu/Hindi itself). When the first model heard Arabic, only Hindi/Urdu from Qwen replaces it;
/// otherwise `first` is returned with `unsure = false` so callers still know the second reader settled it.
pub fn read_again(
    second: &SecondReaderBundle,
    samples: &[f32],
    terms: &[Term],
    first: &Transcript,
    dropped: impl FnMut() -> bool,
    patience: Option<Duration>,
) -> Option<Transcript> {
    let first_lang = first.language.as_deref().unwrap_or("");
    let sr_lang = if first_lang == "ar" || first_lang.is_empty() { None } else { Some(first_lang.to_owned()) };
    let mut better = second.read_with_terms(samples.to_vec(), terms.to_vec(), sr_lang, dropped, patience)?;
    if hears_arabic(first_lang, first.language_probability) && !matches!(better.language.as_deref(), Some("hi" | "ur"))
    {
        let mut kept = first.clone();
        kept.unsure = false;
        return Some(kept);
    }
    better.unsure = false;
    Some(better)
}

/// Couples a `SecondReader` worker with the shared handle populated inside `SecondReaderEngine::load_model`.
pub struct SecondReaderBundle {
    pub reader: SecondReader,
    slot: Arc<Mutex<Option<Arc<dyn SpeechEngine>>>>,
}

impl SecondReaderBundle {
    pub fn is_there(&self) -> bool {
        self.reader.is_there()
    }

    pub fn dictations(&self) -> usize {
        self.reader.dictations()
    }

    pub fn read_with_terms(
        &self,
        samples: Vec<f32>,
        terms: Vec<Term>,
        language: Option<String>,
        dropped: impl FnMut() -> bool,
        patience: Option<Duration>,
    ) -> Option<Transcript> {
        struct DropSoFar(Arc<SoFar>);
        impl Drop for DropSoFar {
            fn drop(&mut self) {
                self.0.set_dropped(true);
            }
        }
        let slot = Arc::clone(&self.slot);
        let so_far = Arc::new(SoFar::default());
        let so_far_worker = Arc::clone(&so_far);
        let _abort_on_exit = DropSoFar(so_far);
        self.reader.read(
            move |_engine| {
                let loaded = unpoisoned(&slot).clone().ok_or_else(EngineError::not_loaded)?;
                transcribe_with_terms(&*loaded, &samples, &terms, language.as_deref(), false, Some(&so_far_worker))
            },
            dropped,
            patience,
        )
    }

    pub fn rest(&self) {
        self.reader.rest();
    }

    pub fn dispose(&self) {
        self.reader.dispose();
    }
}

pub struct Loaded {
    pub running: Running,
    pub seconds: f64,
    pub batch: Result<ActiveEngine>,
    pub streaming: Option<Result<Box<dyn StreamingEngine>>>,
}

/// What a new model has to wait for, and the live text it brings along.
struct Dictated {
    shared: Arc<Shared>,
    live: Arc<LiveStreamingController>,
}

struct SwapGuard<'a>(&'a AtomicUsize);

impl<'a> SwapGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for SwapGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct TakingOver<'a>(&'a (Mutex<bool>, Condvar));

impl<'a> TakingOver<'a> {
    fn begin(sign: &'a (Mutex<bool>, Condvar)) -> Self {
        *unpoisoned(&sign.0) = true;
        Self(sign)
    }
}

impl Drop for TakingOver<'_> {
    fn drop(&mut self) {
        *unpoisoned(&self.0.0) = false;
        self.0.1.notify_all();
    }
}

pub struct Engines {
    core: Arc<Core>,
    words: Arc<Words>,
    detector: Arc<HardwareDetector>,
    hardware: RwLock<Option<HardwareProfile>>,
    /// True once `detect_profile()` (which validates `checked_by` / fingerprint) has run in this process.
    probed_this_run: AtomicBool,
    active: RwLock<Option<ActiveEngine>>,
    hardware_files: Mutex<Option<Arc<HardwareFiles>>>,
    used_at: Mutex<Instant>,
    /// The model gave its memory back in a quiet spell, and the last try to have it again failed.
    is_missing: AtomicBool,
    /// Held while a picked model loads and waits for its turn: one picked meanwhile loads after it.
    swapping: Mutex<()>,
    /// Number of engine swaps (settings, hardware-files, or processor fallback) currently queued or running.
    swaps_in_flight: AtomicUsize,
    /// Held while a loaded model is put in use, so that the one from the start can't undo one picked since.
    installing: Mutex<()>,
    /// Whether the processor loads its model just now, to take over from a card that does nothing any more.
    taking_over: (Mutex<bool>, Condvar),
    /// The model setup tries a dictation with. It is gone before the one to work with loads.
    on_trial: Mutex<Option<(&'static str, Arc<dyn SpeechEngine>)>>,
    /// Frees optional cached memory (such as the kept Roman Urdu model) before a resting model wakes.
    make_room: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    dictated: OnceLock<Dictated>,
    #[cfg(test)]
    stand_in: Mutex<Option<StandIn>>,
}

/// What a test loads in place of a real model, told the engine, whether that one writes question marks, and who drafts.
#[cfg(test)]
type StandIn = Arc<dyn Fn(Engine, bool, Option<ExternalDrafter>) -> Result<Arc<dyn SpeechEngine>> + Send + Sync>;

impl Engines {
    pub fn new(core: Arc<Core>, words: Arc<Words>) -> Self {
        let detector =
            Arc::new(HardwareDetector::new(Arc::clone(&core.config), core.paths.models(), core.paths.local.clone()));
        Self::with_detector(core, words, detector)
    }

    pub(crate) fn with_detector(core: Arc<Core>, words: Arc<Words>, detector: Arc<HardwareDetector>) -> Self {
        detector.check_prior_crashes();
        let initial_hw = detector.peek_profile();
        core.forget_missing_engine(&descriptors_here(&core.paths.models()), initial_hw.as_ref());
        Self {
            hardware: RwLock::new(initial_hw),
            probed_this_run: AtomicBool::new(false),
            detector,
            core,
            words,
            active: RwLock::default(),
            hardware_files: Mutex::default(),
            used_at: Mutex::new(Instant::now()),
            is_missing: AtomicBool::new(false),
            swapping: Mutex::default(),
            swaps_in_flight: AtomicUsize::new(0),
            installing: Mutex::default(),
            taking_over: Default::default(),
            on_trial: Mutex::default(),
            make_room: Mutex::default(),
            dictated: OnceLock::new(),
            #[cfg(test)]
            stand_in: Mutex::default(),
        }
    }

    /// Registers a callback invoked before waking a resting engine (used to release `KeptUrduModel`).
    pub fn set_make_room(&self, cb: impl Fn() + Send + Sync + 'static) {
        *unpoisoned(&self.make_room) = Some(Arc::new(cb));
    }

    fn make_room(&self) {
        if let Some(cb) = unpoisoned(&self.make_room).clone() {
            cb();
        }
    }

    /// Rests only the active engine's lazy second reader (called before loading or deleting a model).
    pub fn rest_second_reader(&self) {
        if let Some(active) = self.active()
            && let Some(sr) = active.second_reader
        {
            sr.rest();
        }
    }

    pub fn hardware_detector(&self) -> &Arc<HardwareDetector> {
        &self.detector
    }

    pub fn descriptors(&self) -> Vec<EngineDescriptor> {
        descriptors_here(&self.core.paths.models())
    }

    pub fn hardware_profile(&self) -> Option<HardwareProfile> {
        self.hardware.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    #[cfg(test)]
    pub fn set_test_hardware(&self, profile: HardwareProfile) {
        *self.hardware.write().unwrap_or_else(PoisonError::into_inner) = Some(profile);
    }

    pub fn hardware(&self) -> Option<Hardware> {
        self.hardware_profile().map(|profile| profile.to_hardware())
    }

    pub fn streaming_supported(&self) -> bool {
        let Some(hw) = self.hardware_profile() else { return false };
        if hw.kind == HardwareKind::Cpu {
            return false;
        }
        self.descriptors().iter().any(|d| d.supports_streaming && (d.available || d.comes_along))
    }

    pub fn attach_hardware_files(self: &Arc<Self>, on_ready: impl Fn() + Send + Sync + 'static) -> Arc<HardwareFiles> {
        let weak = Arc::downgrade(self);
        let hf = self.detector.hardware_files(move || {
            if let Some(engines) = weak.upgrade() {
                engines.refresh_hardware();
            }
            on_ready();
        });
        *unpoisoned(&self.hardware_files) = Some(Arc::clone(&hf));
        hf
    }

    /// Reloads the cached hardware profile from the detector after background runtime installation finishes.
    pub fn refresh_hardware(&self) {
        if let Some(hw) = self.detector.peek_profile() {
            self.note_card(hw);
        }
    }

    pub fn bring_hardware_files(&self) {
        if let Some(hf) = unpoisoned(&self.hardware_files).clone() {
            let _ = hf.bring();
        }
    }

    pub fn delete_unneeded_runtimes(&self) {
        let hw = self.hardware_profile();
        let models_dir = self.core.paths.models();
        let openvino_needed = match hw.as_ref() {
            None => true,
            Some(h) if h.kind == HardwareKind::Cpu && h.has_npu => true,
            Some(h) => {
                self.core.settings().engine.starts_with("openvino")
                    || self.active().is_some_and(|a| a.engine_id.is_openvino())
                    || {
                        let descriptors = self.descriptors();
                        skryb_core::models::MODELS.iter().any(|model| {
                            model.is_installed(&models_dir)
                                && rank_engines(model, h, &descriptors).first().is_some_and(|c| c.id.is_openvino())
                        })
                    }
            }
        };
        self.detector.delete_unneeded_runtimes(openvino_needed);
    }

    fn note_card(&self, found: HardwareProfile) {
        *self.hardware.write().unwrap_or_else(PoisonError::into_inner) = Some(found);
    }

    pub fn detect_hardware(&self) -> HardwareProfile {
        if self.probed_this_run.load(Ordering::Acquire)
            && let Some(known) = self.hardware_profile()
        {
            self.detector.apply_known_card();
            return known;
        }
        let found = self.detector.detect_profile();
        self.note_card(found.clone());
        self.probed_this_run.store(true, Ordering::Release);
        found
    }

    /// What `model` makes of a recording in setup, and how many seconds that took. It stays loaded for the next try.
    pub fn try_out(&self, model: &'static Model, samples: &[f32]) -> Result<(String, f64)> {
        let mut on_trial = unpoisoned(&self.on_trial);
        if !on_trial.as_ref().is_some_and(|(name, _)| *name == model.name) {
            *on_trial = None;
            let hw = self.detect_hardware();
            let engine_id = self.pick_engine_for(model, &hw, None)?;
            let loaded = self.build_speech_engine(model, engine_id, &hw, self.core.settings().question_marks, None)?;
            let so_far = SoFar::default();
            let _ =
                loaded.transcribe(&[0.0; WARM_UP], &TranscribeOptions { so_far: Some(&so_far), ..Default::default() });
            *on_trial = Some((model.name, loaded));
        }
        let (_, engine) = on_trial.as_ref().expect("it was just loaded");
        let started = Instant::now();
        let lang = self.language();
        let so_far = SoFar::default();
        let read = engine.transcribe(
            samples,
            &TranscribeOptions { language: Some(&lang), so_far: Some(&so_far), ..Default::default() },
        )?;
        Ok((read.text, started.elapsed().as_secs_f64()))
    }

    /// Setup is over: give the graphics memory of its model back.
    pub fn end_trial(&self) {
        *unpoisoned(&self.on_trial) = None;
    }

    /// Load the model the settings name (batch and/or streaming).
    pub fn load(&self) -> Loaded {
        self.load_with_device(None)
    }

    /// Load the configured model, optionally forcing CPU fallback (`force_cpu = true`).
    pub fn load_with_device(&self, force_cpu: Option<bool>) -> Loaded {
        let started = Instant::now();
        if let Some(hf) = unpoisoned(&self.hardware_files).clone() {
            hf.model_loads();
        }
        let mut hw = self.detect_hardware();
        let problem = hw.problem.take().filter(|problem| !problem.is_empty());
        let settings = self.core.settings();
        let forced_cpu = force_cpu == Some(true) || settings.device.eq_ignore_ascii_case("cpu");
        if forced_cpu {
            hw.kind = HardwareKind::Cpu;
            hw.gfx_arch = None;
        }
        let initial_device = if forced_cpu { "cpu".to_owned() } else { settings.device.clone() };
        let _mark = self.detector.loading_guard();

        let (mut running, mut batch, streaming) = if settings.transcription_mode == TranscriptionMode::Streaming {
            let model_name = settings.model_size.clone();
            if model_name == NEMOTRON_STREAMING {
                let streaming_res = self.load_nemotron_streaming();
                let running = Running {
                    model: model_name,
                    engine: Engine::NemotronStreaming.name().to_owned(),
                    device: initial_device,
                };
                let batch = Err(EngineError::new("Nemotron Streaming is live-streaming only.".to_owned()));
                (running, batch, Some(streaming_res))
            } else if !matches!(model_name.as_str(), DEFAULT_MODEL | SMALLEST_MODEL) {
                let err = EngineError::new(format!(
                    "{} doesn't support live streaming. Pick Parakeet Ultra, Phonon 2.5, or Nemotron Streaming.",
                    label(&model_name)
                ));
                let running = Running { model: model_name, engine: "unknown".to_owned(), device: initial_device };
                (running, Err(err.clone()), Some(Err(err)))
            } else {
                // Load Parakeet/Phonon once and share the single handle between batch and streaming decoders.
                let batch = self.load_batch_engine(&settings, &hw);
                let (engine_name, streaming_res) = match &batch {
                    Ok(active) => {
                        let stream = self.wrap_parakeet_streaming(active);
                        (active.engine_id.name().to_owned(), Ok(stream))
                    }
                    Err(err) => ("unknown".to_owned(), Err(err.clone())),
                };
                let running = Running { model: model_name, engine: engine_name, device: initial_device };
                (running, batch, Some(streaming_res))
            }
        } else {
            let picked = self.resolve_engine_for_settings(&settings, &hw);
            let batch = self.load_batch_engine(&settings, &hw);
            let actual_engine =
                batch.as_ref().map(|a| a.engine_id.name()).or_else(|_| picked.map(Engine::name).ok_or(()));
            let running = Running {
                model: settings.model_size.clone(),
                engine: actual_engine.unwrap_or("unknown").to_owned(),
                device: initial_device,
            };
            (running, batch, None)
        };

        if let Ok(active) = &batch
            && active.fell_back.is_some()
            && !is_gpu_engine(active.engine_id)
        {
            running.device = "cpu".to_owned();
        }

        if let (Some(problem), Ok(active)) = (problem, &mut batch) {
            let instead = best_on_the_processor(&settings);
            active.fell_back = Some(format!("{problem} Until then your processor does the work. {instead}"));
        }

        drop(_mark);
        if let Some(hf) = unpoisoned(&self.hardware_files).clone() {
            hf.model_has_loaded();
        }
        Loaded { running, seconds: started.elapsed().as_secs_f64(), batch, streaming }
    }

    fn resolve_engine_for_settings(&self, settings: &Settings, hw: &HardwareProfile) -> Option<Engine> {
        let model = Model::find(&settings.model_size)?;
        let descriptors = self.descriptors();
        let picked = Engine::from_name(&settings.engine)
            .filter(|&e| can_be_picked(&descriptors, e, hw) && model.compatible_engines().contains(&e));
        picked.or_else(|| rank_engines(model, hw, &descriptors).first().map(|c| c.id))
    }

    fn pick_engine_for(&self, model: &'static Model, hw: &HardwareProfile, explicit: Option<&str>) -> Result<Engine> {
        let descriptors = self.descriptors();
        if let Some(name) = explicit
            && name != "auto"
            && let Some(engine) = Engine::from_name(name)
            && can_be_picked(&descriptors, engine, hw)
            && model.compatible_engines().contains(&engine)
        {
            return Ok(engine);
        }
        rank_engines(model, hw, &descriptors).first().map(|c| c.id).ok_or_else(|| {
            EngineError::new(format!("{} can't run on this PC. Pick another model on the Model page.", model.label))
        })
    }

    /// What is here to run `model` without a graphics card, the best first. Jais-ASR has nothing but OpenVINO for that.
    fn engines_without_a_card(&self, model: &Model, hw: &HardwareProfile) -> impl Iterator<Item = Engine> + use<> {
        let processor = HardwareProfile { kind: HardwareKind::Cpu, gfx_arch: None, ..hw.clone() };
        let descriptors: Vec<_> = self.descriptors().into_iter().filter(|engine| engine.available).collect();
        rank_engines(model, &processor, &descriptors).into_iter().map(|c| c.id).filter(|&id| !is_gpu_engine(id))
    }

    fn load_batch_engine(&self, settings: &Settings, hw: &HardwareProfile) -> Result<ActiveEngine> {
        let Some(model) = Model::find(&settings.model_size) else {
            return Err(EngineError::new(format!("{} isn't a known speech model.", label(&settings.model_size))));
        };
        let engine_id = self.pick_engine_for(model, hw, Some(&settings.engine))?;
        let engine = match self.build_speech_engine(model, engine_id, hw, settings.question_marks, None) {
            Ok(engine) => engine,
            Err(err) if is_gpu_engine(engine_id) || engine_id.is_openvino() => {
                log::warn!("{} failed to load on {:?} ({err}); falling back to processor.", model.label, engine_id);
                if is_gpu_engine(engine_id) && says_the_card_is_broken(&err) {
                    self.detector.forget_trial();
                }
                let cpu_hw = HardwareProfile { kind: HardwareKind::Cpu, gfx_arch: None, ..hw.clone() };
                let mut last_err = err;
                for cpu_id in self.engines_without_a_card(model, hw).filter(|&id| id != engine_id) {
                    match self.build_speech_engine(model, cpu_id, &cpu_hw, settings.question_marks, None) {
                        Ok(cpu_engine) => {
                            let second_reader =
                                self.build_second_reader_if_cohere(model, cpu_id, &cpu_hw, settings.question_marks);
                            return Ok(ActiveEngine {
                                model_name: model.name.to_owned(),
                                engine_id: cpu_id,
                                engine: cpu_engine,
                                second_reader,
                                turns: Arc::new(EngineTurns::new()),
                                fell_back: Some(processor_took_over(settings, &last_err)),
                            });
                        }
                        Err(next_err) => {
                            log::warn!("Fallback {:?} for {} also failed: {next_err}", cpu_id, model.label);
                            last_err = next_err;
                        }
                    }
                }
                return Err(last_err);
            }
            Err(err) => return Err(err),
        };
        let second_reader = self.build_second_reader_if_cohere(model, engine_id, hw, settings.question_marks);
        Ok(ActiveEngine {
            model_name: model.name.to_owned(),
            engine_id,
            engine,
            second_reader,
            turns: Arc::new(EngineTurns::new()),
            fell_back: None,
        })
    }

    /// Loads a model specifically for a meeting (optionally forced to CPU).
    ///
    /// The setting for question marks is about dictation. A meeting has them in any case.
    pub fn load_for_meeting(self: &Arc<Self>, model_name: &str, on_processor: bool) -> Result<ActiveEngine> {
        let Some(model) = Model::find(model_name) else {
            return Err(EngineError::new(format!("{} isn't a known speech model.", label(model_name))));
        };
        let mut hw = self.detect_hardware();
        if on_processor {
            hw.kind = HardwareKind::Cpu;
            hw.gfx_arch = None;
        }
        let engine_id = self.pick_engine_for(model, &hw, None)?;
        let drafts = self.drafts_of_dictation(model);
        let (engine_id, engine) = match self.build_speech_engine(model, engine_id, &hw, true, drafts.clone()) {
            Ok(engine) => (engine_id, engine),
            Err(err) if engine_id.is_openvino() => {
                let cpu_hw = HardwareProfile { kind: HardwareKind::Cpu, gfx_arch: None, ..hw.clone() };
                let mut found = None;
                for cpu_id in self.engines_without_a_card(model, &hw).filter(|&id| id != engine_id) {
                    if let Ok(cpu_engine) = self.build_speech_engine(model, cpu_id, &cpu_hw, true, drafts.clone()) {
                        found = Some((cpu_id, cpu_engine));
                        break;
                    }
                }
                found.ok_or(err)?
            }
            Err(err) => return Err(err),
        };
        let second_reader = self.build_second_reader_if_cohere(model, engine_id, &hw, true);
        Ok(ActiveEngine {
            model_name: model.name.to_owned(),
            engine_id,
            engine,
            second_reader,
            turns: Arc::new(EngineTurns::new()),
            fell_back: None,
        })
    }

    /// Has dictation's model draft for a meeting's own one, which checks a draft much faster than it writes, and then needs
    /// no second model for it.
    ///
    /// None where that is the same model: a meeting only loads that one again when dictation's has failed.
    fn drafts_of_dictation(self: &Arc<Self>, model: &Model) -> Option<ExternalDrafter> {
        self.active().filter(|dictation| dictation.model_name != model.name)?;
        let engines = Arc::downgrade(self);
        Some(Arc::new(move |samples| engines.upgrade().and_then(|engines| engines.draft(samples)).unwrap_or_default()))
    }

    fn draft(&self, samples: &[f32]) -> Option<String> {
        let dictation = self.active()?;
        let _turn = dictation.turns.meeting()?;
        if dictation.engine.is_resting() {
            self.make_room_for_wake();
        }
        let options = TranscribeOptions { language: Some("en"), ..TranscribeOptions::default() };
        match dictation.engine.transcribe(samples, &options) {
            Ok(draft) => {
                self.note_use();
                Some(draft.text)
            }
            Err(error) => {
                log::warn!("{} wrote no draft for the meeting: {error}", dictation.model_name);
                None
            }
        }
    }

    fn build_speech_engine(
        &self,
        model: &'static Model,
        engine_id: Engine,
        hw: &HardwareProfile,
        question_marks: bool,
        drafts: Option<ExternalDrafter>,
    ) -> Result<Arc<dyn SpeechEngine>> {
        let models_dir = self.core.paths.models();
        let Some(snapshot) = model.snapshot(&models_dir) else {
            return Err(EngineError::new(format!("{} isn't downloaded.", model.label)));
        };
        #[cfg(test)]
        if let Some(stand_in) = unpoisoned(&self.stand_in).clone() {
            return stand_in(engine_id, question_marks, drafts);
        }
        let cuda = hw.kind == HardwareKind::Nvidia;
        let lang = self.language();
        let prompts = self.core.paths.prompts();

        match engine_id {
            Engine::NativeQwen3Asr => {
                let dll = native_engine_dll(cuda).ok_or_else(|| {
                    EngineError::new(format!("The graphics card library for {} is missing.", model.label))
                })?;
                pack::pack(&snapshot, &|| false).map_err(|e| EngineError::new(in_words(&e)))?;
                let qwen = Qwen::load(Library::open(&dll)?, &snapshot, question_marks, Some(&prompts))?
                    .with_load_mark(self.detector.load_mark());
                Ok(Arc::new(qwen))
            }
            Engine::CpuQwen3Asr => {
                let own_drafter = if drafts.is_none() { self.build_cpu_phonon_drafter() } else { None };
                let adapter = CpuQwen3AsrAdapter::new(snapshot, &lang, None, own_drafter);
                if let Some(drafts) = drafts {
                    adapter.set_external_drafter(drafts);
                }
                adapter.load_model()?;
                Ok(Arc::new(adapter))
            }
            Engine::OpenvinoQwen3Asr => {
                let fp = display_adapter_fingerprint();
                openvino_bridge::load_openvino_qwen(&models_dir, &snapshot, &lang, VERSION, &fp, drafts)
            }
            Engine::NativeCohere => {
                let dll = native_engine_dll(cuda).ok_or_else(|| {
                    EngineError::new(format!("The graphics card library for {} is missing.", model.label))
                })?;
                let adapter =
                    NativeCohereAdapter::load(&dll, &snapshot, Some(lang), 8, cuda, Some(silero_voice_detector()))?
                        .with_load_mark(self.detector.load_mark());
                Ok(Arc::new(adapter))
            }
            Engine::CpuCohere => {
                let dll = native_cpu_dll("ct")
                    .ok_or_else(|| EngineError::new("The processor library for Cohere is missing.".to_owned()))?;
                let adapter = CpuCohereAdapter::load(
                    &dll,
                    &snapshot,
                    Some(lang),
                    engine_threads(),
                    Some(silero_voice_detector()),
                )?;
                Ok(Arc::new(adapter))
            }
            Engine::OpenvinoCohere => {
                openvino_bridge::load_openvino_cohere(&models_dir, &snapshot, Some(lang), silero_voice_detector())
            }
            Engine::NativeParakeet => {
                let dll = native_parakeet_dll(cuda).ok_or_else(|| {
                    EngineError::new(format!("The graphics card library for {} is missing.", model.label))
                })?;
                let adapter =
                    NativeParakeetAdapter::new(snapshot, Some(dll), cuda).with_load_mark(self.detector.load_mark());
                adapter.load_model()?;
                Ok(Arc::new(adapter))
            }
            Engine::CpuParakeet => {
                let adapter = CpuParakeetAdapter::new(snapshot);
                adapter.load_model()?;
                Ok(Arc::new(adapter))
            }
            Engine::OpenvinoParakeet => {
                let fp = display_adapter_fingerprint();
                openvino_bridge::load_openvino_parakeet(&models_dir, &snapshot, VERSION, &fp)
            }
            Engine::NativeJaisAsr => {
                let dll = native_engine_dll(cuda)
                    .ok_or_else(|| EngineError::new("The graphics card library for Jais-ASR is missing.".to_owned()))?;
                let adapter = NativeJaisAsrAdapter::new(snapshot, Some(dll), cuda, true)
                    .with_prompts_cache(Some(&prompts))
                    .with_load_mark(self.detector.load_mark());
                adapter.load_model()?;
                Ok(Arc::new(adapter))
            }
            Engine::OpenvinoJaisAsr => {
                let fp = display_adapter_fingerprint();
                openvino_bridge::load_openvino_jais(&models_dir, &snapshot, VERSION, &fp)
            }
            Engine::NemotronStreaming => {
                Err(EngineError::new("Nemotron Streaming only runs in live streaming mode.".to_owned()))
            }
            Engine::NanoParakeet | Engine::Qwen3Asr => Err(EngineError::new(format!(
                "{} can't run on this PC. Pick another model on the Model page.",
                model.label
            ))),
        }
    }

    fn build_cpu_phonon_drafter(&self) -> Option<Arc<dyn BackgroundDrafter>> {
        native_cpu_dll("npk")?;
        let phonon = Model::find(SMALLEST_MODEL)?;
        let snapshot = phonon.snapshot(&self.core.paths.models())?;
        Some(Arc::new(CpuPhononDrafter(CpuParakeetAdapter::new(snapshot))))
    }

    fn build_second_reader_if_cohere(
        &self,
        model: &'static Model,
        engine_id: Engine,
        hw: &HardwareProfile,
        question_marks: bool,
    ) -> Option<Arc<SecondReaderBundle>> {
        if !model.is_cohere() {
            return None;
        }
        let qwen_model = Model::find(LARGEST_MODEL)?;
        let models_dir = self.core.paths.models();
        let prompts = self.core.paths.prompts();
        let on_gpu = engine_id == Engine::NativeCohere;
        if !on_gpu && native_cpu_dll("qasr").is_none() {
            return None;
        }
        let cuda = hw.kind == HardwareKind::Nvidia;
        let patience = Duration::from_secs_f64(if on_gpu { SECOND_TEXT_GPU_SECONDS } else { SECOND_TEXT_CPU_SECONDS });
        let slot: Arc<Mutex<Option<Arc<dyn SpeechEngine>>>> = Arc::new(Mutex::new(None));
        let slot_for_build = Arc::clone(&slot);
        let models_for_build = models_dir.clone();
        let models_for_check = models_dir;
        let load_mark = self.detector.load_mark();
        #[cfg(test)]
        let stand_in = unpoisoned(&self.stand_in).clone();

        let reader = SecondReader::new(
            move || -> Option<Box<dyn SecondReaderEngine>> {
                let reader = QwenSecondReader {
                    snapshot: qwen_model.snapshot(&models_for_build)?,
                    prompts: prompts.clone(),
                    on_gpu,
                    cuda,
                    question_marks,
                    load_mark: Arc::clone(&load_mark),
                    slot: Arc::clone(&slot_for_build),
                    #[cfg(test)]
                    stand_in: stand_in.clone(),
                };
                if !reader.has_room() {
                    return None;
                }
                Some(Box::new(reader))
            },
            move || qwen_model.is_installed(&models_for_check),
            patience,
        );
        Some(Arc::new(SecondReaderBundle { reader, slot }))
    }

    fn load_nemotron_streaming(&self) -> Result<Box<dyn StreamingEngine>> {
        let models_dir = self.core.paths.models();
        let nemo = find_cached_nemotron_nemo(&models_dir)
            .ok_or_else(|| EngineError::new("Nemotron Streaming isn't downloaded yet.".to_owned()))?;
        let mut engine = NemotronStreamingEngine::from_nemo_path(nemo);
        engine.load_model().map_err(|e| EngineError::new(e.to_string()))?;
        let _ = engine.warmup();
        Ok(Box::new(engine))
    }

    fn wrap_parakeet_streaming(&self, active: &ActiveEngine) -> Box<dyn StreamingEngine> {
        let device = match active.engine_id {
            Engine::NativeParakeet => ParakeetDevice::Gpu,
            Engine::OpenvinoParakeet => ParakeetDevice::Npu,
            _ => ParakeetDevice::Cpu,
        };
        let decoder: Arc<dyn ParakeetFrameDecoder> = Arc::new(SpeechParakeetDecoder {
            engine: Arc::clone(&active.engine),
            turns: Arc::clone(&active.turns),
            core: Arc::clone(&self.core),
            words: Arc::clone(&self.words),
        });
        let config = ParakeetStreamingConfig { device, gpu_only: false, ..ParakeetStreamingConfig::default() };
        let engine = ParakeetStreamingEngine::from_loaded(decoder, config);
        let _ = engine.warmup();
        Box::new(engine)
    }

    /// Put the model of the start in use, unless one picked in the settings was quicker.
    pub fn install_first(&self, loaded: Loaded) {
        let _installing = unpoisoned(&self.installing);
        if !self.core.state.is_loading() {
            log::info!("Another model was picked while the first one loaded.");
            return;
        }
        let result = self.install(loaded, false);
        let is_failed = result.is_err();
        if let Err(failed) = result {
            self.core.bus.publish(&failed);
        }
        self.core.state.end_loading(is_failed);
    }

    pub fn attach_dictations(&self, shared: Arc<Shared>, live: Arc<LiveStreamingController>) {
        let _ = self.dictated.set(Dictated { shared, live });
    }

    #[cfg(test)]
    pub fn has_dictations_attached(&self) -> bool {
        self.dictated.get().is_some()
    }

    /// Whether a model swap (settings change, hardware files arrival, or processor fallback) is running.
    pub fn is_swapping(&self) -> bool {
        self.swaps_in_flight.load(Ordering::Acquire) > 0
    }

    /// Load the model the settings now name while the one before stays in use, and tell how that goes.
    pub fn swap(self: &Arc<Self>) {
        let this = Arc::clone(self);
        if self.swap_with(ENGINE_LOAD_TIMEOUT, move || this.load()) {
            self.warm_up_in_background();
        }
    }

    pub(crate) fn swap_with(&self, timeout: Duration, loader: impl FnOnce() -> Loaded + Send + 'static) -> bool {
        let in_flight = SwapGuard::enter(&self.swaps_in_flight);
        let swapping = unpoisoned(&self.swapping);
        let model = self.core.settings().model_size;
        self.core.bus.publish(&Event::EngineLoadStarted { model: model.clone() });
        let outcome =
            run_loader_with_timeout(&model, timeout, loader).and_then(|loaded| self.install_picked(loaded, false));
        drop(swapping);
        drop(in_flight);
        let ok = outcome.is_ok();
        self.core.bus.publish(&outcome.map_or_else(|failed| failed, |()| Event::EngineLoadCompleted { model }));
        ok
    }

    /// Runs a silent warm-up decode on a low-priority background thread after a model is installed so first-dictation
    /// kernel/page-in latency is hidden without delaying Ready, and any broken GPU driver falls back to CPU at once.
    pub fn warm_up_in_background(self: &Arc<Self>) {
        let Some(active) = self.active() else { return };
        let engines = Arc::clone(self);
        crate::in_background("engine-warmup", move || {
            #[cfg(windows)]
            {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                // SAFETY: lowering current background thread priority is always safe.
                let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            }
            engines.run_warmup_for(&active);
        });
    }

    fn run_warmup_for(self: &Arc<Self>, active: &ActiveEngine) {
        let started = Instant::now();
        // A card has the model in its own memory by now, so only the processor reads the file again.
        if !is_gpu_engine(active.engine_id)
            && let Some(packed) = active.engine.packed_file()
        {
            let _ = skryb_engine::cpu_pack_file::read_in_one_go(&packed, None);
        }
        let Some(turn) = active.turns.meeting() else { return };
        let _mark = self.detector.loading_guard();
        let so_far = SoFar::default();
        let waiting = turn.dictations_waiting();
        let done_pair = (Mutex::new(false), Condvar::new());
        let res = std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                let (lock, cv) = &done_pair;
                let mut done = lock.lock().unwrap_or_else(PoisonError::into_inner);
                while !*done {
                    if waiting.load(Ordering::Acquire) > 0 {
                        so_far.set_dropped(true);
                        return;
                    }
                    let (next, _) =
                        cv.wait_timeout(done, Duration::from_millis(5)).unwrap_or_else(PoisonError::into_inner);
                    done = next;
                }
            });
            let silence = vec![0.0f32; WARM_UP];
            let r = active
                .engine
                .transcribe(&silence, &TranscribeOptions { clean: false, so_far: Some(&so_far), ..Default::default() });
            {
                let (lock, cv) = &done_pair;
                *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
                cv.notify_all();
            }
            let _ = watcher.join();
            r
        });
        drop(_mark);
        drop(turn);
        // It gave way to a dictation. A card that failed on the way fails that one too, so it is still dealt with.
        if so_far.is_dropped() && !res.as_ref().is_err_and(EngineError::is_gpu) {
            return;
        }
        match res {
            Ok(_) => {
                self.note_use();
                log::info!("Warmed up {} in {:.2}s.", active.model_name, started.elapsed().as_secs_f64());
            }
            Err(err) => {
                let is_still_active = self.active().is_some_and(|cur| Arc::ptr_eq(&cur.turns, &active.turns));
                if says_the_card_is_broken(&err) {
                    self.detector.forget_trial();
                }
                let can_leave_card = active.model_name != JAIS_ASR
                    || Model::find(JAIS_ASR)
                        .zip(self.hardware_profile())
                        .is_some_and(|(jais, hw)| self.engines_without_a_card(jais, &hw).next().is_some());
                if err.is_gpu() && is_still_active && can_leave_card {
                    log::warn!("Warm-up on graphics card failed ({err}); falling back to processor.");
                    let _ = self.leave_card_for(active, &err);
                } else {
                    log::warn!("Warm-up for {} failed: {err}", active.model_name);
                }
            }
        }
    }

    fn install_picked(&self, loaded: Loaded, at_once: bool) -> std::result::Result<(), Event> {
        let _installing = unpoisoned(&self.installing);
        let told = self.install(loaded, at_once);
        if told.is_ok() && self.core.state.is_loading() {
            self.core.state.end_loading(false);
        }
        told
    }

    /// The processor takes over from a card that has stopped answering, and says so (used by `LostCard`).
    ///
    /// In the background: whoever found out is still in a dictation, and a picked model waits for the end of that one.
    pub fn swap_to_processor(self: &Arc<Self>) {
        let engines = Arc::clone(self);
        crate::in_background("processor-takes-over", move || {
            if let Err(error) = engines.leave_lost_card() {
                log::warn!("The processor couldn't take over: {error}");
            }
        });
    }

    /// While the processor takes over there is nothing that could read a dictation, so this waits for it.
    pub fn wait_for_the_processor(&self) {
        let (is_loading, changed) = &self.taking_over;
        drop(changed.wait_while(unpoisoned(is_loading), |is_loading| *is_loading));
    }

    /// A model picked meanwhile comes first. If that one is on the card, the processor takes over from it.
    fn leave_lost_card(self: &Arc<Self>) -> Result<()> {
        let this = Arc::clone(self);
        let why = EngineError::gpu("The graphics card stopped answering.");
        let is_on_card = |now: &ActiveEngine| is_gpu_engine(now.engine_id);
        self.swap_to_processor_with(ENGINE_LOAD_TIMEOUT, is_on_card, &why, move || this.load_with_device(Some(true)))
    }

    /// The same after `failed` was refused by the card, unless another model has taken its place meanwhile.
    fn leave_card_for(self: &Arc<Self>, failed: &ActiveEngine, why: &EngineError) -> Result<()> {
        let this = Arc::clone(self);
        let is_failed = |now: &ActiveEngine| Arc::ptr_eq(&now.turns, &failed.turns);
        self.swap_to_processor_with(ENGINE_LOAD_TIMEOUT, is_failed, why, move || this.load_with_device(Some(true)))
    }

    fn swap_to_processor_with(
        &self,
        timeout: Duration,
        takes_over_from: impl FnOnce(&ActiveEngine) -> bool,
        why: &EngineError,
        loader: impl FnOnce() -> Loaded + Send + 'static,
    ) -> Result<()> {
        let in_flight = SwapGuard::enter(&self.swaps_in_flight);
        let swapping = unpoisoned(&self.swapping);
        if !self.active().is_some_and(|now| takes_over_from(&now)) {
            return Ok(());
        }
        let taking_over = TakingOver::begin(&self.taking_over);
        let model = self.core.settings().model_size;
        self.core.bus.publish(&Event::EngineLoadStarted { model: model.clone() });
        // What is in use gets nothing done any more, so there is nothing to wait for.
        let outcome = run_loader_with_timeout(&model, timeout, loader).and_then(|mut loaded| {
            if let Ok(active) = &mut loaded.batch {
                active.fell_back = Some(processor_took_over(&self.core.settings(), why));
            }
            self.install_picked(loaded, true)
        });
        drop(taking_over);
        drop(swapping);
        drop(in_flight);
        match outcome {
            Ok(()) => {
                self.core.bus.publish(&Event::EngineLoadCompleted { model });
                Ok(())
            }
            Err(failed) => {
                let err = match &failed {
                    Event::EngineLoadFailed { error, .. } => error.clone(),
                    _ => "The processor couldn't load the model.".to_owned(),
                };
                self.core.bus.publish(&failed);
                Err(EngineError::new(err))
            }
        }
    }

    fn install(&self, loaded: Loaded, at_once: bool) -> std::result::Result<(), Event> {
        let Loaded { running, seconds, batch, streaming } = loaded;
        // Streaming mode succeeds if the streaming engine loaded, even for streaming-only models.
        let ready = match streaming {
            Some(live) => live.map(|live| (batch.ok(), Some(live))),
            None => batch.map(|active| (Some(active), None)),
        };
        match ready {
            Ok((active, live)) => {
                log::info!("{} is ready after {seconds:.2}s, run by {}.", running.model, running.engine);
                self.put_in_use(active, live, at_once);
                self.is_missing.store(false, Ordering::Relaxed);
                self.note_use();
                self.core.session.engine_loaded(running, seconds);
                Ok(())
            }
            Err(error) => {
                log::error!("{} didn't load: {error}", running.model);
                let error = text_in_words(&error.message);
                self.core.session.engine_load_failed(&running, seconds, &error);
                Err(Event::EngineLoadFailed { model: running.model, error })
            }
        }
    }

    /// Waits for the end of a dictation under way: a model picked in the settings can be ready in the middle of one.
    fn put_in_use(&self, next: Option<ActiveEngine>, live: Option<Box<dyn StreamingEngine>>, at_once: bool) {
        let Some(Dictated { shared, live: controller }) = self.dictated.get() else { return self.replace_active(next) };
        // What was said before the first model was there waits for this one.
        let may_swap = || at_once || !shared.is_dictating() || self.core.state.is_loading();
        loop {
            if may_swap() {
                let old = self.active().filter(|_| !at_once);
                // A wake or a history retry still at work ends before its engine goes, and holds up no press.
                let _turn = old.as_ref().and_then(|old| old.turns.dictation());
                let _no_start = shared.hold_starts();
                if may_swap() {
                    self.replace_active(next);
                    controller.set_engine(live);
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn replace_active(&self, next: Option<ActiveEngine>) {
        let old = {
            let mut slot = self.active.write().unwrap_or_else(PoisonError::into_inner);
            std::mem::replace(&mut *slot, next)
        };
        if let Some(old) = old {
            old.turns.close();
            if let Some(sr) = old.second_reader {
                sr.dispose();
            }
        }
    }

    pub fn active(&self) -> Option<ActiveEngine> {
        self.active.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn active_model_name(&self) -> String {
        self.active().map(|a| a.model_name).unwrap_or_else(|| self.core.settings().model_size)
    }

    pub fn active_engine_name(&self) -> String {
        self.active().map(|a| a.engine_id.name().to_owned()).unwrap_or_default()
    }

    /// Device label and optional fallback note for `Host::engine_device()`.
    pub fn device_info(&self) -> (Option<String>, Option<String>) {
        let Some(active) = self.active() else {
            return (None, None);
        };
        let info = active.engine.device_info();
        let device = if info.encoder_device.is_empty() {
            Some(if is_gpu_engine(active.engine_id) { "GPU" } else { "CPU" }.to_owned())
        } else {
            Some(info.encoder_device)
        };
        (device, active.fell_back.or(info.note))
    }

    /// Why dictation isn't on the graphics card it was meant for.
    pub fn fell_back(&self) -> Option<String> {
        self.active()?.fell_back
    }

    pub fn engine_capabilities(&self) -> DeviceInfo {
        self.active().map(|a| a.engine.device_info()).unwrap_or_default()
    }

    /// See [`SpeechEngine::works_ahead`].
    pub fn works_ahead(&self) -> Option<bool> {
        self.active().and_then(|active| active.engine.works_ahead())
    }

    pub fn second_reader_available(&self) -> bool {
        self.active().and_then(|a| a.second_reader).is_some_and(|sr| sr.is_there())
    }

    /// Hints the OS to page packed weights back into memory when a recording starts.
    pub fn recording_begins(&self) {
        if let Some(active) = self.active() {
            active.engine.recording_begins();
        }
    }

    /// Runs a quick silence decode to check whether the GPU is still answering (for `LostCard`).
    pub fn warmup_check(&self) -> Result<()> {
        for _ in 0..3 {
            let active = self.active().ok_or_else(|| EngineError::new(NOT_LOADED))?;
            let Some(_turn) = active.turns.dictation() else {
                continue;
            };
            let so_far = SoFar::default();
            return active
                .engine
                .transcribe(
                    &vec![0.0; SAMPLE_RATE / 4],
                    &TranscribeOptions { clean: false, so_far: Some(&so_far), ..Default::default() },
                )
                .map(drop);
        }
        Err(EngineError::not_loaded())
    }

    /// Single-word alternatives when re-dictating over a short selection.
    pub fn single_word_alternatives(&self, samples: &[f32], language: &str) -> Vec<String> {
        let Some(active) = self.active() else { return Vec::new() };
        if !active.engine.device_info().supports_alternatives {
            return Vec::new();
        }
        let boosted = self.maybe_boost(samples);
        let Some(_turn) = active.turns.dictation() else {
            return Vec::new();
        };
        active.engine.single_word_alternatives(&boosted, language, false)
    }

    /// A recording as the engine hears it, using the current settings language.
    pub fn read_quiet_too(&self, samples: &[f32]) -> Result<Transcript> {
        let boosted = self.maybe_boost(samples);
        self.read(&boosted, &SoFar::default())
    }

    /// A recording as the engine hears it, using an explicit language override (History retry).
    pub fn read_in_language(&self, samples: &[f32], language: &str) -> Result<Transcript> {
        let boosted = self.maybe_boost(samples);
        self.read_with_options(&boosted, &SoFar::default(), Some(language), false)
    }

    fn maybe_boost<'a>(&self, samples: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        let gain = if self.boosts() { speech_level::gain_for(speech_level::peak(samples)) } else { None };
        match gain {
            Some(gain) => std::borrow::Cow::Owned(samples.iter().map(|s| s * gain).collect()),
            None => std::borrow::Cow::Borrowed(samples),
        }
    }

    pub fn boosts(&self) -> bool {
        self.core.config.read(|data| data.is_not_off("audio.boost_quiet_speech"))
    }

    /// The text of `samples` once the first model is there, with the names list as a hint/hotwords.
    pub fn read(&self, samples: &[f32], so_far: &SoFar) -> Result<Transcript> {
        self.read_with_options(samples, so_far, None, false)
    }

    pub fn read_with_options(
        &self,
        samples: &[f32],
        so_far: &SoFar,
        language_override: Option<&str>,
        want_alternatives: bool,
    ) -> Result<Transcript> {
        self.core.state.wait_until_loaded();
        for _ in 0..3 {
            let active = self.active().ok_or_else(|| EngineError::new(NOT_LOADED))?;
            let Some(_turn) = active.turns.dictation() else {
                // Engine handle closed during a model swap; retry with the replacement handle.
                continue;
            };
            // Only with the turn: until then a meeting's line can hold the engine, and this would wait for all of it.
            let was_resting = active.engine.is_resting();
            if was_resting {
                self.make_room();
            }
            let read = self.read_with_names(&active, samples, so_far, language_override, want_alternatives);
            self.note_use();
            self.report_wake_outcome(read.as_ref().map(|_| ()), was_resting, active.engine.is_resting(), false);
            return read;
        }
        Err(EngineError::not_loaded())
    }

    fn read_with_names(
        &self,
        active: &ActiveEngine,
        samples: &[f32],
        so_far: &SoFar,
        language_override: Option<&str>,
        want_alternatives: bool,
    ) -> Result<Transcript> {
        let language = language_override.map(str::to_owned).unwrap_or_else(|| self.language());
        let pipeline = self.words.pipeline();
        let terms: &[Term] = pipeline.terms();
        let read =
            transcribe_with_terms(&*active.engine, samples, terms, Some(&language), want_alternatives, Some(so_far))?;

        let res_lang = read.language.as_deref().unwrap_or("");
        if !so_far.is_dropped()
            && (read.unsure || may_be_urdu(res_lang, read.language_probability, &language))
            && let Some(second) = &active.second_reader
            && second.is_there()
            && let Some(better) = read_again(second, samples, terms, &read, || so_far.is_dropped(), None)
        {
            return Ok(better);
        }
        Ok(read)
    }

    /// The language the model is held to (all 15 valid dictation languages).
    pub fn language(&self) -> String {
        let known = |data: &Data| {
            let language =
                data.text("transcription.language").filter(|one| LANGUAGES.iter().any(|(code, _)| code == one));
            language.unwrap_or("en").to_owned()
        };
        self.core.config.read(known)
    }

    pub(crate) fn make_room_for_wake(&self) {
        self.make_room();
    }

    pub(crate) fn note_use(&self) {
        *unpoisoned(&self.used_at) = Instant::now();
    }

    /// Publishes `EngineLoadFailed` once when waking a resting model fails (including driver refusals during a
    /// meeting turn, where `LostCard` does not run) and clears it with `EngineLoadCompleted` only on a real success.
    pub(crate) fn report_wake_outcome(
        &self,
        outcome: std::result::Result<(), &EngineError>,
        was_resting: bool,
        still_resting: bool,
        from_meeting: bool,
    ) {
        match outcome {
            Ok(()) => {
                if self.is_missing.swap(false, Ordering::AcqRel) {
                    self.core.bus.publish(&Event::EngineLoadCompleted { model: String::new() });
                }
            }
            Err(err) if err.kind == skryb_engine::EngineErrorKind::Reload || (was_resting && still_resting) => {
                if !from_meeting && err.is_driver_refused() {
                    return;
                }
                if !self.is_missing.swap(true, Ordering::AcqRel) {
                    self.core
                        .bus
                        .publish(&Event::EngineLoadFailed { model: String::new(), error: text_in_words(&err.message) });
                }
            }
            Err(_) => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn install_test_active(&self, active: ActiveEngine) {
        self.replace_active(Some(active));
    }

    fn idle(&self) -> Duration {
        unpoisoned(&self.used_at).elapsed()
    }

    /// After a quiet spell the card has clocked down and the model may rest. Somebody starts to talk, so by the time
    /// they are done it is up again.
    pub fn wake_if_idle(self: &Arc<Self>) {
        let after = self.seconds("transcription.wake_after_idle_seconds", WAKE_AFTER_IDLE);
        if after.is_zero() || self.idle() < after {
            return;
        }
        let Some(active) = self.active() else { return };
        self.note_use();
        let engines = Arc::clone(self);
        crate::in_background("engine-wake", move || {
            let started = Instant::now();
            let Some(_turn) = active.turns.dictation() else { return };
            let was_resting = active.engine.is_resting();
            if was_resting {
                engines.make_room();
            }
            let so_far = SoFar::default();
            let woken = active.engine.transcribe(
                &vec![0.0; WARM_UP],
                &TranscribeOptions { clean: false, so_far: Some(&so_far), ..Default::default() },
            );
            engines.note_use();
            engines.report_wake_outcome(woken.as_ref().map(|_| ()), was_resting, active.engine.is_resting(), false);
            match woken {
                Ok(_) => {
                    let seconds = started.elapsed().as_secs_f64();
                    log::info!("Engine woken after a quiet spell in {seconds:.2}s.");
                    let details = Map::from_iter([
                        ("seconds".into(), json!(rounded(seconds, 3))),
                        ("device".into(), json!(engines.device_info().0)),
                    ]);
                    engines.core.profiler.record_engine_event("engine_wake", details);
                }
                Err(error) => log::warn!("Waking the engine after a quiet spell failed: {error}"),
            }
        });
    }

    /// To be called now and then: once nobody has dictated for a while, others can have the card's memory.
    pub fn rest_if_quiet(&self, is_dictating: bool) {
        let after = self.seconds("transcription.rest_after_idle_seconds", REST_AFTER_IDLE);
        if is_dictating {
            self.note_use();
        } else if !after.is_zero()
            && self.idle() >= after
            && let Some(active) = self.active()
        {
            active.engine.rest();
            if let Some(sr) = &active.second_reader {
                sr.rest();
            }
        }
    }

    /// Prepare the prompt, so that the first dictation doesn't wait for it.
    pub fn warm_prompt(&self) {
        let Some(active) = self.active() else { return };
        let pipeline = self.words.pipeline();
        let terms = pipeline.terms();
        let hotwords = hotword_terms(terms);
        active.engine.set_hotwords(&hotwords);
        let hint = hint_text(terms);
        let lang = self.language();
        for hint in [hint.as_deref(), None] {
            if let Err(error) = active.engine.warm_prompt(hint, Some(&lang)) {
                log::warn!("The prompt isn't prepared: {error}");
            }
        }
    }

    /// Disk space needed to pack `model` from its downloaded `snapshot` for this PC.
    pub fn room_to_make_ready(&self, model: &Model, snapshot: &Path) -> u64 {
        let hw = self.hardware_profile();
        let descriptors = self.descriptors();
        let best = hw.as_ref().and_then(|h| rank_engines(model, h, &descriptors).first().map(|c| c.id));

        match model.name {
            COHERE | COHERE_NANO => {
                let packed = snapshot.join(PACK_DIRECTORY_NAME).join("cohere.bin");
                if is_readable(&packed) { 0 } else { u64::from(model.packed_mb) * 1_000_000 }
            }
            LARGEST_MODEL => match best {
                Some(Engine::CpuQwen3Asr) => {
                    let packed = snapshot.join(PACK_DIRECTORY_NAME).join("qwen3-asr.bin");
                    if is_readable(&packed) { 0 } else { 2_000_000_000 }
                }
                Some(Engine::OpenvinoQwen3Asr) => {
                    let dir = snapshot.join(".openvino");
                    if dir.join(qwen_graph::DECODER_FILENAME).is_file() { 0 } else { 2_200_000_000 }
                }
                _ => {
                    if pack::is_needed(snapshot) {
                        pack::PACKED_BYTES
                    } else {
                        0
                    }
                }
            },
            DEFAULT_MODEL | SMALLEST_MODEL => {
                let bytes = if model.name == DEFAULT_MODEL { PACKED_PARAKEET_ULTRA_BYTES } else { PACKED_PHONON_BYTES };
                match best {
                    Some(Engine::CpuParakeet) => {
                        let packed = snapshot.join(PACK_DIRECTORY_NAME).join("parakeet.bin");
                        if is_readable(&packed) { 0 } else { bytes }
                    }
                    Some(Engine::NativeParakeet) => {
                        let packed = native_parakeet::packed_model_path(&snapshot.join("model.safetensors"));
                        if is_npk_packed(&packed) { 0 } else { bytes }
                    }
                    Some(Engine::OpenvinoParakeet) => {
                        let ir = openvino_bridge::openvino_parakeet_ir_path(snapshot);
                        if ir.is_file() { 0 } else { bytes }
                    }
                    _ => 0,
                }
            }
            JAIS_ASR => match best {
                Some(Engine::OpenvinoJaisAsr) => {
                    let dir = snapshot.join(".openvino");
                    if dir.join(qwen_graph::DECODER_FILENAME).is_file() { 0 } else { PACKED_JAIS_BYTES }
                }
                _ => {
                    let packed = snapshot.join(".qasr").join("jais-asr.bin");
                    if packed.is_file() { 0 } else { PACKED_JAIS_BYTES }
                }
            },
            name if (name == DIARIZER.name || name == SMALL_DIARIZER.name)
                && hw.as_ref().is_some_and(|h| h.kind == HardwareKind::Cpu && !h.has_npu)
                && card::has_cpu_diarizer() =>
            {
                let packed = snapshot.join(cpu_diarizer_pack::PACK_DIRECTORY_NAME).join("diarizer.bin");
                if cpu_diarizer_pack::is_readable_pack(&packed) { 0 } else { PACKED_DIARIZER_CPU_BYTES }
            }
            _ => 0,
        }
    }

    /// Whether `model` requires OpenVINO on this PC and OpenVINO isn't installed yet.
    pub fn needs_openvino_alongside(&self, model: &Model) -> bool {
        if openvino_bridge::has_openvino(&self.core.paths.models()) {
            return false;
        }
        let Some(hw) = self.hardware_profile() else {
            return false;
        };
        if model.name == ROMAN_URDU.name {
            return urdu_runs_on_openvino(&hw);
        }
        skryb_core::models::runs_only_on_openvino(model, &hw, &self.descriptors())
    }

    /// Extra runtime bytes (OpenVINO wheel) that must download alongside `model`, or `0`.
    pub fn comes_along_bytes(&self, model: &Model) -> u64 {
        if !self.needs_openvino_alongside(model) {
            return 0;
        }
        skryb_openvino::files::pinned_archives().map(|archives| archives.iter().map(|a| a.size).sum()).unwrap_or(0)
    }

    /// Extra disk space required for OpenVINO when `model` exclusively relies on it.
    pub fn comes_along_room(&self, model: &Model) -> u64 {
        if !self.needs_openvino_alongside(model) {
            return 0;
        }
        self.openvino_job()
            .map(|job| job.room_needed())
            .unwrap_or_else(|_| self.comes_along_bytes(model).saturating_mul(3))
    }

    fn openvino_job(&self) -> std::result::Result<skryb_download::ArchivesJob, skryb_download::Failure> {
        let web = skryb_download::Web::new("skryb")?;
        skryb_openvino::files::openvino_job(&self.core.paths.models(), Arc::new(web))
            .map_err(|err| skryb_download::Failure::Unfit(err.to_string()))
    }

    /// Downloads and unpacks OpenVINO when `model` exclusively relies on it.
    pub fn bring_comes_along(
        &self,
        model: &Model,
        on_progress: &(dyn Fn(u64, u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> std::result::Result<(), skryb_download::Failure> {
        if !self.needs_openvino_alongside(model) {
            return Ok(());
        }
        self.openvino_job()?.run(on_progress, stop)
    }

    /// Deletes what a cancelled download of `model` has brought of OpenVINO.
    pub fn discard_comes_along(&self, model: &Model) {
        if self.needs_openvino_alongside(model)
            && let Ok(job) = self.openvino_job()
        {
            job.discard();
        }
    }

    /// Packs `model` in `snapshot` for this PC's chosen engine right after download finishes.
    pub fn make_ready(&self, model: &Model, snapshot: &Path, stop: &dyn Fn() -> bool) -> io::Result<()> {
        if stop() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
        }
        let hw = self.hardware_profile();
        let descriptors = self.descriptors();
        let best = hw.as_ref().and_then(|h| rank_engines(model, h, &descriptors).first().map(|c| c.id));

        match model.name {
            COHERE | COHERE_NANO => {
                let packed = snapshot.join(PACK_DIRECTORY_NAME).join("cohere.bin");
                packed_once(&packed, |writer| {
                    if stop() {
                        return Err(LoadError::from_io(io::Error::new(io::ErrorKind::Interrupted, "stopped")));
                    }
                    cohere_pack::pack(snapshot, writer, 8)
                })
                .map_err(load_error_io)?;
                Ok(())
            }
            LARGEST_MODEL => match best {
                Some(Engine::CpuQwen3Asr) => {
                    let packed = snapshot.join(PACK_DIRECTORY_NAME).join("qwen3-asr.bin");
                    packed_once(&packed, |writer| {
                        if stop() {
                            return Err(LoadError::from_io(io::Error::new(io::ErrorKind::Interrupted, "stopped")));
                        }
                        cpu_qwen3_asr_pack::pack(snapshot, writer)
                    })
                    .map_err(load_error_io)?;
                    Ok(())
                }
                Some(Engine::OpenvinoQwen3Asr) => {
                    if stop() {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                    }
                    let dir = snapshot.join(".openvino");
                    qwen_graph::build_missing_graphs(snapshot, &dir).map_err(io::Error::other)
                }
                _ => pack::pack(snapshot, stop),
            },
            DEFAULT_MODEL | SMALLEST_MODEL => match best {
                Some(Engine::CpuParakeet) => {
                    let packed = snapshot.join(PACK_DIRECTORY_NAME).join("parakeet.bin");
                    packed_once(&packed, |writer| {
                        if stop() {
                            return Err(LoadError::from_io(io::Error::new(io::ErrorKind::Interrupted, "stopped")));
                        }
                        let st_file = snapshot.join("model.safetensors");
                        if st_file.is_file() {
                            let st = SafetensorsParakeetState::open(&st_file, None)
                                .map_err(|e| LoadError::Corrupt(e.to_string()))?;
                            cpu_parakeet_pack::pack(&st, writer).map_err(LoadError::from_io)
                        } else {
                            let ph = phonon_weights(snapshot).map_err(|e| LoadError::Corrupt(e.message))?;
                            let fallback = load_parakeet_vocab_from_snapshot(snapshot).ok();
                            let st = PhononParakeetState::new(ph, fallback)
                                .map_err(|e| LoadError::Corrupt(e.to_string()))?;
                            cpu_parakeet_pack::pack(&st, writer).map_err(LoadError::from_io)
                        }
                    })
                    .map_err(load_error_io)?;
                    Ok(())
                }
                Some(Engine::NativeParakeet) => {
                    if stop() {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                    }
                    native_parakeet::ensure_packed_npk(snapshot).map(|_| ()).map_err(io::Error::other)
                }
                Some(Engine::OpenvinoParakeet) => openvino_bridge::prepare_openvino_parakeet(snapshot, stop),
                _ => Ok(()),
            },
            JAIS_ASR => match best {
                Some(Engine::OpenvinoJaisAsr) => {
                    if stop() {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                    }
                    let dir = snapshot.join(".openvino");
                    qwen_graph::build_missing_graphs(snapshot, &dir).map_err(io::Error::other)
                }
                _ => {
                    if stop() {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                    }
                    let packed = snapshot.join(".qasr").join("jais-asr.bin");
                    if !packed.is_file() {
                        if let Some(parent) = packed.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        jais_asr_pack::pack(snapshot, &packed)?;
                    }
                    Ok(())
                }
            },
            name if name == DIARIZER.name || name == SMALL_DIARIZER.name => {
                if stop() {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                }
                if hw.as_ref().is_some_and(|h| h.kind == HardwareKind::Cpu && !h.has_npu) && card::has_cpu_diarizer() {
                    let packed = snapshot.join(cpu_diarizer_pack::PACK_DIRECTORY_NAME).join("diarizer.bin");
                    cpu_diarizer_pack::packed_once(&packed, |writer| cpu_diarizer_pack::pack(snapshot, writer))
                        .map_err(io::Error::other)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// A time from the settings, 0 for never.
    fn seconds(&self, key: &str, default: f64) -> Duration {
        let seconds = self.core.config.read(|data| data.number(key, default, 0.0, 1e9));
        Duration::from_secs_f64(seconds)
    }
}

fn load_error_io(error: LoadError) -> io::Error {
    match error {
        LoadError::Corrupt(msg) => io::Error::new(io::ErrorKind::InvalidData, msg),
        LoadError::System(err) => io::Error::other(err.message),
    }
}

pub fn run_loader_with_timeout(
    model: &str,
    timeout: Duration,
    loader: impl FnOnce() -> Loaded + Send + 'static,
) -> std::result::Result<Loaded, Event> {
    let (tx, rx) = channel();
    if let Err(err) = std::thread::Builder::new().name("engine-load".into()).spawn(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(loader));
        let _ = tx.send(outcome);
    }) {
        return Err(Event::EngineLoadFailed { model: model.to_owned(), error: in_words(&err) });
    }
    match rx.recv_timeout(timeout) {
        Ok(Ok(loaded)) => Ok(loaded),
        Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => {
            log::error!("Loading {model} panicked.");
            Err(Event::EngineLoadFailed { model: model.to_owned(), error: text_in_words("engine load panicked") })
        }
        Err(RecvTimeoutError::Timeout) => {
            drop(rx);
            let secs = timeout.as_secs();
            let error = format!("It took longer than {secs} seconds, so Skryb stopped waiting.");
            log::error!("Loading {model} timed out after {secs}s.");
            Err(Event::EngineLoadFailed { model: model.to_owned(), error })
        }
    }
}

/// Whether the Urdu model has an NPU to run on. Everywhere else it does without OpenVINO.
pub fn urdu_runs_on_openvino(hw: &HardwareProfile) -> bool {
    hw.kind == HardwareKind::Cpu && (hw.has_npu || hw.npu.is_some())
}

fn is_gpu_engine(engine: Engine) -> bool {
    matches!(engine, Engine::NativeQwen3Asr | Engine::NativeParakeet | Engine::NativeJaisAsr | Engine::NativeCohere)
}

fn silero_voice_detector() -> VoiceDetector {
    Arc::new(|samples: &[f32]| {
        let mut vad = Silero::new();
        vad.process(samples)
    })
}

struct CpuPhononDrafter(CpuParakeetAdapter);

impl BackgroundDrafter for CpuPhononDrafter {
    fn load_model(&self) -> Result<()> {
        self.0.load_model()
    }

    fn transcribe_draft(&self, samples: &[f32]) -> Result<String> {
        Ok(self.0.transcribe(samples, &TranscribeOptions::default())?.text)
    }

    fn recording_begins(&self) {
        self.0.recording_begins();
    }

    fn dispose(&self) {
        self.0.dispose();
    }
}

struct QwenSecondReader {
    snapshot: PathBuf,
    prompts: PathBuf,
    on_gpu: bool,
    cuda: bool,
    question_marks: bool,
    load_mark: Arc<skryb_engine::load_mark::LoadMark>,
    slot: Arc<Mutex<Option<Arc<dyn SpeechEngine>>>>,
    #[cfg(test)]
    stand_in: Option<StandIn>,
}

impl QwenSecondReader {
    fn has_room(&self) -> bool {
        #[cfg(test)]
        if self.stand_in.is_some() {
            return true;
        }
        if !self.on_gpu {
            return has_room_for_cpu_second_reader();
        }
        let Some(library) = native_engine_dll(self.cuda).and_then(|dll| Library::open(&dll).ok()) else {
            return false;
        };
        let packed = Qwen::packed_model(&self.snapshot);
        !packed.is_file() || Qwen::has_room_for_packed(library, &packed)
    }
}

impl SecondReaderEngine for QwenSecondReader {
    fn load_model(&mut self) -> Result<()> {
        #[cfg(test)]
        if let Some(stand_in) = &self.stand_in {
            let engine = if self.on_gpu { Engine::NativeQwen3Asr } else { Engine::CpuQwen3Asr };
            *unpoisoned(&self.slot) = Some(stand_in(engine, self.question_marks, None)?);
            return Ok(());
        }
        let engine: Arc<dyn SpeechEngine> = if self.on_gpu {
            let dll = native_engine_dll(self.cuda)
                .ok_or_else(|| EngineError::new("The graphics card library for Qwen3-ASR is missing.".to_owned()))?;
            pack::pack(&self.snapshot, &|| false).map_err(|e| EngineError::new(in_words(&e)))?;
            let _mark = self.load_mark.loading();
            let qwen = Qwen::load(Library::open(&dll)?, &self.snapshot, self.question_marks, Some(&self.prompts))?
                .with_load_mark(Arc::clone(&self.load_mark));
            Arc::new(qwen)
        } else {
            let adapter = CpuQwen3AsrAdapter::new(self.snapshot.clone(), "en", None, None);
            adapter.load_model()?;
            Arc::new(adapter)
        };
        *unpoisoned(&self.slot) = Some(engine);
        Ok(())
    }

    fn recording_begins(&mut self) {
        if let Some(engine) = unpoisoned(&self.slot).as_ref() {
            engine.recording_begins();
        }
    }

    fn packed_file(&self) -> Option<PathBuf> {
        if self.on_gpu {
            Some(Qwen::packed_model(&self.snapshot))
        } else {
            Some(self.snapshot.join(PACK_DIRECTORY_NAME).join("qwen3-asr.bin"))
        }
    }

    fn dispose(&mut self) {
        *unpoisoned(&self.slot) = None;
    }
}

struct SpeechParakeetDecoder {
    engine: Arc<dyn SpeechEngine>,
    turns: Arc<EngineTurns>,
    core: Arc<Core>,
    words: Arc<Words>,
}

impl ParakeetFrameDecoder for SpeechParakeetDecoder {
    fn decode(&self, audio: &[f32], _sample_rate: usize) -> skryb_streaming::Result<ParakeetDecodeOutput> {
        let Some(_turn) = self.turns.dictation() else {
            return Err(StreamingError::NotLoaded(NOT_LOADED.to_owned()));
        };
        let lang = self.core.config.read(|data| {
            data.text("transcription.language")
                .filter(|one| LANGUAGES.iter().any(|(code, _)| code == one))
                .unwrap_or("en")
                .to_owned()
        });
        let pipeline = self.words.pipeline();
        let hotwords = hotword_terms(pipeline.terms());
        self.engine.set_hotwords(&hotwords);
        let opts = TranscribeOptions {
            language: Some(&lang),
            hotwords: &hotwords,
            clean: false,
            ..TranscribeOptions::default()
        };
        let Some(pieces) = self.engine.transcribe_timed(audio, &opts).map_err(|e| StreamingError::Engine(e.message))?
        else {
            return Err(StreamingError::Engine(
                "This speech engine does not provide token timestamps for live text.".to_owned(),
            ));
        };
        let tokens = pieces.into_iter().map(|p| TokenFrame::new(p.piece, p.start_frame, p.end_frame)).collect();
        Ok(ParakeetDecodeOutput::tokens(tokens))
    }
}

/// A big model can take many times as long as the dictation there, so the small one is worth naming.
fn best_on_the_processor(settings: &Settings) -> String {
    if matches!(settings.model_size.as_str(), COHERE | LARGEST_MODEL) && settings.language == "en" {
        return format!("{} is much faster there.", label(SMALLEST_MODEL));
    }
    "Dictation is slower there.".to_owned()
}

/// Whether an engine the settings name can be used. Only a card engine on a PC that has just the processor left can't.
fn can_be_picked(descriptors: &[EngineDescriptor], engine: Engine, hw: &HardwareProfile) -> bool {
    descriptors.iter().any(|d| {
        d.id == engine && d.available && (hw.kind != HardwareKind::Cpu || d.supported_hardware.contains(&hw.kind))
    })
}

fn processor_took_over(settings: &Settings, why: &EngineError) -> String {
    format!("Your processor took over. {} {}", best_on_the_processor(settings), text_in_words(&why.message))
}

/// Memory that a game has taken says nothing about the card.
fn says_the_card_is_broken(failed: &EngineError) -> bool {
    failed.is_gpu() && !failed.message.to_ascii_lowercase().contains("out of memory")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use skryb_core::paths::Paths;
    use skryb_core::time::Stamp;
    use skryb_engine::cached_hardware_detector::CHECKED_BY_KEY;

    use super::*;

    #[test]
    fn all_fourteen_engines_and_all_fifteen_languages_are_supported() {
        assert_eq!(ALL_ENGINES.len(), 14);
        let home = crate::testing::home("engines-lang");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let words = Arc::new(Words::new(&core.paths));
        let engines = Engines::new(Arc::clone(&core), words);

        let descriptors = engines.descriptors();
        assert_eq!(descriptors.len(), 14);
        assert!(descriptors.iter().any(|d| d.id == Engine::NemotronStreaming && d.available && d.supports_streaming));

        for &(code, _) in &LANGUAGES {
            core.config.set("transcription.language", code);
            assert_eq!(engines.language(), code, "expected language {code} to be accepted");
        }
        core.config.set("transcription.language", "xx-invalid");
        assert_eq!(engines.language(), "en");

        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn taking_over_on_the_processor_names_the_small_model_only_where_it_helps() {
        let home = crate::testing::home("engines-took-over");
        let core = Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap();
        let advice = |model: &str, language: &str| {
            core.config.set("transcription.model_size", model);
            core.config.set("transcription.language", language);
            best_on_the_processor(&core.settings())
        };
        assert_eq!(advice(COHERE, "en"), "Phonon 2.5 English is much faster there.");
        assert_eq!(advice(LARGEST_MODEL, "en"), "Phonon 2.5 English is much faster there.");
        assert_eq!(advice(COHERE, "ar"), "Dictation is slower there.");
        assert_eq!(advice(DEFAULT_MODEL, "en"), "Dictation is slower there.");

        assert!(says_the_card_is_broken(&EngineError::gpu("Parakeet didn't start on your graphics card. No device.")));
        assert!(!says_the_card_is_broken(&EngineError::gpu("hipMalloc(&p, n): out of memory")));
        assert!(!says_the_card_is_broken(&EngineError::new("Phonon isn't downloaded.")));
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn gpu_driver_refusal_matches_real_dll_messages_and_ignores_start_errors_and_oom() {
        assert!(
            !EngineError::gpu("Cohere Transcribe stopped with an error. hipMalloc(&p, n): out of memory")
                .is_driver_refused()
        );
        assert!(
            !EngineError::gpu("Qwen3-ASR didn't start on your graphics card. Couldn't open pack file.")
                .is_driver_refused()
        );
        assert!(!EngineError::gpu("Parakeet didn't start on your graphics card. Damaged header.").is_driver_refused());
        assert!(!EngineError::new("CPU failed with hipStreamSynchronize(s): launch failure").is_driver_refused());

        assert!(
            EngineError::gpu("Qwen3-ASR stopped with an error. hipStreamSynchronize(s): unspecified launch failure")
                .is_driver_refused()
        );
        assert!(
            EngineError::gpu("Parakeet stopped with an error. hipStreamSynchronize(s): the launch timed out")
                .is_driver_refused()
        );
        assert!(
            EngineError::gpu(
                "Cohere Transcribe didn't start on your graphics card. hipStreamCreate(&s): invalid device"
            )
            .as_reload()
            .is_driver_refused()
        );
    }

    #[test]
    fn tell_if_missing_leaves_state_unchanged_and_publishes_nothing_on_driver_refusal() {
        let home = crate::testing::home("tell-if-missing");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&events);
        core.bus.subscribe(move |ev| match ev {
            Event::EngineLoadFailed { .. } => unpoisoned(&seen).push("failed".into()),
            Event::EngineLoadCompleted { .. } => unpoisoned(&seen).push("completed".into()),
            _ => {}
        });
        let words = Arc::new(Words::new(&core.paths));
        let engines = Engines::new(Arc::clone(&core), words);

        // First non-driver failure reports missing once.
        let oom =
            EngineError::gpu("Cohere Transcribe didn't start on your graphics card. hipMalloc(&p, n): out of memory")
                .as_reload();
        engines.report_wake_outcome(Err(&oom), true, true, false);
        assert!(engines.is_missing.load(Ordering::Relaxed));
        assert_eq!(*unpoisoned(&events), vec!["failed"]);

        // Subsequent driver refusal in dictation MUST NOT clear `is_missing` or publish `EngineLoadCompleted`.
        let tdr = EngineError::gpu("Cohere Transcribe stopped with an error. hipStreamSynchronize(s): launch failure")
            .as_reload();
        engines.report_wake_outcome(Err(&tdr), true, true, false);
        assert!(engines.is_missing.load(Ordering::Relaxed));
        assert_eq!(*unpoisoned(&events), vec!["failed"]);

        // Actual recovery clears `is_missing` and publishes `EngineLoadCompleted`.
        engines.report_wake_outcome(Ok(()), false, false, false);
        assert!(!engines.is_missing.load(Ordering::Relaxed));
        assert_eq!(*unpoisoned(&events), vec!["failed", "completed"]);

        // In a meeting turn, driver refusal while waking a resting model MUST report missing once too.
        engines.report_wake_outcome(Err(&tdr), true, true, true);
        assert!(engines.is_missing.load(Ordering::Relaxed));
        assert_eq!(*unpoisoned(&events), vec!["failed", "completed", "failed"]);

        let _ = fs::remove_dir_all(home);
    }

    struct Silent;
    impl skryb_streaming::AudioRecorder for Silent {
        fn start_recording(&self, _: Box<dyn Fn(Vec<f32>) + Send + Sync>) -> skryb_streaming::Result<()> {
            Ok(())
        }
        fn stop_recording(&self) -> skryb_streaming::Result<Option<skryb_streaming::AudioSegment>> {
            Ok(None)
        }
    }
    impl skryb_streaming::TextOutputHandler for Silent {
        fn output(&self, _: &str) {}
    }
    impl StreamingEngine for Silent {
        fn load_model(&mut self) -> skryb_streaming::Result<()> {
            Ok(())
        }
        fn is_model_loaded(&self) -> bool {
            true
        }
        fn start_session(&self) -> skryb_streaming::Result<Box<dyn skryb_streaming::StreamingSession>> {
            Err(StreamingError::NotLoaded(String::new()))
        }
        fn dispose(&mut self) {}
    }

    #[test]
    fn a_new_model_waits_for_the_dictation_and_a_failed_one_changes_nothing() {
        let home = crate::testing::home("model-swap");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        core.state.end_loading(false);
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        let (shared, live) =
            (Arc::new(Shared::default()), Arc::new(LiveStreamingController::new(Arc::new(Silent), Arc::new(Silent))));
        engines.attach_dictations(Arc::clone(&shared), Arc::clone(&live));
        let load = |streaming: Option<Result<Box<dyn StreamingEngine>>>| {
            let running = Running { model: "x".into(), engine: "x".into(), device: "auto".into() };
            Loaded { running, seconds: 0.0, batch: Err(EngineError::new("no room")), streaming }
        };

        shared.is_recording.store(true, Ordering::Release);
        std::thread::scope(|scope| {
            let swap = scope.spawn(|| engines.install(load(Some(Ok(Box::new(Silent)))), false));
            std::thread::sleep(Duration::from_millis(250));
            assert!(!live.has_engine() && !swap.is_finished());
            shared.is_recording.store(false, Ordering::Release);
            assert!(swap.join().unwrap().is_ok());
        });
        assert!(live.has_engine());

        assert!(engines.install(load(None), false).is_err());
        assert!(engines.install(load(Some(Err(EngineError::new("no room")))), false).is_err());
        assert!(live.has_engine());

        // After a lost card nothing waits.
        shared.is_recording.store(true, Ordering::Release);
        assert!(engines.install(load(Some(Ok(Box::new(Silent)))), true).is_ok());
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn a_dictation_interrupts_a_meeting_line_that_holds_the_engine() {
        struct Held(Mutex<()>);
        impl SpeechEngine for Held {
            fn is_resting(&self) -> bool {
                let _engine = unpoisoned(&self.0);
                false
            }
            fn transcribe(&self, _: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript> {
                Ok(Transcript::new("Hello.", options.language, 1.0, 0.1))
            }
        }
        let home = crate::testing::home("dictation-first");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        core.state.end_loading(false);
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        let (engine, turns) = (Arc::new(Held(Mutex::new(()))), Arc::new(EngineTurns::new()));
        engines.replace_active(Some(ActiveEngine {
            model_name: "x".into(),
            engine_id: Engine::NativeParakeet,
            engine: Arc::clone(&engine) as Arc<dyn SpeechEngine>,
            second_reader: None,
            turns: Arc::clone(&turns),
            fell_back: None,
        }));
        let line = turns.meeting().unwrap();
        let held = unpoisoned(&engine.0);
        let is_interrupted = std::thread::scope(|scope| {
            scope.spawn(|| engines.read(&[0.0; SAMPLE_RATE], &SoFar::default()).unwrap());
            let started = Instant::now();
            while line.dictations_waiting().load(Ordering::Acquire) == 0 && started.elapsed() < Duration::from_secs(5) {
                std::thread::yield_now();
            }
            let is_interrupted = line.dictations_waiting().load(Ordering::Acquire) > 0;
            drop(held);
            drop(line);
            is_interrupted
        });
        assert!(is_interrupted);
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn transcribe_with_terms_only_hints_prompted_engines_and_filters_qwen_languages() {
        struct RecordingEngine {
            prompted: bool,
            calls: AtomicUsize,
            seen_contexts: Mutex<Vec<Option<String>>>,
            seen_langs: Mutex<Vec<Option<String>>>,
            reply: String,
        }
        impl SpeechEngine for RecordingEngine {
            fn takes_hint(&self) -> bool {
                self.prompted
            }
            fn transcribe(&self, _samples: &[f32], opts: &TranscribeOptions<'_>) -> Result<Transcript> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                unpoisoned(&self.seen_contexts).push(opts.context.map(str::to_owned));
                unpoisoned(&self.seen_langs).push(opts.language.map(str::to_owned));
                Ok(Transcript::new(&self.reply, opts.language, 1.0, 0.1))
            }
        }

        let terms = vec![
            Term { written: "Alice".into(), note: String::new(), heard_as: vec![], phonetic: false },
            Term { written: "Bob".into(), note: String::new(), heard_as: vec![], phonetic: false },
            Term { written: "Carol".into(), note: String::new(), heard_as: vec![], phonetic: false },
        ];
        let long_clip = vec![0.0f32; 3 * SAMPLE_RATE]; // >= 2s

        // 1. Non-hint engine (Cohere/Parakeet/Phonon/Jais): empty 3s clip is NEVER read twice, gets context=None, keeps "fr".
        let cohere_empty = RecordingEngine {
            prompted: false,
            calls: AtomicUsize::new(0),
            seen_contexts: Mutex::new(Vec::new()),
            seen_langs: Mutex::new(Vec::new()),
            reply: String::new(),
        };
        let r_empty = transcribe_with_terms(&cohere_empty, &long_clip, &terms, Some("fr"), false, None).unwrap();
        assert_eq!(r_empty.text, "");
        assert_eq!(cohere_empty.calls.load(Ordering::Relaxed), 1);
        assert_eq!(*unpoisoned(&cohere_empty.seen_contexts), vec![None]);
        assert_eq!(*unpoisoned(&cohere_empty.seen_langs), vec![Some("fr".to_owned())]);

        // 2. Non-hint engine saying three listed names in a row is NEVER discarded or re-read.
        let cohere_names = RecordingEngine {
            prompted: false,
            calls: AtomicUsize::new(0),
            seen_contexts: Mutex::new(Vec::new()),
            seen_langs: Mutex::new(Vec::new()),
            reply: "Alice, Bob, Carol joined the call.".into(),
        };
        let r_names = transcribe_with_terms(&cohere_names, &long_clip, &terms, Some("en"), false, None).unwrap();
        assert_eq!(r_names.text, "Alice, Bob, Carol joined the call.");
        assert_eq!(cohere_names.calls.load(Ordering::Relaxed), 1);
        assert_eq!(*unpoisoned(&cohere_names.seen_contexts), vec![None]);

        // 3. Prompted engine (Qwen3-ASR): gets hint on >=2s clip, drops unsupported "fr" to None, keeps "ar".
        let qwen = RecordingEngine {
            prompted: true,
            calls: AtomicUsize::new(0),
            seen_contexts: Mutex::new(Vec::new()),
            seen_langs: Mutex::new(Vec::new()),
            reply: "Bonjour tout le monde.".into(),
        };
        let _ = transcribe_with_terms(&qwen, &long_clip, &terms, Some("fr"), false, None).unwrap();
        let _ = transcribe_with_terms(&qwen, &long_clip, &terms, Some("ar"), false, None).unwrap();
        assert_eq!(qwen.calls.load(Ordering::Relaxed), 2);
        assert!(unpoisoned(&qwen.seen_contexts).iter().all(Option::is_some));
        assert_eq!(*unpoisoned(&qwen.seen_langs), vec![None, Some("ar".to_owned())]);
    }

    #[test]
    fn streaming_decoder_uses_real_model_tdt_timestamps_across_window_trims_without_pauses() {
        use skryb_engine::speech_engine::TimedPiece;

        // Continuous non-silent audio ramp (no pauses) where each sample carries its absolute index,
        // and the engine reports true TDT token timestamps (varying word durations: 4 frames, 12 frames, 6 frames...).
        // Guessing uniform spacing would misplace trims and drop or repeat words; real model timestamps stay exact.
        struct VariableTempoTimedEngine;
        impl SpeechEngine for VariableTempoTimedEngine {
            fn transcribe(&self, _samples: &[f32], _opts: &TranscribeOptions<'_>) -> Result<Transcript> {
                panic!("SpeechParakeetDecoder must call transcribe_timed, not text-only transcribe");
            }
            fn transcribe_timed(
                &self,
                samples: &[f32],
                _opts: &TranscribeOptions<'_>,
            ) -> Result<Option<Vec<TimedPiece>>> {
                if samples.is_empty() {
                    return Ok(Some(Vec::new()));
                }
                let start_frame = (samples[0].round() as usize) / 1280;
                let window_frames = samples.len() / 1280;
                let end_frame = start_frame + window_frames;
                // Deterministic uneven word schedule spanning > 90s (1200 frames) with zero silence gaps.
                let mut cursor = 0usize;
                let mut idx = 0usize;
                let mut out = Vec::new();
                while cursor < end_frame {
                    let dur = [4usize, 11, 5, 14, 7][idx % 5];
                    let word_end = cursor + dur;
                    if cursor >= start_frame && word_end <= end_frame {
                        out.push(TimedPiece {
                            piece: format!("\u{2581}w{idx}"),
                            start_frame: cursor - start_frame,
                            end_frame: word_end - start_frame,
                        });
                    }
                    cursor = word_end;
                    idx += 1;
                }
                Ok(Some(out))
            }
        }

        let home = crate::testing::home("streaming-tdt-times");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let words = Arc::new(Words::new(&core.paths));
        let decoder: Arc<dyn ParakeetFrameDecoder> = Arc::new(SpeechParakeetDecoder {
            engine: Arc::new(VariableTempoTimedEngine),
            turns: Arc::new(EngineTurns::new()),
            core,
            words,
        });
        let config = ParakeetStreamingConfig {
            cadence_seconds: 0.6,
            max_window_seconds: 30.0,
            device: ParakeetDevice::Gpu,
            ..Default::default()
        };
        let engine = ParakeetStreamingEngine::from_loaded(decoder, config);
        let mut session = engine.start_session().unwrap();
        // Feed 90s of continuous audio in 0.2s chunks.
        let total_samples = 90 * SAMPLE_RATE;
        let step = SAMPLE_RATE / 5;
        let audio: Vec<f32> = (0..total_samples).map(|i| i as f32).collect();
        for chunk in audio.chunks(step) {
            let _ = session.feed(chunk).unwrap();
        }
        let result = session.finalize().unwrap();
        let got: Vec<&str> = result.text.split_whitespace().collect();

        // Compute exact expected sequence for 90s = 1125 frames.
        let mut cursor = 0usize;
        let mut idx = 0usize;
        let mut expected = Vec::new();
        while cursor + [4usize, 11, 5, 14, 7][idx % 5] <= total_samples / 1280 {
            expected.push(format!("w{idx}"));
            cursor += [4usize, 11, 5, 14, 7][idx % 5];
            idx += 1;
        }
        assert_eq!(got.len(), expected.len(), "no word dropped or duplicated across 30s trims");
        assert_eq!(got, expected.iter().map(String::as_str).collect::<Vec<_>>());
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn read_again_rules_handle_arabic_language_preservation_and_hint_echo_retry() {
        struct StubSecondEngine {
            seen_langs: Arc<Mutex<Vec<Option<String>>>>,
            seen_contexts: Arc<Mutex<Vec<Option<String>>>>,
            reply_lang: Arc<Mutex<String>>,
            reply_text: Arc<Mutex<String>>,
            echo_first_hint: Arc<AtomicBool>,
        }
        impl SpeechEngine for StubSecondEngine {
            fn takes_hint(&self) -> bool {
                true
            }
            fn transcribe(&self, _samples: &[f32], opts: &TranscribeOptions<'_>) -> Result<Transcript> {
                unpoisoned(&self.seen_langs).push(opts.language.map(str::to_owned));
                unpoisoned(&self.seen_contexts).push(opts.context.map(str::to_owned));
                if let Some(hint) = opts.context
                    && self.echo_first_hint.swap(false, Ordering::AcqRel)
                {
                    return Ok(Transcript::new(hint, opts.language, 1.0, 0.1));
                }
                let lang = unpoisoned(&self.reply_lang).clone();
                let text = unpoisoned(&self.reply_text).clone();
                Ok(Transcript::new(text, Some(lang.as_str()), 0.99, 0.1))
            }
        }
        struct StubLoader {
            engine: Arc<dyn SpeechEngine>,
            slot: Arc<Mutex<Option<Arc<dyn SpeechEngine>>>>,
        }
        impl SecondReaderEngine for StubLoader {
            fn load_model(&mut self) -> Result<()> {
                *unpoisoned(&self.slot) = Some(Arc::clone(&self.engine));
                Ok(())
            }
            fn dispose(&mut self) {
                *unpoisoned(&self.slot) = None;
            }
        }

        let seen_langs = Arc::new(Mutex::new(Vec::new()));
        let seen_contexts = Arc::new(Mutex::new(Vec::new()));
        let reply_lang = Arc::new(Mutex::new("ar".to_owned()));
        let reply_text = Arc::new(Mutex::new("قراءة ثانية".to_owned()));
        let echo_first_hint = Arc::new(AtomicBool::new(false));
        let engine: Arc<dyn SpeechEngine> = Arc::new(StubSecondEngine {
            seen_langs: Arc::clone(&seen_langs),
            seen_contexts: Arc::clone(&seen_contexts),
            reply_lang: Arc::clone(&reply_lang),
            reply_text: Arc::clone(&reply_text),
            echo_first_hint: Arc::clone(&echo_first_hint),
        });
        let slot: Arc<Mutex<Option<Arc<dyn SpeechEngine>>>> = Arc::new(Mutex::new(None));
        let slot_cl = Arc::clone(&slot);
        let engine_cl = Arc::clone(&engine);
        let reader = SecondReader::new(
            move || Some(Box::new(StubLoader { engine: Arc::clone(&engine_cl), slot: Arc::clone(&slot_cl) })),
            || true,
            Duration::from_secs(5),
        );
        let bundle = SecondReaderBundle { reader, slot };
        let terms = vec![Term { written: "Skryb".into(), note: "app".into(), heard_as: vec![], phonetic: false }];

        // 1. Cohere heard Arabic (prob 0.90): Qwen gets language=None, returns Arabic -> Cohere's Arabic is preserved and settled.
        let cohere_ar = Transcript {
            text: "مرحبا".into(),
            language: Some("ar".into()),
            language_probability: 0.90,
            unsure: true,
            ..Default::default()
        };
        let short_clip = vec![0.1f32; SAMPLE_RATE]; // 1.0s < MIN_HINT_SECONDS -> no hint sent
        let out = read_again(&bundle, &short_clip, &terms, &cohere_ar, || false, Some(Duration::from_secs(5))).unwrap();
        assert_eq!(out.text, "مرحبا");
        assert!(!out.unsure);
        assert_eq!(*unpoisoned(&seen_langs), vec![None]);
        assert_eq!(*unpoisoned(&seen_contexts), vec![None]);

        // 2. Cohere misheard Urdu as Arabic: Qwen gets language=None, returns Hindi/Urdu -> Qwen's Urdu replaces it,
        //    and an echoed hint on a >=2s clip triggers an automatic retry without the hint.
        unpoisoned(&seen_langs).clear();
        unpoisoned(&seen_contexts).clear();
        *unpoisoned(&reply_lang) = "hi".to_owned();
        *unpoisoned(&reply_text) = "aap kaise hain".to_owned();
        echo_first_hint.store(true, Ordering::Release);
        let long_clip = vec![0.1f32; 3 * SAMPLE_RATE]; // 3.0s >= MIN_HINT_SECONDS
        let out2 = read_again(&bundle, &long_clip, &terms, &cohere_ar, || false, Some(Duration::from_secs(5))).unwrap();
        assert_eq!(out2.text, "aap kaise hain");
        assert_eq!(out2.language.as_deref(), Some("hi"));
        assert_eq!(unpoisoned(&seen_contexts).len(), 2);
        assert!(unpoisoned(&seen_contexts)[0].is_some());
        assert_eq!(unpoisoned(&seen_contexts)[1], None);

        bundle.dispose();
    }

    #[test]
    fn force_cpu_load_records_cpu_device_in_running() {
        let home = crate::testing::home("running-device-cpu");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        engines.note_card(HardwareProfile {
            kind: HardwareKind::Amd,
            device_name: "AMD Radeon RX 9060 XT".into(),
            gfx_arch: Some("gfx1200".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: Some("driver".into()),
            hip_device: Some("0".into()),
        });
        let loaded = engines.load_with_device(Some(true));
        assert_eq!(loaded.running.device, "cpu");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn hardware_profile_refreshes_when_hardware_files_updates_detector() {
        use skryb_engine::cached_hardware_detector::{
            CHECKED_BY_KEY, DEVICE_NAME_KEY, FINGERPRINT_KEY, GFX_ARCH_KEY, HIP_DEVICE_KEY, HIP_RUNTIME_KEY, KIND_KEY,
            PROBLEM_KEY,
        };

        let home = crate::testing::home("hw-refresh-cache");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths))));
        engines.note_card(HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: String::new(),
            gfx_arch: None,
            npu: None,
            has_npu: false,
            problem: Some("needs AMD runtime".into()),
            hip_runtime: None,
            hip_device: None,
        });
        let fp = display_adapter_fingerprint();
        core.config.set(KIND_KEY, "cpu");
        core.config.set(DEVICE_NAME_KEY, "");
        core.config.set(GFX_ARCH_KEY, "");
        core.config.set(HIP_RUNTIME_KEY, "");
        core.config.set(HIP_DEVICE_KEY, "");
        core.config.set(PROBLEM_KEY, "needs AMD runtime");
        core.config.set(CHECKED_BY_KEY, VERSION);
        core.config.set(FINGERPRINT_KEY, fp);

        let ready_called = Arc::new(AtomicBool::new(false));
        let ready_cl = Arc::clone(&ready_called);
        let hf = engines.attach_hardware_files(move || {
            ready_cl.store(true, Ordering::Release);
        });
        hf.model_loads();
        core.config.set(KIND_KEY, "amd_rocm");
        core.config.set(DEVICE_NAME_KEY, "AMD Radeon RX 9060 XT");
        core.config.set(GFX_ARCH_KEY, "gfx1200");
        core.config.set(HIP_RUNTIME_KEY, "installed");
        core.config.set(HIP_DEVICE_KEY, "0");
        core.config.set(PROBLEM_KEY, "");
        hf.model_has_loaded();
        assert!(ready_called.load(Ordering::Acquire), "on_ready should fire after hardware upgrade");
        assert_eq!(
            engines.hardware_profile().map(|h| h.kind),
            Some(HardwareKind::Amd),
            "Engines::hardware cache must refresh before on_ready so setup and swap see the new card"
        );
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn swap_times_out_hung_loader_publishes_failure_and_ignores_late_result() {
        let home = crate::testing::home("swap-timeout");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        let (failed_tx, failed_rx) = channel::<String>();
        core.bus.subscribe(move |ev| {
            if let Event::EngineLoadFailed { error, .. } = ev {
                let _ = failed_tx.send(error.clone());
            }
        });

        let (entered_tx, entered_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let (loader_done_tx, loader_done_rx) = channel::<()>();
        // Loader stays blocked until AFTER swap_with returns and publishes EngineLoadFailed:
        // causality (not wall-clock duration) proves swap_with timed out instead of waiting.
        engines.swap_with(Duration::from_millis(50), move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
            let _ = loader_done_tx.send(());
            Loaded {
                running: Running {
                    model: SMALLEST_MODEL.to_owned(),
                    engine: "cpu_parakeet".to_owned(),
                    device: "cpu".to_owned(),
                },
                seconds: 0.35,
                batch: Ok(ActiveEngine {
                    model_name: SMALLEST_MODEL.to_owned(),
                    engine_id: Engine::CpuParakeet,
                    engine: Arc::new(StubEngine),
                    second_reader: None,
                    turns: Arc::new(EngineTurns::new()),
                    fell_back: None,
                }),
                streaming: None,
            }
        });

        entered_rx.recv_timeout(Duration::from_secs(5)).expect("hung loader thread must have started");
        let error = failed_rx.recv_timeout(Duration::from_secs(5)).expect("expected EngineLoadFailed timeout event");
        assert!(error.contains("stopped waiting"), "unexpected timeout message: {error}");
        assert!(loader_done_rx.try_recv().is_err(), "swap_with must return before the hung loader is released");

        let _ = release_tx.send(());
        loader_done_rx.recv_timeout(Duration::from_secs(5)).expect("hung loader finishes after release");
        assert!(engines.active().is_none(), "late result from timed-out load must not become active");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn a_model_picked_while_another_loads_is_loaded_after_it() {
        let home = crate::testing::home("swap-overlap");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths))));
        let loaded = |model: &str| Loaded {
            running: Running { model: model.to_owned(), engine: "cpu_parakeet".to_owned(), device: "cpu".to_owned() },
            seconds: 0.0,
            batch: Ok(ActiveEngine {
                model_name: model.to_owned(),
                engine_id: Engine::CpuParakeet,
                engine: Arc::new(StubEngine),
                second_reader: None,
                turns: Arc::new(EngineTurns::new()),
                fell_back: None,
            }),
            streaming: None,
        };
        let (first, second) = (loaded(SMALLEST_MODEL), loaded("picked-meanwhile"));

        let (started_tx, started) = channel::<()>();
        let (release, released) = channel::<()>();
        let (slow_done_tx, slow_done_rx) = channel::<()>();
        let (pick_done_tx, pick_done_rx) = channel::<()>();
        let busy = Arc::clone(&engines);
        let slow = std::thread::spawn(move || {
            busy.swap_with(Duration::from_secs(10), move || {
                started_tx.send(()).unwrap();
                let _ = released.recv_timeout(Duration::from_secs(5));
                first
            });
            let _ = slow_done_tx.send(());
        });
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        let picking = Arc::clone(&engines);
        let pick = std::thread::spawn(move || {
            picking.swap_with(Duration::from_secs(10), move || second);
            let _ = pick_done_tx.send(());
        });
        // Wait deterministically until the second swap is queued behind the first, rather than sleeping.
        let deadline = Instant::now() + Duration::from_secs(5);
        while engines.swaps_in_flight.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(engines.swaps_in_flight.load(Ordering::Acquire), 2, "second swap must be waiting behind first");
        release.send(()).unwrap();
        slow_done_rx.recv_timeout(Duration::from_secs(5)).expect("first swap finished");
        pick_done_rx.recv_timeout(Duration::from_secs(5)).expect("second swap finished");
        slow.join().unwrap();
        pick.join().unwrap();

        assert_eq!(engines.active_model_name(), "picked-meanwhile");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn the_pill_stops_waiting_for_the_first_model_once_another_one_that_was_picked_is_there() {
        let home = crate::testing::home("picked-before-the-first");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        let setup = crate::setup::Setup::new(false);
        let app = crate::app::App::new(Arc::clone(&core), Arc::clone(&engines), words, setup).unwrap();
        app.parts.overlay.model_loading(true);
        let picked = |model| move || loaded_on(Engine::CpuCohere, model, Arc::new(StubEngine));

        let fails = move || Loaded { batch: Err(EngineError::incomplete()), ..picked(COHERE)() };
        assert!(!engines.swap_with(Duration::from_secs(10), fails));
        assert!(core.state.is_loading() && app.parts.overlay.is_model_loading(), "the first one is still on its way");

        assert!(engines.swap_with(Duration::from_secs(10), picked(COHERE_NANO)));
        assert!(!core.state.is_loading() && !app.parts.overlay.is_model_loading());
        app.say_goodbye();
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn is_swapping_is_true_during_swap_and_swap_to_processor() {
        let home = crate::testing::home("is-swapping");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths))));
        assert!(!engines.is_swapping());

        let mk_loaded = |model: &str| Loaded {
            running: Running { model: model.to_owned(), engine: "cpu_parakeet".to_owned(), device: "cpu".to_owned() },
            seconds: 0.0,
            batch: Ok(ActiveEngine {
                model_name: model.to_owned(),
                engine_id: Engine::CpuParakeet,
                engine: Arc::new(StubEngine),
                second_reader: None,
                turns: Arc::new(EngineTurns::new()),
                fell_back: None,
            }),
            streaming: None,
        };

        // 1) During swap_with
        let (entered_tx, entered_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let e1 = Arc::clone(&engines);
        let m1 = mk_loaded(SMALLEST_MODEL);
        let t1 = std::thread::spawn(move || {
            e1.swap_with(Duration::from_secs(10), move || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
                m1
            });
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("swap_with entered");
        let during_swap = engines.is_swapping();
        let _ = release_tx.send(());
        t1.join().unwrap();
        assert!(during_swap, "is_swapping must be true while swap_with is running");
        assert!(!engines.is_swapping(), "is_swapping must clear after swap_with finishes");

        // 2) During swap_to_processor_with
        let (entered2_tx, entered2_rx) = channel::<()>();
        let (release2_tx, release2_rx) = channel::<()>();
        let e2 = Arc::clone(&engines);
        let m2 = mk_loaded(SMALLEST_MODEL);
        let t2 = std::thread::spawn(move || {
            let why = EngineError::gpu("The graphics card stopped answering.");
            e2.swap_to_processor_with(
                Duration::from_secs(10),
                |_| true,
                &why,
                move || {
                    let _ = entered2_tx.send(());
                    let _ = release2_rx.recv_timeout(Duration::from_secs(5));
                    m2
                },
            )
        });
        entered2_rx.recv_timeout(Duration::from_secs(5)).expect("swap_to_processor_with entered");
        let during_cpu_swap = engines.is_swapping();
        let _ = release2_tx.send(());
        assert!(t2.join().unwrap().is_ok());
        assert!(during_cpu_swap, "is_swapping must be true while swap_to_processor_with is running");
        let told = engines.fell_back().expect("the window is told why everything is slower now");
        assert_eq!(told, "Your processor took over. Dictation is slower there. The graphics card stopped answering.");
        assert_eq!(engines.device_info().1.as_deref(), Some(told.as_str()));

        // 3) Somebody picked another model since the card failed: that one stays.
        let failed = mk_loaded(SMALLEST_MODEL).batch.unwrap();
        let why = EngineError::gpu("hipErrorDeviceLost");
        engines.leave_card_for(&failed, &why).unwrap();
        assert_eq!(engines.fell_back(), Some(told));
        assert!(!engines.is_swapping(), "is_swapping must clear after swap_to_processor_with finishes");

        let _ = fs::remove_dir_all(home);
    }

    /// The card stops answering in the middle of a dictation, once the test says so.
    struct LosesTheCard {
        reading: std::sync::mpsc::Sender<()>,
        fail: Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl SpeechEngine for LosesTheCard {
        fn transcribe(&self, samples: &[f32], _: &TranscribeOptions<'_>) -> Result<Transcript> {
            if samples.len() >= SAMPLE_RATE {
                let _ = self.reading.send(());
                let _ = unpoisoned(&self.fail).recv_timeout(Duration::from_secs(5));
            }
            Err(EngineError::gpu("The model stopped. hipStreamSynchronize(s): the launch timed out"))
        }
    }

    fn loaded_on(engine_id: Engine, model: &str, engine: Arc<dyn SpeechEngine>) -> Loaded {
        Loaded {
            running: Running {
                model: model.to_owned(),
                engine: engine_id.name().to_owned(),
                device: "auto".to_owned(),
            },
            seconds: 0.0,
            batch: Ok(ActiveEngine {
                model_name: model.to_owned(),
                engine_id,
                engine,
                second_reader: None,
                turns: Arc::new(EngineTurns::new()),
                fell_back: None,
            }),
            streaming: None,
        }
    }

    /// The app in the middle of a dictation on a card that is about to stop answering, and just after a restart for one.
    struct AboutToLoseTheCard {
        app: Arc<crate::app::App>,
        home: PathBuf,
        fail: std::sync::mpsc::Sender<()>,
        told: std::sync::mpsc::Receiver<Event>,
    }

    impl AboutToLoseTheCard {
        fn new(name: &str) -> Self {
            let home = crate::testing::home(name);
            let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
            core.state.end_loading(false);
            fs::create_dir_all(&core.paths.local).unwrap();
            fs::write(core.paths.local.join("restarted-for-the-card.txt"), "").unwrap();
            let words = Arc::new(Words::new(&core.paths));
            let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
            // Nothing here looks at the real card.
            engines.set_test_hardware(HardwareProfile {
                kind: HardwareKind::Cpu,
                device_name: "CPU".into(),
                gfx_arch: None,
                npu: None,
                has_npu: false,
                problem: None,
                hip_runtime: None,
                hip_device: None,
            });
            engines.probed_this_run.store(true, Ordering::Release);
            let (reading, is_reading) = channel();
            let (fail, failing) = channel();
            let lost = LosesTheCard { reading, fail: Mutex::new(failing) };
            engines.replace_active(loaded_on(Engine::NativeCohere, COHERE, Arc::new(lost)).batch.ok());
            let (tell, told) = channel();
            core.bus.subscribe(move |event| drop(tell.send(event.clone())));
            let app = crate::app::App::new(core, engines, words, crate::setup::Setup::new(false)).unwrap();
            app.attach_lost_card(|_| {});
            app.dictations.ask(crate::dictation::Ask::Again(Arc::new(vec![0.25; SAMPLE_RATE])));
            is_reading.recv_timeout(Duration::from_secs(5)).expect("the dictation is being read");
            Self { app, home, fail, told }
        }

        /// The next event that `is_it`, or none within 5 s.
        fn wait_for(&self, is_it: impl Fn(&Event) -> bool) -> Option<Event> {
            let until = Instant::now() + Duration::from_secs(5);
            while let Ok(event) = self.told.recv_timeout(until.saturating_duration_since(Instant::now())) {
                if is_it(&event) {
                    return Some(event);
                }
            }
            None
        }

        /// The processor begins to load its model, and has it once the test says so.
        fn take_over(&self) -> (std::sync::mpsc::Sender<()>, std::thread::JoinHandle<Result<()>>) {
            let engines = Arc::clone(&self.app.engines);
            let (loading, is_loading) = channel();
            let (load, may_load) = channel::<()>();
            let taking_over = std::thread::spawn(move || {
                let why = EngineError::gpu("The graphics card stopped answering.");
                engines.swap_to_processor_with(
                    Duration::from_secs(10),
                    |_| true,
                    &why,
                    move || {
                        loading.send(()).unwrap();
                        let _ = may_load.recv_timeout(Duration::from_secs(5));
                        loaded_on(Engine::CpuCohere, COHERE, Arc::new(StubEngine))
                    },
                )
            });
            is_loading.recv_timeout(Duration::from_secs(5)).unwrap();
            (load, taking_over)
        }

        fn wait_for_the_swaps(&self) {
            let until = Instant::now() + Duration::from_secs(5);
            while self.app.engines.is_swapping() {
                assert!(Instant::now() < until, "a swap never ends");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    impl Drop for AboutToLoseTheCard {
        fn drop(&mut self) {
            self.app.say_goodbye();
            let _ = fs::remove_dir_all(&self.home);
        }
    }

    #[test]
    fn a_card_that_fails_while_a_picked_model_loads_or_waits_ends_the_dictation_at_once() {
        for (is_loaded, on_card) in [(true, true), (true, false), (false, true), (false, false)] {
            let case = AboutToLoseTheCard::new("card-fails-in-swap");
            let engines = Arc::clone(&case.app.engines);
            let (loading, is_loading) = channel();
            let (load, may_load) = channel::<()>();
            let picked = if on_card { Engine::NativeCohere } else { Engine::CpuCohere };
            let picking = std::thread::spawn({
                let engines = Arc::clone(&engines);
                move || {
                    engines.swap_with(Duration::from_secs(10), move || {
                        loading.send(()).unwrap();
                        let _ = may_load.recv_timeout(Duration::from_secs(10));
                        loaded_on(picked, COHERE_NANO, Arc::new(StubEngine))
                    })
                }
            });
            is_loading.recv_timeout(Duration::from_secs(5)).unwrap();
            if is_loaded {
                load.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(150)); // by now it waits for the end of the dictation
            }
            case.fail.send(()).unwrap();
            let failed = case.wait_for(|event| matches!(event, Event::TranscriptionFailed { .. }));
            assert!(
                matches!(failed, Some(Event::TranscriptionFailed { recoverable: true, .. })),
                "loaded {is_loaded}, on the card {on_card}: the dictation never ended ({failed:?})"
            );
            if !is_loaded {
                load.send(()).unwrap();
            }
            let is_there = |event: &Event| matches!(event, Event::EngineLoadCompleted { model } if !model.is_empty());
            assert!(case.wait_for(is_there).is_some(), "the picked model is used");
            assert!(picking.join().unwrap());
            if on_card {
                // The processor has nothing to load in this folder, but it tried.
                assert!(case.wait_for(|event| matches!(event, Event::EngineLoadFailed { .. })).is_some());
            }
            case.wait_for_the_swaps();
            assert_eq!(engines.active_model_name(), COHERE_NANO);
            // The processor has nothing to take over from.
            if !on_card {
                engines.leave_lost_card().unwrap();
                assert!(case.told.try_iter().all(|event| !matches!(event, Event::EngineLoadStarted { .. })));
            }
        }
    }

    #[test]
    fn a_model_picked_while_the_processor_takes_over_waits_for_the_dictation_and_wins() {
        let case = AboutToLoseTheCard::new("pick-in-takeover");
        let engines = Arc::clone(&case.app.engines);
        let (load, taking_over) = case.take_over();
        let picking = std::thread::spawn({
            let engines = Arc::clone(&engines);
            move || {
                engines.swap_with(Duration::from_secs(10), || {
                    loaded_on(Engine::CpuCohere, COHERE_NANO, Arc::new(StubEngine))
                })
            }
        });
        load.send(()).unwrap();
        // The takeover waits for nobody: what the dictation is read with gets nothing done any more.
        taking_over.join().unwrap().unwrap();
        assert_eq!(engines.active_model_name(), COHERE);
        case.fail.send(()).unwrap();
        assert!(case.wait_for(|event| matches!(event, Event::TranscriptionFailed { .. })).is_some());
        assert!(picking.join().unwrap());
        case.wait_for_the_swaps();
        assert_eq!((engines.active_model_name().as_str(), engines.fell_back()), (COHERE_NANO, None));
    }

    #[test]
    fn what_is_said_while_the_processor_takes_over_is_read_by_it() {
        let case = AboutToLoseTheCard::new("said-in-takeover");
        let (load, taking_over) = case.take_over();
        case.fail.send(()).unwrap();
        let is_over =
            |event: &Event| matches!(event, Event::TranscriptionFailed { .. } | Event::TranscriptionCompleted { .. });
        assert!(matches!(case.wait_for(is_over), Some(Event::TranscriptionFailed { .. })));
        case.app.dictations.ask(crate::dictation::Ask::Again(Arc::new(vec![0.25; SAMPLE_RATE])));
        case.fail.send(()).unwrap(); // the card would fail that one too
        std::thread::sleep(Duration::from_millis(50));
        load.send(()).unwrap();
        taking_over.join().unwrap().unwrap();
        let read = case.wait_for(is_over);
        assert!(matches!(&read, Some(Event::TranscriptionCompleted { text, .. }) if text == "ok"), "{read:?}");
    }

    fn radeon() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::Amd,
            device_name: "Radeon".into(),
            gfx_arch: Some("gfx1200".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    /// A PC with `hardware` and `available` engines, where `stand_in` is loaded in place of each of `models`.
    fn engines_with(
        home: &Path,
        hardware: HardwareProfile,
        available: &[Engine],
        models: &[&str],
        stand_in: impl Fn(Engine, bool, Option<ExternalDrafter>) -> Result<Arc<dyn SpeechEngine>> + Send + Sync + 'static,
    ) -> Arc<Engines> {
        let core = Arc::new(Core::open(Paths::at(home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        for model in models {
            crate::testing::install_stub(&core.paths.models(), model);
        }
        TEST_ENGINES.set(Some(skryb_core::models::descriptors_for(available)));
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        engines.set_test_hardware(hardware);
        engines.probed_this_run.store(true, Ordering::Release);
        *unpoisoned(&engines.stand_in) = Some(Arc::new(stand_in));
        Arc::new(engines)
    }

    #[test]
    fn a_meetings_own_qwen_writes_question_marks_and_one_that_helps_cohere_does_as_dictation_is_set() {
        let home = crate::testing::home("question-marks");
        let loaded: Arc<Mutex<Vec<(Engine, bool)>>> = Arc::default();
        let seen = Arc::clone(&loaded);
        let engines = engines_with(
            &home,
            radeon(),
            &[Engine::NativeQwen3Asr, Engine::NativeCohere],
            &[COHERE, LARGEST_MODEL],
            move |engine, question_marks, _| {
                unpoisoned(&seen).push((engine, question_marks));
                Ok(Arc::new(StubEngine))
            },
        );
        let loads = || std::mem::take(&mut *unpoisoned(&loaded));
        let read_beside = |active: &ActiveEngine| {
            let second = active.second_reader.as_ref().expect("Cohere has a second reader");
            second
                .read_with_terms(vec![0.1; 16_000], Vec::new(), None, || false, Some(Duration::from_secs(5)))
                .unwrap();
            second.dispose();
        };

        for asked in [false, true] {
            engines.core.config.set("transcription.question_marks", asked);
            engines.load_for_meeting(LARGEST_MODEL, false).unwrap();
            assert_eq!(loads(), [(Engine::NativeQwen3Asr, true)], "a meeting's own model, with the setting at {asked}");

            read_beside(&engines.load_for_meeting(COHERE, false).unwrap());
            assert!(loads().contains(&(Engine::NativeQwen3Asr, true)), "beside a meeting's own Cohere");

            engines.core.config.set("transcription.model_size", COHERE);
            read_beside(&engines.load().batch.unwrap());
            assert!(loads().contains(&(Engine::NativeQwen3Asr, asked)), "beside the Cohere of dictation");
        }
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn a_pytorch_engine_picked_in_an_older_skryb_gives_way_to_automatic() {
        let home = crate::testing::home("missing-engine");
        for (picked, kept) in [(Engine::NanoParakeet, "auto"), (Engine::NativeParakeet, "native_parakeet")] {
            let here = |engine: Engine| EngineDescriptor {
                available: engine == Engine::NativeParakeet,
                ..engine.descriptor()
            };
            TEST_ENGINES.set(Some(ALL_ENGINES.map(here).to_vec()));
            let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
            core.config.set("transcription.engine", picked.name());
            let _engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
            assert_eq!(core.settings().engine, kept, "{picked:?}");
        }
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn openvino_comes_along_with_the_urdu_model_where_an_npu_runs_it() {
        let home = crate::testing::home("urdu-openvino");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        let with = |kind: HardwareKind, has_npu: bool| {
            engines.set_test_hardware(HardwareProfile { kind, has_npu, gfx_arch: None, ..radeon() });
            engines.comes_along_bytes(&ROMAN_URDU)
        };
        assert!(with(HardwareKind::Cpu, true) > 80_000_000);
        assert_eq!(with(HardwareKind::Cpu, false), 0, "the processor runs it itself");
        assert_eq!(with(HardwareKind::Amd, true), 0, "and so does a card");

        let libs = core.paths.models().join("openvino").join("libs");
        fs::create_dir_all(&libs).unwrap();
        fs::write(libs.join("openvino_c.dll"), "").unwrap();
        assert_eq!(with(HardwareKind::Cpu, true), 0, "it is here already");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn dictations_model_drafts_for_a_meetings_own_one_unless_it_is_the_same() {
        let home = crate::testing::home("meeting-drafts");
        let drafters: Arc<Mutex<Vec<Option<ExternalDrafter>>>> = Arc::default();
        let seen = Arc::clone(&drafters);
        let processor = HardwareProfile { kind: HardwareKind::Cpu, has_npu: true, gfx_arch: None, ..radeon() };
        let engines =
            engines_with(&home, processor, &[Engine::OpenvinoQwen3Asr], &[LARGEST_MODEL], move |_, _, drafter| {
                unpoisoned(&seen).push(drafter);
                Ok(Arc::new(StubEngine))
            });
        let drafter_beside = |dictation: Option<&str>| {
            let active =
                dictation.map(|model| loaded_on(Engine::OpenvinoParakeet, model, Arc::new(StubEngine)).batch.unwrap());
            engines.replace_active(active);
            engines.load_for_meeting(LARGEST_MODEL, false).unwrap();
            unpoisoned(&drafters).pop().unwrap()
        };
        assert!(drafter_beside(None).is_none(), "there is nobody to draft");
        assert!(drafter_beside(Some(LARGEST_MODEL)).is_none(), "that one has failed, or the meeting would use it");
        let drafter = drafter_beside(Some(SMALLEST_MODEL)).expect("dictation's model drafts");
        assert_eq!(drafter(&[0.1; 1600]), "ok");
        engines.replace_active(None);
        assert_eq!(drafter(&[0.1; 1600]), "", "the meeting goes on without a draft while another model loads");
        let _ = fs::remove_dir_all(home);
    }

    /// A PC where the card can't take Jais-ASR.
    fn engines_where_jais_fails(home: &Path, available: &[Engine]) -> Arc<Engines> {
        let engines = engines_with(home, radeon(), available, &[JAIS_ASR], |engine, _, _| match engine {
            Engine::NativeJaisAsr => Err(EngineError::gpu("Jais-ASR didn't start on your graphics card. Damaged.")),
            _ => Ok(Arc::new(StubEngine)),
        });
        engines.core.config.set("transcription.model_size", JAIS_ASR);
        engines.core.config.set(CHECKED_BY_KEY, "test");
        engines
    }

    #[test]
    fn jais_goes_on_with_openvino_when_the_card_cannot_load_it() {
        let home = crate::testing::home("jais-falls-back");
        let engines = engines_where_jais_fails(&home, &[Engine::NativeJaisAsr, Engine::OpenvinoJaisAsr]);
        let loaded = engines.load();
        assert_eq!(loaded.running.device, "cpu");
        let active = loaded.batch.unwrap();
        assert_eq!(active.engine_id, Engine::OpenvinoJaisAsr);
        assert_eq!(
            active.fell_back.as_deref(),
            Some(
                "Your processor took over. Dictation is slower there. Jais-ASR didn't start on your graphics card. Damaged."
            )
        );
        let checked_by = engines.core.config.read(|data| data.text(CHECKED_BY_KEY).map(str::to_owned));
        assert_eq!(checked_by, None, "the next start tries the card again");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn without_openvino_jais_says_why_the_card_failed() {
        let home = crate::testing::home("jais-without-openvino");
        let engines = engines_where_jais_fails(&home, &[Engine::NativeJaisAsr]);
        TEST_ENGINES.with_borrow_mut(|engines| {
            let mut openvino = Engine::OpenvinoJaisAsr.descriptor();
            (openvino.available, openvino.comes_along) = (false, true);
            engines.as_mut().unwrap().push(openvino);
        });
        let error = engines.load().batch.err().expect("nothing else here runs it");
        assert_eq!(error.message, "Jais-ASR didn't start on your graphics card. Damaged.");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn jais_leaves_a_card_that_fails_as_it_warms_up_only_when_openvino_is_here() {
        struct FailsOnTheCard;
        impl SpeechEngine for FailsOnTheCard {
            fn transcribe(&self, _: &[f32], _: &TranscribeOptions<'_>) -> Result<Transcript> {
                Err(EngineError::gpu("Jais-ASR stopped with an error. hipStreamSynchronize(s): launch failure"))
            }
        }
        for (openvino, runs_on) in [(false, Engine::NativeJaisAsr), (true, Engine::OpenvinoJaisAsr)] {
            let home = crate::testing::home("jais-warm-up");
            let engines = engines_where_jais_fails(&home, &[]);
            // The model loads on a thread of its own, which looks for what is really here.
            TEST_ENGINES.set(None);
            if openvino {
                let libs = engines.core.paths.models().join("openvino").join("libs");
                fs::create_dir_all(&libs).unwrap();
                fs::write(libs.join("openvino_c.dll"), "").unwrap();
            }
            let failing = loaded_on(Engine::NativeJaisAsr, JAIS_ASR, Arc::new(FailsOnTheCard)).batch.unwrap();
            engines.replace_active(Some(failing.clone()));
            engines.run_warmup_for(&failing);
            assert_eq!(engines.active().unwrap().engine_id, runs_on, "with OpenVINO here: {openvino}");
            let _ = fs::remove_dir_all(home);
        }
    }

    struct StubEngine;
    impl SpeechEngine for StubEngine {
        fn transcribe(&self, _samples: &[f32], _opts: &TranscribeOptions<'_>) -> Result<Transcript> {
            Ok(Transcript::new("ok", Some("en"), 1.0, 0.01))
        }
    }

    #[test]
    fn forced_cpu_ignores_pinned_gpu_engine_in_settings() {
        let home = crate::testing::home("forced-cpu-pinned");
        TEST_ENGINES.set(Some(skryb_core::models::descriptors_for(&[Engine::NativeCohere, Engine::CpuCohere])));
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths))));
        let cpu_hw = HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: "CPU".into(),
            gfx_arch: None,
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        let model = Model::find(skryb_core::models::COHERE_NANO).unwrap();
        let picked = engines
            .pick_engine_for(model, &cpu_hw, Some(Engine::NativeCohere.name()))
            .expect("must pick CPU Cohere when CPU is forced despite pinned GPU engine");
        assert_eq!(picked, Engine::CpuCohere, "CPU mode must not pick GPU-only NativeCohere");

        let mut settings = core.settings();
        settings.model_size = skryb_core::models::COHERE_NANO.to_owned();
        settings.engine = Engine::NativeCohere.name().to_owned();
        let resolved = engines.resolve_engine_for_settings(&settings, &cpu_hw);
        assert_eq!(resolved, Some(Engine::CpuCohere), "resolve_engine_for_settings must respect hw.kind == Cpu");

        // Somebody who picked the processor on a PC with a card keeps it.
        let card = HardwareProfile { kind: HardwareKind::Amd, gfx_arch: Some("gfx1200".into()), ..cpu_hw };
        settings.engine = Engine::CpuCohere.name().to_owned();
        assert_eq!(engines.resolve_engine_for_settings(&settings, &card), Some(Engine::CpuCohere));
        assert_eq!(engines.pick_engine_for(model, &card, Some(&settings.engine)).unwrap(), Engine::CpuCohere);
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn tell_if_missing_reports_meeting_driver_refusal_and_keeps_missing_on_non_reload_error() {
        let home = crate::testing::home("tell-if-missing");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths))));
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_sub = Arc::clone(&seen);
        core.bus.subscribe(move |ev| match ev {
            Event::EngineLoadFailed { error, .. } => unpoisoned(&seen_sub).push(format!("failed:{error}")),
            Event::EngineLoadCompleted { .. } => unpoisoned(&seen_sub).push("completed".into()),
            _ => {}
        });

        // 1) A meeting turn hitting a reload error caused by a driver refusal MUST publish EngineLoadFailed once.
        let driver_err = EngineError::as_reload(EngineError::gpu("hipErrorDeviceLost"));
        engines.report_wake_outcome(Err(&driver_err), true, true, true);
        engines.report_wake_outcome(Err(&driver_err), true, true, true);
        assert_eq!(
            unpoisoned(&seen).iter().filter(|s| s.starts_with("failed:")).count(),
            1,
            "meeting wake failure must publish EngineLoadFailed exactly once: {:?}",
            *unpoisoned(&seen)
        );

        // 2) A subsequent non-reload error must NOT clear is_missing or publish EngineLoadCompleted.
        let other_err = EngineError::new("transient decode error");
        engines.report_wake_outcome(Err(&other_err), false, false, false);
        assert_eq!(
            unpoisoned(&seen).iter().filter(|s| s.as_str() == "completed").count(),
            0,
            "non-reload error must never publish EngineLoadCompleted: {:?}",
            *unpoisoned(&seen)
        );

        // 3) Once a wake succeeds, EngineLoadCompleted is published once to clear the notice.
        engines.report_wake_outcome(Ok(()), true, false, true);
        assert_eq!(unpoisoned(&seen).iter().filter(|s| s.as_str() == "completed").count(), 1);
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn detect_hardware_reprobes_when_checked_by_is_old_or_forgotten() {
        let home = crate::testing::home("detect-reprobe-version");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        // Seed saved hardware profile for current fingerprint with an OLD checked_by version (simulating an app update).
        core.config.change(|data| {
            data.set("hardware.probe.fingerprint", "GPU-FP-1");
            data.set("hardware.probe.kind", "cpu");
            data.set("hardware.probe.device_name", "CPU");
            data.set("hardware.probe.problem", "Old driver crashed.");
            data.set("hardware.probe.checked_by", "0.41.0");
        });
        let trials = Arc::new(AtomicUsize::new(0));
        let trials_hook = Arc::clone(&trials);
        let detector = Arc::new(crate::card::HardwareDetector::with_test_hooks(
            Arc::clone(&core.config),
            core.paths.models(),
            core.paths.local.clone(),
            || "0.42.1".to_owned(),
            || "GPU-FP-1".to_owned(),
            move |_| {
                trials_hook.fetch_add(1, Ordering::AcqRel);
                Some(skryb_engine::driver_hardware_detector::HardwareProfile {
                    kind: skryb_engine::driver_hardware_detector::HardwareKind::AmdRocm,
                    device_name: "AMD Radeon RX 9060 XT".into(),
                    gfx_arch: Some("gfx1200".into()),
                    npu: None,
                    has_npu: false,
                    problem: None,
                    hip_runtime: Some("driver".into()),
                    hip_device: Some("0".into()),
                })
            },
        ));
        let engines = Arc::new(Engines::with_detector(Arc::clone(&core), Arc::new(Words::new(&core.paths)), detector));
        // peek_profile gave the remembered profile immediately without blocking startup:
        assert_eq!(engines.hardware_profile().unwrap().kind, HardwareKind::Cpu);
        assert_eq!(trials.load(Ordering::Acquire), 0);

        // First detect_hardware() must validate checked_by and re-try the card!
        let detected = engines.detect_hardware();
        assert_eq!(
            trials.load(Ordering::Acquire),
            1,
            "stale checked_by must trigger driver trial on detect_hardware()"
        );
        assert_eq!(detected.kind, HardwareKind::Amd, "updated app must rediscover working card");

        // Second detect_hardware() in the same process uses the validated result without re-probing.
        let _ = engines.detect_hardware();
        assert_eq!(trials.load(Ordering::Acquire), 1);
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn warm_up_in_background_decodes_silence_and_triggers_cpu_fallback_on_gpu_error() {
        let home = crate::testing::home("bg-warmup");
        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths))));

        let (saw_len_tx, saw_len_rx) = channel::<usize>();
        struct WarmupProbeEngine(std::sync::mpsc::Sender<usize>);
        impl SpeechEngine for WarmupProbeEngine {
            fn transcribe(&self, samples: &[f32], _opts: &TranscribeOptions<'_>) -> Result<Transcript> {
                let _ = self.0.send(samples.len());
                Ok(Transcript::new("", Some("en"), 1.0, 0.01))
            }
        }
        engines.install_test_active(ActiveEngine {
            model_name: SMALLEST_MODEL.to_owned(),
            engine_id: Engine::CpuParakeet,
            engine: Arc::new(WarmupProbeEngine(saw_len_tx)),
            second_reader: None,
            turns: Arc::new(EngineTurns::new()),
            fell_back: None,
        });
        engines.warm_up_in_background();
        let len = saw_len_rx.recv_timeout(Duration::from_secs(5)).expect("background warmup must invoke transcribe");
        assert_eq!(len, WARM_UP, "warmup must feed 2s silence ({WARM_UP} samples)");

        // GPU error during warmup must trigger swap_to_processor (EngineLoadStarted + forget_trial).
        let (swap_tx, swap_rx) = channel::<()>();
        core.bus.subscribe(move |ev| {
            if matches!(ev, Event::EngineLoadStarted { .. }) {
                let _ = swap_tx.send(());
            }
        });
        struct BrokenGpuWarmup;
        impl SpeechEngine for BrokenGpuWarmup {
            fn transcribe(&self, _samples: &[f32], _opts: &TranscribeOptions<'_>) -> Result<Transcript> {
                Err(EngineError::gpu("hipErrorDeviceLost"))
            }
        }
        engines.install_test_active(ActiveEngine {
            model_name: SMALLEST_MODEL.to_owned(),
            engine_id: Engine::NativeParakeet,
            engine: Arc::new(BrokenGpuWarmup),
            second_reader: None,
            turns: Arc::new(EngineTurns::new()),
            fell_back: None,
        });
        engines.warm_up_in_background();
        swap_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GPU failure during background warmup must start processor takeover immediately");

        // The same when somebody dictates in the middle of it: their dictation fails on that card as well.
        struct BreaksForDictation(std::sync::mpsc::Sender<()>);
        impl SpeechEngine for BreaksForDictation {
            fn transcribe(&self, _samples: &[f32], opts: &TranscribeOptions<'_>) -> Result<Transcript> {
                let _ = self.0.send(());
                let give_up = Instant::now() + Duration::from_secs(5);
                while !opts.so_far.is_some_and(SoFar::is_dropped) && Instant::now() < give_up {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(EngineError::gpu("hipErrorOutOfMemory: out of memory"))
            }
        }
        while swap_rx.recv_timeout(Duration::from_millis(200)).is_ok() || engines.is_swapping() {}
        let (began_tx, began) = channel();
        let turns = Arc::new(EngineTurns::new());
        engines.install_test_active(ActiveEngine {
            model_name: SMALLEST_MODEL.to_owned(),
            engine_id: Engine::NativeParakeet,
            engine: Arc::new(BreaksForDictation(began_tx)),
            second_reader: None,
            turns: Arc::clone(&turns),
            fell_back: None,
        });
        engines.warm_up_in_background();
        began.recv_timeout(Duration::from_secs(5)).expect("the warm-up began");
        drop(turns.dictation());
        swap_rx.recv_timeout(Duration::from_secs(5)).expect("the processor takes over all the same");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn broken_openvino_falls_back_to_next_cpu_engine_when_loading_batch_model() {
        let home = crate::testing::home("ov-fallback-cpu");
        let models_dir = home.join("models");
        TEST_ENGINES.set(Some(skryb_core::models::descriptors_for(&[Engine::OpenvinoParakeet, Engine::CpuParakeet])));
        // Seed a fake openvino_c.dll that LoadLibrary will refuse,
        // and seed an installed Phonon 2.5 snapshot so OpenvinoParakeet is picked on an NPU profile.
        let ov_dir = models_dir.join("openvino").join("libs");
        fs::create_dir_all(&ov_dir).unwrap();
        fs::write(ov_dir.join("openvino_c.dll"), b"not-a-real-dll").unwrap();
        let phonon = Model::find(SMALLEST_MODEL).unwrap();
        let repo_dir = models_dir.join(format!("models--{}", phonon.repo.replace('/', "--")));
        let snap = repo_dir.join("snapshots").join(phonon.revision);
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(repo_dir.join("refs")).unwrap();
        fs::write(repo_dir.join("refs").join("main"), phonon.revision).unwrap();
        fs::write(snap.join("config.json"), b"{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"stub").unwrap();

        let core = Arc::new(Core::open(Paths::at(&home), "test", Stamp::now(), &ALL_ENGINES).unwrap());
        let engines = Engines::new(Arc::clone(&core), Arc::new(Words::new(&core.paths)));
        let npu_hw = HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: "Intel Core Ultra".into(),
            gfx_arch: None,
            npu: Some("FD3E".into()),
            has_npu: true,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        let mut settings = core.settings();
        settings.model_size = SMALLEST_MODEL.to_owned();
        settings.engine = "openvino_parakeet".to_owned();
        // OpenVINO fails to load because the DLL is corrupt; load_batch_engine must attempt the next CPU engine
        // (CpuParakeet) instead of stopping at OpenVINO's error.
        let err = engines.load_batch_engine(&settings, &npu_hw).err().expect("stub snapshot fails after fallback");
        assert!(
            !err.message.contains("openvino_c.dll") && !err.message.contains("OpenVINO"),
            "broken OpenVINO must fall through to CPU engine instead of surfacing OpenVINO load error: {}",
            err.message
        );
        let _ = fs::remove_dir_all(home);
    }
}
