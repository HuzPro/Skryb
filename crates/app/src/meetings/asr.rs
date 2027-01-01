//! Everything a meeting loads when it starts and lets go of when it stops.
//!
//! When dictation already has the meeting's speech model loaded, the meeting borrows it between dictations via
//! `EngineTurns`. Otherwise it loads its own copy, falling back from graphics card to processor on GPU errors
//! (except Jais-ASR, which refuses CPU fallback). Urdu and Auto meetings hear each line with Roman Urdu Whisper
//! first; English meetings promote to Roman Urdu after two confirmed Urdu turns, using Cohere's doubted-line
//! signal and the lazy second reader when present.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
#[cfg(test)]
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use skryb_core::Core;
use skryb_core::models::{COHERE, COHERE_NANO, HardwareKind, JAIS_ASR, label};
use skryb_engine::dll_lookup::{native_cpu_dll, native_diarizer_dll};
use skryb_engine::qwen::SoFar;
use skryb_engine::speech_engine::{ExpectedLine, SpeechEngine};
use skryb_engine::{EngineError, EngineErrorKind, SAMPLE_RATE, Transcript as EngineTranscript};
use skryb_listen::{CpuDiarizer, Labeller, NativeDiarizer, ONE_SPEAKER_WARNING, Vad};
use skryb_text::{MIN_HINT_SECONDS, Term, hint_text, hotword_terms, may_be_urdu, remove_fillers};
use skryb_urdu::{
    KeptUrduModel, NativeRomanUrduAsr, URDU_LANGUAGES, reads_as_urdu, romanize, transcribe_in_windows, urdu_spelling,
};

use crate::engines::{ActiveEngine, Engines, read_again, transcribe_with_terms};
use crate::meetings::model_files::MeetingModelFiles;
use crate::meetings::urdu_on_card::{self, CardThenProcessor};
use crate::openvino_bridge;
use crate::unpoisoned;

/// Confirmed Urdu turns in an English-mode meeting before promoting the rest of the call to Apex-first routing.
pub const URDU_PROMOTE_TURNS: usize = 2;
/// Doubted-line log-probability thresholds matching Cohere's English-over-Urdu behavior.
pub const DOUBT_TO_LOAD: (f64, usize) = (-0.20, 16);
pub const DOUBT_TO_ASK: (f64, usize) = (-0.15, 8);
pub const DOUBTED_LINES_NEEDED: usize = 2;
pub const DOUBTED_WINDOW: usize = 20;

/// Error returned while loading or transcribing a meeting utterance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeetingSpeechError {
    /// Transient reload/out-of-memory failure: a waiting line stays queued and is retried.
    Reload(String),
    /// Graphics card refused or crashed during load/transcribe (triggers CPU fallback unless Jais-ASR).
    Gpu(String),
    /// Non-recoverable failure for this model.
    Fatal(String),
}

impl fmt::Display for MeetingSpeechError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reload(msg) | Self::Gpu(msg) | Self::Fatal(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for MeetingSpeechError {}

/// Single utterance transcription result returned by a meeting speech engine.
#[derive(Clone, Debug, Default)]
pub struct MeetingUtterance {
    pub text: String,
    pub language: Option<String>,
    pub language_probability: f64,
    pub log_chance: f64,
    pub pieces: usize,
}

impl From<EngineTranscript> for MeetingUtterance {
    fn from(t: EngineTranscript) -> Self {
        Self {
            text: t.text,
            language: t.language,
            language_probability: t.language_probability,
            log_chance: t.log_chance,
            pieces: t.pieces,
        }
    }
}

impl MeetingUtterance {
    fn to_engine_transcript(&self) -> EngineTranscript {
        EngineTranscript {
            text: self.text.clone(),
            language: self.language.clone(),
            language_probability: self.language_probability,
            log_chance: self.log_chance,
            pieces: self.pieces,
            ..EngineTranscript::default()
        }
    }
}

/// Polymorphic speech-to-text handle used by [`MeetingModels`].
pub trait MeetingAsrBackend: Send + Sync {
    fn model_name(&self) -> &str;
    fn lines_ahead(&self) -> usize {
        0
    }
    fn takes_hint(&self) -> bool {
        false
    }
    fn set_hotwords(&self, _words: &[String]) {}
    fn expect_lines(&self, _lines: &[ExpectedLine]) {}
    fn transcribe(&self, audio: &[f32], language: &str, terms: &[Term])
    -> Result<MeetingUtterance, MeetingSpeechError>;
    /// Single borrowed-engine turn attempt with hotwords, lookahead lines, and reusable `so_far`.
    ///
    /// Returns `Ok(None)` when the borrowed engine yielded to a waiting dictation or swapped out, so
    /// [`MeetingModels::written`] re-queries the active dictation engine and retries (or falls back to `own`).
    fn try_transcribe_borrowed(
        &self,
        audio: &[f32],
        expected: &[ExpectedLine],
        language: &str,
        terms: &[Term],
        _so_far: &SoFar,
    ) -> Result<Option<MeetingUtterance>, MeetingSpeechError> {
        let hotwords = hotword_terms(terms);
        self.set_hotwords(&hotwords);
        if self.lines_ahead() > 0 && !expected.is_empty() {
            self.expect_lines(expected);
        }
        self.transcribe(audio, language, terms).map(Some)
    }
    /// Whether this borrowed handle's turn lock has been closed by a model swap.
    fn is_closed(&self) -> bool {
        false
    }
    /// Identity of the underlying `EngineTurns` lock for borrowed dictation handles, so freshly wrapped
    /// `BorrowedDictationBackend` values pointing at the same closed dictation engine compare equal.
    fn turns_ptr(&self) -> Option<usize> {
        None
    }
    /// Optional second reader check (Cohere -> lazy Qwen3-ASR) when an English line is doubted or looks Arabic.
    ///
    /// Returns `Some` whenever the second reader answered (even if it confirmed the same text or kept Arabic),
    /// and `None` when no second reader answered (absent, timed out, or cancelled).
    fn second_read(
        &self,
        _audio: &[f32],
        _first: &MeetingUtterance,
        _terms: &[Term],
        _cancelled: &AtomicBool,
    ) -> Option<MeetingUtterance> {
        None
    }
    fn rest_second_reader(&self) {}
    fn dispose(&self) {}
}

/// Polymorphic Roman Urdu (Whisper Apex) engine used by [`MeetingModels`].
pub trait MeetingUrduBackend: Send {
    fn transcribe_urdu(&mut self, audio: &[f32]) -> Result<String, String>;
    fn take_news(&mut self) -> Option<String> {
        None
    }
}

/// Interface consumed by [`super::Session`] and [`super::FileSession`] (implemented by [`MeetingModels`] and test doubles).
pub trait Models: Send {
    fn voice_detector(&self) -> Box<dyn Labeller>;
    fn speaker_labeller(&mut self, finished: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError>;
    fn lines_ahead(&self) -> usize;
    fn expect(&mut self, lines: Vec<Vec<f32>>);
    fn transcribe(&mut self, audio: &[f32], terms: &[Term]) -> Result<String, MeetingSpeechError>;
    fn take_news(&mut self) -> Option<String>;
    fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }
    fn release(&mut self);
}

pub type ActiveDictationFn = Arc<dyn Fn() -> Option<Arc<dyn MeetingAsrBackend>> + Send + Sync>;
pub type AsrModelForFn = Arc<dyn Fn(&str) -> &'static str + Send + Sync>;
pub type BuildAsrFn = Arc<dyn Fn(&str, bool) -> Result<Arc<dyn MeetingAsrBackend>, MeetingSpeechError> + Send + Sync>;
pub type LoadUrduFn = Arc<dyn Fn() -> Result<Box<dyn MeetingUrduBackend>, String> + Send + Sync>;
pub type OpenLabellerFn = Arc<dyn Fn(bool) -> (Box<dyn Labeller>, Option<String>) + Send + Sync>;

/// Injectable factories for [`MeetingModels`], keeping production hardware paths and deterministic tests identical.
pub struct MeetingModelHooks {
    pub active_dictation: ActiveDictationFn,
    pub asr_model_for: AsrModelForFn,
    pub build_asr: BuildAsrFn,
    pub load_urdu: LoadUrduFn,
    pub open_labeller: OpenLabellerFn,
}

/// Loads models for one meeting, sharing dictation's model when possible and releasing cleanly on stop.
pub struct MeetingModels {
    urdu: bool,
    lazy_urdu: bool,
    urdu_turns: usize,
    doubted: VecDeque<bool>,
    apex_unavailable: bool,
    asr_language: String,
    hooks: MeetingModelHooks,
    kept_urdu: Arc<KeptUrduModel<Box<dyn MeetingUrduBackend>>>,
    finished: bool,
    own: Option<Arc<dyn MeetingAsrBackend>>,
    cached_asr_models: HashMap<String, &'static str>,
    dictation_failed: bool,
    cancelled: Arc<AtomicBool>,
    news: Option<String>,
    expected: Vec<Vec<f32>>,
    had_expected_on_shared: bool,
    roman_urdu: Option<Box<dyn MeetingUrduBackend>>,
    when_loaded: Option<Box<dyn FnOnce() + Send>>,
}

impl MeetingModels {
    pub fn with_hooks(
        language: impl Into<String>,
        hooks: MeetingModelHooks,
        kept_urdu: Arc<KeptUrduModel<Box<dyn MeetingUrduBackend>>>,
    ) -> Self {
        let language = language.into();
        let urdu = URDU_LANGUAGES.contains(&language.as_str());
        let lazy_urdu = language == "en";
        let asr_language = if language == "ar" { "ar" } else { "en" }.to_owned();
        Self {
            urdu,
            lazy_urdu,
            urdu_turns: 0,
            doubted: VecDeque::with_capacity(DOUBTED_WINDOW),
            apex_unavailable: false,
            asr_language,
            hooks,
            kept_urdu,
            finished: false,
            own: None,
            cached_asr_models: HashMap::new(),
            dictation_failed: false,
            cancelled: Arc::new(AtomicBool::new(false)),
            news: None,
            expected: Vec::new(),
            had_expected_on_shared: false,
            roman_urdu: None,
            when_loaded: None,
        }
    }

    /// Have `tell` called once everything this meeting is written down with has its memory.
    pub fn when_loaded(mut self, tell: impl FnOnce() + Send + 'static) -> Self {
        self.when_loaded = Some(Box::new(tell));
        self
    }

    /// Production constructor backed by the running `Core`, `Engines`, hardware probe, and shared 5-min `KeptUrduModel`.
    pub fn for_app(
        language: impl Into<String>,
        core: Arc<Core>,
        engines: Arc<Engines>,
        kept_urdu: Arc<KeptUrduModel<Box<dyn MeetingUrduBackend>>>,
    ) -> Self {
        let language = language.into();
        let lang_for_asr = language.clone();
        let core_for_asr = Arc::clone(&core);
        let engines_for_asr = Arc::clone(&engines);
        let engines_for_active = Arc::clone(&engines);
        let engines_for_build = Arc::clone(&engines);
        let core_for_urdu = Arc::clone(&core);
        let engines_for_urdu = Arc::clone(&engines);
        let core_for_diar = Arc::clone(&core);
        let engines_for_diar = Arc::clone(&engines);

        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || {
                engines_for_active.active().map(|active| {
                    Arc::new(BorrowedDictationBackend::with_engines(active, Some(Arc::clone(&engines_for_active))))
                        as Arc<dyn MeetingAsrBackend>
                })
            }),
            asr_model_for: Arc::new(move |dictation_model| {
                let effective_dictation = if dictation_model.is_empty() {
                    let active = engines_for_asr.active_model_name();
                    if active.is_empty() { core_for_asr.settings().model_size } else { active }
                } else {
                    dictation_model.to_owned()
                };
                let files = MeetingModelFiles::new(
                    &lang_for_asr,
                    &effective_dictation,
                    engines_for_asr.hardware_profile(),
                    crate::card::has_cpu_diarizer(),
                    core_for_asr.paths.models(),
                    engines_for_asr.descriptors(),
                );
                files.asr_model(Some(&lang_for_asr), &effective_dictation, "")
            }),
            build_asr: Arc::new(move |model_name, on_processor| {
                let active = engines_for_build
                    .load_for_meeting(model_name, on_processor)
                    .map_err(|e| classify_engine_error(&e))?;
                Ok(Arc::new(OwnedMeetingBackend::new(active)) as Arc<dyn MeetingAsrBackend>)
            }),
            load_urdu: Arc::new(move || {
                let models_dir = core_for_urdu.paths.models();
                let snapshot = skryb_core::models::ROMAN_URDU.snapshot(&models_dir).ok_or_else(|| {
                    "The Urdu model isn't downloaded yet. You can download it on the Model page.".to_owned()
                })?;
                let hw = engines_for_urdu.detect_hardware();
                if crate::engines::urdu_runs_on_openvino(&hw) && openvino_bridge::has_openvino(&models_dir) {
                    match openvino_bridge::load_openvino_roman_urdu(&models_dir, &snapshot) {
                        Ok(asr) => return Ok(Box::new(OpenVinoUrduBackend(asr)) as Box<dyn MeetingUrduBackend>),
                        Err(err) => log::warn!("The NPU Urdu model didn't load, using processor instead: {err}"),
                    }
                }
                let resting = engines_for_urdu.active().filter(|active| active.engine.is_resting());
                let resting = resting.and_then(|active| active.engine.packed_file());
                let loading = engines_for_urdu.hardware_detector().loading_guard();
                let on_card = urdu_on_card::load(&snapshot, &hw, resting.as_deref());
                drop(loading);
                if let Some(reader) = on_card {
                    return Ok(Box::new(CardThenProcessor::new(reader, snapshot)) as Box<dyn MeetingUrduBackend>);
                }
                let asr = NativeRomanUrduAsr::load(&snapshot).map_err(|e| skryb_core::in_words(&e))?;
                Ok(Box::new(NativeUrduBackend(asr)) as Box<dyn MeetingUrduBackend>)
            }),
            open_labeller: Arc::new(move |finished| {
                open_labeller_for_this_pc(&core_for_diar, &engines_for_diar, finished)
            }),
        };

        Self::with_hooks(language, hooks, kept_urdu)
    }

    #[cfg(test)]
    pub fn is_promoted_to_urdu(&self) -> bool {
        self.urdu
    }

    #[cfg(test)]
    pub fn urdu_turns(&self) -> usize {
        self.urdu_turns
    }

    fn resolved_asr_model(&mut self, dictation_model: &str) -> &'static str {
        if let Some(&cached) = self.cached_asr_models.get(dictation_model) {
            return cached;
        }
        let picked = (self.hooks.asr_model_for)(dictation_model);
        self.cached_asr_models.insert(dictation_model.to_owned(), picked);
        picked
    }

    fn can_borrow(&mut self, dictation: Option<&Arc<dyn MeetingAsrBackend>>) -> bool {
        if self.dictation_failed {
            return false;
        }
        let Some(engine) = dictation else { return false };
        engine.model_name() == self.resolved_asr_model(engine.model_name())
    }

    fn own_engine(&mut self, dictation_model: &str) -> Result<Arc<dyn MeetingAsrBackend>, MeetingSpeechError> {
        if let Some(own) = &self.own {
            return Ok(Arc::clone(own));
        }
        let model = self.resolved_asr_model(dictation_model);
        let loaded = match (self.hooks.build_asr)(model, false) {
            Ok(engine) => engine,
            Err(MeetingSpeechError::Gpu(reason)) => self.on_the_processor(model, &reason)?,
            Err(other) => return Err(other),
        };
        log::info!("Loaded {} for the meeting: dictation uses another model.", label(model));
        self.own = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn on_the_processor(
        &mut self,
        model: &str,
        reason: &str,
    ) -> Result<Arc<dyn MeetingAsrBackend>, MeetingSpeechError> {
        let clean_reason = skryb_core::text_in_words(reason);
        if model == JAIS_ASR {
            return Err(MeetingSpeechError::Fatal(format!(
                "Your graphics card couldn't run Jais-ASR, and Jais-ASR can't fall back to the processor. {clean_reason}"
            )));
        }
        log::warn!("The graphics card doesn't run {} for the meeting, so the processor does: {reason}", label(model));
        if let Some(old) = self.own.take() {
            old.dispose();
        }
        let cpu = (self.hooks.build_asr)(model, true)?;
        self.news =
            Some(format!("Your graphics card couldn't run the model, so your processor took over. {clean_reason}"));
        self.own = Some(Arc::clone(&cpu));
        Ok(cpu)
    }

    fn roman_urdu_engine(&mut self) -> Result<&mut Box<dyn MeetingUrduBackend>, MeetingSpeechError> {
        if self.roman_urdu.is_none() {
            let loaded = self.kept_or_loaded_roman_urdu("for an Urdu meeting")?;
            self.roman_urdu = Some(loaded);
        }
        Ok(self.roman_urdu.as_mut().expect("roman_urdu initialized"))
    }

    fn lazy_roman_urdu_engine(&mut self) -> Option<&mut Box<dyn MeetingUrduBackend>> {
        if self.roman_urdu.is_some() {
            return self.roman_urdu.as_mut();
        }
        if self.apex_unavailable {
            return None;
        }
        match self.kept_or_loaded_roman_urdu("after hearing Urdu in an English meeting") {
            Ok(engine) => {
                self.roman_urdu = Some(engine);
                self.roman_urdu.as_mut()
            }
            Err(err) => {
                self.apex_unavailable = true;
                log::warn!("Roman Urdu model didn't load on demand; staying on the other model: {err}");
                None
            }
        }
    }

    fn kept_or_loaded_roman_urdu(&mut self, why: &str) -> Result<Box<dyn MeetingUrduBackend>, MeetingSpeechError> {
        if let Some(kept) = self.kept_urdu.take() {
            return Ok(kept);
        }
        // Rest the second reader first so smaller cards have room for Apex.
        if let Some(own) = &self.own {
            own.rest_second_reader();
        } else if let Some(dict) = (self.hooks.active_dictation)() {
            dict.rest_second_reader();
        }
        let model = (self.hooks.load_urdu)().map_err(MeetingSpeechError::Fatal)?;
        log::info!("Loaded Roman Urdu Whisper Apex {why}.");
        Ok(model)
    }

    fn transcribe_primary(
        &mut self,
        audio: &[f32],
        terms: &[Term],
    ) -> Result<(Arc<dyn MeetingAsrBackend>, MeetingUtterance), MeetingSpeechError> {
        match self.written(audio, terms) {
            Ok(pair) => Ok(pair),
            Err(MeetingSpeechError::Gpu(reason)) => {
                let dictation = (self.hooks.active_dictation)();
                let dict_name = dictation.as_ref().map(|d| d.model_name().to_owned()).unwrap_or_default();
                if self.can_borrow(dictation.as_ref()) {
                    self.dictation_failed = true;
                }
                let model = self.resolved_asr_model(&dict_name);
                let _ = self.on_the_processor(model, &reason)?;
                self.written(audio, terms)
            }
            Err(other) => Err(other),
        }
    }

    fn expected_lines_for(&self, engine: &dyn MeetingAsrBackend, audio: &[f32], terms: &[Term]) -> Vec<ExpectedLine> {
        if engine.lines_ahead() == 0 {
            return Vec::new();
        }
        let takes_hint = engine.takes_hint();
        let hint = if takes_hint { hint_text(terms) } else { None };
        let expected_lang = if takes_hint {
            skryb_engine::prompt::language_name(&self.asr_language).map(|_| self.asr_language.clone())
        } else {
            Some(self.asr_language.clone())
        };
        std::iter::once(audio)
            .chain(self.expected.iter().map(Vec::as_slice))
            .map(|samples| {
                let long_enough = samples.len() as f64 / SAMPLE_RATE as f64 >= MIN_HINT_SECONDS;
                ExpectedLine {
                    samples: samples.to_vec(),
                    context: if long_enough { hint.clone() } else { None },
                    language: expected_lang.clone(),
                }
            })
            .collect()
    }

    fn written(
        &mut self,
        audio: &[f32],
        terms: &[Term],
    ) -> Result<(Arc<dyn MeetingAsrBackend>, MeetingUtterance), MeetingSpeechError> {
        let mut so_far_by_model: HashMap<String, SoFar> = HashMap::new();
        let mut closed_engine: Option<Arc<dyn MeetingAsrBackend>> = None;
        let dictation = loop {
            let dictation = (self.hooks.active_dictation)();
            if !self.can_borrow(dictation.as_ref()) {
                break dictation;
            }
            let engine = dictation.expect("checked Some");
            if closed_engine.as_ref().is_some_and(|prev| same_borrowed_engine(prev, &engine)) {
                return Err(MeetingSpeechError::Reload("The speech model is reloading.".into()));
            }
            let expected = self.expected_lines_for(&*engine, audio, terms);
            let so_far = so_far_by_model.entry(engine.model_name().to_owned()).or_default();
            match engine.try_transcribe_borrowed(audio, &expected, &self.asr_language, terms, so_far)? {
                Some(mut result) => {
                    if !expected.is_empty() {
                        self.had_expected_on_shared = true;
                    }
                    // Drop any dedicated copy only once dictation's shared model answered.
                    if let Some(old) = self.own.take() {
                        old.dispose();
                    }
                    result = without_ums(engine.model_name(), result);
                    return Ok((engine, result));
                }
                None => {
                    if engine.is_closed() {
                        closed_engine = Some(engine);
                    }
                }
            }
        };

        let dict_name = dictation.as_ref().map(|d| d.model_name().to_owned()).unwrap_or_default();
        let engine = self.own_engine(&dict_name)?;
        let hotwords = hotword_terms(terms);
        engine.set_hotwords(&hotwords);
        let expected = self.expected_lines_for(&*engine, audio, terms);
        if !expected.is_empty() {
            engine.expect_lines(&expected);
        }
        let mut result = engine.transcribe(audio, &self.asr_language, terms)?;
        result = without_ums(engine.model_name(), result);
        Ok((engine, result))
    }

    fn in_english_or_urdu(
        &mut self,
        audio: &[f32],
        terms: &[Term],
        engine: &Arc<dyn MeetingAsrBackend>,
        result: MeetingUtterance,
    ) -> String {
        let in_arabic =
            may_be_urdu(result.language.as_deref().unwrap_or(""), result.language_probability, &self.asr_language);
        let mut heard = result.clone();
        let maybe_urdu = if self.roman_urdu.is_some() {
            in_arabic || is_doubted(&result, DOUBT_TO_ASK)
        } else {
            let doubted = is_doubted(&result, DOUBT_TO_LOAD);
            let mut second_answered = false;
            if (doubted || in_arabic)
                && !self.cancelled.load(Ordering::Acquire)
                && let Some(second) = engine.second_read(audio, &result, terms, &self.cancelled)
            {
                second_answered = true;
                heard = second;
            }
            if self.doubted.len() == DOUBTED_WINDOW {
                self.doubted.pop_front();
            }
            let unresolved_doubt = doubted && !second_answered;
            self.doubted.push_back(unresolved_doubt);
            let count = self.doubted.iter().filter(|&&flag| flag).count();
            unresolved_doubt && count >= DOUBTED_LINES_NEEDED
        };

        if maybe_urdu || looks_like_urdu(&heard.text) {
            if let Some(urdu_text) = self.retry_as_roman_urdu(audio) {
                return urdu_text;
            }
            return romanize(&heard.text);
        }
        heard.text
    }

    fn retry_as_roman_urdu(&mut self, audio: &[f32]) -> Option<String> {
        if self.cancelled.load(Ordering::Acquire) {
            return None;
        }
        let line = {
            let apex = self.lazy_roman_urdu_engine()?;
            match apex.transcribe_urdu(audio) {
                Ok(text) => text,
                Err(err) => {
                    log::warn!("Roman Urdu retry failed: {err}");
                    return None;
                }
            }
        };
        if !reads_as_urdu(&line) {
            return None;
        }
        self.urdu_turns += 1;
        if self.urdu_turns >= URDU_PROMOTE_TURNS {
            self.urdu = true;
            log::info!("Urdu heard on {} turns; switching this meeting to Roman Urdu routing.", self.urdu_turns);
        }
        Some(urdu_spelling(&line))
    }
}

impl Models for MeetingModels {
    fn voice_detector(&self) -> Box<dyn Labeller> {
        Box::new(Vad::new())
    }

    fn speaker_labeller(&mut self, finished: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
        self.finished = finished;
        if !self.urdu && !(finished && self.lazy_urdu) {
            self.kept_urdu.let_go();
        }
        let dictation = (self.hooks.active_dictation)();
        if !self.can_borrow(dictation.as_ref()) {
            let dict_name = dictation.as_ref().map(|d| d.model_name().to_owned()).unwrap_or_default();
            self.own_engine(&dict_name)?;
        }
        if self.urdu {
            let _ = self.roman_urdu_engine()?;
        }
        let (labeller, labeller_warning) = (self.hooks.open_labeller)(finished);
        if let Some(tell) = self.when_loaded.take() {
            tell();
        }
        let news = self.take_news();
        let combined = match (news, labeller_warning) {
            (Some(a), Some(b)) => Some(format!("{a} {b}")),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Ok((labeller, combined))
    }

    fn lines_ahead(&self) -> usize {
        if self.urdu {
            return 0;
        }
        if let Some(own) = &self.own {
            return own.lines_ahead();
        }
        (self.hooks.active_dictation)().map_or(0, |d| d.lines_ahead())
    }

    fn expect(&mut self, lines: Vec<Vec<f32>>) {
        self.expected = lines;
    }

    fn transcribe(&mut self, audio: &[f32], terms: &[Term]) -> Result<String, MeetingSpeechError> {
        if self.urdu {
            let apex = self.roman_urdu_engine()?;
            let line = apex.transcribe_urdu(audio).map_err(MeetingSpeechError::Fatal)?;
            if reads_as_urdu(&line) {
                return Ok(urdu_spelling(&line));
            }
        }
        let (engine, result) = self.transcribe_primary(audio, terms)?;
        if self.lazy_urdu && !self.urdu {
            return Ok(self.in_english_or_urdu(audio, terms, &engine, result));
        }
        Ok(result.text)
    }

    fn take_news(&mut self) -> Option<String> {
        self.news.take().or_else(|| self.roman_urdu.as_mut()?.take_news())
    }

    fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    fn release(&mut self) {
        if let Some(urdu) = self.roman_urdu.take() {
            // Keep the Roman Urdu model warm for 5 minutes across back-to-back file transcriptions.
            if self.finished {
                self.kept_urdu.keep(urdu);
            }
        }
        if self.had_expected_on_shared {
            self.had_expected_on_shared = false;
            if let Some(dict) = (self.hooks.active_dictation)() {
                dict.expect_lines(&[]);
            }
        }
        if let Some(own) = self.own.take() {
            own.dispose();
        }
    }
}

/// Speaker labeller cascade: GPU `NativeDiarizer` -> OpenVINO NPU `OpenVinoDiarizer` -> CPU `CpuDiarizer` -> Silero `Vad`.
pub fn open_labeller_for_this_pc(
    core: &Core,
    engines: &Engines,
    finished: bool,
) -> (Box<dyn Labeller>, Option<String>) {
    let hw = engines.detect_hardware();
    let models_dir = core.paths.models();
    let files = MeetingModelFiles::new(
        "en",
        engines.active_model_name(),
        Some(hw.clone()),
        crate::card::has_cpu_diarizer(),
        models_dir.clone(),
        engines.descriptors(),
    );
    let Some(snapshot) = files.diarizer_snapshot() else {
        return (Box::new(Vad::new()), Some(ONE_SPEAKER_WARNING.to_owned()));
    };

    // 1. Native GPU diarizer (AMD `nd.dll` or NVIDIA `nd_cuda.dll`), which internally falls back to CPU on mid-meeting GPU errors.
    if hw.kind != HardwareKind::Cpu
        && skryb_core::models::is_native_gpu_arch(hw.gfx_arch.as_deref())
        && let Some(dll) = native_diarizer_dll(hw.kind == HardwareKind::Nvidia)
    {
        match NativeDiarizer::open_with_cpu_dll(&snapshot, &dll, finished, native_cpu_dll("nd")) {
            Ok(diarizer) => return (Box::new(diarizer), None),
            Err(err) => log::warn!("The native GPU diarizer didn't load, trying next option: {err}"),
        }
    }

    // 2. OpenVINO NPU diarizer when an Intel NPU + OpenVINO runtime are present.
    if (hw.has_npu || hw.npu.is_some()) && openvino_bridge::has_openvino(&models_dir) {
        match openvino_bridge::open_openvino_diarizer(&models_dir, &snapshot, finished) {
            Ok(labeller) => return (labeller, None),
            Err(err) => log::warn!("The NPU diarizer didn't load, trying processor diarizer: {err}"),
        }
    }

    // 3. Native CPU diarizer (`nd_cpu_*.dll`), searching exe dir, build/engines-*, and native/cpu/build.
    if let Some(cpu_dll) = native_cpu_dll("nd") {
        match CpuDiarizer::open(&snapshot, &cpu_dll, finished, None) {
            Ok(diarizer) => return (Box::new(diarizer), None),
            Err(err) => log::warn!("The processor diarizer didn't load; falling back to single-speaker VAD: {err}"),
        }
    }

    // 4. Single-speaker Silero VAD fallback.
    (Box::new(Vad::new()), Some(ONE_SPEAKER_WARNING.to_owned()))
}

/// Checks whether a Cohere line is doubted according to `(log_chance_limit, min_pieces)`.
pub fn is_doubted(result: &MeetingUtterance, (unlikely, min_pieces): (f64, usize)) -> bool {
    result.pieces >= min_pieces && result.log_chance < unlikely
}

/// True when `text` contains Devanagari characters or looks like Roman Urdu (`reads_as_urdu`).
pub fn looks_like_urdu(text: &str) -> bool {
    text.chars().any(|c| ('\u{0900}'..='\u{097F}').contains(&c)) || reads_as_urdu(text)
}

/// Strips filler `um`/`uh` from Cohere English meeting lines (preserving German `"um"` and non-Cohere models).
pub fn without_ums(model_name: &str, mut result: MeetingUtterance) -> MeetingUtterance {
    let is_cohere = matches!(model_name, COHERE | COHERE_NANO);
    if !is_cohere || result.language.as_deref() != Some("en") {
        return result;
    }
    result.text = remove_fillers(&result.text).trim().to_owned();
    result
}

/// Loads People terms plus custom speaker names currently on the meeting transcript.
pub fn terms_here(people_path: &Path, speaker_names: &BTreeMap<String, String>) -> Vec<Term> {
    let mut terms = skryb_core::files::read_words(people_path)
        .ok()
        .map(|obj| skryb_text::People::from_saved(&Value::Object(obj)).terms)
        .unwrap_or_default();
    let existing: Vec<String> = terms.iter().map(|t| t.written.clone()).collect();
    for extra in skryb_meetings::extra_speaker_names(existing, speaker_names.values()) {
        terms.push(Term { written: extra, note: String::new(), heard_as: Vec::new(), phonetic: false });
    }
    terms
}

fn classify_engine_error(error: &EngineError) -> MeetingSpeechError {
    match error.kind {
        EngineErrorKind::Reload if !error.is_driver_refused() => MeetingSpeechError::Reload(error.message.clone()),
        EngineErrorKind::Reload | EngineErrorKind::Gpu => MeetingSpeechError::Gpu(error.message.clone()),
        EngineErrorKind::Other => MeetingSpeechError::Fatal(error.message.clone()),
    }
}

fn transcribe_raw_via_speech_engine(
    engine: &Arc<dyn SpeechEngine>,
    audio: &[f32],
    language: &str,
    terms: &[Term],
    so_far: Option<&SoFar>,
) -> skryb_engine::Result<MeetingUtterance> {
    transcribe_with_terms(&**engine, audio, terms, Some(language), false, so_far).map(MeetingUtterance::from)
}

fn transcribe_via_speech_engine(
    engine: &Arc<dyn SpeechEngine>,
    audio: &[f32],
    language: &str,
    terms: &[Term],
    so_far: Option<&SoFar>,
) -> Result<MeetingUtterance, MeetingSpeechError> {
    transcribe_raw_via_speech_engine(engine, audio, language, terms, so_far).map_err(|e| classify_engine_error(&e))
}

fn same_borrowed_engine(a: &Arc<dyn MeetingAsrBackend>, b: &Arc<dyn MeetingAsrBackend>) -> bool {
    match (a.turns_ptr(), b.turns_ptr()) {
        (Some(pa), Some(pb)) => pa == pb,
        _ => Arc::ptr_eq(a, b),
    }
}

struct BorrowedDictationBackend {
    active: ActiveEngine,
    engines: Option<Arc<Engines>>,
    closed: AtomicBool,
}

impl BorrowedDictationBackend {
    #[cfg(test)]
    fn new(active: ActiveEngine) -> Self {
        Self::with_engines(active, None)
    }

    fn with_engines(active: ActiveEngine, engines: Option<Arc<Engines>>) -> Self {
        Self { active, engines, closed: AtomicBool::new(false) }
    }
}

impl MeetingAsrBackend for BorrowedDictationBackend {
    fn model_name(&self) -> &str {
        &self.active.model_name
    }

    fn lines_ahead(&self) -> usize {
        self.active.engine.lines_ahead()
    }

    fn takes_hint(&self) -> bool {
        self.active.engine.takes_hint()
    }

    fn set_hotwords(&self, words: &[String]) {
        let Some(_turn) = self.active.turns.meeting() else { return };
        self.active.engine.set_hotwords(words);
    }

    fn expect_lines(&self, lines: &[ExpectedLine]) {
        let Some(_turn) = self.active.turns.meeting() else { return };
        self.active.engine.expect_lines(lines);
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn turns_ptr(&self) -> Option<usize> {
        Some(Arc::as_ptr(&self.active.turns) as usize)
    }

    fn try_transcribe_borrowed(
        &self,
        audio: &[f32],
        expected: &[ExpectedLine],
        language: &str,
        terms: &[Term],
        so_far: &SoFar,
    ) -> Result<Option<MeetingUtterance>, MeetingSpeechError> {
        let Some(turn) = self.active.turns.meeting() else {
            self.closed.store(true, Ordering::Release);
            return Ok(None);
        };
        let was_resting = self.active.engine.is_resting();
        if was_resting && let Some(engines) = &self.engines {
            engines.make_room_for_wake();
        }
        let hotwords = hotword_terms(terms);
        self.active.engine.set_hotwords(&hotwords);
        if self.active.engine.lines_ahead() > 0 && !expected.is_empty() {
            self.active.engine.expect_lines(expected);
        }
        if self.active.engine.works_ahead().is_none() {
            let raw = transcribe_raw_via_speech_engine(&self.active.engine, audio, language, terms, None);
            if let Some(engines) = &self.engines {
                engines.note_use();
                engines.report_wake_outcome(
                    raw.as_ref().map(|_| ()),
                    was_resting,
                    self.active.engine.is_resting(),
                    true,
                );
            }
            return raw.map(Some).map_err(|e| classify_engine_error(&e));
        }
        so_far.set_dropped(false);
        let waiting = turn.dictations_waiting();
        let done_pair = (Mutex::new(false), Condvar::new());
        let raw = std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                let (lock, cv) = &done_pair;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    if waiting.load(Ordering::Acquire) > 0 {
                        so_far.set_dropped(true);
                        return;
                    }
                    let (next, _) = cv.wait_timeout(done, Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner());
                    done = next;
                }
            });
            let res = transcribe_raw_via_speech_engine(&self.active.engine, audio, language, terms, Some(so_far));
            {
                let (lock, cv) = &done_pair;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
            let _ = watcher.join();
            res
        });
        let preempted = so_far.is_dropped();
        if !preempted && let Some(engines) = &self.engines {
            engines.note_use();
            engines.report_wake_outcome(raw.as_ref().map(|_| ()), was_resting, self.active.engine.is_resting(), true);
        }
        drop(turn);
        if preempted { Ok(None) } else { raw.map(Some).map_err(|e| classify_engine_error(&e)) }
    }

    fn transcribe(
        &self,
        audio: &[f32],
        language: &str,
        terms: &[Term],
    ) -> Result<MeetingUtterance, MeetingSpeechError> {
        let so_far = SoFar::default();
        loop {
            match self.try_transcribe_borrowed(audio, &[], language, terms, &so_far)? {
                Some(utterance) => return Ok(utterance),
                None if self.is_closed() => {
                    return Err(MeetingSpeechError::Reload("The speech model is reloading.".into()));
                }
                None => continue,
            }
        }
    }

    fn second_read(
        &self,
        audio: &[f32],
        first: &MeetingUtterance,
        terms: &[Term],
        cancelled: &AtomicBool,
    ) -> Option<MeetingUtterance> {
        let sr = self.active.second_reader.as_ref()?;
        read_between_dictations(sr, audio, first, terms, cancelled)
    }

    fn rest_second_reader(&self) {
        if let Some(sr) = &self.active.second_reader {
            sr.rest();
        }
    }
}

struct OwnedMeetingBackend {
    active: ActiveEngine,
    disposed: Mutex<bool>,
}

impl OwnedMeetingBackend {
    fn new(active: ActiveEngine) -> Self {
        Self { active, disposed: Mutex::new(false) }
    }
}

impl MeetingAsrBackend for OwnedMeetingBackend {
    fn model_name(&self) -> &str {
        &self.active.model_name
    }

    fn lines_ahead(&self) -> usize {
        self.active.engine.lines_ahead()
    }

    fn takes_hint(&self) -> bool {
        self.active.engine.takes_hint()
    }

    fn set_hotwords(&self, words: &[String]) {
        self.active.engine.set_hotwords(words);
    }

    fn expect_lines(&self, lines: &[ExpectedLine]) {
        self.active.engine.expect_lines(lines);
    }

    fn transcribe(
        &self,
        audio: &[f32],
        language: &str,
        terms: &[Term],
    ) -> Result<MeetingUtterance, MeetingSpeechError> {
        transcribe_via_speech_engine(&self.active.engine, audio, language, terms, None)
    }

    fn second_read(
        &self,
        audio: &[f32],
        first: &MeetingUtterance,
        terms: &[Term],
        cancelled: &AtomicBool,
    ) -> Option<MeetingUtterance> {
        let sr = self.active.second_reader.as_ref()?;
        read_between_dictations(sr, audio, first, terms, cancelled)
    }

    fn rest_second_reader(&self) {
        if let Some(sr) = &self.active.second_reader {
            sr.rest();
        }
    }

    fn dispose(&self) {
        let mut disposed = unpoisoned(&self.disposed);
        if *disposed {
            return;
        }
        *disposed = true;
        self.active.engine.rest();
        if let Some(sr) = &self.active.second_reader {
            sr.dispose();
        }
    }
}

struct NativeUrduBackend(NativeRomanUrduAsr);

impl MeetingUrduBackend for NativeUrduBackend {
    fn transcribe_urdu(&mut self, audio: &[f32]) -> Result<String, String> {
        transcribe_in_windows(audio, |window, _| self.0.transcribe_samples(window))
            .map_err(|e| skryb_core::in_words(&e))
    }
}

struct OpenVinoUrduBackend(openvino_bridge::OvRomanUrduAsr);

impl MeetingUrduBackend for OpenVinoUrduBackend {
    fn transcribe_urdu(&mut self, audio: &[f32]) -> Result<String, String> {
        transcribe_in_windows(audio, |window, _| self.0.transcribe(window).map_err(skryb_urdu::UrduError::InvalidInput))
            .map_err(|e| skryb_core::in_words(&e))
    }
}

fn read_between_dictations(
    sr: &Arc<crate::engines::SecondReaderBundle>,
    audio: &[f32],
    first: &MeetingUtterance,
    terms: &[Term],
    cancelled: &AtomicBool,
) -> Option<MeetingUtterance> {
    let deadline = Instant::now() + Duration::from_secs(60);
    let first_tr = first.to_engine_transcript();
    while !cancelled.load(Ordering::Acquire) && Instant::now() < deadline {
        let before = sr.dictations();
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        let sr_check = Arc::clone(sr);
        let heard = read_again(
            sr,
            audio,
            terms,
            &first_tr,
            || cancelled.load(Ordering::Acquire) || sr_check.dictations() > before,
            Some(left),
        );
        if let Some(t) = heard {
            return Some(MeetingUtterance::from(t));
        }
        if sr.dictations() == before {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    type FakeReplyFn = Box<dyn FnMut(&[f32]) -> Result<MeetingUtterance, MeetingSpeechError> + Send>;

    struct FakeBackend {
        model: String,
        calls: Arc<AtomicUsize>,
        reply: Mutex<FakeReplyFn>,
        second: Option<MeetingUtterance>,
    }

    impl FakeBackend {
        fn new(
            model: &str,
            calls: Arc<AtomicUsize>,
            reply: impl FnMut(&[f32]) -> Result<MeetingUtterance, MeetingSpeechError> + Send + 'static,
        ) -> Arc<Self> {
            Arc::new(Self { model: model.to_owned(), calls, reply: Mutex::new(Box::new(reply)), second: None })
        }

        fn with_second(
            model: &str,
            calls: Arc<AtomicUsize>,
            second: MeetingUtterance,
            reply: impl FnMut(&[f32]) -> Result<MeetingUtterance, MeetingSpeechError> + Send + 'static,
        ) -> Arc<Self> {
            Arc::new(Self { model: model.to_owned(), calls, reply: Mutex::new(Box::new(reply)), second: Some(second) })
        }
    }

    impl MeetingAsrBackend for FakeBackend {
        fn model_name(&self) -> &str {
            &self.model
        }

        fn transcribe(&self, audio: &[f32], _: &str, _: &[Term]) -> Result<MeetingUtterance, MeetingSpeechError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            (unpoisoned(&self.reply))(audio)
        }

        fn second_read(&self, _: &[f32], _: &MeetingUtterance, _: &[Term], _: &AtomicBool) -> Option<MeetingUtterance> {
            self.second.clone()
        }
    }

    struct FakeUrdu {
        calls: Arc<AtomicUsize>,
        outputs: VecDeque<String>,
    }

    impl MeetingUrduBackend for FakeUrdu {
        fn transcribe_urdu(&mut self, _: &[f32]) -> Result<String, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.outputs.pop_front().unwrap_or_else(|| "aap kya kar rahe hain".to_owned()))
        }
    }

    #[test]
    fn borrows_dictation_engine_when_models_match_and_strips_cohere_fillers() {
        let dict_calls = Arc::new(AtomicUsize::new(0));
        let build_calls = Arc::new(AtomicUsize::new(0));
        let dict = FakeBackend::new(COHERE, Arc::clone(&dict_calls), |_| {
            Ok(MeetingUtterance {
                text: "Um hello there, uh friend.".into(),
                language: Some("en".into()),
                ..Default::default()
            })
        });
        let build_calls_cl = Arc::clone(&build_calls);
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || Some(Arc::clone(&dict) as Arc<dyn MeetingAsrBackend>)),
            asr_model_for: Arc::new(|_| COHERE),
            build_asr: Arc::new(move |_, _| {
                build_calls_cl.fetch_add(1, Ordering::Relaxed);
                Err(MeetingSpeechError::Fatal("should not build own engine".into()))
            }),
            load_urdu: Arc::new(|| Err("not needed".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), Some(ONE_SPEAKER_WARNING.to_owned()))),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        let (_, warning) = models.speaker_labeller(false).unwrap();
        assert_eq!(warning.as_deref(), Some(ONE_SPEAKER_WARNING));
        let text = models.transcribe(&[0.1; 1600], &[]).unwrap();
        assert_eq!(dict_calls.load(Ordering::Relaxed), 1);
        assert_eq!(build_calls.load(Ordering::Relaxed), 0);
        assert!(!text.to_ascii_lowercase().contains("um"));
        assert!(!text.to_ascii_lowercase().contains("uh"));
        assert!(text.to_ascii_lowercase().contains("hello there"));
    }

    #[test]
    fn extras_are_told_only_once_the_meetings_own_models_are_loaded() {
        for loads in [true, false] {
            let steps = Arc::new(Mutex::new(Vec::new()));
            let note = |step: &'static str| {
                let steps = Arc::clone(&steps);
                move || steps.lock().unwrap().push(step)
            };
            let (speech, speakers) = (note("speech"), note("speakers"));
            let hooks = MeetingModelHooks {
                active_dictation: Arc::new(|| None),
                asr_model_for: Arc::new(|_| JAIS_ASR),
                build_asr: Arc::new(move |model, _| {
                    speech();
                    if !loads {
                        return Err(MeetingSpeechError::Gpu("out of memory".into()));
                    }
                    Ok(FakeBackend::new(model, Arc::default(), |_| Ok(MeetingUtterance::default())))
                }),
                load_urdu: Arc::new(|| Err("unused".into())),
                open_labeller: Arc::new(move |_| {
                    speakers();
                    (Box::new(Vad::new()), None)
                }),
            };
            let models = MeetingModels::with_hooks("ar", hooks, Arc::new(KeptUrduModel::new()));
            let opened = models.when_loaded(note("extras")).speaker_labeller(false);
            assert_eq!(opened.is_ok(), loads);
            let expected: &[_] = if loads { &["speech", "speakers", "extras"] } else { &["speech"] };
            assert_eq!(*steps.lock().unwrap(), expected);
        }
    }

    #[test]
    fn gpu_failure_falls_back_to_cpu_for_cohere_but_refuses_for_jais() {
        let cpu_calls = Arc::new(AtomicUsize::new(0));
        let cpu_calls_cl = Arc::clone(&cpu_calls);
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(|| None),
            asr_model_for: Arc::new(|_| COHERE),
            build_asr: Arc::new(move |model, on_cpu| {
                if !on_cpu {
                    return Err(MeetingSpeechError::Gpu("HIP driver stopped answering".into()));
                }
                Ok(FakeBackend::new(model, Arc::clone(&cpu_calls_cl), |_| {
                    Ok(MeetingUtterance {
                        text: "Recovered on CPU.".into(),
                        language: Some("en".into()),
                        ..Default::default()
                    })
                }))
            }),
            load_urdu: Arc::new(|| Err("unused".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        let (_, warning) = models.speaker_labeller(false).unwrap();
        assert!(warning.as_deref().is_some_and(|w| w.contains("processor took over")));
        assert_eq!(models.transcribe(&[0.1; 1600], &[]).unwrap(), "Recovered on CPU.");
        assert_eq!(cpu_calls.load(Ordering::Relaxed), 1);

        // Jais-ASR refuses CPU fallback cleanly.
        let jais_hooks = MeetingModelHooks {
            active_dictation: Arc::new(|| None),
            asr_model_for: Arc::new(|_| JAIS_ASR),
            build_asr: Arc::new(|_, on_cpu| {
                assert!(!on_cpu, "Jais-ASR must never ask for CPU fallback");
                Err(MeetingSpeechError::Gpu("out of VRAM".into()))
            }),
            load_urdu: Arc::new(|| Err("unused".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };
        let mut jais = MeetingModels::with_hooks("ar", jais_hooks, Arc::new(KeptUrduModel::new()));
        let err = jais.speaker_labeller(false).err().expect("Jais GPU failure must return error");
        assert!(err.to_string().contains("Jais-ASR"));
    }

    #[test]
    fn lazy_urdu_promotes_after_two_confirmed_turns() {
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let urdu_calls = Arc::new(AtomicUsize::new(0));
        let primary = FakeBackend::with_second(
            COHERE,
            Arc::clone(&primary_calls),
            MeetingUtterance {
                text: "aap kya kar rahe hain".into(),
                language: Some("ur".into()),
                ..Default::default()
            },
            |_| {
                Ok(MeetingUtterance {
                    text: "garbled english words".into(),
                    language: Some("en".into()),
                    log_chance: -0.35,
                    pieces: 20,
                    ..Default::default()
                })
            },
        );
        let urdu_calls_cl = Arc::clone(&urdu_calls);
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || Some(Arc::clone(&primary) as Arc<dyn MeetingAsrBackend>)),
            asr_model_for: Arc::new(|_| COHERE),
            build_asr: Arc::new(|_, _| Err(MeetingSpeechError::Fatal("not built".into()))),
            load_urdu: Arc::new(move || {
                Ok(Box::new(FakeUrdu {
                    calls: Arc::clone(&urdu_calls_cl),
                    outputs: VecDeque::from([
                        "aap kya kar rahe hain".into(),
                        "main theek hoon aur aap kaise hain".into(),
                        "hum kal milenge aur baat karenge".into(),
                    ]),
                }))
            }),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        assert!(!models.is_promoted_to_urdu());

        // Turn 1: primary doubted -> second reader identifies Urdu -> Apex runs -> 1 confirmed turn (not promoted yet).
        let t1 = models.transcribe(&[0.1; 1600], &[]).unwrap();
        assert!(t1.contains("kar rahe"));
        assert_eq!(models.urdu_turns(), 1);
        assert!(!models.is_promoted_to_urdu());
        assert_eq!(primary_calls.load(Ordering::Relaxed), 1);

        // Turn 2: Apex already loaded; doubted line hits Apex -> 2 confirmed turns -> promoted!
        let t2 = models.transcribe(&[0.1; 1600], &[]).unwrap();
        assert!(t2.contains("theek"));
        assert_eq!(models.urdu_turns(), 2);
        assert!(models.is_promoted_to_urdu());
        assert_eq!(primary_calls.load(Ordering::Relaxed), 2);

        // Turn 3: Now promoted -> Apex runs FIRST, primary is NOT called when Apex reads Urdu!
        let t3 = models.transcribe(&[0.1; 1600], &[]).unwrap();
        assert!(t3.contains("kal milenge"));
        assert_eq!(primary_calls.load(Ordering::Relaxed), 2);
        assert_eq!(urdu_calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn mid_meeting_gpu_failure_switches_to_cpu_and_missing_diarizer_falls_back_to_vad() {
        let gpu_calls = Arc::new(AtomicUsize::new(0));
        let cpu_calls = Arc::new(AtomicUsize::new(0));
        let gpu_backend = FakeBackend::new(COHERE, Arc::clone(&gpu_calls), |_| {
            Err(MeetingSpeechError::Gpu("graphics card stopped answering mid-call".into()))
        });
        let cpu_calls_cl = Arc::clone(&cpu_calls);
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || Some(Arc::clone(&gpu_backend) as Arc<dyn MeetingAsrBackend>)),
            asr_model_for: Arc::new(|_| COHERE),
            build_asr: Arc::new(move |model, on_cpu| {
                assert!(on_cpu, "mid-meeting GPU failure must fall back to CPU");
                Ok(FakeBackend::new(model, Arc::clone(&cpu_calls_cl), |_| {
                    Ok(MeetingUtterance {
                        text: "Continued on processor.".into(),
                        language: Some("en".into()),
                        ..Default::default()
                    })
                }))
            }),
            load_urdu: Arc::new(|| Err("unused".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), Some(ONE_SPEAKER_WARNING.to_owned()))),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        let text = models.transcribe(&[0.1; 1600], &[]).unwrap();
        assert_eq!(text, "Continued on processor.");
        assert_eq!(gpu_calls.load(Ordering::Relaxed), 1);
        assert_eq!(cpu_calls.load(Ordering::Relaxed), 1);
        assert!(models.take_news().as_deref().is_some_and(|w| w.contains("processor took over")));

        // Without any diarizer snapshot on disk, `open_labeller_for_this_pc` degrades cleanly to Silero VAD.
        let home = crate::testing::home("asr-vad-fallback");
        let core = Arc::new(
            skryb_core::Core::open(
                skryb_core::paths::Paths::at(&home),
                "test",
                skryb_core::time::Stamp::now(),
                &crate::ENGINES,
            )
            .unwrap(),
        );
        let words = Arc::new(crate::words::Words::new(&core.paths));
        let engines = Arc::new(crate::engines::Engines::new(Arc::clone(&core), words));
        let (mut labeller, warning) = open_labeller_for_this_pc(&core, &engines, false);
        assert_eq!(warning.as_deref(), Some(ONE_SPEAKER_WARNING));
        assert!((labeller.frame_seconds() - 0.032).abs() < 1e-6);
        assert_eq!(labeller.push(&vec![0.0; 512], false).unwrap().len(), 1);
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn typed_engine_error_classification_separates_gpu_fallback_from_rested_reload() {
        // Own-model GPU OOM and arbitrary GPU errors classify as Gpu -> trigger CPU fallback (not Reload/Fatal).
        assert!(matches!(
            classify_engine_error(&EngineError::gpu(
                "Cohere Transcribe didn't start on your graphics card. HIP error: out of memory"
            )),
            MeetingSpeechError::Gpu(_)
        ));
        assert!(matches!(
            classify_engine_error(&EngineError::gpu("Cohere Transcribe stopped with an error. bad kernel shape")),
            MeetingSpeechError::Gpu(_)
        ));
        // Rested-model wake OOM classifies as Reload -> LineWriter waits and retries.
        assert!(matches!(
            classify_engine_error(&EngineError::gpu("HIP error: out of memory").as_reload()),
            MeetingSpeechError::Reload(_)
        ));
        // Rested-model wake driver refusal classifies as Gpu -> switches to CPU instead of hanging forever.
        assert!(matches!(
            classify_engine_error(
                &EngineError::gpu(
                    "Qwen3-ASR stopped with an error. hipStreamSynchronize(s): unspecified launch failure"
                )
                .as_reload()
            ),
            MeetingSpeechError::Gpu(_)
        ));
        // A rested model start failure without `" hip"` stays Reload (waits/retries rather than moving to CPU).
        assert!(matches!(
            classify_engine_error(
                &EngineError::gpu("Qwen3-ASR didn't start on your graphics card. File temporarily busy.").as_reload()
            ),
            MeetingSpeechError::Reload(_)
        ));
        // Non-GPU errors classify as Fatal.
        assert!(matches!(classify_engine_error(&EngineError::damaged()), MeetingSpeechError::Fatal(_)));

        // Short English utterance (< 16 pieces) with low log-chance must NOT trigger `DOUBT_TO_LOAD`.
        let short_unsure =
            MeetingUtterance { text: "yeah okay".into(), pieces: 4, log_chance: -0.30, ..Default::default() };
        assert!(!is_doubted(&short_unsure, DOUBT_TO_LOAD));
        assert!(!is_doubted(&short_unsure, DOUBT_TO_ASK));

        let long_doubted =
            MeetingUtterance { text: "long unlikely line".into(), pieces: 16, log_chance: -0.25, ..Default::default() };
        assert!(is_doubted(&long_doubted, DOUBT_TO_LOAD));
    }

    #[test]
    fn confirmed_english_line_from_second_reader_is_settled_and_never_loads_urdu() {
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let urdu_loads = Arc::new(AtomicUsize::new(0));
        let confirmed_text = "We shipped the release on Friday afternoon with zero regressions.";
        let primary = FakeBackend::with_second(
            COHERE,
            Arc::clone(&primary_calls),
            MeetingUtterance { text: confirmed_text.into(), language: Some("en".into()), ..Default::default() },
            move |_| {
                Ok(MeetingUtterance {
                    text: confirmed_text.into(),
                    language: Some("en".into()),
                    log_chance: -0.35,
                    pieces: 20,
                    ..Default::default()
                })
            },
        );
        let urdu_loads_cl = Arc::clone(&urdu_loads);
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || Some(Arc::clone(&primary) as Arc<dyn MeetingAsrBackend>)),
            asr_model_for: Arc::new(|_| COHERE),
            build_asr: Arc::new(|_, _| Err(MeetingSpeechError::Fatal("unused".into()))),
            load_urdu: Arc::new(move || {
                urdu_loads_cl.fetch_add(1, Ordering::Relaxed);
                Err("Apex must not load for confirmed English lines".into())
            }),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        for _ in 0..4 {
            let line = models.transcribe(&[0.1; 1600], &[]).unwrap();
            assert_eq!(line, confirmed_text);
        }
        assert_eq!(urdu_loads.load(Ordering::Relaxed), 0);
        assert!(!models.is_promoted_to_urdu());
    }

    #[test]
    fn without_ums_runs_filler_removal_only_without_dictation_cleanup() {
        let res = without_ums(
            COHERE,
            MeetingUtterance {
                text: "Um, hello hello, uh, test test.".into(),
                language: Some("en".into()),
                ..Default::default()
            },
        );
        // Repeated words ("hello hello", "test test") must remain untouched; only fillers are removed.
        assert_eq!(res.text, "Hello hello, test test.");

        // Non-English (German "um") stays untouched.
        let de = without_ums(
            COHERE,
            MeetingUtterance { text: "Ich komme um acht.".into(), language: Some("de".into()), ..Default::default() },
        );
        assert_eq!(de.text, "Ich komme um acht.");
    }

    #[test]
    fn transcribe_via_speech_engine_skips_short_hints_and_retries_when_hint_is_echoed() {
        use skryb_engine::speech_engine::TranscribeOptions;

        struct EchoingEngine {
            seen_contexts: Mutex<Vec<Option<String>>>,
        }
        impl SpeechEngine for EchoingEngine {
            fn takes_hint(&self) -> bool {
                true
            }
            fn transcribe(
                &self,
                _samples: &[f32],
                opts: &TranscribeOptions<'_>,
            ) -> skryb_engine::Result<EngineTranscript> {
                unpoisoned(&self.seen_contexts).push(opts.context.map(str::to_owned));
                if let Some(hint) = opts.context {
                    return Ok(EngineTranscript::new(hint, Some("en"), 1.0, 0.1));
                }
                Ok(EngineTranscript::new("Actual meeting speech.", Some("en"), 1.0, 0.1))
            }
        }

        let engine = Arc::new(EchoingEngine { seen_contexts: Mutex::new(Vec::new()) });
        let engine_dyn: Arc<dyn SpeechEngine> = engine.clone();
        let terms = vec![Term { written: "Skryb".into(), note: "app".into(), heard_as: vec![], phonetic: false }];

        // Short clip (< 2s) receives no hint at all.
        let short = transcribe_via_speech_engine(&engine_dyn, &vec![0.1; 16_000], "en", &terms, None).unwrap();
        assert_eq!(short.text, "Actual meeting speech.");
        assert_eq!(*unpoisoned(&engine.seen_contexts), vec![None]);

        // Longer clip (>= 2s) gets the hint, echoes it, and automatically retries without the hint.
        unpoisoned(&engine.seen_contexts).clear();
        let long = transcribe_via_speech_engine(&engine_dyn, &vec![0.1; 40_000], "en", &terms, None).unwrap();
        assert_eq!(long.text, "Actual meeting speech.");
        assert_eq!(unpoisoned(&engine.seen_contexts).len(), 2);
        assert!(unpoisoned(&engine.seen_contexts)[0].is_some());
        assert_eq!(unpoisoned(&engine.seen_contexts)[1], None);
    }

    #[test]
    fn meeting_models_for_app_uses_configured_dictation_model_when_no_engine_is_active() {
        let dir = crate::testing::home("asr-no-active-dictation");
        let core = Arc::new(
            skryb_core::Core::open(
                skryb_core::paths::Paths::at(&dir),
                "test",
                skryb_core::time::Stamp::now(),
                &crate::ENGINES,
            )
            .unwrap(),
        );
        // Install Cohere on disk and select it in config, while leaving Engines::active() == None.
        let model = skryb_core::models::Model::find(COHERE).unwrap();
        let snap = core
            .paths
            .models()
            .join(format!("models--{}", model.repo.replace('/', "--")))
            .join("snapshots")
            .join(model.revision);
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("config.json"), "{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"").unwrap();
        core.config.set("transcription.model_size", COHERE);

        let words = Arc::new(crate::words::Words::new(&core.paths));
        let engines = Arc::new(crate::engines::Engines::new(Arc::clone(&core), words));
        assert!(engines.active().is_none());

        let mut models = MeetingModels::for_app("en", core, engines, Arc::new(KeptUrduModel::new()));
        // Passing "" (from engines.active() == None) must resolve to the configured COHERE model, not fall off.
        assert_eq!(models.resolved_asr_model(""), COHERE);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn borrowed_backend_respects_closed_turns_and_yields_to_waiting_dictation() {
        use skryb_core::models::Engine;
        use skryb_engine::engine_turns::EngineTurns;
        use skryb_engine::speech_engine::TranscribeOptions;

        struct PreemptibleEngine {
            started: Arc<std::sync::Barrier>,
            calls: Arc<AtomicUsize>,
            last_clean: Arc<Mutex<Option<bool>>>,
        }
        impl SpeechEngine for PreemptibleEngine {
            fn works_ahead(&self) -> Option<bool> {
                Some(false)
            }
            fn transcribe(
                &self,
                _samples: &[f32],
                opts: &TranscribeOptions<'_>,
            ) -> skryb_engine::Result<EngineTranscript> {
                *unpoisoned(&self.last_clean) = Some(opts.clean);
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    self.started.wait();
                    let so_far = opts.so_far.expect("borrowed meeting must pass SoFar");
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !so_far.is_dropped() && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    assert!(so_far.is_dropped(), "waiting dictation must set so_far.drop");
                    return Ok(EngineTranscript::new("partial", Some("en"), 1.0, 0.1));
                }
                Ok(EngineTranscript::new("full line after dictation", Some("en"), 1.0, 0.1))
            }
        }

        let turns = Arc::new(EngineTurns::new());
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let calls = Arc::new(AtomicUsize::new(0));
        let last_clean = Arc::new(Mutex::new(None));
        let active = ActiveEngine {
            model_name: COHERE.to_owned(),
            engine_id: Engine::NativeCohere,
            engine: Arc::new(PreemptibleEngine {
                started: Arc::clone(&barrier),
                calls: Arc::clone(&calls),
                last_clean: Arc::clone(&last_clean),
            }),
            second_reader: None,
            turns: Arc::clone(&turns),
            fell_back: None,
        };
        let backend = Arc::new(BorrowedDictationBackend::new(active));

        let b_worker = Arc::clone(&backend);
        let meeting_thread = std::thread::spawn(move || b_worker.transcribe(&[0.1; 1600], "en", &[]));

        barrier.wait();
        // Request a dictation turn while meeting is mid-decode: this preempts meeting, runs dictation, then meeting retries.
        let dict_turn = turns.dictation().expect("dictation turn granted");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        drop(dict_turn);

        let utterance = meeting_thread.join().unwrap().unwrap();
        assert_eq!(utterance.text, "full line after dictation");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(*unpoisoned(&last_clean), Some(false), "meeting decode must pass clean: false");

        // Once EngineTurns is closed, borrowed transcribe must refuse without touching the closing engine.
        turns.close();
        let closed_res = backend.transcribe(&[0.1; 1600], "en", &[]);
        assert!(matches!(closed_res, Err(MeetingSpeechError::Reload(_))));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn meeting_adopts_shared_dictation_model_after_dictation_switches_to_cohere() {
        let own_calls = Arc::new(AtomicUsize::new(0));
        let own_disposed = Arc::new(AtomicBool::new(false));
        let dict_cohere_calls = Arc::new(AtomicUsize::new(0));

        struct DisposableFake {
            model: &'static str,
            calls: Arc<AtomicUsize>,
            disposed: Arc<AtomicBool>,
        }
        impl MeetingAsrBackend for DisposableFake {
            fn model_name(&self) -> &str {
                self.model
            }
            fn transcribe(
                &self,
                _audio: &[f32],
                _language: &str,
                _terms: &[Term],
            ) -> Result<MeetingUtterance, MeetingSpeechError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(MeetingUtterance {
                    text: format!("from {}", self.model),
                    language: Some("en".into()),
                    ..Default::default()
                })
            }
            fn dispose(&self) {
                self.disposed.store(true, Ordering::Release);
            }
        }

        let parakeet: Arc<dyn MeetingAsrBackend> = Arc::new(DisposableFake {
            model: skryb_core::models::DEFAULT_MODEL,
            calls: Arc::new(AtomicUsize::new(0)),
            disposed: Arc::new(AtomicBool::new(false)),
        });
        let cohere_nano: Arc<dyn MeetingAsrBackend> = Arc::new(DisposableFake {
            model: COHERE_NANO,
            calls: Arc::clone(&dict_cohere_calls),
            disposed: Arc::new(AtomicBool::new(false)),
        });
        let current_dictation = Arc::new(Mutex::new(Some(Arc::clone(&parakeet))));
        let current_for_hook = Arc::clone(&current_dictation);
        let own_calls_cl = Arc::clone(&own_calls);
        let own_disposed_cl = Arc::clone(&own_disposed);

        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || unpoisoned(&current_for_hook).clone()),
            asr_model_for: Arc::new(
                |dict| if dict == COHERE_NANO { COHERE_NANO } else { skryb_core::models::LARGEST_MODEL },
            ),
            build_asr: Arc::new(move |model, _| {
                assert_eq!(model, skryb_core::models::LARGEST_MODEL);
                Ok(Arc::new(DisposableFake {
                    model: skryb_core::models::LARGEST_MODEL,
                    calls: Arc::clone(&own_calls_cl),
                    disposed: Arc::clone(&own_disposed_cl),
                }))
            }),
            load_urdu: Arc::new(|| Err("unused".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        assert_eq!(models.transcribe(&[0.1; 1600], &[]).unwrap(), "from qwen3-asr-1.7b");
        assert_eq!(own_calls.load(Ordering::Relaxed), 1);
        assert!(!own_disposed.load(Ordering::Acquire));

        // User switches dictation to Cohere Nano: meeting should share it and drop its own Qwen3-ASR copy.
        *unpoisoned(&current_dictation) = Some(cohere_nano);
        assert_eq!(models.transcribe(&[0.1; 1600], &[]).unwrap(), "from cohere-transcribe-2.0-nano");
        assert_eq!(dict_cohere_calls.load(Ordering::Relaxed), 1);
        assert!(own_disposed.load(Ordering::Acquire));
    }

    #[test]
    fn non_work_ahead_borrowed_engine_finishes_its_line_instead_of_dropping_and_redoing() {
        use skryb_core::models::Engine;
        use skryb_engine::engine_turns::EngineTurns;
        use skryb_engine::speech_engine::TranscribeOptions;

        struct FinishOnceEngine {
            started: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            turns: Arc<EngineTurns>,
            calls: Arc<AtomicUsize>,
            saw_so_far: Arc<AtomicBool>,
        }
        impl SpeechEngine for FinishOnceEngine {
            fn works_ahead(&self) -> Option<bool> {
                None
            }
            fn transcribe(
                &self,
                _samples: &[f32],
                opts: &TranscribeOptions<'_>,
            ) -> skryb_engine::Result<EngineTranscript> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                if opts.so_far.is_some() {
                    self.saw_so_far.store(true, Ordering::Release);
                }
                if n == 0
                    && let Some(tx) = unpoisoned(&self.started).take()
                {
                    let _ = tx.send(());
                }
                // Wait deterministically until the dictation actually arrives and queues on EngineTurns.
                let deadline = Instant::now() + Duration::from_secs(5);
                while self.turns.dictations_waiting().load(Ordering::Acquire) == 0 && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                Ok(EngineTranscript::new("completed without redo", Some("en"), 1.0, 0.1))
            }
        }

        let turns = Arc::new(EngineTurns::new());
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (meeting_done_tx, meeting_done_rx) = std::sync::mpsc::channel();
        let calls = Arc::new(AtomicUsize::new(0));
        let saw_so_far = Arc::new(AtomicBool::new(false));
        let active = ActiveEngine {
            model_name: JAIS_ASR.to_owned(),
            engine_id: Engine::NativeJaisAsr,
            engine: Arc::new(FinishOnceEngine {
                started: Mutex::new(Some(started_tx)),
                turns: Arc::clone(&turns),
                calls: Arc::clone(&calls),
                saw_so_far: Arc::clone(&saw_so_far),
            }),
            second_reader: None,
            turns: Arc::clone(&turns),
            fell_back: None,
        };
        let backend = Arc::new(BorrowedDictationBackend::new(active));
        let b_worker = Arc::clone(&backend);
        let meeting_thread = std::thread::spawn(move || {
            let res = b_worker.transcribe(&[0.1; 1600], "ar", &[]);
            let _ = meeting_done_tx.send(res);
        });

        started_rx.recv_timeout(Duration::from_secs(5)).expect("meeting started transcribing");
        let dict_turn = turns.dictation().expect("dictation turn granted after meeting finishes");
        drop(dict_turn);

        let utterance = meeting_done_rx.recv_timeout(Duration::from_secs(5)).expect("meeting finished").unwrap();
        meeting_thread.join().unwrap();
        assert_eq!(utterance.text, "completed without redo");
        assert_eq!(calls.load(Ordering::Relaxed), 1, "must not drop and redo a non-work-ahead line");
        assert!(!saw_so_far.load(Ordering::Acquire), "must not pass SoFar to non-work-ahead engine");
    }

    #[test]
    fn model_swap_mid_borrowed_line_falls_back_to_own_model_without_losing_last_lines() {
        use skryb_core::models::Engine;
        use skryb_engine::engine_turns::EngineTurns;
        use skryb_engine::speech_engine::TranscribeOptions;

        struct InterruptibleCohere {
            started: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        }
        impl SpeechEngine for InterruptibleCohere {
            fn works_ahead(&self) -> Option<bool> {
                Some(false)
            }
            fn transcribe(
                &self,
                _samples: &[f32],
                opts: &TranscribeOptions<'_>,
            ) -> skryb_engine::Result<EngineTranscript> {
                if let Some(tx) = unpoisoned(&self.started).take() {
                    let _ = tx.send(());
                }
                let so_far = opts.so_far.expect("work-ahead engine receives SoFar");
                let deadline = Instant::now() + Duration::from_secs(5);
                while !so_far.is_dropped() && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                Ok(EngineTranscript::new("interrupted partial", Some("en"), 1.0, 0.1))
            }
        }

        let turns = Arc::new(EngineTurns::new());
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let old_borrowed: Arc<dyn MeetingAsrBackend> = Arc::new(BorrowedDictationBackend::new(ActiveEngine {
            model_name: COHERE.to_owned(),
            engine_id: Engine::NativeCohere,
            engine: Arc::new(InterruptibleCohere { started: Mutex::new(Some(started_tx)) }),
            second_reader: None,
            turns: Arc::clone(&turns),
            fell_back: None,
        }));
        let current_dictation: Arc<Mutex<Option<Arc<dyn MeetingAsrBackend>>>> =
            Arc::new(Mutex::new(Some(old_borrowed)));
        let dict_hook = Arc::clone(&current_dictation);
        let own_calls = Arc::new(AtomicUsize::new(0));
        let own_calls_cl = Arc::clone(&own_calls);

        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || unpoisoned(&dict_hook).clone()),
            asr_model_for: Arc::new(|dict| if dict == COHERE { COHERE } else { COHERE_NANO }),
            build_asr: Arc::new(move |_, _| {
                Ok(FakeBackend::new(COHERE_NANO, Arc::clone(&own_calls_cl), |_| {
                    Ok(MeetingUtterance {
                        text: "last line kept".into(),
                        language: Some("en".into()),
                        ..Default::default()
                    })
                }))
            }),
            load_urdu: Arc::new(|| Err("unused".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };

        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        let line = std::thread::scope(|scope| {
            let turns_swap = Arc::clone(&turns);
            let current_swap = Arc::clone(&current_dictation);
            let swapper = scope.spawn(move || {
                started_rx.recv_timeout(Duration::from_secs(5)).expect("borrowed transcribe started");
                // Simulate Engines::put_in_use: take dictation turn (preempts meeting), replace active with None, close old turns.
                let turn = turns_swap.dictation().expect("swap dictation turn");
                *unpoisoned(&current_swap) = None;
                turns_swap.close();
                drop(turn);
            });
            let res = models.transcribe(&[0.1; 1600], &[]);
            swapper.join().unwrap();
            res
        });

        assert_eq!(line.expect("must not fail with reloading error"), "last line kept");
        assert_eq!(own_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn terms_here_reads_utf16_people_file() {
        let dir = crate::testing::home("terms-here-utf16");
        let file = dir.join("people.json");
        let raw = r#"{"version": 1, "people": [{"written": "Zarqa"}]}"#;
        let utf16: Vec<u8> = [0xFEFF].into_iter().chain(raw.encode_utf16()).flat_map(u16::to_le_bytes).collect();
        fs::write(&file, utf16).unwrap();
        let terms = terms_here(&file, &BTreeMap::new());
        assert!(terms.iter().any(|t| t.written == "Zarqa"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn written_stops_immediately_when_real_borrowed_dictation_hook_returns_same_closed_engine() {
        use crate::engines::ActiveEngine;
        use skryb_core::models::Engine;
        use skryb_engine::engine_turns::EngineTurns;
        use skryb_engine::speech_engine::{SpeechEngine, TranscribeOptions};
        use std::sync::atomic::AtomicUsize;

        struct DummySpeech;
        impl SpeechEngine for DummySpeech {
            fn transcribe(
                &self,
                _samples: &[f32],
                _opts: &TranscribeOptions<'_>,
            ) -> skryb_engine::Result<EngineTranscript> {
                Ok(EngineTranscript::new("ok", Some("en"), 1.0, 0.1))
            }
        }

        let turns = Arc::new(EngineTurns::new());
        turns.close();
        let active = ActiveEngine {
            model_name: COHERE_NANO.to_owned(),
            engine_id: Engine::CpuCohere,
            engine: Arc::new(DummySpeech),
            second_reader: None,
            turns,
            fell_back: None,
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_hook = Arc::clone(&calls);
        let active_hook = active.clone();
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(move || {
                let n = calls_hook.fetch_add(1, Ordering::SeqCst) + 1;
                assert!(n <= 4, "infinite retry loop: closed borrowed engine was queried {n} times");
                Some(Arc::new(BorrowedDictationBackend::new(active_hook.clone())) as Arc<dyn MeetingAsrBackend>)
            }),
            asr_model_for: Arc::new(|_| COHERE_NANO),
            build_asr: Arc::new(|_, _| panic!("must not build own engine when dictation is still closed same engine")),
            load_urdu: Arc::new(|| Err("no urdu".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };
        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        let err = models
            .transcribe(&vec![0.1; 16_000], &[])
            .expect_err("same closed borrowed engine must return Reload error instead of looping forever");
        assert!(matches!(err, MeetingSpeechError::Reload(_)), "expected Reload, got {err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "should detect duplicate closed engine on second query");
    }

    #[test]
    fn meeting_gpu_fallback_news_and_jais_error_strip_raw_driver_text() {
        use skryb_core::text_in_words;

        struct StubCpuBackend(&'static str, &'static str);
        impl MeetingAsrBackend for StubCpuBackend {
            fn model_name(&self) -> &str {
                self.0
            }
            fn transcribe(
                &self,
                _: &[f32],
                _: &str,
                _: &[skryb_text::Term],
            ) -> Result<MeetingUtterance, MeetingSpeechError> {
                Ok(MeetingUtterance { text: self.1.to_owned(), language: Some("en".into()), ..Default::default() })
            }
            fn dispose(&self) {}
        }

        // 1) GPU->CPU fallback news must pass raw driver error through text_in_words.
        let hooks = MeetingModelHooks {
            active_dictation: Arc::new(|| None),
            asr_model_for: Arc::new(|_| COHERE_NANO),
            build_asr: Arc::new(|_, on_cpu| {
                if !on_cpu {
                    Err(MeetingSpeechError::Gpu("hipStreamSynchronize(0): unspecified launch failure".into()))
                } else {
                    Ok(Arc::new(StubCpuBackend(COHERE_NANO, "cpu ok")) as Arc<dyn MeetingAsrBackend>)
                }
            }),
            load_urdu: Arc::new(|| Err("no urdu".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };
        let mut models = MeetingModels::with_hooks("en", hooks, Arc::new(KeptUrduModel::new()));
        let text = models.transcribe(&vec![0.1; 16_000], &[]).unwrap();
        assert_eq!(text, "cpu ok");
        let news = models.take_news().expect("fallback must set news");
        assert!(
            !news.contains("hipStreamSynchronize"),
            "meeting fallback warning must not leak raw driver text: {news:?}"
        );

        // 2) Jais-ASR GPU refusal must also sanitize driver reason so text_in_words preserves the Jais sentence.
        let hooks_jais = MeetingModelHooks {
            active_dictation: Arc::new(|| None),
            asr_model_for: Arc::new(|_| JAIS_ASR),
            build_asr: Arc::new(|_, _| {
                Err(MeetingSpeechError::Gpu("hipStreamSynchronize(0): unspecified launch failure".into()))
            }),
            load_urdu: Arc::new(|| Err("no urdu".into())),
            open_labeller: Arc::new(|_| (Box::new(Vad::new()), None)),
        };
        let mut models_jais = MeetingModels::with_hooks("ar", hooks_jais, Arc::new(KeptUrduModel::new()));
        let err = models_jais.transcribe(&vec![0.1; 16_000], &[]).unwrap_err();
        let shown = text_in_words(&err.to_string());
        assert!(shown.contains("Jais-ASR"), "sanitized Jais refusal must keep Jais explanation, got: {shown:?}");
        assert!(!shown.contains("hipStreamSynchronize"), "must not leak raw driver text: {shown:?}");
    }
}
