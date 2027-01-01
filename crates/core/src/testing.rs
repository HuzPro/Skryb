//! A host that only notes what it is asked for, to try the window's API without the app.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use skryb_coach::CoachCoordinator;
use skryb_meetings::English;
use skryb_translate::TranslationService;
use skryb_update::UpdateStatus;

use crate::host::{Cue, Dictate, Host, KeyMove, LiveMeetingHandle, Microphone, MicrophoneRefused, Take, UpdateRefused};
use crate::models::{Engine, EngineDescriptor, Hardware, HardwareProfile, Model, descriptors_for};
use crate::settings::Changes;
use crate::unpoisoned;

type Keys = Box<dyn Fn(KeyMove) + Send + Sync>;

#[derive(Default)]
pub struct TestHost {
    pub engines: Vec<Engine>,
    pub descriptors: Mutex<Option<Vec<EngineDescriptor>>>,
    pub device: (Option<String>, Option<String>),
    pub active_model: Mutex<Option<String>>,
    pub engine_swapping: Mutex<bool>,
    pub hardware: Mutex<Option<Hardware>>,
    pub hardware_profile: Mutex<Option<HardwareProfile>>,
    /// What a probe finds.
    pub found: Option<Hardware>,
    pub streaming_supported: Option<bool>,
    pub has_cpu_diarizer: Option<bool>,
    pub display_languages: Option<HashSet<String>>,
    pub total_memory_bytes: Option<u64>,
    pub microphones: Vec<Microphone>,
    /// What the meter hears as soon as it starts.
    pub levels: Vec<f64>,
    pub refuses_microphone: Option<MicrophoneRefused>,
    pub is_blocked_by_windows: bool,
    /// What a dictation in setup comes to.
    pub take: Take,
    pub room_to_make_ready: u64,
    /// The size of a runtime that a model needs and this PC doesn't have yet.
    pub comes_along: Mutex<Option<(&'static str, u64)>>,
    pub refuses_capture: bool,
    pub copilot_is_right_ctrl: bool,
    pub refuses_to_play: bool,
    /// What another try at a recording comes to.
    pub heard: Option<Result<String, String>>,
    pub last_retry_language: Mutex<Option<String>>,
    pub update: Mutex<Option<UpdateStatus>>,
    pub update_ready: Mutex<bool>,
    pub meeting_recording: Mutex<bool>,
    pub live_meeting: Mutex<Option<Value>>,
    pub live_sessions: Mutex<HashMap<String, LiveMeetingHandle>>,
    pub start_meeting_error: Mutex<Option<String>>,
    pub transcribe_file_error: Mutex<Option<String>>,
    pub deferred_meeting_names: Mutex<HashMap<String, String>>,
    pub recycle_dir: Option<PathBuf>,
    pub recycle_error: Mutex<Option<String>>,
    pub meeting_english: Mutex<Option<English>>,
    pub translation_service: Mutex<Option<Arc<TranslationService>>>,
    pub coach_coordinator: Mutex<Option<Arc<CoachCoordinator>>>,
    pub noted: Noted,
}

#[derive(Default)]
pub struct Noted {
    calls: Mutex<Vec<String>>,
    keys: Mutex<Option<Keys>>,
}

impl TestHost {
    /// What the host was asked for so far, but for questions.
    pub fn calls(&self) -> Vec<String> {
        unpoisoned(&self.noted.calls).clone()
    }

    fn listen(&self, what: &str, name: &str, mut heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused> {
        self.note(format!("{what} {name}"));
        self.levels.iter().for_each(|level| heard(*level));
        self.refuses_microphone.clone().map_or(Ok(()), Err)
    }

    /// Press or let go of a key while a shortcut is recorded.
    pub fn key(&self, key: KeyMove) {
        if let Some(keys) = &*unpoisoned(&self.noted.keys) {
            keys(key);
        }
    }

    fn note(&self, call: impl Into<String>) {
        unpoisoned(&self.noted.calls).push(call.into());
    }
}

impl Host for TestHost {
    fn engines(&self) -> &[Engine] {
        &self.engines
    }

    fn engine_descriptors(&self) -> Vec<EngineDescriptor> {
        if let Some(custom) = unpoisoned(&self.descriptors).clone() {
            return custom;
        }
        descriptors_for(&self.engines)
    }

    fn engine_device(&self) -> (Option<String>, Option<String>) {
        self.device.clone()
    }

    fn active_model(&self) -> Option<String> {
        unpoisoned(&self.active_model).clone()
    }

    fn is_engine_swapping(&self) -> bool {
        *unpoisoned(&self.engine_swapping)
    }

    fn hardware(&self) -> Option<Hardware> {
        unpoisoned(&self.hardware).clone()
    }

    fn hardware_profile(&self) -> Option<HardwareProfile> {
        if let Some(profile) = unpoisoned(&self.hardware_profile).clone() {
            return Some(profile);
        }
        self.hardware().map(HardwareProfile::from)
    }

    fn streaming_supported(&self) -> bool {
        if let Some(flag) = self.streaming_supported {
            return flag;
        }
        self.hardware_profile().is_some_and(|hw| hw.kind != crate::models::HardwareKind::Cpu)
            && self.engine_descriptors().iter().any(|d| d.supports_streaming && (d.available || d.comes_along))
    }

    fn has_cpu_diarizer(&self) -> bool {
        self.has_cpu_diarizer.unwrap_or(true)
    }

    fn display_languages(&self) -> Option<HashSet<String>> {
        self.display_languages.clone()
    }

    fn total_memory_bytes(&self) -> Option<u64> {
        self.total_memory_bytes
    }

    fn probe_hardware(&self, done: Box<dyn FnOnce() + Send>) {
        self.note("probe");
        unpoisoned(&self.hardware).clone_from(&self.found);
        done();
    }

    fn load_model(&self) {
        self.note("load model");
    }

    fn settings_saved(&self, changes: Changes) {
        self.note(format!("saved {}", serde_json::json!(changes)));
    }

    fn repaint_icon(&self) {
        self.note("repaint icon");
    }

    fn look_changed(&self) {
        self.note("look changed");
    }

    fn pattern_works(&self, pattern: &str, _replacement: &str) -> bool {
        !pattern.ends_with('(')
    }

    fn microphones(&self, look_again: bool) -> Vec<Microphone> {
        if look_again {
            self.note("look for microphones");
        }
        self.microphones.clone()
    }

    fn start_meter(&self, name: &str, heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused> {
        self.listen("meter", name, heard)
    }

    fn stop_meter(&self) {
        self.note("stop meter");
    }

    fn start_take(&self, name: &str, heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused> {
        self.listen("take", name, heard)
    }

    fn finish_take(&self, model: Option<&'static Model>) -> Result<Take, String> {
        self.note(format!("finish take with {}", model.map_or("nothing", |model| model.name)));
        Ok(Take { written: self.take.written.clone().filter(|_| model.is_some()), ..self.take.clone() })
    }

    fn microphones_are_blocked(&self) -> bool {
        self.is_blocked_by_windows
    }

    fn room_to_make_ready(&self, _model: &Model, _snapshot: &Path) -> u64 {
        self.room_to_make_ready
    }

    fn comes_along_bytes(&self, model: &Model) -> u64 {
        unpoisoned(&self.comes_along).filter(|(needs_it, _)| *needs_it == model.name).map_or(0, |(_, bytes)| bytes)
    }

    fn discard_comes_along(&self, model: &Model) {
        self.note(format!("discard what comes along with {}", model.name));
    }

    fn make_ready(&self, model: &Model, _snapshot: &Path, _stop: &dyn Fn() -> bool) -> io::Result<()> {
        self.note(format!("make {} ready", model.name));
        Ok(())
    }

    fn setup_done(&self) {
        self.note("setup done");
    }

    fn start_capture(&self, keys: Keys) -> Result<(), String> {
        if self.refuses_capture {
            return Err("no hook".into());
        }
        self.note("start capture");
        *unpoisoned(&self.noted.keys) = Some(keys);
        Ok(())
    }

    fn stop_capture(&self) {
        self.note("stop capture");
    }

    fn copilot_acts_as_right_ctrl(&self) -> bool {
        self.copilot_is_right_ctrl
    }

    fn preview_cue(&self, cue: Cue, volume: f64) {
        self.note(format!("cue {cue:?} {volume}"));
    }

    fn play(&self, samples: Vec<f32>, rate: u32) -> Result<(), String> {
        self.note(format!("play {} at {rate}", samples.len()));
        if self.refuses_to_play { Err("no speakers".into()) } else { Ok(()) }
    }

    fn stop_playing(&self) {
        self.note("stop playing");
    }

    fn transcribe(&self, recording: PathBuf, done: Box<dyn FnOnce(Result<String, String>) + Send>) {
        let name = recording.file_name().unwrap_or_default().to_string_lossy().into_owned();
        self.note(format!("transcribe {name}"));
        if let Some(heard) = self.heard.clone() {
            done(heard);
        }
    }

    fn transcribe_in_language(
        &self,
        recording: PathBuf,
        language: &str,
        done: Box<dyn FnOnce(Result<String, String>) + Send>,
    ) {
        *unpoisoned(&self.last_retry_language) = Some(language.to_owned());
        self.transcribe(recording, done);
    }

    fn dictate(&self, what: Dictate) {
        self.note(format!("dictate {what:?}"));
    }

    fn open_folder(&self, folder: &Path) {
        self.note(format!("open {}", folder.display()));
    }

    fn open_windows_settings(&self, page: &str) {
        self.note(format!("open {page}"));
    }

    fn update_status(&self) -> Option<UpdateStatus> {
        unpoisoned(&self.update).clone()
    }

    fn check_for_updates(&self) -> bool {
        if unpoisoned(&self.update).is_none() {
            return false;
        }
        self.note("check updates");
        true
    }

    fn install_update(&self) -> Result<(), UpdateRefused> {
        if unpoisoned(&self.update).is_none() {
            return Err(UpdateRefused::Unavailable);
        }
        if !*unpoisoned(&self.update_ready) {
            return Err(UpdateRefused::NotReady);
        }
        self.note("install update");
        Ok(())
    }

    fn meeting_recording(&self) -> bool {
        *unpoisoned(&self.meeting_recording)
    }

    fn live_meeting(&self) -> Option<Value> {
        unpoisoned(&self.live_meeting).clone()
    }

    fn live_meeting_session(&self, id: &str) -> Option<LiveMeetingHandle> {
        unpoisoned(&self.live_sessions).get(id).cloned()
    }

    fn start_meeting(&self) -> Result<(), String> {
        if let Some(err) = unpoisoned(&self.start_meeting_error).clone() {
            return Err(err);
        }
        self.note("start meeting");
        *unpoisoned(&self.meeting_recording) = true;
        Ok(())
    }

    fn stop_meeting(&self) {
        self.note("stop meeting");
        *unpoisoned(&self.meeting_recording) = false;
    }

    fn transcribe_meeting_file(&self, path: PathBuf, language: String) -> Result<(), String> {
        if let Some(err) = unpoisoned(&self.transcribe_file_error).clone() {
            return Err(err);
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        self.note(format!("transcribe file {name} [{language}]"));
        Ok(())
    }

    fn name_meeting_later(&self, id: &str, name: &str) -> bool {
        if self.live_meeting_session(id).is_some_and(|session| session.is_recording) {
            unpoisoned(&self.deferred_meeting_names).insert(id.to_owned(), name.to_owned());
            return true;
        }
        false
    }

    fn let_go_meeting(&self, id: &str) -> Result<(), String> {
        let mut sessions = unpoisoned(&self.live_sessions);
        if sessions.get(id).is_some_and(|session| session.is_recording) {
            return Err("This meeting is still being recorded or transcribed. Stop it first.".to_owned());
        }
        sessions.remove(id);
        Ok(())
    }

    fn recycle_folder(&self, folder: &Path) -> io::Result<()> {
        if let Some(err) = unpoisoned(&self.recycle_error).clone() {
            return Err(io::Error::other(err));
        }
        if let Some(bin) = &self.recycle_dir {
            fs::create_dir_all(bin)?;
            let name = folder.file_name().unwrap_or(folder.as_os_str());
            return fs::rename(folder, bin.join(name));
        }
        fs::remove_dir_all(folder)
    }

    fn meeting_english(&self) -> Option<English> {
        unpoisoned(&self.meeting_english).clone()
    }

    fn translation_service(&self) -> Option<Arc<TranslationService>> {
        unpoisoned(&self.translation_service).clone()
    }

    fn install_translation(&self) {
        self.note("install translation");
        if let Some(service) = self.translation_service() {
            service.install();
        }
    }

    fn coach_coordinator(&self) -> Option<Arc<CoachCoordinator>> {
        unpoisoned(&self.coach_coordinator).clone()
    }
}
