//! What the settings window asks for that only the running app can do.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use skryb_coach::CoachCoordinator;
use skryb_core::host::{
    Cue, Dictate, Host, KeyMove, LiveMeetingHandle, Microphone, MicrophoneRefused, Take, UpdateRefused,
};
use skryb_core::in_words;
use skryb_core::models::{Engine, EngineDescriptor, Hardware, HardwareProfile, Model};
use skryb_core::settings::{Changes, saves_dictations};
use skryb_desktop::hotkeys::copilot_key_acts_as_right_ctrl;
use skryb_desktop::microphone::{LevelMeter, is_blocked_by_windows};
use skryb_desktop::sounds;
use skryb_engine::SAMPLE_RATE;
use skryb_meetings::English;
use skryb_translate::TranslationService;
use skryb_update::UpdateStatus;

use crate::app::{App, open_in_background};
use crate::dictation::{Ask, at_our_rate, load};
use crate::{ENGINES, in_background, unpoisoned};

pub struct WindowHost(pub Arc<App>);

/// Listen on the microphone `name` from now on, in place of what `slot` has listened to.
fn listen(
    slot: &Mutex<Option<LevelMeter>>,
    name: &str,
    is_take: bool,
    heard: Box<dyn FnMut(f64) + Send>,
) -> Result<(), MicrophoneRefused> {
    let mut slot = unpoisoned(slot);
    *slot = None;
    let started = LevelMeter::start(name, is_take, heard).map_err(|error| MicrophoneRefused {
        message: error.message.to_owned(),
        settings: error.settings.map(str::to_owned),
    })?;
    *slot = Some(started);
    Ok(())
}

impl Host for WindowHost {
    fn engines(&self) -> &[Engine] {
        &ENGINES
    }

    fn engine_descriptors(&self) -> Vec<EngineDescriptor> {
        self.0.engines.descriptors()
    }

    fn engine_device(&self) -> (Option<String>, Option<String>) {
        self.0.engines.device_info()
    }

    fn active_model(&self) -> Option<String> {
        let name = self.0.engines.active_model_name();
        (!name.is_empty()).then_some(name)
    }

    fn hardware(&self) -> Option<Hardware> {
        self.0.engines.hardware()
    }

    fn hardware_profile(&self) -> Option<HardwareProfile> {
        self.0.engines.hardware_profile()
    }

    fn streaming_supported(&self) -> bool {
        self.0.engines.streaming_supported()
    }

    fn has_cpu_diarizer(&self) -> bool {
        crate::card::has_cpu_diarizer()
    }

    fn probe_hardware(&self, done: Box<dyn FnOnce() + Send>) {
        let engines = Arc::clone(&self.0.engines);
        in_background("look-for-card", move || {
            let _ = engines.detect_hardware();
            engines.bring_hardware_files();
            done();
        });
    }

    fn load_model(&self) {
        let app = Arc::clone(&self.0);
        in_background("model-swap", move || app.swap_model());
    }

    fn is_engine_swapping(&self) -> bool {
        self.0.engines.is_swapping()
    }

    fn settings_saved(&self, changes: Changes) {
        let core = &self.0.core;
        self.0.look_changed();
        if changes.hotkey_changed {
            self.0.shortcuts_changed();
        }
        if changes.output_changed {
            self.0.parts.words.prepare_punctuation_in_background();
        }
        if changes.history_retention_changed {
            core.pruner.prune_now();
        }
        if changes.diagnostics_changed {
            self.0.stop_unwanted_edit_capture();
            if !core.config.read(saves_dictations) {
                let core = Arc::clone(core);
                in_background("unfinished-delete", move || drop(core.bring_back_unfinished()));
            }
        }
    }

    fn repaint_icon(&self) {
        self.0.repaint_icon();
    }

    fn look_changed(&self) {
        self.0.look_changed();
    }

    fn pattern_works(&self, pattern: &str, replacement: &str) -> bool {
        skryb_text::check_pattern(pattern, replacement).is_ok()
    }

    fn microphones(&self, look_again: bool) -> Vec<Microphone> {
        self.0.list_microphones(look_again)
    }

    fn start_meter(&self, name: &str, heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused> {
        listen(&self.0.meter, name, false, heard)
    }

    fn stop_meter(&self) {
        *unpoisoned(&self.0.meter) = None;
    }

    fn start_take(&self, name: &str, heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused> {
        self.stop_meter();
        listen(&self.0.take, name, true, heard)
    }

    fn finish_take(&self, model: Option<&'static Model>) -> Result<Take, String> {
        let take = unpoisoned(&self.0.take).take();
        let samples = take.map(LevelMeter::finish).unwrap_or_default();
        let written = model.filter(|_| !samples.is_empty()).map(|model| self.0.engines.try_out(model, &samples));
        let written = written.transpose().map_err(|error| error.message)?;
        Ok(Take { audio_seconds: samples.len() as f64 / SAMPLE_RATE as f64, written })
    }

    fn microphones_are_blocked(&self) -> bool {
        is_blocked_by_windows()
    }

    fn room_to_make_ready(&self, model: &Model, snapshot: &Path) -> u64 {
        self.0.engines.room_to_make_ready(model, snapshot)
    }

    fn make_ready(&self, model: &Model, snapshot: &Path, stop: &dyn Fn() -> bool) -> io::Result<()> {
        self.0.engines.make_ready(model, snapshot, stop)
    }

    fn comes_along_bytes(&self, model: &Model) -> u64 {
        self.0.engines.comes_along_bytes(model)
    }

    fn comes_along_room(&self, model: &Model) -> u64 {
        self.0.engines.comes_along_room(model)
    }

    fn bring_comes_along(
        &self,
        model: &Model,
        on_progress: &(dyn Fn(u64, u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), skryb_download::Failure> {
        self.0.engines.bring_comes_along(model, on_progress, stop)
    }

    fn discard_comes_along(&self, model: &Model) {
        self.0.engines.discard_comes_along(model);
    }

    fn setup_done(&self) {
        self.0.setup_done();
    }

    fn start_capture(&self, keys: Box<dyn Fn(KeyMove) + Send + Sync>) -> Result<(), String> {
        let hotkeys = self.0.hotkeys.get().ok_or("Shortcuts have stopped. Try restarting Skryb.")?;
        *unpoisoned(&self.0.captured) = Some(keys.into());
        hotkeys.start_capture()
    }

    fn stop_capture(&self) {
        if let Some(hotkeys) = self.0.hotkeys.get() {
            hotkeys.stop_capture();
        }
        *unpoisoned(&self.0.captured) = None;
    }

    fn copilot_acts_as_right_ctrl(&self) -> bool {
        copilot_key_acts_as_right_ctrl()
    }

    fn preview_cue(&self, cue: Cue, volume: f64) {
        let cue = match cue {
            Cue::Start => sounds::Cue::Start,
            Cue::Stop => sounds::Cue::Stop,
        };
        self.0.sounds.play(cue, volume);
    }

    fn play(&self, samples: Vec<f32>, rate: u32) -> Result<(), String> {
        self.0.sounds.play_recording(at_our_rate(samples, rate))
    }

    fn stop_playing(&self) {
        self.0.sounds.stop_recording();
    }

    fn transcribe(&self, recording: PathBuf, done: Box<dyn FnOnce(Result<String, String>) + Send>) {
        let app = Arc::clone(&self.0);
        in_background("history-retry", move || {
            let text = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                load(&recording).map_err(|error| in_words(&error)).and_then(|samples| {
                    let read = app.engines.read_quiet_too(&samples).map_err(|error| in_words(&error))?;
                    let heard = app.parts.words.apply_punctuation(&read.text);
                    Ok(app
                        .parts
                        .words
                        .pipeline()
                        .process_at_with_language(
                            &heard,
                            &skryb_text::CaretContext::default(),
                            "",
                            read.language.as_deref(),
                        )
                        .text)
                })
            }))
            .unwrap_or_else(|_| {
                log::error!("History retry panicked.");
                Err(skryb_core::text_in_words("history retry panicked"))
            });
            done(text);
        });
    }

    fn transcribe_in_language(
        &self,
        recording: PathBuf,
        language: &str,
        done: Box<dyn FnOnce(Result<String, String>) + Send>,
    ) {
        let app = Arc::clone(&self.0);
        let lang = language.to_owned();
        in_background("history-retry-lang", move || {
            let text = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                load(&recording).map_err(|error| in_words(&error)).and_then(|samples| {
                    let read = app.engines.read_in_language(&samples, &lang).map_err(|error| in_words(&error))?;
                    let heard = app.parts.words.apply_punctuation(&read.text);
                    Ok(app
                        .parts
                        .words
                        .pipeline()
                        .process_at_with_language(
                            &heard,
                            &skryb_text::CaretContext::default(),
                            "",
                            read.language.as_deref(),
                        )
                        .text)
                })
            }))
            .unwrap_or_else(|_| {
                log::error!("History retry (explicit language) panicked.");
                Err(skryb_core::text_in_words("history retry panicked"))
            });
            done(text);
        });
    }

    fn dictate(&self, what: Dictate) {
        let dictations = &self.0.dictations;
        match what {
            Dictate::Toggle => dictations.ask(Ask::Press),
            Dictate::Start if dictations.shared.is_recording() => {}
            Dictate::Start => dictations.ask(Ask::Press),
            Dictate::Stop => dictations.ask(Ask::End),
            Dictate::Cancel => dictations.ask(Ask::Cancel),
        }
    }

    fn open_folder(&self, folder: &Path) {
        open_in_background(folder.to_string_lossy().into_owned());
    }

    fn open_windows_settings(&self, page: &str) {
        open_in_background(page.to_owned());
    }

    fn update_status(&self) -> Option<UpdateStatus> {
        self.0.updater().map(|updater| updater.status())
    }

    fn check_for_updates(&self) -> bool {
        let Some(updater) = self.0.updater() else { return false };
        updater.check_now();
        true
    }

    fn install_update(&self) -> Result<(), UpdateRefused> {
        let updater = self.0.updater().ok_or(UpdateRefused::Unavailable)?;
        if updater.offered_version().is_none() {
            return Err(UpdateRefused::NotReady);
        }
        updater.install();
        Ok(())
    }

    // -- meetings, translation, coach --

    fn meeting_recording(&self) -> bool {
        self.0.meetings.is_recording()
    }

    fn live_meeting(&self) -> Option<Value> {
        self.0.meetings.live()
    }

    fn live_meeting_session(&self, id: &str) -> Option<LiveMeetingHandle> {
        self.0.meetings.live_session(id)
    }

    fn start_meeting(&self) -> Result<(), String> {
        self.0.meetings.start()
    }

    fn stop_meeting(&self) {
        self.0.meetings.stop();
    }

    fn transcribe_meeting_file(&self, path: PathBuf, language: String) -> Result<(), String> {
        self.0.meetings.transcribe_file(path, language)
    }

    fn name_meeting_later(&self, id: &str, name: &str) -> bool {
        self.0.meetings.name_later(id, name)
    }

    fn let_go_meeting(&self, id: &str) -> Result<(), String> {
        self.0.meetings.let_go(id)
    }

    fn recycle_folder(&self, folder: &Path) -> io::Result<()> {
        skryb_desktop::system::move_to_recycle_bin(folder).map_err(io::Error::other)
    }

    fn meeting_english(&self) -> Option<English> {
        self.0.meeting_english()
    }

    fn translation_service(&self) -> Option<Arc<TranslationService>> {
        Some(Arc::clone(&self.0.translation))
    }

    fn coach_coordinator(&self) -> Option<Arc<CoachCoordinator>> {
        Some(Arc::clone(&self.0.coach))
    }
}
