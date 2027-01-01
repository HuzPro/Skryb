//! What the window asks for that only the app itself can do.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use skryb_coach::CoachCoordinator;
use skryb_meetings::{English, Transcript};
use skryb_translate::TranslationService;
use skryb_update::UpdateStatus;

use crate::models::{Engine, EngineDescriptor, Hardware, HardwareKind, HardwareProfile, Model, descriptors_for};
use crate::settings::Changes;

/// Live meeting handle returned by [`Host::live_meeting_session`].
#[derive(Clone)]
pub struct LiveMeetingHandle {
    pub folder: PathBuf,
    pub transcript: Transcript,
    /// True while audio capture or file transcription is still running (before status becomes `"Saved"`).
    pub is_recording: bool,
}

/// Called on the server's threads, several at once. Nothing here may wait for a save in the window to end: the call
/// can come from within one.
pub trait Host: Send + Sync + 'static {
    /// The engines this app has.
    fn engines(&self) -> &[Engine];

    /// Engine descriptors with availability, `comes_along`, and `last_resort` metadata.
    fn engine_descriptors(&self) -> Vec<EngineDescriptor> {
        descriptors_for(self.engines())
    }

    /// Where dictation runs, such as "NPU", and why, when that isn't where it should be.
    fn engine_device(&self) -> (Option<String>, Option<String>);

    /// The speech model currently loaded in dictation, if any (may differ from the newly picked setting during a swap or failed switch).
    fn active_model(&self) -> Option<String> {
        None
    }

    /// Whether a model swap (from settings, hardware files arrival, or processor fallback) is currently running.
    fn is_engine_swapping(&self) -> bool {
        false
    }

    /// What this PC has to run models on, once that is known.
    fn hardware(&self) -> Option<Hardware>;

    /// Full probed hardware profile including NPU and GPU problem details.
    fn hardware_profile(&self) -> Option<HardwareProfile> {
        self.hardware().map(HardwareProfile::from)
    }

    /// Whether detected hardware supports live streaming transcription.
    fn streaming_supported(&self) -> bool {
        self.hardware_profile().is_some_and(|hw| hw.kind != HardwareKind::Cpu)
            && self.engine_descriptors().iter().any(|d| d.supports_streaming && (d.available || d.comes_along))
    }

    /// Whether this CPU supports the native CPU diarizer (`nd_cpu_*.dll`).
    fn has_cpu_diarizer(&self) -> bool {
        true
    }

    /// Optional override for Windows display languages (used in tests); `None` queries Windows directly.
    fn display_languages(&self) -> Option<HashSet<String>> {
        None
    }

    /// Optional override for system RAM bytes (used in tests); `None` queries Windows directly.
    fn total_memory_bytes(&self) -> Option<u64> {
        None
    }

    /// Find that out, on another thread, and call `done` once `hardware` can say.
    fn probe_hardware(&self, done: Box<dyn FnOnce() + Send>);

    /// Load the model that the settings now name, on another thread. It has to end in an
    /// [`EngineLoadCompleted`](crate::events::Event::EngineLoadCompleted) or an
    /// [`EngineLoadFailed`](crate::events::Event::EngineLoadFailed) with the model's name.
    fn load_model(&self);

    /// The settings on disk have changed, and any model they need is in place.
    fn settings_saved(&self, changes: Changes);

    /// Another accent colour was picked, which the app's icon has too.
    fn repaint_icon(&self);

    /// The pill's visibility, look or saved position changed and should update right away.
    fn look_changed(&self) {}

    /// Whether a rule of the dictionary with this pattern can be used.
    fn pattern_works(&self, pattern: &str, replacement: &str) -> bool;

    /// The connected microphones. `look_again` when somebody has just asked for a fresh look.
    fn microphones(&self, look_again: bool) -> Vec<Microphone>;

    /// Tell `heard` how loud the microphone `name` is, from 0 to 1, until [`stop_meter`](Self::stop_meter). An empty
    /// name is Windows' default.
    fn start_meter(&self, name: &str, heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused>;
    fn stop_meter(&self);

    /// As [`start_meter`](Self::start_meter), which it ends, but what is said stays for
    /// [`finish_take`](Self::finish_take). A meter that starts or stops meanwhile changes nothing about the take.
    fn start_take(&self, name: &str, heard: Box<dyn FnMut(f64) + Send>) -> Result<(), MicrophoneRefused>;

    /// End the take, and have `model` write what was said into the microphone since it started. An error is for the log.
    fn finish_take(&self, model: Option<&'static Model>) -> Result<Take, String>;

    /// Whether Windows' privacy settings keep the microphones from Skryb.
    fn microphones_are_blocked(&self) -> bool;

    /// How much room [`make_ready`](Self::make_ready) takes on the disk for `model`, whose files are in `snapshot` or
    /// will be.
    fn room_to_make_ready(&self, model: &Model, snapshot: &Path) -> u64;

    /// Make what this PC's engine loads out of a model's download. `stop` is asked now and then.
    fn make_ready(&self, model: &Model, snapshot: &Path, stop: &dyn Fn() -> bool) -> io::Result<()>;

    /// Extra runtime bytes (such as OpenVINO) that must come alongside `model`, or `0` when already present or unneeded.
    fn comes_along_bytes(&self, _model: &Model) -> u64 {
        0
    }

    /// Extra disk room needed to download and unpack the runtime that comes alongside `model`.
    fn comes_along_room(&self, _model: &Model) -> u64 {
        0
    }

    /// Downloads and unpacks the runtime that comes alongside `model` (for example OpenVINO on a non-AVX2 CPU).
    fn bring_comes_along(
        &self,
        _model: &Model,
        _on_progress: &(dyn Fn(u64, u64) + Sync),
        _stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), skryb_download::Failure> {
        Ok(())
    }

    /// Deletes what a cancelled download of `model` has brought of that runtime.
    fn discard_comes_along(&self, _model: &Model) {}

    /// Whether `model` and any runtime it exclusively depends on are both installed on disk.
    fn is_model_installed(&self, model: &Model, models_dir: &Path) -> bool {
        model.is_installed(models_dir) && self.comes_along_bytes(model) == 0
    }

    /// First-run setup is done and saved: load the model and listen for the shortcuts.
    fn setup_done(&self);

    /// Take every key from here on away from Windows and Skryb's own shortcuts, and tell `keys` of it, until
    /// [`stop_capture`](Self::stop_capture), which isn't called from within `keys`.
    fn start_capture(&self, keys: Box<dyn Fn(KeyMove) + Send + Sync>) -> Result<(), String>;
    fn stop_capture(&self);

    /// Whether Windows is set to turn the Copilot key into the right Ctrl.
    fn copilot_acts_as_right_ctrl(&self) -> bool;

    fn preview_cue(&self, cue: Cue, volume: f64);

    /// Play a recording without waiting for its end.
    fn play(&self, samples: Vec<f32>, rate: u32) -> Result<(), String>;
    fn stop_playing(&self);

    /// Turn a recording into text once more, on another thread. An error says in words for people what happened.
    fn transcribe(&self, recording: PathBuf, done: Box<dyn FnOnce(Result<String, String>) + Send>);

    /// Turn a recording into text once more with an explicit dictation language.
    fn transcribe_in_language(
        &self,
        recording: PathBuf,
        _language: &str,
        done: Box<dyn FnOnce(Result<String, String>) + Send>,
    ) {
        self.transcribe(recording, done);
    }

    fn dictate(&self, what: Dictate);

    /// Show a folder in Explorer.
    fn open_folder(&self, folder: &Path);

    /// Open a page of Windows' settings, such as `ms-settings:sound`.
    fn open_windows_settings(&self, page: &str);

    /// Where an in-app update is, or nothing when this copy doesn't update that way.
    fn update_status(&self) -> Option<UpdateStatus> {
        None
    }

    /// Look for a newer release now. False when this copy doesn't update that way.
    fn check_for_updates(&self) -> bool {
        false
    }

    /// Install the ready update, or say why it can't begin.
    fn install_update(&self) -> Result<(), UpdateRefused> {
        Err(UpdateRefused::Unavailable)
    }

    // -- meetings --

    /// Whether a live meeting or file transcription is currently active.
    fn meeting_recording(&self) -> bool {
        false
    }

    /// Current live meeting snapshot matching `LiveMeeting` in `ui/src/lib/types.ts`, if any.
    fn live_meeting(&self) -> Option<Value> {
        None
    }

    /// Active or recently finished live session held by the recorder for `id`.
    fn live_meeting_session(&self, _id: &str) -> Option<LiveMeetingHandle> {
        None
    }

    /// Start recording a live meeting.
    fn start_meeting(&self) -> Result<(), String> {
        Err("Meetings can't start yet on this host.".to_owned())
    }

    /// Stop the running live meeting or cancel a running file transcription.
    fn stop_meeting(&self) {}

    /// Start transcribing a media file into a meeting in `language` (`"en"`, `"ur"`, `"ar"`).
    fn transcribe_meeting_file(&self, _path: PathBuf, _language: String) -> Result<(), String> {
        Err("File transcription can't start yet on this host.".to_owned())
    }

    /// Defer renaming a meeting while it is still recording; returns `true` if accepted.
    fn name_meeting_later(&self, _id: &str, _name: &str) -> bool {
        false
    }

    /// Release a finished meeting from the recorder before renaming or deleting its folder.
    /// Returns an error if the meeting is still being recorded or transcribed.
    fn let_go_meeting(&self, id: &str) -> Result<(), String> {
        if self.live_meeting_session(id).is_some_and(|session| session.is_recording) {
            return Err("This meeting is still being recorded or transcribed. Stop it first.".to_owned());
        }
        Ok(())
    }

    /// Move a deleted meeting folder to the Recycle Bin.
    fn recycle_folder(&self, folder: &Path) -> io::Result<()>;

    /// Live Arabic-to-English translator hook for meetings when Show English is on and ready.
    fn meeting_english(&self) -> Option<English> {
        None
    }

    /// Optional callback invoked when `/api/meetings/models/download` starts downloads.
    /// Return `true` to handle the download inside the host instead of `Downloads`.
    fn download_meeting_models(&self, _names: &[&'static str]) -> bool {
        false
    }

    // -- agents, translation, coach --

    /// Live Show English translation service, if attached by the host.
    fn translation_service(&self) -> Option<Arc<TranslationService>> {
        None
    }

    /// Trigger downloading the translation model and runtime.
    fn install_translation(&self) {
        if let Some(service) = self.translation_service() {
            service.install();
        }
    }

    /// Live meeting coach coordinator, if attached by the host.
    fn coach_coordinator(&self) -> Option<Arc<CoachCoordinator>> {
        None
    }
}

/// Why an in-app update request can't begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateRefused {
    Unavailable,
    NotReady,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Microphone {
    pub name: String,
    /// The name people read.
    pub label: String,
    /// Whether it is Windows' default.
    pub is_default: bool,
    pub is_bluetooth: bool,
}

/// A dictation that was only to try.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Take {
    pub audio_seconds: f64,
    /// What the model wrote, and how many seconds it took.
    pub written: Option<(String, f64)>,
}

/// Why a microphone won't open, and the page of Windows' settings that helps, if one does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicrophoneRefused {
    pub message: String,
    pub settings: Option<String>,
}

/// A key by the name shortcuts are saved with, such as `ctrl_r` or `f9`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyMove<'a> {
    Down(&'a str),
    Up(&'a str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cue {
    Start,
    Stop,
}

/// What the shortcut, the pill and Esc do, for other programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dictate {
    /// What the shortcut does: start, or end the one going on.
    Toggle,
    Start,
    Stop,
    Cancel,
}
