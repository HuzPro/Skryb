//! Everything Skryb consists of while it runs, and what passes between the parts.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use skryb_cli::AppAddress;
use skryb_coach::{CoachCoordinator, CoachEvent, CoachSettings, SecretStore, default_draft_path};
use skryb_core::Core;
use skryb_core::api::Api;
use skryb_core::bindings::Action;
use skryb_core::config::Data;
use skryb_core::events::Event;
use skryb_core::host::{KeyMove, Microphone as HostMicrophone};
use skryb_core::launcher::Launcher;
use skryb_core::models::{
    HardwareKind, MODELS, Model, ROMAN_URDU, languages_to_offer, models_to_offer, with_language, with_model,
};
use skryb_core::profiler::LatencyProfiler;
use skryb_core::python_leftovers::delete_what_python_left;
use skryb_core::settings::{
    OutputMode, PasteMethod, Recording, Settings, paste_method_overrides, pill_position, program_name,
};
use skryb_core::state::AppState;
use skryb_desktop::caret::{CaretReader, LastTextBox};
use skryb_desktop::ducking::{Ducking, share_to_keep};
use skryb_desktop::hotkeys::{HotkeyEvent, Hotkeys, Listening, Oddity, copilot_key_acts_as_right_ctrl};
use skryb_desktop::microphone::devices::{
    list_microphones as scan_microphones, meeting_microphone_endpoints, short_microphone_name,
};
use skryb_desktop::microphone::{HotPlug, LevelMeter, Microphone};
use skryb_desktop::paste::{Delivery, DeliveryEvent, DeliverySettings, PasteMemory};
use skryb_desktop::sounds::{Cue, Sounds};
use skryb_desktop::system::{self, StayAwake, dev_install, primary_monitor_scale};
use skryb_desktop::tray::app_icon::repaint_app_icon;
use skryb_desktop::tray::{Choice, MenuContent, TrayEvent, TrayHandle};
use skryb_engine::cpu_parakeet::physical_core_count;
use skryb_engine::lost_card::LostCard;
use skryb_listen::Capture;
use skryb_meetings::{English, MeetingDateTime, MeetingSettings, Translation as MeetingTranslation};
use skryb_pill::{Look, Overlay, OverlayEvent, OverlayOptions, PillPosition, PillPreferences};
use skryb_place::Place;
use skryb_streaming::LiveStreamingController;
use skryb_text::RepickMemory;
use skryb_translate::{
    Downloads as TranslateDownloads, HardwareKind as TranslateHardwareKind, HardwareProfile as TranslateHardware,
    INSTALL_JOB_ID, InstallError, InstallJob, TranslationService,
};
use skryb_update::installed_versions::tidy_up;
use skryb_update::{UpdateState, Updater};
use skryb_urdu::KeptUrduModel;

use crate::dictation::{
    Ask, Dictations, EditCaptureSlot, LONGEST_LAST_TEXT, MicrophoneStreamRecorder, Parts, StreamingDeliverySink,
    count_rules,
};
use crate::engines::Engines;
use crate::icon::Icon;
use crate::meetings::asr::{MeetingModels, MeetingUrduBackend, Models};
use crate::meetings::model_files::MeetingModelFiles;
use crate::meetings::recorder::{MeetingRecorder, MeetingRecorderConfig};
use crate::meetings::session::{LiveCapture, SystemCapture};
use crate::notices::Notices;
use crate::setup::{NOT_SET_UP, Setup};
use crate::words::Words;
use crate::{in_background, unpoisoned};

const LANGUAGE: &str = "Language";
const MODEL: &str = "Model";
const MICROPHONE: &str = "Microphone";
/// What the shortcuts can do so far. One for anything else reaches the app in front.
const WIRED: [Action; 6] =
    [Action::Dictate, Action::PasteLast, Action::CopyLast, Action::UndoLast, Action::RestoreRaw, Action::ToggleMeeting];
const QUIET_CHECK: Duration = Duration::from_secs(60);
/// Between the things that wait for the first model, so that none of them gets in the way of a dictation.
const BREATHER: Duration = Duration::from_millis(60);
/// Until then the version before this one is there to go back to.
const TIDY_UP_AFTER: Duration = Duration::from_secs(120);
/// Quitting takes this long at most, whatever hangs.
const LONGEST_GOODBYE: Duration = Duration::from_secs(3);
/// Downloads note how far they are within this, or go on from two seconds earlier the next time.
const LONGEST_PAUSE: Duration = Duration::from_millis(500);
/// Reuse a recent microphone scan across rapid UI/menu reads; hot-plug and explicit refresh clear it immediately.
const MICROPHONES_CACHE_TTL: Duration = Duration::from_secs(5);

type OnKey = Arc<dyn Fn(KeyMove) + Send + Sync>;

/// The shortcuts from the moment the settings are read. What is pressed before the app is there waits for it: with cold
/// files on a hard disk that can take seconds.
pub struct EarlyShortcuts {
    hotkeys: Result<Hotkeys, String>,
    events: Receiver<HotkeyEvent>,
}

impl EarlyShortcuts {
    pub fn listen(core: &Core, needs_setup: bool) -> Self {
        let (tell, events) = channel();
        Self { hotkeys: Hotkeys::start(shortcuts(core, needs_setup), Arc::default(), tell, None), events }
    }
}

fn shortcuts(core: &Core, needs_setup: bool) -> Listening {
    let settings = core.settings();
    Listening {
        bindings: settings.hotkey_bindings,
        wired: if needs_setup { Vec::new() } else { WIRED.to_vec() },
        double_tap_locks_hold: settings.double_tap_locks_hold,
    }
}

/// What is left to do of what was pressed before anybody could listen. Something that was let go or pressed again
/// meanwhile is over, and there was nothing to paste yet.
fn still_wanted(pressed: impl Iterator<Item = HotkeyEvent>) -> Vec<HotkeyEvent> {
    let (mut dictate, mut meeting) = (false, false);
    let mut oddities = Vec::new();
    for event in pressed {
        match event {
            HotkeyEvent::Pressed(Action::Dictate) => dictate = !dictate,
            HotkeyEvent::Released(Action::Dictate) => dictate = false,
            HotkeyEvent::Pressed(Action::ToggleMeeting) => meeting = !meeting,
            HotkeyEvent::Odd(_) => oddities.push(event),
            _ => {}
        }
    }
    let wanted = [(dictate, Action::Dictate), (meeting, Action::ToggleMeeting)];
    oddities.extend(wanted.into_iter().filter(|(is_wanted, _)| *is_wanted).map(|(_, it)| HotkeyEvent::Pressed(it)));
    oddities
}

pub struct App {
    pub core: Arc<Core>,
    pub engines: Arc<Engines>,
    pub dictations: Dictations,
    pub parts: Arc<Parts>,
    pub meetings: Arc<MeetingRecorder>,
    pub translation: Arc<TranslationService>,
    pub coach: Arc<CoachCoordinator>,
    translation_downloads: Arc<TranslationDownloads>,
    kept_urdu: Arc<KeptUrduModel<Box<dyn MeetingUrduBackend>>>,
    pub sounds: Sounds,
    memory: Arc<PasteMemory>,
    ducking: Ducking,
    awake: StayAwake,
    pub meter: Mutex<Option<LevelMeter>>,
    /// The dictation to try during setup.
    pub take: Mutex<Option<LevelMeter>>,
    /// Recently scanned microphones, invalidated on device-change events or explicit refresh.
    microphones_cache: Mutex<Option<(Instant, Vec<HostMicrophone>)>>,
    /// Who hears the keys while the window records a shortcut.
    pub captured: Mutex<Option<OnKey>>,
    pub hotkeys: OnceLock<Hotkeys>,
    hot_plug: OnceLock<HotPlug>,
    icon: Arc<OnceLock<Arc<Icon>>>,
    notices: Arc<OnceLock<Arc<Notices>>>,
    api: Arc<OnceLock<Arc<Api>>>,
    api_address: OnceLock<AppAddress>,
    launcher: OnceLock<Launcher>,
    pub setup: Setup,
    updater: OnceLock<Arc<Updater>>,
    is_quitting: AtomicBool,
    has_said_goodbye: AtomicBool,
}

impl App {
    /// Tests run on a PC that somebody is using, so what they build shows, plays, types and hears nothing.
    pub fn new(core: Arc<Core>, engines: Arc<Engines>, words: Arc<Words>, setup: Setup) -> Result<Arc<Self>, String> {
        let is_test = cfg!(test);
        let text = |error: std::io::Error| skryb_core::in_words(&error);
        let (dictations, not_started) = Dictations::new();
        let memory = Arc::new(PasteMemory::new());
        memory.set_shortcuts(&core.settings().hotkey_bindings);
        let notices = Arc::new(OnceLock::<Arc<Notices>>::new());
        let icon = Arc::new(OnceLock::<Arc<Icon>>::new());
        let api = Arc::new(OnceLock::<Arc<Api>>::new());
        let overlay =
            if is_test { Overlay::unseen() } else { start_overlay(&core, &dictations, &memory).map_err(text)? };
        let overlay = Arc::new(overlay);
        let microphone = if is_test { Microphone::unplugged() } else { Microphone::new() };
        let microphone = Arc::new(microphone.map_err(|error| error.message)?);
        let caret = if is_test { CaretReader::blind } else { CaretReader::new };
        let caret = Arc::new(caret(Arc::clone(&memory)).map_err(text)?);
        let last_text_box = Arc::new(if is_test { LastTextBox::none() } else { LastTextBox::new().map_err(text)? });
        let repick_memory = Arc::new(RepickMemory::new());
        let edit_capture = EditCaptureSlot::new(Arc::clone(&core));
        let delivery = Arc::new(start_delivery(&core, &memory, Arc::clone(&notices), Arc::clone(&edit_capture))?);
        core.profiler.also_describe(pc_and_engine(&core, &engines));

        let stream_recorder = Arc::new(MicrophoneStreamRecorder::new(
            Arc::clone(&core),
            Arc::clone(&microphone),
            Arc::clone(&overlay),
            dictations.clone(),
        ));
        let stream_sink = Arc::new(StreamingDeliverySink(Arc::clone(&delivery)));
        let caret_for_pw = Arc::clone(&caret);
        let core_for_fired = Arc::clone(&core);
        let streaming = Arc::new(
            LiveStreamingController::new(stream_recorder, stream_sink)
                .with_password_box_check(Arc::new(move || caret_for_pw.is_in_password_box()))
                .with_on_fired(Arc::new(move |fired| count_rules(&core_for_fired, fired))),
        );

        let parts = Arc::new(Parts {
            microphone,
            caret,
            last_text_box,
            repick_memory,
            memory: Arc::clone(&memory),
            delivery,
            core: Arc::clone(&core),
            engines: Arc::clone(&engines),
            words,
            overlay,
            edit_capture,
            streaming,
            lost_card: OnceLock::new(),
            on_often_unsure: OnceLock::new(),
        });
        engines.attach_dictations(Arc::clone(&dictations.shared), Arc::clone(&parts.streaming));
        not_started.start(&dictations, Arc::clone(&parts)).map_err(text)?;
        let kept_urdu: Arc<KeptUrduModel<Box<dyn MeetingUrduBackend>>> = Arc::new(KeptUrduModel::new());
        engines.set_make_room({
            let kept = Arc::clone(&kept_urdu);
            move || {
                kept.let_go();
            }
        });
        let translation_downloads = Arc::new(TranslationDownloads::new(Arc::clone(&api)));
        let translation = Arc::new(build_translation(&core, &engines, Arc::clone(&translation_downloads)));
        let coach = Arc::new(build_coach(&core, Arc::clone(&api)));
        let meetings = build_meetings(
            &core,
            &engines,
            Arc::clone(&kept_urdu),
            Arc::clone(&translation),
            Arc::clone(&coach),
            Arc::clone(&api),
            Arc::clone(&icon),
        );

        let app = Arc::new(Self {
            sounds: if is_test { Sounds::silent() } else { Sounds::new().map_err(text)? },
            ducking: if is_test { Ducking::off() } else { Ducking::new(core.paths.local.join("lowered-volumes.json")) },
            awake: StayAwake::new("Skryb is recording what you say."),
            core,
            engines,
            dictations,
            parts,
            meetings,
            translation,
            coach,
            translation_downloads,
            kept_urdu,
            memory,
            meter: Mutex::default(),
            take: Mutex::default(),
            microphones_cache: Mutex::default(),
            captured: Mutex::default(),
            hotkeys: OnceLock::new(),
            hot_plug: OnceLock::new(),
            icon,
            notices,
            api,
            api_address: OnceLock::new(),
            launcher: OnceLock::new(),
            setup,
            updater: OnceLock::new(),
            is_quitting: AtomicBool::new(false),
            has_said_goodbye: AtomicBool::new(false),
        });
        let listening = Arc::clone(&app);
        app.core.bus.subscribe(move |event| listening.heard(event));
        Ok(app)
    }

    /// Attaches floating notices and connects direct callbacks (`OftenUnsure`, `LostCard`, `ClipboardFailed`).
    pub fn attach_notices(self: &Arc<Self>, notices: Arc<Notices>) {
        let _ = self.notices.set(Arc::clone(&notices));
        let for_unsure = Arc::clone(&notices);
        let _ = self.parts.on_often_unsure.set(Arc::new(move || for_unsure.show_often_unsure()));

        self.attach_lost_card(move |message| notices.show_lost_card(message));
    }

    /// `tell` shows what becomes of a card that stopped answering.
    pub(crate) fn attach_lost_card(self: &Arc<Self>, tell: impl Fn(&str) + Send + Sync + 'static) {
        let app_busy = Arc::downgrade(self);
        let app_restart = Arc::downgrade(self);
        let app_cpu = Arc::downgrade(self);
        let app_gui = Arc::downgrade(self);
        let lost_card = Arc::new(LostCard::new(
            self.core.paths.local.join("restarted-for-the-card.txt"),
            move || {
                app_busy
                    .upgrade()
                    .is_some_and(|app| app.dictations.shared.is_dictating() || app.is_busy_for_background())
            },
            move || {
                if let Some(app) = app_restart.upgrade() {
                    app.restart_for_lost_card();
                }
            },
            move || {
                if let Some(app) = app_cpu.upgrade() {
                    app.engines.swap_to_processor();
                }
            },
            tell,
            move |action| {
                if let Some(app) = app_gui.upgrade()
                    && let Some(icon) = app.icon()
                {
                    icon.call(action);
                } else {
                    action();
                }
            },
        ));
        let _ = self.parts.lost_card.set(lost_card);
    }

    /// Loads the model the settings now name, and begins what was asked for meanwhile.
    pub fn swap_model(&self) {
        self.engines.swap();
        self.dictations.ask(Ask::StreamingReady);
    }

    /// Launches a replacement copy with `--restart` and quits this instance cleanly.
    pub fn restart_for_lost_card(&self) {
        self.hand_over_window();
        if let Err(err) = dev_install::start_another_copy(&Place::here().program(), &["--restart"]) {
            log::error!("Couldn't start a fresh copy of Skryb after the graphics card reset: {err}");
        }
        self.quit();
    }

    /// The icon is there, so what goes wrong from here on can be told.
    pub fn show_icon(&self, tray: TrayHandle) {
        let _ = self.icon.set(Icon::start(&self.core, tray));
    }

    pub fn icon(&self) -> Option<&Arc<Icon>> {
        self.icon.get()
    }

    pub fn serve(&self, api: Arc<Api>) {
        let address = AppAddress::for_paths(&self.core.paths);
        if !self.setup.is_open() {
            address.publish(api.port(), api.token());
        }
        let _ = self.api_address.set(address);
        let updates_dir = self.updater.get().map(|updater| updater.updates_dir().to_path_buf());
        let _ = self.launcher.set(Launcher::new(Arc::clone(&api)).with_updates_dir(updates_dir));
        let _ = self.api.set(api);
    }

    pub fn publish_api_address(&self) {
        if let (Some(address), Some(api)) = (self.api_address.get(), self.api.get()) {
            address.publish(api.port(), api.token());
        }
    }

    pub fn attach_updater(&self, updater: Arc<Updater>) {
        let _ = self.updater.set(updater);
    }

    pub fn updater(&self) -> Option<&Arc<Updater>> {
        self.updater.get()
    }

    pub fn publish_app(&self) {
        if let Some(api) = self.api.get() {
            api.publish_app();
        }
    }

    pub fn publish_hardware(&self) {
        if let Some(api) = self.api.get() {
            api.publish_hardware();
        }
    }

    /// True while a meeting, file transcription, download, or update is active (blocks window rest and LostCard restart).
    pub fn is_busy_for_background(&self) -> bool {
        self.meetings.live().is_some()
            || self.is_updating()
            || self.translation_downloads.is_running()
            || self.api.get().is_some_and(|api| api.is_downloading())
    }

    pub fn hand_over_window(&self) {
        if let Some(launcher) = self.launcher.get() {
            launcher.hand_over();
        }
    }

    pub fn is_quitting(&self) -> bool {
        self.is_quitting.load(Ordering::Acquire)
    }

    pub fn quit(&self) {
        self.is_quitting.store(true, Ordering::Release);
        let engines = Arc::clone(&self.engines);
        in_background("hard-exit", move || {
            std::thread::sleep(LONGEST_GOODBYE);
            engines.hardware_detector().clear_load_marks();
            system::exit_now(0);
        });
        if let Some(icon) = self.icon.get() {
            icon.stop();
        }
    }

    pub fn tell(&self, message: &str) {
        match self.icon.get() {
            Some(icon) => icon.tell(message),
            None => log::warn!("Nowhere to say this yet: {message}"),
        }
    }

    /// The pill, the sounds, other apps' volumes and the screen go by what happens.
    fn heard(&self, event: &Event) {
        let overlay = &self.parts.overlay;
        match event {
            Event::StateChanged { old, new } => {
                match (old, new) {
                    (_, AppState::Recording) => overlay.recording_started(),
                    (AppState::Recording, AppState::Transcribing) => overlay.transcribing(),
                    (AppState::Recording | AppState::Transcribing, _) => overlay.leave(),
                    (AppState::Loading, AppState::Idle) => self.play(Cue::Ready),
                    _ => {}
                }
                self.awake.hold(*new == AppState::Recording);
                match (old, new) {
                    (_, AppState::Recording) => self.duck(),
                    (AppState::Recording, _) => self.ducking.restore(),
                    _ => {}
                }
            }
            Event::RecordingStarted => self.play(Cue::Start),
            Event::RecordingStopping => overlay.transcribing(),
            Event::RecordingStopped => self.play(Cue::Stop),
            Event::RecordingPaused => {
                overlay.paused(true);
                self.awake.hold(false);
                self.ducking.restore();
            }
            Event::RecordingResumed => {
                overlay.paused(false);
                self.awake.hold(true);
                self.duck();
            }
            Event::RecordingCapWarning { remaining_seconds } => {
                overlay.cap_warning(*remaining_seconds);
                self.play(Cue::Warning);
            }
            Event::MicrophoneSilent { device_name, .. } => {
                overlay.microphone_silent(short_microphone_name(device_name));
            }
            Event::MicrophoneAudioResumed => overlay.microphone_back(),
            Event::TextPasted => overlay.pasted(self.dictations.shared.has_more_to_write()),
            Event::EngineLoadStarted { .. } => {
                self.engines.rest_second_reader();
                self.kept_urdu.let_go();
            }
            Event::ModelDeletionStarted { name } => {
                self.engines.rest_second_reader();
                if name == ROMAN_URDU.name {
                    self.kept_urdu.let_go();
                }
            }
            // One back from a rest says nothing: that can be in the middle of a sentence.
            Event::EngineLoadCompleted { model } if !model.is_empty() => {
                overlay.model_loading(false); // also when the model of the start is still on its way
                self.play(Cue::Ready);
            }
            _ => {}
        }
    }

    fn play(&self, cue: Cue) {
        let settings = self.core.config.read(Recording::from_config);
        if settings.cues_enabled {
            self.sounds.play(cue, settings.cue_volume);
        }
    }

    fn duck(&self) {
        let settings = self.core.config.read(Recording::from_config);
        if let Some(keep) = share_to_keep(&settings.duck_other_audio, settings.duck_level) {
            self.ducking.duck(keep);
        }
    }

    // -- shortcuts and microphones --

    pub fn listen_for_shortcuts(self: &Arc<Self>, early: EarlyShortcuts) {
        let EarlyShortcuts { hotkeys, events } = early;
        match hotkeys {
            Ok(hotkeys) => {
                let memory = Arc::clone(&self.memory);
                let mut edit_key_observer = self.parts.edit_capture.key_observer();
                hotkeys.serve(
                    Arc::clone(&self.dictations.shared.is_recording),
                    Box::new(move |key| {
                        memory.key_seen(key);
                        edit_key_observer(key);
                    }),
                );
                let _ = self.hotkeys.set(hotkeys);
            }
            Err(error) => {
                log::error!("The shortcuts don't work: {error}");
                self.tell(&error);
            }
        }
        let app = Arc::clone(self);
        in_background("shortcut-events", move || {
            let pressed_early = still_wanted(events.try_iter());
            app.follow_shortcuts(pressed_early.into_iter().chain(events));
        });
    }

    fn follow_shortcuts(self: &Arc<Self>, events: impl Iterator<Item = HotkeyEvent>) {
        let delivery = &self.parts.delivery;
        for event in events {
            let is_capture = matches!(event, HotkeyEvent::Captured { .. });
            dispatch_shortcut_event(
                is_capture,
                || {
                    self.memory.sync_clicks();
                    match event {
                        HotkeyEvent::Pressed(Action::Dictate) => {
                            let late = self.hotkeys.get().map_or(0.0, Hotkeys::take_last_late_seconds);
                            self.core.profiler.note_shortcut_triggered(late);
                            self.dictations.ask(Ask::Press);
                        }
                        HotkeyEvent::Pressed(Action::PasteLast) => delivery.paste_last(),
                        HotkeyEvent::Pressed(Action::CopyLast) => delivery.copy_last(),
                        HotkeyEvent::Pressed(Action::UndoLast) => delivery.undo_last(),
                        HotkeyEvent::Pressed(Action::RestoreRaw) => delivery.restore_raw(),
                        HotkeyEvent::Pressed(Action::ToggleMeeting) => {
                            let app = Arc::clone(self);
                            in_background("toggle-meeting", move || app.toggle_meeting());
                        }
                        HotkeyEvent::Released(_) => {
                            let late = self.hotkeys.get().map_or(0.0, Hotkeys::take_last_late_seconds);
                            self.core.profiler.note_shortcut_triggered(late);
                            self.dictations.ask(Ask::End);
                        }
                        HotkeyEvent::Cancel => self.dictations.ask(Ask::Cancel),
                        HotkeyEvent::Odd(oddity) => note_oddity(&self.core.profiler, oddity),
                        HotkeyEvent::Captured { name, is_down } => {
                            let on_key = unpoisoned(&self.captured).clone();
                            if let Some(on_key) = on_key {
                                on_key(if is_down { KeyMove::Down(name) } else { KeyMove::Up(name) });
                            }
                        }
                    }
                },
                || {
                    if let Some(hotkeys) = self.hotkeys.get() {
                        hotkeys.stop_capture();
                    }
                    *unpoisoned(&self.captured) = None;
                },
            );
        }
    }

    pub fn shortcuts_changed(&self) {
        let shortcuts = shortcuts(&self.core, self.setup.is_open());
        self.memory.set_shortcuts(&shortcuts.bindings);
        if let Some(Err(error)) = self.hotkeys.get().map(|hotkeys| hotkeys.listen(shortcuts)) {
            self.tell(&error);
        }
    }

    pub fn watch_for_microphones(self: &Arc<Self>) {
        let (busy, choosing, telling) = (Arc::clone(self), Arc::clone(self), Arc::clone(self));
        let hot_plug = HotPlug::new(
            move || busy.core.state.state() != AppState::Idle || busy.dictations.shared.is_recording(),
            move || {
                let settings = choosing.core.settings();
                let preferred = settings.recording.preferred_devices;
                skryb_desktop::microphone::Choice { preferred, chosen: settings.input_device }
            },
            move |plugged| {
                telling.invalidate_microphones();
                telling
                    .core
                    .bus
                    .publish(&Event::MicrophoneConnected { name: plugged.label, will_be_used: plugged.will_be_used });
            },
        );
        match hot_plug {
            Ok(hot_plug) => drop(self.hot_plug.set(hot_plug)),
            Err(error) => log::warn!("New microphones won't be noticed: {error}"),
        }
    }

    pub fn invalidate_microphones(&self) {
        *unpoisoned(&self.microphones_cache) = None;
    }

    pub fn list_microphones(&self, look_again: bool) -> Vec<HostMicrophone> {
        if !look_again
            && let Some((at, cached)) = unpoisoned(&self.microphones_cache).as_ref()
            && at.elapsed() < MICROPHONES_CACHE_TTL
        {
            return cached.clone();
        }
        let scanned: Vec<HostMicrophone> = scan_microphones()
            .into_iter()
            .map(|m| HostMicrophone {
                name: m.name,
                label: m.label,
                is_default: m.is_default,
                is_bluetooth: m.is_bluetooth,
            })
            .collect();
        *unpoisoned(&self.microphones_cache) = Some((Instant::now(), scanned.clone()));
        scanned
    }

    // -- the icon's menu --

    pub fn menu(&self) -> MenuContent {
        let settings = self.core.settings();
        let installed = self.installed_models();
        let choice = |title: &str, offered: Vec<(&str, &str)>, chosen: String| Choice {
            title: title.to_owned(),
            offered: offered.into_iter().map(|(value, label)| (value.to_owned(), label.to_owned())).collect(),
            chosen,
        };
        MenuContent {
            state: match self.icon.get() {
                _ if self.setup.is_open() => NOT_SET_UP.to_owned(),
                icon => icon.map(|icon| icon.state()).unwrap_or_default(),
            },
            update: self.updater.get().and_then(|updater| updater.offered_version()),
            meeting: Some(self.meetings.is_recording()),
            microphones: Some(Choice {
                title: MICROPHONE.to_owned(),
                offered: self.list_microphones(false).into_iter().map(|m| (m.name, m.label)).collect(),
                chosen: settings.input_device.clone(),
            }),
            choices: vec![
                choice(LANGUAGE, languages_to_offer(&installed, &settings.language), settings.language.clone()),
                choice(MODEL, models_to_offer(&installed), settings.model_size.clone()),
            ],
        }
    }

    /// The downloaded models that run here in the current transcription mode.
    fn installed_models(&self) -> Vec<&'static Model> {
        let mode = self.core.settings().transcription_mode;
        let (folder, hardware, descriptors) =
            (self.core.paths.models(), self.engines.hardware_profile(), self.engines.descriptors());
        MODELS
            .iter()
            .filter(|model| model.is_offered_with(mode, hardware.as_ref(), &descriptors))
            .filter(|model| model.is_installed(&folder) && self.engines.comes_along_bytes(model) == 0)
            .collect()
    }

    /// On the icon's thread, so whatever takes long goes elsewhere.
    pub fn picked(self: &Arc<Self>, event: TrayEvent) {
        match event {
            TrayEvent::Open => self.show_page("settings"),
            TrayEvent::History => self.show_page("history"),
            TrayEvent::Meetings => self.show_page("meetings"),
            TrayEvent::PasteLast => self.parts.delivery.paste_last(),
            TrayEvent::CopyLast => self.parts.delivery.copy_last(),
            TrayEvent::Update => self.install_update(),
            TrayEvent::ToggleMeeting => {
                let app = Arc::clone(self);
                in_background("toggle-meeting", move || app.toggle_meeting());
            }
            TrayEvent::Microphone(name) => self.with_api(move |app, api| {
                if let Err(error) = api.choose_microphone(&name) {
                    app.tell(&skryb_core::in_words(&error));
                }
            }),
            TrayEvent::Chosen { title, value } => self.with_api(move |app, api| {
                let installed = app.installed_models();
                let change = |settings: &Settings| match title.as_str() {
                    LANGUAGE => with_language(settings, &value, &installed),
                    _ => with_model(settings, &value),
                };
                if let Err(why) = api.change_settings(change) {
                    app.tell(&why);
                }
            }),
            TrayEvent::Quit => self.quit(),
            TrayEvent::SessionEnds => {
                self.quit();
                self.say_goodbye();
            }
            TrayEvent::DevicesChanged => {
                self.invalidate_microphones();
                if let Some(hot_plug) = self.hot_plug.get() {
                    hot_plug.devices_changed();
                }
            }
            TrayEvent::SessionChanged(change) => {
                if let Some(hotkeys) = self.hotkeys.get() {
                    hotkeys.session_changed(change);
                }
                self.dictations.session_changed(change);
                self.core.bus.publish(&Event::SessionChanged(change));
            }
        }
    }

    fn with_api(self: &Arc<Self>, act: impl FnOnce(&Arc<Self>, &Arc<Api>) + Send + 'static) {
        let app = Arc::clone(self);
        in_background("menu-choice", move || {
            if let Some(api) = app.api.get() {
                act(&app, api);
            }
        });
    }

    pub fn show_page(self: &Arc<Self>, page: &'static str) {
        let app = Arc::clone(self);
        in_background("open-window", move || {
            let page = if app.setup.is_open() { "setup" } else { page };
            if let Err(why) = app.open_window(page) {
                app.tell(&why);
            }
        });
    }

    pub fn open_window(&self, page: &str) -> Result<(), String> {
        self.launcher.get().map_or(Ok(()), |launcher| launcher.open(page))
    }

    pub fn has_window(&self) -> bool {
        self.launcher.get().is_some_and(Launcher::is_running)
    }

    /// How many windows show a page of this copy, whoever started them.
    pub fn pages(&self) -> usize {
        self.api.get().map_or(0, |api| api.windows())
    }

    pub fn end_first_run(&self) {
        if let Some(api) = self.api.get() {
            api.end_first_run();
        }
    }

    pub fn restore_page(self: &Arc<Self>, page: &'static str) {
        let app = Arc::clone(self);
        in_background("restore-window", move || {
            if let Some(Err(why)) = app.launcher.get().map(|launcher| launcher.restore(page)) {
                app.tell(&why);
            }
        });
    }

    pub fn install_update(self: &Arc<Self>) {
        if let Some(updater) = self.updater.get() {
            self.show_page("updates");
            updater.install();
        }
    }

    pub fn toggle_meeting(self: &Arc<Self>) {
        if let Err(why) = self.meetings.toggle() {
            self.tell(&why);
            self.show_page("meetings");
        }
    }

    pub fn meeting_english(&self) -> Option<English> {
        meeting_english_for(&self.core, &self.translation)
    }

    fn is_updating(&self) -> bool {
        self.updater
            .get()
            .is_some_and(|updater| matches!(updater.status().state, UpdateState::Downloading | UpdateState::Installing))
    }

    // -- settings --

    pub fn look_changed(&self) {
        self.parts.overlay.set_preferences(self.core.config.read(pill_preferences));
        let (across, down) = self.core.config.read(pill_position);
        self.parts.overlay.set_position(PillPosition { across, down });
    }

    /// Repaints the installed app icon in the chosen theme/colourway on a background thread.
    pub fn repaint_icon(&self) {
        let settings = self.core.settings();
        let theme = settings.theme.clone();
        let colourway = settings.colourways.of(&settings.theme).to_owned();
        let appearance = settings.appearance.clone();
        let icon_path = app_icon_path(&self.core);
        in_background("repaint-icon", move || {
            if let Err(err) = repaint_app_icon(&icon_path, &theme, &colourway, &appearance) {
                log::warn!("Couldn't repaint the app icon: {err}");
            }
        });
    }

    /// Stops recording corrections once the settings say so. They only begin with a start of Skryb.
    pub fn stop_unwanted_edit_capture(&self) {
        self.parts.edit_capture.stop_unless_wanted();
    }

    /// From a card that says a program has no text box: it has, and this text goes there now.
    pub fn always_paste_in(&self, process: String, text: String) {
        self.core.config.change(|data| {
            let mut rules = paste_method_overrides(data);
            let program = program_name(&process);
            rules.retain(|(known, _)| *known != program);
            rules.push((program, PasteMethod::CtrlV));
            let rules: serde_json::Map<_, _> =
                rules.into_iter().map(|(program, method)| (program, method.name().into())).collect();
            data.set("output.paste_method_overrides", rules);
        });
        if let Err(error) = self.core.config.save() {
            log::warn!("The rule to paste there isn't saved: {error}");
        }
        if let Some(api) = self.api.get() {
            api.publish_settings();
        }
        self.parts.delivery.paste_again(text);
    }

    // -- what waits for a quiet moment --

    /// What can wait until the first model is there.
    pub fn catch_up_once_ready(self: &Arc<Self>) {
        let (app, first) = (Arc::clone(self), Once::new());
        self.core.bus.subscribe(move |event| {
            if matches!(event, Event::StateChanged { new: AppState::Idle, .. }) {
                first.call_once(|| {
                    let app = Arc::clone(&app);
                    in_background("catch-up", move || app.catch_up());
                });
            }
        });
    }

    fn catch_up(&self) {
        let microphone = || {
            let preferred = self.core.config.read(Recording::from_config).preferred_devices;
            self.parts.microphone.get_ready(&preferred, &self.core.settings().input_device);
        };
        let steps: [&dyn Fn(); 12] = [
            &|| self.engines.warm_prompt(),
            &microphone,
            &|| self.parts.overlay.get_ready(),
            &|| self.parts.words.prepare_punctuation_in_background(),
            &|| self.core.session.tidy_up_and_learn(),
            &|| self.core.history.warm_up(),
            // Looks at every session's log once. After a restart of the PC that takes seconds on a hard disk, and the
            // first window would wait for it.
            &|| drop(self.core.history.usage()),
            &|| {
                if let Some(api) = self.api.get() {
                    api.warm_meetings_cache();
                }
            },
            &|| {
                let vocab = std::path::PathBuf::from(self.core.settings().meetings.folder).join("vocabulary.txt");
                if let Err(err) = self.core.people.import_vocabulary(&vocab) {
                    log::warn!("Couldn't import meetings vocabulary.txt: {err}");
                }
            },
            &|| {
                if self.core.settings().show_english {
                    self.translation.catch_up();
                }
            },
            &|| self.repaint_icon(),
            &|| self.engines.delete_unneeded_runtimes(),
        ];
        for step in steps {
            step();
            std::thread::sleep(BREATHER);
        }
        if let Some(version) = Place::here().version() {
            tidy_up_later(version.to_owned(), self.core.paths.models(), TIDY_UP_AFTER);
        }
        self.engines.bring_hardware_files();
        if let Some(brought_back) = self.core.bring_back_unfinished() {
            while self.dictations.shared.is_dictating() {
                std::thread::sleep(Duration::from_secs(1));
            }
            self.core.bus.publish(&brought_back);
        }
    }

    /// Publishes app state when dictation moves devices asynchronously (such as NPU replacing a CPU stand-in).
    pub fn watch_engine_device(self: &Arc<Self>) {
        let app = Arc::clone(self);
        in_background("engine-device-watch", move || {
            // A model that is there already can have something to say, too.
            let mut seen = (None, None);
            while !app.is_quitting() {
                std::thread::sleep(Duration::from_secs(1));
                if app.is_quitting() {
                    break;
                }
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let now = app.engines.device_info();
                    if now != seen {
                        seen = now;
                        app.publish_app();
                        if let Some(why) = app.engines.fell_back() {
                            app.tell(&why);
                        }
                    }
                }));
            }
        });
    }

    /// Give back what nobody has needed for a while: the window's memory, and the model's.
    pub fn rest_when_quiet(self: &Arc<Self>) {
        let app = Arc::clone(self);
        in_background("quiet-rest", move || {
            while !app.is_quitting() {
                std::thread::sleep(QUIET_CHECK);
                if app.is_quitting() {
                    break;
                }
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Some(launcher) = app.launcher.get() {
                        launcher.rest_if_quiet(app.setup.is_open() || app.is_busy_for_background());
                    }
                    app.engines.rest_if_quiet(app.dictations.shared.is_dictating() || app.meetings.live().is_some());
                    if let Some(api) = app.api.get() {
                        api.rest_when_quiet();
                    }
                }));
            }
        });
    }

    /// Leave everything as it was before Skryb was there. Once is enough.
    pub fn say_goodbye(&self) {
        self.is_quitting.store(true, Ordering::Release);
        if self.has_said_goodbye.swap(true, Ordering::AcqRel) {
            return;
        }
        let started = Instant::now();
        if let Some(hotkeys) = self.hotkeys.get() {
            hotkeys.set_paused(true);
        }
        // Flush any in-progress dictation to disk right after pausing shortcuts, before slower shutdown steps.
        self.dictations.quit();
        self.engines.hardware_detector().cancel_hardware_files();
        self.translation_downloads.stop();
        if let Some(api) = self.api.get() {
            api.pause_downloads(LONGEST_PAUSE);
        }
        self.meetings.dispose();
        self.coach.dispose();
        self.translation.dispose();
        self.kept_urdu.let_go();
        self.parts.edit_capture.stop();
        self.ducking.dispose();
        self.dictations.wait_for_texts(LONGEST_LAST_TEXT.saturating_sub(started.elapsed()));
        self.parts.delivery.finish();
        if let Some(updater) = self.updater.get() {
            updater.dispose();
        }
        if let Some(launcher) = self.launcher.get() {
            launcher.close();
        }
        if let Some(address) = self.api_address.get() {
            address.dispose();
        }
        self.engines.hardware_detector().clear_load_marks();
        self.core.session.end();
        log::info!("Skryb has quit in {:.2}s.", started.elapsed().as_secs_f64());
        log::logger().flush();
    }
}

/// What only the app knows of the timing file's first line.
fn pc_and_engine(core: &Arc<Core>, engines: &Arc<Engines>) -> impl Fn() -> Map<String, Value> + Send + Sync + use<> {
    let (core, engines) = (Arc::clone(core), Arc::clone(engines));
    move || {
        let card = engines.hardware_detector().peek_profile();
        let running = core.session.running();
        Map::from_iter([
            ("cpu_physical".into(), json!(physical_core_count())),
            ("hardware_kind".into(), json!(card.as_ref().map_or("unprobed", |card| card.kind.name()))),
            ("hardware_name".into(), json!(card.as_ref().map_or("", |card| &card.device_name))),
            ("npu".into(), json!(card.as_ref().and_then(|card| card.npu.as_ref()))),
            ("has_npu".into(), json!(card.as_ref().is_some_and(|card| card.has_npu))),
            ("screen_scale".into(), json!(primary_monitor_scale())),
            ("model".into(), json!(running.model)),
            ("engine".into(), json!(running.engine)),
            ("device".into(), json!(running.device)),
            ("copilot_as_right_ctrl".into(), json!(copilot_key_acts_as_right_ctrl())),
        ])
    }
}

fn note_oddity(profiler: &LatencyProfiler, oddity: Oddity) {
    let late = |late_by_ms: u32| Map::from_iter([("late_by_ms".into(), json!(late_by_ms))]);
    match oddity {
        Oddity::CopilotRepeatIgnored => profiler.note_copilot_repeat_ignored(),
        Oddity::LateHook { late_by_ms } => profiler.record_hotkey_anomaly("late_hook", late(late_by_ms)),
        Oddity::HeardWithoutHook { late_by_ms } => {
            profiler.record_hotkey_anomaly("raw_input_fallback", late(late_by_ms));
        }
        Oddity::HookPutBack { device, reason, dropped_by_windows, elevated_window } => {
            let details = Map::from_iter([
                ("device".into(), json!(device)),
                ("reason".into(), json!(reason)),
                ("dropped_by_windows".into(), json!(dropped_by_windows)),
                ("elevated_window".into(), json!(elevated_window)),
            ]);
            profiler.record_hotkey_anomaly("hook_reinstalled", details);
        }
    }
}

fn pill_preferences(data: &Data) -> PillPreferences {
    let settings = Settings::from_config(data);
    PillPreferences {
        is_wanted: settings.recording.show_pill,
        look: Look::from_saved(&settings.theme, settings.colourways.of(&settings.theme), &settings.appearance),
    }
}

fn start_overlay(core: &Arc<Core>, dictations: &Dictations, memory: &Arc<PasteMemory>) -> std::io::Result<Overlay> {
    let (across, down) = core.config.read(pill_position);
    let (saving, dictations, memory) = (Arc::clone(core), dictations.clone(), Arc::clone(memory));
    Overlay::start(OverlayOptions {
        preferences: core.config.read(pill_preferences),
        position: PillPosition { across, down },
        on_event: Box::new(move |event| match event {
            OverlayEvent::Pressed => memory.excuse_click(),
            OverlayEvent::Tick => memory.sync_clicks(),
            OverlayEvent::Shown { scale, prepare_ms, is_first } => {
                if saving.profiler.is_enabled() {
                    let core = Arc::clone(&saving);
                    in_background("pill-shown", move || core.profiler.record_pill_show(scale, prepare_ms, is_first));
                }
            }
            OverlayEvent::Cancel => dictations.ask(Ask::Cancel),
            OverlayEvent::PauseToggle => dictations.ask(Ask::TogglePause),
            OverlayEvent::Finish => dictations.ask(Ask::End),
            OverlayEvent::PositionChanged(PillPosition { across, down }) => {
                let core = Arc::clone(&saving);
                in_background("save-position", move || {
                    core.config.change(|data| {
                        data.set("overlay.position.x", across);
                        data.set("overlay.position.y", down);
                    });
                    if let Err(error) = core.config.save() {
                        log::warn!("Where the pill is isn't saved: {error}");
                    }
                });
            }
        }),
    })
}

fn start_delivery(
    core: &Arc<Core>,
    memory: &Arc<PasteMemory>,
    notices: Arc<OnceLock<Arc<Notices>>>,
    edit_capture: Arc<EditCaptureSlot>,
) -> Result<Delivery, String> {
    let (asking, telling) = (Arc::clone(core), Arc::clone(core));
    let settings = move || {
        asking.config.read(|data| DeliverySettings {
            mode: OutputMode::from_saved(data.text("output.mode")),
            paste_methods: paste_method_overrides(data),
            reliable_paste: data.is_not_off("output.wait_for_slow_apps"),
            keep_out_of_history: data.is_on("output.keep_out_of_clipboard_history"),
        })
    };
    let on_event = move |event| {
        dispatch_delivery_event(
            event,
            |err| {
                if let Some(notices) = notices.get() {
                    notices.show_clipboard_failed(err);
                }
            },
            |text| text.map_or_else(|| edit_capture.look_away(), |text| edit_capture.observe_delivery(text)),
            |ev| telling.bus.publish(ev),
        );
    };
    let start = if cfg!(test) { Delivery::to_nowhere } else { Delivery::start };
    start(Arc::clone(memory), settings, on_event)
}

fn dispatch_delivery_event(
    event: DeliveryEvent,
    on_clipboard_failed: impl FnOnce(&str),
    on_pasting: impl FnOnce(Option<&str>),
    publish: impl FnOnce(&Event),
) {
    match event {
        DeliveryEvent::Pasting(text) => on_pasting(Some(&text)),
        DeliveryEvent::PastingSecretly => on_pasting(None),
        DeliveryEvent::ClipboardFailed(error) => on_clipboard_failed(&error),
        DeliveryEvent::Pasted => publish(&Event::TextPasted),
        DeliveryEvent::NotPasted { failure, text, process } => {
            publish(&Event::DeliveryFailed { reason: failure.name().to_owned(), text, process })
        }
        DeliveryEvent::NoLastDictation => publish(&Event::NoLastDictation),
        DeliveryEvent::UndoUnavailable => publish(&Event::UndoUnavailable),
    }
}

/// Open a folder or a page of Windows' settings.
pub fn open_in_background(target: String) {
    in_background("open", move || {
        if let Err(error) = system::open(&target) {
            log::warn!("{error}");
        }
    });
}

/// Deletes the versions before `version` once it has worked for that long, and then what only they needed of the models.
fn tidy_up_later(version: PathBuf, models: PathBuf, after: Duration) {
    in_background("tidy-up", move || {
        std::thread::sleep(after);
        if tidy_up(&version) {
            let freed = delete_what_python_left(&models);
            if freed > 0 {
                log::info!("Deleted {} MB that only a Skryb in Python needed.", freed >> 20);
            }
        }
    });
}

fn app_icon_path(core: &Core) -> std::path::PathBuf {
    Place::here().app().unwrap_or(&core.paths.local).join("skryb.ico")
}

fn meeting_english_for(core: &Core, translation: &Arc<TranslationService>) -> Option<English> {
    if !core.settings().show_english || !translation.installed() {
        return None;
    }
    let service = Arc::clone(translation);
    Some(Arc::new(move |line: String, done: Box<dyn FnOnce(MeetingTranslation) + Send>| {
        service.submit(
            line,
            Box::new(move |tr| {
                done(MeetingTranslation { english: tr.english, words: tr.words });
            }),
        );
    }))
}

struct TranslationDownloads {
    api: Arc<OnceLock<Arc<Api>>>,
    running: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
}

impl TranslationDownloads {
    fn new(api: Arc<OnceLock<Arc<Api>>>) -> Self {
        Self { api, running: Arc::new(AtomicBool::new(false)), stopped: Arc::new(AtomicBool::new(false)) }
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    fn publish(&self, state: &str, bytes_done: u64, bytes_total: u64, error: &str) {
        if let Some(api) = self.api.get() {
            api.publish_download(&json!({
                "name": INSTALL_JOB_ID,
                "state": state,
                "bytes_done": bytes_done,
                "bytes_total": bytes_total,
                "minutes_left": serde_json::Value::Null,
                "silent": false,
                "error": error,
            }));
        }
    }
}

impl TranslateDownloads for TranslationDownloads {
    fn enqueue(&self, job: InstallJob) {
        if self.running.swap(true, Ordering::AcqRel) {
            return;
        }
        self.stopped.store(false, Ordering::Release);
        let total = job.total_bytes();
        self.publish("downloading", 0, total, "");

        let api = Arc::clone(&self.api);
        let running = Arc::clone(&self.running);
        let stopped = Arc::clone(&self.stopped);
        in_background("translation-download", move || {
            struct ResetRunning(Arc<AtomicBool>);
            impl Drop for ResetRunning {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _reset_running = ResetRunning(running);
            let progress = Mutex::new(skryb_core::downloads::DownloadProgress::new(total, Instant::now()));
            let api_prog = Arc::clone(&api);
            let on_progress = |done: u64, cur_total: u64| {
                let event = unpoisoned(&progress).update(INSTALL_JOB_ID, Instant::now(), done, cur_total);
                if let Some(event) = event
                    && let Some(api) = api_prog.get()
                {
                    api.publish_download(&event);
                }
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                job.run(&on_progress, &|| stopped.load(Ordering::Acquire))
            }));
            drop(_reset_running);
            if let Some(api) = api.get() {
                let tracker = unpoisoned(&progress);
                match result {
                    Ok(Ok(())) => {
                        api.publish_download(&json!({
                            "name": INSTALL_JOB_ID,
                            "state": "completed",
                            "bytes_done": 0,
                            "bytes_total": 0,
                            "minutes_left": serde_json::Value::Null,
                            "silent": false,
                            "error": "",
                        }));
                        api.publish_app();
                    }
                    Ok(Err(InstallError::Stopped)) => {
                        api.publish_download(&tracker.event(INSTALL_JOB_ID, "paused", ""));
                    }
                    Ok(Err(err)) => {
                        api.publish_download(&tracker.event(INSTALL_JOB_ID, "failed", &err.to_string()));
                    }
                    Err(_) => {
                        log::error!("Translation download worker panicked.");
                        let msg = skryb_core::text_in_words("translation download panicked");
                        api.publish_download(&tracker.event(INSTALL_JOB_ID, "failed", &msg));
                    }
                }
            }
        });
    }

    fn others_to_come(&self, job_id: &str) -> u64 {
        self.api.get().map_or(0, |api| api.others_to_come(job_id))
    }
}

fn build_translation(
    core: &Arc<Core>,
    engines: &Arc<Engines>,
    downloads: Arc<TranslationDownloads>,
) -> TranslationService {
    let engines_hw = Arc::clone(engines);
    TranslationService::new(
        core.paths.models(),
        core.session.folder().join("translation-server.log"),
        // The service keeps its first answer, so it waits for the card to be looked for.
        move || {
            let hw = engines_hw.detect_hardware();
            TranslateHardware {
                kind: match hw.kind {
                    HardwareKind::Nvidia => TranslateHardwareKind::Nvidia,
                    HardwareKind::Amd => TranslateHardwareKind::Amd,
                    HardwareKind::Cpu => TranslateHardwareKind::Cpu,
                },
                device_name: hw.device_name,
                npu: hw.npu,
            }
        },
        downloads,
    )
}

fn build_coach(core: &Arc<Core>, api: Arc<OnceLock<Arc<Api>>>) -> CoachCoordinator {
    let secrets = Arc::new(SecretStore::new(core.paths.base.join("secrets.bin")));
    let draft_path = default_draft_path(&core.paths.base);
    let settings_core = Arc::clone(core);
    let folder_core = Arc::clone(core);
    CoachCoordinator::new(
        secrets,
        draft_path,
        Arc::new(move || {
            let coach = settings_core.settings().coach;
            CoachSettings {
                enabled: coach.enabled,
                model: coach.model,
                interval_seconds: u32::try_from(coach.interval_seconds).unwrap_or(25),
                max_cost_usd: coach.max_cost_usd,
                auto_summarize: coach.auto_summarize,
            }
        }),
        Arc::new(move || std::path::PathBuf::from(folder_core.settings().meetings.folder)),
        Arc::new(move |event: CoachEvent| {
            if let Some(api) = api.get()
                && let Ok(val) = serde_json::to_value(&event)
            {
                api.publish_coach(&val);
            }
        }),
    )
}

fn build_meetings(
    core: &Arc<Core>,
    engines: &Arc<Engines>,
    kept_urdu: Arc<KeptUrduModel<Box<dyn MeetingUrduBackend>>>,
    translation: Arc<TranslationService>,
    coach: Arc<CoachCoordinator>,
    api: Arc<OnceLock<Arc<Api>>>,
    icon: Arc<OnceLock<Arc<Icon>>>,
) -> Arc<MeetingRecorder> {
    let core_settings = Arc::clone(core);
    let core_missing = Arc::clone(core);
    let engines_missing = Arc::clone(engines);
    let core_models = Arc::clone(core);
    let engines_models = Arc::clone(engines);
    let core_cap = Arc::clone(core);
    let core_eng = Arc::clone(core);
    let translation_warm = Arc::clone(&translation);
    let api_pub = Arc::clone(&api);
    let coach_pub = Arc::clone(&coach);
    let api_change = Arc::clone(&api);
    let icon_change = Arc::clone(&icon);
    let coach_start = Arc::clone(&coach);
    let coach_stop = Arc::clone(&coach);
    let coach_saved = Arc::clone(&coach);

    MeetingRecorder::new(MeetingRecorderConfig {
        settings: Arc::new(move || {
            let s = core_settings.settings().meetings;
            MeetingSettings {
                folder: std::path::PathBuf::from(s.folder),
                record_microphone: s.record_microphone,
                language: s.language,
            }
        }),
        missing_models: Arc::new(move |lang| {
            let s = core_missing.settings();
            let active = engines_missing.active_model_name();
            let dictation_model = if active.is_empty() { s.model_size.as_str() } else { active.as_str() };
            let files = MeetingModelFiles::new(
                lang,
                dictation_model,
                engines_missing.hardware_profile(),
                crate::card::has_cpu_diarizer(),
                core_missing.paths.models(),
                engines_missing.descriptors(),
            );
            files.missing(Some(lang)).into_iter().map(str::to_owned).collect()
        }),
        make_models: Arc::new(move |settings| {
            let models = MeetingModels::for_app(
                &settings.language,
                Arc::clone(&core_models),
                Arc::clone(&engines_models),
                Arc::clone(&kept_urdu),
            );
            let is_arabic = settings.language == "ar";
            let (core, translation) = (Arc::clone(&core_models), Arc::clone(&translation_warm));
            // The translator is only an extra, so the meeting's own models get the card's memory first.
            let warm_up = move || {
                if is_arabic && core.settings().show_english {
                    translation.warm_up();
                }
            };
            Box::new(models.when_loaded(warm_up)) as Box<dyn Models>
        }),
        make_capture: Arc::new(move |record_microphone| {
            #[cfg(feature = "stand-in")]
            if StandInCapture::has_audio() {
                return Box::new(StandInCapture::new(record_microphone)) as Box<dyn LiveCapture>;
            }
            let core_mics = Arc::clone(&core_cap);
            let capture = Capture::new(
                move || {
                    let s = core_mics.settings();
                    meeting_microphone_endpoints(&s.recording.preferred_devices, &s.input_device)
                },
                record_microphone,
            );
            Box::new(SystemCapture(capture)) as Box<dyn LiveCapture>
        }),
        publish: Arc::new(move |event| {
            if let Some(api) = api_pub.get() {
                api.publish_meeting(&event);
            }
            coach_pub.on_meeting_event(&event);
        }),
        people: core.paths.people(),
        on_change: Arc::new(move |recording| {
            if let Some(icon) = icon_change.get() {
                icon.set_meeting_recording(recording);
            }
            if let Some(api) = api_change.get() {
                api.publish_app();
            }
        }),
        clock: Arc::new(MeetingDateTime::now),
        check_file: MeetingRecorderConfig::default_check_file(),
        make_decode_file: MeetingRecorderConfig::default_decode_factory(),
        make_thumbnail: MeetingRecorderConfig::default_thumbnail_factory(),
        english: Arc::new(move || meeting_english_for(&core_eng, &translation)),
        on_session_started: Arc::new(move |id, folder, is_file| {
            coach_start.on_meeting_started(id, folder, is_file);
        }),
        on_session_stopping: Arc::new(move |id| {
            coach_stop.on_meeting_stopping(id);
        }),
        on_session_saved: Arc::new(move |old_id, final_id, final_folder, is_file| {
            coach_saved.on_meeting_saved(old_id, final_id, final_folder, is_file);
        }),
    })
}

#[cfg(feature = "stand-in")]
struct StandInCapture {
    record_microphone: bool,
    them: Vec<f32>,
    me: Vec<f32>,
    given_them: usize,
    given_me: usize,
    started: Option<Instant>,
}

#[cfg(feature = "stand-in")]
impl StandInCapture {
    fn has_audio() -> bool {
        ["stand-in-meeting.f32", "stand-in.f32"].iter().any(|name| Place::here().beside(name).is_file())
    }

    fn new(record_microphone: bool) -> Self {
        Self { record_microphone, them: Vec::new(), me: Vec::new(), given_them: 0, given_me: 0, started: None }
    }

    fn read_f32_file(path: &std::path::Path) -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        Some(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    fn slice_due(samples: &[f32], given: &mut usize, started: Option<Instant>) -> Vec<f32> {
        let Some(started) = started else { return Vec::new() };
        let due = (started.elapsed().as_secs_f64() * 16_000.0) as usize;
        if due <= *given {
            return Vec::new();
        }
        let need = due - *given;
        let mut out: Vec<f32> = samples.iter().skip(*given).take(need).copied().collect();
        out.resize(need, 0.0);
        *given = due;
        out
    }
}

#[cfg(feature = "stand-in")]
impl LiveCapture for StandInCapture {
    fn start(&mut self) -> Result<(), String> {
        self.them = Self::read_f32_file(&Place::here().beside("stand-in-meeting.f32"))
            .or_else(|| Self::read_f32_file(&Place::here().beside("stand-in.f32")))
            .ok_or_else(|| "Stand-in meeting audio file not found beside Skryb.".to_owned())?;
        self.me = if self.record_microphone {
            Self::read_f32_file(&Place::here().beside("stand-in-me.f32")).unwrap_or_default()
        } else {
            Vec::new()
        };
        (self.given_them, self.given_me, self.started) = (0, 0, Some(Instant::now()));
        Ok(())
    }

    fn stop(&mut self) {
        self.started = None;
    }

    fn read_them(&mut self) -> Vec<f32> {
        Self::slice_due(&self.them, &mut self.given_them, self.started)
    }

    fn read_me(&mut self) -> Vec<f32> {
        if !self.record_microphone {
            return Vec::new();
        }
        Self::slice_due(&self.me, &mut self.given_me, self.started)
    }

    fn output_name(&self) -> Option<String> {
        Some("Stand-in Speakers".to_owned())
    }

    fn take_warning(&mut self) -> Option<String> {
        None
    }
}

fn dispatch_shortcut_event(is_capture: bool, step: impl FnOnce(), stop_capture: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(step)).is_err() {
        log::error!("Shortcut dispatch recovered from an unexpected panic.");
        if is_capture {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(stop_capture));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn clipboard_failed_event_shows_notice_without_publishing_error_occurred() {
        let mut saw_card = Vec::new();
        let mut published = Vec::new();
        dispatch_delivery_event(
            DeliveryEvent::ClipboardFailed("Another app is using the clipboard.".into()),
            |err| saw_card.push(err.to_owned()),
            |_| {},
            |ev| published.push(format!("{ev:?}")),
        );
        assert_eq!(saw_card.len(), 1);
        assert!(published.is_empty(), "ClipboardFailed must not also publish ErrorOccurred: {published:?}");
    }

    #[test]
    fn the_version_before_is_there_to_go_back_to_for_a_while() {
        let app = crate::testing::home("version-before");
        let [version, before] = ["0.43.0", "0.42.2"].map(|name| {
            fs::create_dir(app.join(name)).unwrap();
            fs::write(app.join(name).join(skryb_place::HOST), "").unwrap();
            app.join(name)
        });
        fs::write(version.join("works"), "").unwrap();
        fs::write(app.join("starts.txt"), "0.43.0\n0.42.2\n").unwrap();

        let (after, began) = (Duration::from_millis(500), Instant::now());
        tidy_up_later(version.clone(), app.join("models"), after);
        while before.exists() {
            assert!(began.elapsed() < Duration::from_secs(20), "the version before is never deleted");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(began.elapsed() >= after, "it went after {:?}", began.elapsed());
        assert!(version.exists());
        fs::remove_dir_all(app).unwrap();
    }

    #[test]
    fn shortcut_capture_panic_stops_capture_and_clears_callback() {
        let stopped = AtomicBool::new(false);
        dispatch_shortcut_event(
            true,
            || panic!("simulated capture callback panic"),
            || stopped.store(true, Ordering::Release),
        );
        assert!(stopped.load(Ordering::Acquire), "capture mode must be stopped when a captured-key handler panics");
    }

    #[test]
    fn of_what_was_pressed_during_the_start_only_what_nobody_ended_meanwhile_is_done() {
        use Action::{CopyLast, Dictate, PasteLast, ToggleMeeting};
        use HotkeyEvent::{Cancel, Odd, Pressed, Released};
        for (pressed, left) in [
            (vec![], vec![]),
            (vec![Pressed(Dictate)], vec![Pressed(Dictate)]),
            (vec![Pressed(Dictate), Released(Dictate)], vec![]),
            (vec![Pressed(Dictate), Pressed(Dictate)], vec![]),
            (vec![Pressed(Dictate), Pressed(Dictate), Pressed(Dictate)], vec![Pressed(Dictate)]),
            (vec![Pressed(Dictate), Released(Dictate), Pressed(Dictate)], vec![Pressed(Dictate)]),
            (vec![Pressed(ToggleMeeting), Pressed(Dictate)], vec![Pressed(Dictate), Pressed(ToggleMeeting)]),
            (vec![Pressed(ToggleMeeting), Pressed(ToggleMeeting)], vec![]),
            (vec![Pressed(PasteLast), Pressed(CopyLast), Cancel], vec![]),
            (vec![Odd(Oddity::CopilotRepeatIgnored)], vec![Odd(Oddity::CopilotRepeatIgnored)]),
        ] {
            assert_eq!(still_wanted(pressed.iter().copied()), left, "{pressed:?}");
        }
    }

    #[test]
    fn a_dictation_shortcut_pressed_before_the_app_was_there_starts_a_recording_once_it_is() {
        let home = crate::testing::home("pressed-early");
        let core = Arc::new(
            Core::open(skryb_core::paths::Paths::at(&home), "test", skryb_core::time::Stamp::now(), &crate::ENGINES)
                .unwrap(),
        );
        let (press, events) = channel();
        press.send(HotkeyEvent::Pressed(Action::Dictate)).unwrap();

        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        let app = App::new(Arc::clone(&core), engines, words, Setup::new(false)).unwrap();
        let (tell, told) = channel();
        core.bus.subscribe(move |event| {
            // No microphone here, so that is as far as a recording gets.
            if matches!(event, Event::MicrophoneFailed { .. }) {
                let _ = tell.send(());
            }
        });
        app.listen_for_shortcuts(EarlyShortcuts { hotkeys: Err("No hooks in a test.".into()), events });
        told.recv_timeout(Duration::from_secs(5)).expect("the recording was asked for");
        drop(press);
        app.say_goodbye();
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn tray_menu_filters_installed_models_by_transcription_mode() {
        let home = crate::testing::home("tray-menu-mode");
        let models_dir = home.join("models");
        // Seed snapshots for streaming-only Nemotron, batch-only Cohere Nano, and dual-mode Parakeet Ultra.
        for name in
            [skryb_core::models::NEMOTRON_STREAMING, skryb_core::models::COHERE_NANO, skryb_core::models::DEFAULT_MODEL]
        {
            let m = Model::find(name).unwrap();
            let repo_dir = models_dir.join(format!("models--{}", m.repo.replace('/', "--")));
            let snap = repo_dir.join("snapshots").join(m.revision);
            fs::create_dir_all(&snap).unwrap();
            fs::create_dir_all(repo_dir.join("refs")).unwrap();
            fs::write(repo_dir.join("refs").join("main"), m.revision).unwrap();
            fs::write(snap.join("config.json"), b"{}").unwrap();
            if !m.weights.is_empty() {
                fs::write(snap.join(m.weights), b"stub").unwrap();
            } else {
                fs::write(snap.join("model.safetensors"), b"stub").unwrap();
            }
        }
        let core = Arc::new(
            Core::open(skryb_core::paths::Paths::at(&home), "test", skryb_core::time::Stamp::now(), &crate::ENGINES)
                .unwrap(),
        );
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        let app = App::new(Arc::clone(&core), engines, words, Setup::new(false)).unwrap();

        // Batch mode must omit streaming-only Nemotron.
        core.config.set("transcription.mode", "batch");
        let batch_names: Vec<&str> = app.installed_models().into_iter().map(|m| m.name).collect();
        assert!(
            !batch_names.contains(&skryb_core::models::NEMOTRON_STREAMING),
            "Batch mode tray menu must not offer streaming-only Nemotron: {batch_names:?}"
        );

        // Streaming mode must omit batch-only Cohere Nano.
        core.config.set("transcription.mode", "streaming");
        let stream_names: Vec<&str> = app.installed_models().into_iter().map(|m| m.name).collect();
        assert!(
            !stream_names.contains(&skryb_core::models::COHERE_NANO),
            "Streaming mode tray menu must not offer batch-only Cohere Nano: {stream_names:?}"
        );

        app.say_goodbye();
        let _ = fs::remove_dir_all(home);
    }

    struct NoReleases;

    impl skryb_update::Source for NoReleases {
        fn latest(&self) -> Result<Value, String> {
            Err("nobody is asked in tests".to_owned())
        }

        fn download(
            &self,
            _url: &str,
            _target: &std::path::Path,
            _size: u64,
            _on_progress: &(dyn Fn(u64) + Sync),
            _cancelled: &AtomicBool,
        ) -> Result<(), String> {
            Err("nothing is downloaded in tests".to_owned())
        }
    }

    #[test]
    fn real_app_startup_hooks_all_wired_in_start_order() {
        use std::sync::mpsc::channel;
        let home = crate::testing::home("startup-hooks-order");
        let core = Arc::new(
            Core::open(skryb_core::paths::Paths::at(&home), "test", skryb_core::time::Stamp::now(), &crate::ENGINES)
                .unwrap(),
        );
        core.state.end_loading(false);
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));

        // In main.rs's order. Only the shortcuts are left out: they would be taken from the Skryb in use on this PC.
        let _hf = engines.attach_hardware_files(|| {});
        let app = App::new(Arc::clone(&core), Arc::clone(&engines), words, Setup::new(false)).unwrap();
        assert!(
            app.engines.has_dictations_attached(),
            "App::new must wire engines.dictated before model-load completes"
        );

        // Set after App::new as by attach_notices, and before it so that no card shows here.
        let (tx, rx) = channel::<()>();
        let _ = app.parts.on_often_unsure.set(Arc::new(move || {
            let _ = tx.send(());
        }));
        app.attach_notices(Notices::start(&app));
        assert!(app.notices.get().is_some(), "attach_notices() must populate app.notices");
        assert!(app.parts.lost_card.get().is_some(), "a dictation must be able to tell that the card is lost");
        crate::updates::attach(&app, Arc::new(NoReleases));
        assert!(app.updater().is_some(), "attach() must populate app.updater");
        let api = Api::start(Arc::clone(&core), Arc::new(crate::host::WindowHost(Arc::clone(&app))), false).unwrap();
        app.serve(api);
        assert!(app.api.get().is_some(), "serve() must populate app.api");
        assert!(app.api_address.get().is_some(), "serve() must populate app.api_address");
        assert!(app.launcher.get().is_some(), "serve() must populate app.launcher");

        let samples = Arc::new(vec![0.1f32; 16_000]);
        for _ in 0..2 {
            let mut tr = skryb_engine::Transcript::new("hello", Some("en"), 0.5, 0.1);
            tr.unsure = true;
            app.dictations.ask(crate::dictation::Ask::test_written_done(Arc::clone(&samples), tr));
        }
        rx.recv_timeout(Duration::from_secs(2))
            .expect("on_often_unsure set after App::new must fire when 2 unsure dictations arrive");
        app.say_goodbye();
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn say_goodbye_flushes_dictations_before_cancelling_downloads_and_meetings() {
        use std::sync::mpsc::channel;
        let home = crate::testing::home("goodbye-order");
        let core = Arc::new(
            Core::open(skryb_core::paths::Paths::at(&home), "test", skryb_core::time::Stamp::now(), &crate::ENGINES)
                .unwrap(),
        );
        core.state.end_loading(false);
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        let app = App::new(Arc::clone(&core), engines, words, Setup::new(false)).unwrap();

        let (tx, rx) = channel::<bool>();
        let app_weak = Arc::downgrade(&app);
        let _ = app.parts.on_often_unsure.set(Arc::new(move || {
            let hw_cancelled =
                app_weak.upgrade().is_some_and(|a| a.engines.hardware_detector().is_hardware_files_cancelled());
            let _ = tx.send(hw_cancelled);
        }));

        // Queue two unsure finishes immediately followed by say_goodbye(): dictations.quit() must drain them
        // BEFORE hardware_files / downloads / meetings / coach shutdown runs.
        let samples = Arc::new(vec![0.1f32; 16_000]);
        for _ in 0..2 {
            let mut tr = skryb_engine::Transcript::new("hello", Some("en"), 0.5, 0.1);
            tr.unsure = true;
            app.dictations.ask(crate::dictation::Ask::test_written_done(Arc::clone(&samples), tr));
        }
        app.say_goodbye();

        let hw_cancelled_during_dictation_flush = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            !hw_cancelled_during_dictation_flush,
            "dictations.quit() must finish before cancel_hardware_files / pause_downloads / meetings.dispose"
        );
        assert!(app.engines.hardware_detector().is_hardware_files_cancelled());
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn history_retry_cleans_up_using_model_reported_language() {
        use skryb_core::host::Host;
        use skryb_engine::engine_turns::EngineTurns;
        use skryb_engine::speech_engine::{SpeechEngine, TranscribeOptions};
        use std::sync::mpsc::channel;

        struct SpanishStub;
        impl SpeechEngine for SpanishStub {
            fn transcribe(
                &self,
                _samples: &[f32],
                _opts: &TranscribeOptions<'_>,
            ) -> skryb_engine::Result<skryb_engine::Transcript> {
                // Short Spanish utterance "um" / "como" -> in English cleanup "um" is stripped as a filler,
                // whereas with language = Some("es") English fillers must NOT strip Spanish text.
                Ok(skryb_engine::Transcript::new("um sí", Some("es"), 1.0, 0.01))
            }
        }

        let home = crate::testing::home("history-retry-lang");
        let core = Arc::new(
            Core::open(skryb_core::paths::Paths::at(&home), "test", skryb_core::time::Stamp::now(), &crate::ENGINES)
                .unwrap(),
        );
        core.state.end_loading(false);
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        engines.install_test_active(crate::engines::ActiveEngine {
            model_name: skryb_core::models::COHERE_NANO.to_owned(),
            engine_id: skryb_core::models::Engine::CpuCohere,
            engine: Arc::new(SpanishStub),
            second_reader: None,
            turns: Arc::new(EngineTurns::new()),
            fell_back: None,
        });
        let app = App::new(Arc::clone(&core), engines, words, Setup::new(false)).unwrap();
        let host = crate::host::WindowHost(Arc::clone(&app));

        let wav = home.join("clip.flac");
        skryb_listen::flac::write_flac_f32(&wav, &vec![0.1f32; 16_000], 16_000).unwrap();

        // 1) WindowHost::transcribe must pass read.language ("es"), not None (which treats "um" as English filler).
        let (tx1, rx1) = channel();
        host.transcribe(
            wav.clone(),
            Box::new(move |r| {
                let _ = tx1.send(r);
            }),
        );
        let out1 = rx1.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert!(
            out1.to_lowercase().contains("um"),
            "transcribe must preserve non-English word using read.language, got: {out1:?}"
        );

        // 2) WindowHost::transcribe_in_language(..., "en") must ALSO clean up by read.language ("es"), not requested "en".
        let (tx2, rx2) = channel();
        host.transcribe_in_language(
            wav,
            "en",
            Box::new(move |r| {
                let _ = tx2.send(r);
            }),
        );
        let out2 = rx2.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert!(out2.to_lowercase().contains("um"), "transcribe_in_language must use read.language, got: {out2:?}");

        app.say_goodbye();
        let _ = fs::remove_dir_all(home);
    }
}
