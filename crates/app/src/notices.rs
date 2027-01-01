//! The cards that come up where the pill is: what went wrong with a dictation or the microphone, and the way back.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use skryb_core::events::{Event, SessionChange};
use skryb_core::models::{Model, models_for_other_languages};
use skryb_core::state::AppState;
use skryb_desktop::microphone::devices::{label_of, short_microphone_name};
use skryb_desktop::microphone::is_muted_in_windows;
use skryb_desktop::paste::Failure;
use skryb_pill::{Notice, Overlay};

use crate::app::App;
use crate::dictation::Ask;
use crate::unpoisoned;

const NO_SOUND_YET: &str = "No sound from the microphone yet.";
/// No text ever goes into the desktop, the taskbar or the lock screen, and Skryb knows its own window's text boxes. The
/// last one is the window around every Store app, so a rule for it would count for all of them.
const NO_RULE_FOR: [&str; 6] =
    ["", "explorer.exe", "lockapp.exe", "skryb.exe", "skryb-ui.exe", "applicationframehost.exe"];
/// Skryb has only just started again, and the text goes to a box that has to be found first.
const TIME_TO_FIND_THE_BOX: f64 = 20.0;

type Action = Box<dyn FnOnce() + Send>;
type Button = (&'static str, Action);

#[derive(Default)]
struct Card {
    message: String,
    buttons: Vec<Button>,
    is_warning: bool,
    extra_seconds: f64,
    on_gone: Option<Action>,
}

/// The one card there can be, and what it says.
struct Cards {
    overlay: Arc<Overlay>,
    shown: Arc<Mutex<(u64, String)>>,
}

impl Cards {
    fn show(&self, card: Card) {
        let number = {
            let mut shown = unpoisoned(&self.shown);
            *shown = (shown.0 + 1, card.message.clone());
            shown.0
        };
        let mut notice = Notice::new(card.message).extra_seconds(card.extra_seconds);
        if card.is_warning {
            notice = notice.warning();
        }
        for (label, action) in card.buttons {
            notice = notice.button(label, action);
        }
        let shown = Arc::clone(&self.shown);
        self.overlay.show_notice(notice.on_gone(move || {
            let mut shown = unpoisoned(&shown);
            if shown.0 == number {
                shown.1.clear();
            }
            drop(shown);
            if let Some(on_gone) = card.on_gone {
                on_gone();
            }
        }));
    }

    fn take_back(&self, messages: &[&str]) {
        let is_shown = {
            let shown = unpoisoned(&self.shown);
            !shown.1.is_empty() && messages.contains(&shown.1.as_str())
        };
        if is_shown {
            self.overlay.hide_notice();
        }
    }
}

#[derive(Default)]
struct Said {
    /// What ended the last recording, until the next one has sound.
    failure: String,
    silence: String,
    limit: String,
    is_playing: bool,
}

pub struct Notices {
    app: Arc<App>,
    cards: Cards,
    said: Mutex<Said>,
    told_of_other_models: AtomicBool,
}

impl Notices {
    /// Show cards from here on, returning a handle for direct notices (`OftenUnsure`, `LostCard`, `ClipboardFailed`).
    pub fn start(app: &Arc<App>) -> Arc<Self> {
        let cards = Cards { overlay: Arc::clone(&app.parts.overlay), shown: Arc::default() };
        let notices = Arc::new(Self {
            app: Arc::clone(app),
            cards,
            said: Mutex::default(),
            told_of_other_models: AtomicBool::new(false),
        });
        if let Some(name) = &app.core.old_settings {
            notices.cards.show(Card {
                message: format!(
                    "Skryb couldn't read your settings, so it started with its defaults. The old file is kept as {name}."
                ),
                buttons: vec![notices.page("Open settings", "updates")],
                is_warning: true,
                extra_seconds: 20.0,
                ..Card::default()
            });
        }
        let listening = Arc::clone(&notices);
        app.core.bus.subscribe(move |event| listening.heard(event));
        notices
    }

    /// Shows a warning card when Cohere repeatedly reports `unsure` (once per launch).
    pub fn show_often_unsure(&self) {
        if self.told_of_other_models.load(Ordering::Acquire) {
            return;
        }
        let hw = self.app.engines.hardware_profile();
        let descriptors = self.app.engines.descriptors();
        let folder = self.app.core.paths.models();
        let others = other_models_hint(hw.as_ref(), &descriptors, &folder);
        if others.is_empty() {
            return;
        }
        if self.told_of_other_models.swap(true, Ordering::AcqRel) {
            return;
        }
        self.cards.show(Card {
            message: format!("In 2 of your last 10 dictations Skryb wasn't sure what you said. {others}"),
            buttons: vec![self.page("Choose a model", "transcription")],
            ..Card::default()
        });
    }

    /// Shows the graphics-card-lost floating warning card (4s countdown or manual restart prompt).
    pub fn show_lost_card(&self, message: &str) {
        self.warn(message, Vec::new());
    }

    /// Shows a floating warning card when writing to the Windows clipboard fails.
    pub fn show_clipboard_failed(&self, error: &str) {
        self.warn(&skryb_core::text_in_words(error), Vec::new());
    }

    fn heard(self: &Arc<Self>, event: &Event) {
        match event {
            Event::TranscriptionFailed { recoverable, .. } => {
                let retry = recoverable.then(|| self.retry("Try again"));
                self.warn(
                    "Skryb couldn't turn that into text.",
                    retry.into_iter().chain([self.page("Open history", "history")]).collect(),
                );
            }
            Event::DeliveryFailed { reason, text, process } => self.not_pasted(reason, text, process),
            Event::DictationBroughtBack { recording, audio_seconds } => self.brought_back(recording, *audio_seconds),
            Event::MicrophoneLate => self.warn(NO_SOUND_YET, Vec::new()),
            Event::MicrophoneFailed { message, settings } => {
                message.clone_into(&mut unpoisoned(&self.said).failure);
                let button = (!settings.is_empty()).then(|| self.windows_settings(settings));
                self.warn(message, button.into_iter().collect());
            }
            Event::RecordingStarted | Event::RetryStarted => self.make_way(),
            Event::RecordingCancelled { recoverable } => {
                self.make_way();
                if *recoverable {
                    self.cards.show(Card {
                        message: "Recording cancelled.".into(),
                        buttons: vec![self.retry("Transcribe anyway")],
                        ..Card::default()
                    });
                }
            }
            Event::TranscriptionEmpty { audio_seconds, silent, recoverable, .. } => {
                self.no_words(*audio_seconds, *silent, *recoverable);
            }
            Event::MicrophoneSilent { device_name, .. } => {
                let name = short_microphone_name(device_name);
                let silence = format!("No sound from {name}. Check that it isn't muted.");
                silence.clone_into(&mut unpoisoned(&self.said).silence);
                self.say_for_the_pill(&silence);
            }
            Event::MicrophoneAudioResumed => {
                let silence = unpoisoned(&self.said).silence.clone();
                self.cards.take_back(&[&silence]);
            }
            Event::RecordingCapWarning { remaining_seconds } => {
                let limit = stops_in(*remaining_seconds);
                limit.clone_into(&mut unpoisoned(&self.said).limit);
                self.say_for_the_pill(&limit);
            }
            Event::StateChanged { old: AppState::Recording, .. } => {
                let (silence, limit) = {
                    let said = unpoisoned(&self.said);
                    (said.silence.clone(), said.limit.clone())
                };
                self.cards.take_back(&[&silence, &limit]);
            }
            // Waking up tells nothing: the PC can still be locked.
            Event::SessionChanged(change @ (SessionChange::Locked | SessionChange::Unlocked)) => {
                self.cards.overlay.hold_notices(*change == SessionChange::Locked);
            }
            Event::UpdateReady { version } => self.cards.show(Card {
                message: format!("Skryb {version} is ready to install."),
                buttons: vec![self.button("Restart and update", |app| app.install_update())],
                ..Card::default()
            }),
            _ => {}
        }
    }

    fn warn(&self, message: &str, buttons: Vec<Button>) {
        self.cards.show(Card { message: message.to_owned(), buttons, is_warning: true, ..Card::default() });
    }

    fn button(&self, label: &'static str, action: impl FnOnce(&Arc<App>) + Send + 'static) -> Button {
        let app = Arc::clone(&self.app);
        (label, Box::new(move || action(&app)))
    }

    fn page(&self, label: &'static str, page: &'static str) -> Button {
        self.button(label, move |app| app.show_page(page))
    }

    fn retry(&self, label: &'static str) -> Button {
        self.button(label, |app| app.dictations.ask(Ask::Retry))
    }

    fn windows_settings(&self, page: &str) -> Button {
        let page = format!("ms-settings:{page}");
        self.button("Open Windows settings", move |_| crate::app::open_in_background(page))
    }

    fn not_pasted(&self, reason: &str, text: &str, process: &str) {
        let (message, button) = match reason {
            _ if reason == Failure::NoTextField.name() => {
                ("No text box here, so it's on your clipboard.", Some("Paste again"))
            }
            _ if reason == Failure::AdminWindow.name() => {
                ("Windows doesn't let Skryb paste into an administrator window, so it's on your clipboard.", None)
            }
            _ if reason == Failure::ClipboardBusy.name() => {
                ("Another app is using the clipboard, so your text isn't there yet.", Some("Try again"))
            }
            _ => ("Couldn't paste it, so it's on your clipboard.", Some("Paste again")),
        };
        // This very text: a later one may have landed by the time somebody presses it.
        let again = button.map(|label| {
            let text = text.to_owned();
            self.button(label, move |app| app.parts.delivery.paste_again(text))
        });
        let can_have_a_rule = reason == Failure::NoTextField.name() && !NO_RULE_FOR.contains(&process);
        let always = can_have_a_rule.then(|| {
            let (text, process) = (text.to_owned(), process.to_owned());
            self.button("Always paste here", move |app| app.always_paste_in(process, text))
        });
        self.warn(message, again.into_iter().chain(always).collect());
    }

    fn brought_back(&self, recording: &std::path::Path, seconds: f64) {
        let recording: PathBuf = recording.to_owned();
        let transcribe =
            self.button("Transcribe", move |app| app.dictations.transcribe(recording, Arc::clone(&app.core)));
        self.cards.show(Card {
            message: format!(
                "Skryb closed before it wrote down your last dictation. It saved {} of the recording.",
                length(seconds)
            ),
            buttons: vec![transcribe, self.page("Open history", "history")],
            is_warning: true,
            extra_seconds: TIME_TO_FIND_THE_BOX,
            ..Card::default()
        });
    }

    fn no_words(self: &Arc<Self>, audio_seconds: f64, silent: bool, recoverable: bool) {
        let microphone = self.app.dictations.shared.microphone();
        if silent && is_muted_in_windows(&microphone) {
            return self.warn("Your microphone is muted in Windows.", vec![self.windows_settings("sound")]);
        }
        let failure = unpoisoned(&self.said).failure.clone();
        let message = if failure.is_empty() {
            let heard = if silent { "anything" } else { "any words" };
            format!("Skryb didn't hear {heard} from {}.", short_microphone_name(&label_of(&microphone)))
        } else {
            failure
        };
        self.show_no_words(message, audio_seconds, recoverable);
    }

    fn show_no_words(self: &Arc<Self>, message: String, audio_seconds: f64, recoverable: bool) {
        let mut buttons = Vec::new();
        if recoverable {
            let (notices, said) = (Arc::clone(self), message.clone());
            buttons.push(self.retry("Try again"));
            buttons.push(("Play", Box::new(move || notices.play_beside(said, audio_seconds))));
        }
        buttons.push(self.page("Choose another", "microphone"));
        self.warn(&message, buttons);
    }

    fn play_beside(self: &Arc<Self>, message: String, audio_seconds: f64) {
        unpoisoned(&self.said).is_playing = true;
        if let Some(kept) = self.app.dictations.shared.kept() {
            let sounds = self.app.sounds.clone();
            crate::in_background("play-kept", move || {
                if let Err(err) = sounds.play_recording(kept.to_vec()) {
                    log::debug!("Couldn't play kept recording: {err}");
                }
            });
        }
        let (stopping, ending, said) = (Arc::clone(self), Arc::clone(self), message.clone());
        self.cards.show(Card {
            message,
            buttons: vec![
                self.retry("Try again"),
                ("Stop", Box::new(move || stopping.show_no_words(said, audio_seconds, true))),
                self.page("Choose another", "microphone"),
            ],
            is_warning: true,
            extra_seconds: audio_seconds,
            on_gone: Some(Box::new(move || {
                unpoisoned(&ending.said).is_playing = false;
                ending.app.sounds.stop_recording();
            })),
        });
    }

    fn say_for_the_pill(&self, message: &str) {
        if !self.cards.overlay.is_pill_up() {
            self.warn(message, Vec::new());
        }
    }

    fn make_way(&self) {
        let is_playing = {
            let mut said = unpoisoned(&self.said);
            said.failure.clear();
            said.is_playing
        };
        if is_playing {
            self.cards.overlay.hide_notice();
        } else {
            self.cards.take_back(&[NO_SOUND_YET]);
        }
    }
}

fn stops_in(seconds: f64) -> String {
    let seconds = seconds.round_ties_even().max(1.0);
    format!("Recording stops in {seconds} second{}.", if seconds > 1.0 { "s" } else { "" })
}

fn length(seconds: f64) -> String {
    let (count, unit) =
        if seconds >= 60.0 { ((seconds / 60.0).floor(), "minute") } else { (seconds.floor().max(1.0), "second") };
    format!("{count} {unit}{}", if count == 1.0 { "" } else { "s" })
}

fn other_models_hint(
    hw: Option<&skryb_core::models::HardwareProfile>,
    descriptors: &[skryb_core::models::EngineDescriptor],
    models_dir: &std::path::Path,
) -> String {
    models_for_other_languages(|name| {
        Model::find(name).is_some_and(|model| {
            let candidates = model.candidates_with(hw, descriptors);
            !candidates.is_empty()
                && (model.is_installed(models_dir) || (!model.only_if_here && !candidates[0].last_resort))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn often_unsure_hides_uninstalled_last_resort_models() {
        use skryb_core::models::{Engine, EngineDescriptor, HardwareKind, HardwareProfile};
        let empty_dir = crate::testing::home("often-unsure-last-resort");
        let cpu = HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: "CPU".into(),
            gfx_arch: None,
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        // Non-AVX2 CPU with only OpenVINO Qwen (last_resort = true) and uninstalled snapshot.
        let descriptors = vec![EngineDescriptor { last_resort: true, ..Engine::OpenvinoQwen3Asr.descriptor() }];
        let hint = other_models_hint(Some(&cpu), &descriptors, &empty_dir);
        assert!(hint.is_empty(), "must not suggest hidden uninstalled last-resort model: {hint:?}");
        let _ = std::fs::remove_dir_all(empty_dir);
    }

    #[test]
    fn times_are_told_in_words_with_the_right_plural() {
        assert_eq!(stops_in(30.0), "Recording stops in 30 seconds.");
        assert_eq!(stops_in(0.2), "Recording stops in 1 second.");
        assert_eq!(length(0.6), "1 second");
        assert_eq!(length(59.9), "59 seconds");
        assert_eq!(length(60.0), "1 minute");
        assert_eq!(length(185.0), "3 minutes");
    }
}
