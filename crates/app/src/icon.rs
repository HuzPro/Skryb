//! What the icon by the clock shows and says.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use skryb_core::Core;
use skryb_core::events::Event;
use skryb_core::state::AppState;
use skryb_desktop::microphone::devices::short_microphone_name;
use skryb_desktop::tray::TrayHandle;

use crate::unpoisoned;

const TITLE: &str = "Skryb";

#[derive(Default)]
struct Now {
    /// The icon keeps the colour of an error until somebody records or tries again: a message can be missed.
    has_failed: bool,
    has_told_of_silence: bool,
    /// A picked model is loading; until it is ready, dictations use the one before.
    is_changing_model: bool,
}

pub struct Icon {
    core: Arc<Core>,
    tray: TrayHandle,
    now: Mutex<Now>,
}

pub fn label_of(state: AppState) -> &'static str {
    match state {
        AppState::Loading => "Loading the model…",
        AppState::Idle => "Ready",
        AppState::Recording => "Recording…",
        AppState::Transcribing => "Transcribing…",
        AppState::Error => "Something went wrong",
    }
}

impl Icon {
    /// Keep the icon up to date from here on.
    pub fn start(core: &Arc<Core>, tray: TrayHandle) -> Arc<Self> {
        let icon = Arc::new(Self { core: Arc::clone(core), tray, now: Mutex::default() });
        let listening = Arc::clone(&icon);
        core.bus.subscribe(move |event| listening.heard(event));
        icon
    }

    pub fn tell(&self, message: &str) {
        self.tray.notify(TITLE, message);
    }

    pub fn call(&self, work: impl FnOnce() + Send + 'static) {
        self.tray.call(work);
    }

    pub fn set_meeting_recording(&self, recording: bool) {
        self.tray.set_meeting_recording(recording);
    }

    pub fn stop(&self) {
        self.tray.stop();
    }

    /// Show what Skryb does now.
    pub fn refresh(&self) {
        self.show(self.core.state.state());
    }

    /// The first line of its menu.
    pub fn state(&self) -> String {
        let is_changing_model = unpoisoned(&self.now).is_changing_model;
        self.label(shown(self.core.state.state(), is_changing_model)).to_owned()
    }

    fn label(&self, state: AppState) -> &'static str {
        let waits_for_the_model = state == AppState::Transcribing && self.core.state.is_loading();
        label_of(if waits_for_the_model { AppState::Loading } else { state })
    }

    fn show(&self, state: AppState) {
        let state = shown(state, unpoisoned(&self.now).is_changing_model);
        self.tray.set_state(state, self.label(state));
    }

    fn heard(&self, event: &Event) {
        match event {
            Event::StateChanged { old, new } => self.state_changed(*old, *new),
            Event::ErrorOccurred { error } => self.failed(error),
            Event::TranscriptionFailed { error, .. } => {
                self.failed(&format!("Skryb couldn't turn that into text. {error}"));
            }
            Event::EngineLoadStarted { .. } => {
                {
                    let mut now = unpoisoned(&self.now);
                    now.has_failed = false;
                    now.is_changing_model = true;
                }
                self.show(self.core.state.state());
            }
            Event::EngineLoadCompleted { model } => {
                let has_failed = {
                    let mut now = unpoisoned(&self.now);
                    if is_about_the_old_model(&now, model) {
                        return;
                    }
                    now.has_failed &= !model.is_empty();
                    now.is_changing_model = false;
                    now.has_failed
                };
                if !has_failed {
                    self.show(self.core.state.state());
                }
            }
            Event::EngineLoadFailed { model, error } => {
                {
                    let mut now = unpoisoned(&self.now);
                    if is_about_the_old_model(&now, model) {
                        return;
                    }
                    now.is_changing_model = false;
                }
                self.failed(&format!("The model didn't load. {error}"));
            }
            Event::RecordingCapped { max_duration_seconds } => self.tell(&format!(
                "Recording stopped, because it reached your limit of {}.",
                clock(*max_duration_seconds)
            )),
            Event::MicrophoneMissing { name } => self.tell(&format!(
                "Skryb can't use {} right now, so it's using the same microphone as Windows.",
                short_microphone_name(name)
            )),
            // Once per recording: a microphone that cuts in and out would stack up messages.
            Event::MicrophoneSilent { device_name, .. } => {
                if !std::mem::replace(&mut unpoisoned(&self.now).has_told_of_silence, true) {
                    self.tell(&format!(
                        "No sound from {device_name}. Check it isn't muted, or pick another microphone in the tray menu."
                    ));
                }
            }
            Event::MicrophoneConnected { name, will_be_used: true } => {
                self.tell(&format!("Your next dictation will use {name}."));
            }
            Event::MicrophoneConnected { name, .. } => {
                self.tell(&format!("Found {name}. To use it, pick it under Microphone in the tray menu."));
            }
            Event::NoLastDictation => self.tell("You haven't dictated anything yet."),
            Event::UndoUnavailable => self.tell("Nothing to undo here."),
            Event::RetryStarted => {
                unpoisoned(&self.now).has_failed = false;
                let state = self.core.state.state();
                self.tray.set_state(state, label_of(state));
            }
            _ => {}
        }
    }

    /// While somebody dictates the icon waits for the end of that, so a recording never looks over when it isn't.
    fn failed(&self, message: &str) {
        self.tell(message);
        unpoisoned(&self.now).has_failed = true;
        if !matches!(self.core.state.state(), AppState::Recording | AppState::Transcribing) {
            self.show(AppState::Error);
        }
    }

    fn state_changed(&self, old: AppState, new: AppState) {
        let has_failed = {
            let mut now = unpoisoned(&self.now);
            if new == AppState::Recording {
                now.has_failed = false;
                now.has_told_of_silence = false;
            }
            now.has_failed
        };
        if new == AppState::Recording {
            let started = Instant::now();
            self.tray.set_elapsed(Some(Box::new(move || started.elapsed())));
        } else if old == AppState::Recording {
            self.tray.set_elapsed(None);
        }
        match new {
            AppState::Idle if has_failed && old == AppState::Error => {}
            AppState::Idle if has_failed => self.show(AppState::Error),
            _ => self.show(new),
        }
    }
}

fn shown(state: AppState, is_changing_model: bool) -> AppState {
    if is_changing_model && state == AppState::Idle { AppState::Loading } else { state }
}

/// While another model loads in its place, how the old one is doing is no news.
fn is_about_the_old_model(now: &Now, model: &str) -> bool {
    now.is_changing_model && model.is_empty()
}

/// `M:SS`, or `H:MM:SS` from an hour on. Never more than has passed.
fn clock(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let (hours, minutes, seconds) = (total / 3600, total / 60 % 60, total % 60);
    if hours > 0 { format!("{hours}:{minutes:02}:{seconds:02}") } else { format!("{minutes}:{seconds:02}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_told_like_a_clock() {
        assert_eq!(clock(600.0), "10:00");
        assert_eq!(clock(59.9), "0:59");
        assert_eq!(clock(3661.0), "1:01:01");
        assert_eq!(clock(-1.0), "0:00");
    }
}
