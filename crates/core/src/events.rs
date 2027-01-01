//! What happens in the app, told to every part that wants to know.

use std::path::PathBuf;
use std::sync::{Arc, PoisonError, RwLock};

use crate::state::AppState;

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    RecordingStarted,
    /// The stop key came; the microphone still listens a moment for the end of the last word.
    RecordingStopping,
    RecordingStopped,
    RecordingCapped {
        max_duration_seconds: f64,
    },
    RecordingPaused,
    RecordingResumed,
    /// `recoverable` when the discarded sound can still be transcribed.
    RecordingCancelled {
        recoverable: bool,
    },
    /// The chosen microphone is gone or won't open; recording uses the Windows default.
    MicrophoneMissing {
        name: String,
    },
    /// The microphone opened a second ago and still hasn't sent any sound.
    MicrophoneLate,
    /// A recording ended, or never began, because of the microphone. `settings` is the page of Windows' settings that
    /// helps, if one does.
    MicrophoneFailed {
        message: String,
        settings: String,
    },
    /// The recording microphone has sent nothing but digital silence.
    MicrophoneSilent {
        device_name: String,
        seconds_silent: f64,
    },
    MicrophoneAudioResumed,
    /// A microphone was plugged in; `will_be_used` if the next recording picks it.
    MicrophoneConnected {
        name: String,
        will_be_used: bool,
    },
    RecordingCapWarning {
        remaining_seconds: f64,
    },
    StateChanged {
        old: AppState,
        new: AppState,
    },
    /// The keys that paste a dictation have just gone out.
    TextPasted,
    TranscriptionCompleted {
        text: String,
        transcription_seconds: f64,
    },
    /// `recoverable` when the recording can be transcribed again.
    TranscriptionFailed {
        error: String,
        recoverable: bool,
    },
    /// Skryb closed before a dictation had its text. What it saved of the sound is in history now, as `recording`.
    DictationBroughtBack {
        recording: PathBuf,
        audio_seconds: f64,
    },
    /// A recording without words: `silent` when it was too quiet to try, `recoverable` when it is kept.
    TranscriptionEmpty {
        audio_seconds: f64,
        transcription_seconds: f64,
        silent: bool,
        recoverable: bool,
    },
    ErrorOccurred {
        error: String,
    },
    /// Without a model's name, these three are about the one in use, back from a rest or not.
    EngineLoadStarted {
        model: String,
    },
    EngineLoadCompleted {
        model: String,
    },
    EngineLoadFailed {
        model: String,
        error: String,
    },
    /// Dictated text didn't reach a text field. `process` is the app in front, or empty when Windows won't say.
    DeliveryFailed {
        reason: String,
        text: String,
        process: String,
    },
    /// The last dictation was asked for before anything was dictated.
    NoLastDictation,
    /// Undo was asked for after the cursor moved or nothing was pasted.
    UndoUnavailable,
    /// A cancelled or failed recording is being transcribed again.
    RetryStarted,
    /// The PC was locked, unlocked, put to sleep or woken; it can wake up locked.
    SessionChanged(SessionChange),
    /// A model is about to be deleted from disk (lets a loaded second reader release its file handle).
    ModelDeletionStarted {
        name: String,
    },
    /// A newer release has been downloaded and verified, and is ready to install.
    UpdateReady {
        version: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionChange {
    Locked,
    Unlocked,
    Asleep,
    Awake,
}

type Handler = Arc<dyn Fn(&Event) + Send + Sync>;

/// Tells every event to every subscriber, in order, on the thread that publishes it.
#[derive(Default)]
pub struct Bus {
    handlers: RwLock<Arc<[Handler]>>,
}

impl Bus {
    pub fn subscribe(&self, handler: impl Fn(&Event) + Send + Sync + 'static) {
        let mut handlers = self.handlers.write().unwrap_or_else(PoisonError::into_inner);
        *handlers = handlers.iter().cloned().chain([Arc::new(handler) as Handler]).collect();
    }

    pub fn publish(&self, event: &Event) {
        let handlers = Arc::clone(&self.handlers.read().unwrap_or_else(PoisonError::into_inner));
        for handler in handlers.iter() {
            handler(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::unpoisoned;

    #[test]
    fn everybody_hears_every_event_in_order_and_may_publish_or_subscribe_while_hearing_one() {
        let bus = Arc::new(Bus::default());
        let heard = Arc::new(Mutex::new(Vec::new()));
        for listener in 0..2 {
            let (heard, again) = (Arc::clone(&heard), Arc::downgrade(&bus));
            bus.subscribe(move |event| {
                unpoisoned(&heard).push((listener, event.clone()));
                if let (0, Event::RecordingStarted, Some(bus)) = (listener, event, again.upgrade()) {
                    bus.subscribe(|_| ());
                    bus.publish(&Event::RecordingStopped);
                }
            });
        }
        bus.publish(&Event::RecordingStarted);
        let heard = unpoisoned(&heard).clone();
        assert_eq!(
            heard,
            [
                (0, Event::RecordingStarted),
                (0, Event::RecordingStopped),
                (1, Event::RecordingStopped),
                (1, Event::RecordingStarted),
            ]
        );
    }
}
