//! What the window reports of its use, while its owner lets it.

use serde_json::{Map, Value, json};

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api, path_in, read};
use crate::settings::Settings;
use crate::words::in_words;

impl Api {
    pub(super) fn telemetry_counts(&self) -> Answer {
        let (events, counts) = self.telemetry.counts()?;
        Reply::json(&json!({"events": events, "counts": counts}))
    }

    pub(super) fn record_telemetry(&self, request: &Request) -> Answer {
        let events = read(request, "Send the events as a list.", |body| body.items("events").map(<[_]>::to_vec))?;
        self.telemetry.record(&events)?;
        Reply::done()
    }

    pub(super) fn export_telemetry(&self, request: &Request) -> Answer {
        let path = path_in(request)?;
        let events = self.telemetry.export(&path, self.about_this_install());
        let events = events
            .map_err(|error| Refusal::new(400, format!("Couldn't export your usage data. {}", in_words(&error))))?;
        Reply::json(&json!({"events": events}))
    }

    pub(super) fn clear_telemetry(&self) -> Answer {
        let cleared = self.telemetry.clear();
        cleared.map_err(|error| Refusal::new(400, format!("Couldn't delete your usage data. {}", in_words(&error))))?;
        Reply::done()
    }

    /// Nothing typed, said or named by its owner.
    fn about_this_install(&self) -> Map<String, Value> {
        let hardware = self.hardware();
        let (device, note) = self.host.engine_device();
        let model = crate::unpoisoned(&self.engine).model.clone();
        let about = json!({
            "app": {"version": self.core.config.app_version()},
            "hardware": {"kind": hardware["kind"], "device_name": hardware["device_name"]},
            "engine": {"model": model, "device": device, "device_note": note},
            "settings": without_names(&self.core.settings()),
            "dictation": *self.core.history.usage(),
        });
        match about {
            Value::Object(about) => about,
            _ => Map::new(),
        }
    }
}

/// The switches, numbers and fixed choices, listed one by one so that a setting that holds a folder, a device's name
/// or anything typed is never in it by default.
fn without_names(settings: &Settings) -> Value {
    let recording = &settings.recording;
    json!({
        "model_size": settings.model_size,
        "language": settings.language,
        "device": settings.device,
        "engine": settings.engine,
        "output_mode": settings.output_mode,
        "transcription_mode": settings.transcription_mode,
        "question_marks": settings.question_marks,
        "capture_content": settings.capture_content,
        "capture_edits": settings.capture_edits,
        "capture_profile": settings.capture_profile,
        "boost_quiet_speech": settings.boost_quiet_speech,
        "shortcuts": settings.hotkey_bindings,
        "double_tap_locks_hold": settings.double_tap_locks_hold,
        "recording": {
            "warn_when_silent": recording.warn_when_silent,
            "preferred_devices": recording.preferred_devices.len(),
            "cues_enabled": recording.cues_enabled,
            "cue_volume": recording.cue_volume,
            "duck_other_audio": recording.duck_other_audio,
            "duck_level": recording.duck_level,
            "max_duration_seconds": recording.max_duration_seconds,
            "warn_before_cap_seconds": recording.warn_before_cap_seconds,
            "show_pill": recording.show_pill,
        },
        "history_retention_days": settings.history_retention_days,
        "paste_method_overrides": settings.paste_method_overrides.len(),
        "reliable_paste": settings.reliable_paste,
        "keep_out_of_clipboard_history": settings.keep_out_of_clipboard_history,
        "check_for_updates": settings.check_for_updates,
        "meetings": {
            "record_microphone": settings.meetings.record_microphone,
            "language": settings.meetings.language,
        },
        "agents": settings.agents,
        "coach": {
            "enabled": settings.coach.enabled,
            "model": settings.coach.model,
            "auto_summarize": settings.coach.auto_summarize,
        },
        "show_english": settings.show_english,
        "theme": settings.theme,
        "appearance": settings.appearance,
        "colourway": settings.colourways.of(&settings.theme),
    })
}
