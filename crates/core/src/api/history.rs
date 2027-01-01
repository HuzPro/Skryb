//! The History page and Home.

use std::sync::Arc;

use serde::Serialize;
use serde_json::json;

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api, path_in};
use crate::audio;
use crate::history::{Entry, ExportError};
use crate::words::in_words;

#[derive(Serialize)]
struct Shown<'a> {
    id: String,
    at: String,
    text: &'a str,
    audio_seconds: f64,
    status: &'static str,
    error: Option<&'a str>,
    has_audio: bool,
    typed: &'a str,
}

impl<'a> Shown<'a> {
    fn new(entry: &'a Entry, has_audio: bool) -> Self {
        Self {
            id: entry.id(),
            at: entry.at.local().iso(),
            text: &entry.text,
            audio_seconds: entry.audio_seconds,
            status: entry.status.name(),
            error: entry.error.as_deref(),
            has_audio,
            typed: &entry.typed,
        }
    }
}

fn number(request: &Request, key: &str) -> Result<Option<usize>, Refusal> {
    let Some(text) = request.query(key) else { return Ok(None) };
    if !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Refusal::new(400, format!("{key} must be a whole number.")));
    }
    Ok(Some(text.parse().unwrap_or(usize::MAX)))
}

fn no_sound() -> Refusal {
    Refusal::new(404, "The sound wasn't saved for this dictation.")
}

impl Api {
    pub(super) fn refuse_history_in_setup(&self) -> Result<(), Refusal> {
        if self.is_first_run() {
            return Err(Refusal::new(404, "You can open History once setup is done."));
        }
        Ok(())
    }

    pub(super) fn list_history(&self, request: &Request) -> Answer {
        let offset = number(request, "offset")?;
        let limit = number(request, "limit")?.unwrap_or(usize::MAX);
        let entries = self.core.history.matching(request.query("query").unwrap_or_default());
        let page = entries.iter().skip(offset.unwrap_or(0)).take(limit);
        // A list that is scrolled through doesn't look for each file: the window asks again for the one it opens.
        let has_audio =
            |entry: &Entry| if offset.is_some() { entry.has_audio_path() } else { self.recording(entry).is_some() };
        Reply::json(&page.map(|entry| Shown::new(entry, has_audio(entry))).collect::<Vec<_>>())
    }

    pub(super) fn history_entry(&self, id: &str) -> Answer {
        let entry = self.entry(id)?;
        Reply::json(&Shown::new(&entry, self.recording(&entry).is_some()))
    }

    pub(super) fn delete_history_entry(&self, id: &str) -> Answer {
        let entry = self.entry(id)?;
        self.host.stop_playing();
        self.core.history.delete(&entry);
        self.history_changed();
        Reply::done()
    }

    pub(super) fn delete_all_history(&self) -> Answer {
        self.host.stop_playing();
        let (history, hub) = (Arc::clone(&self.core.history), Arc::clone(&self.hub));
        std::thread::Builder::new().name("history-delete-all".into()).spawn(move || {
            let (deleted, all_ok) = history.delete_all_checked();
            log::info!("Deleted {deleted} history entries.");
            if all_ok {
                hub.publish("history", &json!({"event": "deleted_all"}));
            } else {
                hub.publish(
                    "history",
                    &json!({"event": "changed", "error": "Something may be using the files. Try again in a moment."}),
                );
            }
        })?;
        Reply::accepted()
    }

    pub(super) fn play(&self, id: &str) -> Answer {
        let recording = self.recording(&self.entry(id)?).ok_or_else(no_sound)?;
        let played = audio::load(&recording)
            .map_err(|error| error.to_string())
            .and_then(|(samples, rate)| self.host.play(samples, rate));
        played.map_err(|error| {
            let what = "Couldn't play the recording. Check that your speakers or headphones are connected.";
            Refusal::new(500, what).with_detail(error)
        })?;
        Reply::done()
    }

    pub(super) fn retry(&self, id: &str, request: &Request) -> Answer {
        let entry = self.entry(id)?;
        let recording = self.recording(&entry).ok_or_else(no_sound)?;
        let language = request
            .body
            .as_object()
            .and_then(|obj| obj.get("language"))
            .and_then(serde_json::Value::as_str)
            .filter(|lang| !lang.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| self.core.settings().language);
        let (hub, id) = (Arc::clone(&self.hub), entry.id());
        let done = move |heard: Result<String, String>| match heard {
            Ok(text) => hub.publish("history", &json!({"event": "retry_done", "id": id, "text": text})),
            Err(error) => hub.publish("history", &json!({"event": "retry_failed", "id": id, "error": error})),
        };
        self.host.transcribe_in_language(recording, &language, Box::new(done));
        Reply::accepted()
    }

    pub(super) fn export_recording(&self, id: &str, request: &Request) -> Answer {
        let entry = self.entry(id)?;
        let destination = path_in(request)?;
        self.core.history.export_audio(&entry, &destination).map_err(|error| {
            let why = match &error {
                ExportError::NotOurs => "The recording isn't in the history folder.".to_owned(),
                ExportError::Io(error) => in_words(error),
            };
            Refusal::new(400, format!("Couldn't save the recording. {why}"))
        })?;
        Reply::done()
    }

    pub(super) fn export_history(&self, request: &Request) -> Answer {
        let destination = path_in(request)?;
        let rows = self.core.history.export_csv(request.query("query").unwrap_or_default(), &destination);
        let rows =
            rows.map_err(|error| Refusal::new(400, format!("Couldn't export your history. {}", in_words(&error))))?;
        Reply::json(&json!({"rows": rows}))
    }

    fn entry(&self, id: &str) -> Result<Entry, Refusal> {
        let gone = || Refusal::new(404, "That dictation isn't in your history any more.");
        self.core.history.find(id).ok_or_else(gone)
    }

    /// The file with its sound, if that is still there.
    fn recording(&self, entry: &Entry) -> Option<std::path::PathBuf> {
        entry.audio_path(self.core.history.root()).filter(|path| path.is_file())
    }
}
