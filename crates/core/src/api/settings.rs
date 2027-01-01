//! The settings pages: settings, models, microphones, shortcuts and words.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use serde_json::{Map, Value, json};

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api, path_in, read};
use crate::bindings::{self, Binding};
use crate::config::Data;
use crate::dictionary::{Dictionary, Rule};
use crate::fields::Fields;
use crate::files::{ReadError, read_object, with_windows_lines};
use crate::host::{Cue, Dictate, MicrophoneRefused};
use crate::migrations;
use crate::models::{
    HardwareProfile, MODELS, Model, has_files_on_disk, label, model_supports_batch, model_supports_streaming,
};
use crate::paths::tidy;
use crate::people::{People, joined, terms_from_json};
use crate::settings::{Changes, PILL_POSITION, Settings, TranscriptionMode, bindings_from_window};
use crate::unpoisoned;
use crate::words::in_words;

const ONLY_THE_WORDS: Changes = Changes {
    engine_reload_required: false,
    hotkey_changed: false,
    output_changed: true,
    mode_changed: false,
    diagnostics_changed: false,
    history_retention_changed: false,
};
const WINDOWS_PAGES: [&str; 2] = ["privacy-microphone", "sound"];
const PYTORCH_NOT_NEEDED: &str = "Your graphics card works without it now, so nothing was downloaded.";

impl Api {
    pub(super) fn put_settings(&self, request: &Request) -> Answer {
        let settings = Settings::from_window(&request.body, &self.core.settings())
            .map_err(|error| Refusal::new(400, "Skryb couldn't read those settings.").with_detail(error))?;
        let (changes, is_loading) = self.save(&settings)?;
        Reply::json(&json!({"changes": changes, "engine_reload_started": is_loading}))
    }

    /// Save `settings` and put them into effect. Returns what changed, and whether a model loads for it.
    pub(super) fn save(&self, settings: &Settings) -> Result<(Changes, bool), Refusal> {
        check(&settings.hotkey_bindings)?;
        let folder = self.core.paths.models();
        if self.is_first_run()
            && !self.offered_in_setup().iter().any(|model| self.host.is_model_installed(model, &folder))
        {
            return Err(Refusal::new(400, "Download a model first."));
        }
        let model = Model::find(&settings.model_size);
        if !model.is_some_and(|model| self.host.is_model_installed(model, &folder)) {
            let model = label(&settings.model_size);
            return Err(Refusal::new(400, format!("{model} isn't downloaded yet. Download it first.")));
        }
        self.refuse_until_licensed(&settings.model_size)?;
        self.refuse_while_busy()?;
        let before = self.core.settings();
        self.core.config.change(|data| settings.save_to(data));
        self.core.config.save()?;
        self.repaint_icon_if_changed(&before);
        if Self::look_or_pill_changed(&before, settings) {
            self.host.look_changed();
        }
        let changes = Changes::between(&before, settings);
        let is_loading = self.put_into_effect(changes);
        self.publish_settings();
        Ok((changes, is_loading))
    }

    pub(super) fn refuse_until_licensed(&self, model_name: &str) -> Result<(), Refusal> {
        if !self.core.licenses.requires_acceptance(model_name) {
            return Ok(());
        }
        let Some(terms) = self.core.licenses.terms_for_model(model_name) else {
            return Ok(());
        };
        Err(Refusal::new(
            409,
            format!(
                "You need to accept the licence for {} before you can use it. Nothing was changed.",
                label(model_name)
            ),
        )
        .with_extra("license", json!(terms)))
    }

    pub(super) fn accept_license(&self, request: &Request) -> Answer {
        let license_id = read(request, "Say which licence to accept.", |body| body.text("id").map(str::to_owned))?;
        if !self.core.licenses.is_known_license(&license_id) || !self.core.licenses.accept_license_id(&license_id)? {
            return Err(Refusal::new(404, "No model uses that licence."));
        }
        Reply::done()
    }

    fn refuse_while_busy(&self) -> Result<(), Refusal> {
        use crate::state::AppState::{Recording, Transcribing};
        if matches!(self.core.state.state(), Recording | Transcribing) {
            return Err(Refusal::new(409, "Skryb is busy recording or writing. Try again when it's done."));
        }
        if unpoisoned(&self.waiting).is_some() || self.host.is_engine_swapping() {
            return Err(Refusal::new(409, "A model is still loading. Try again when it's done."));
        }
        Ok(())
    }

    /// Returns whether a model loads for it. During setup none does: it is loaded once that is done.
    fn put_into_effect(&self, changes: Changes) -> bool {
        let is_loading = changes.engine_reload_required && !self.is_first_run();
        if is_loading {
            *unpoisoned(&self.waiting) = Some(changes);
            self.host.load_model();
        } else {
            self.now_in_effect(changes);
        }
        is_loading
    }

    /// Settings whose model didn't load never get here, so nothing is downloaded for those either.
    pub(super) fn now_in_effect(&self, changes: Changes) {
        self.host.settings_saved(changes);
        if self.core.settings().show_english {
            self.host.install_translation();
        }
    }

    fn repaint_icon_if_changed(&self, before: &Settings) {
        let now = self.core.settings();
        if now.colourways.of(&now.theme) != before.colourways.of(&before.theme) {
            self.host.repaint_icon();
        }
    }

    fn look_or_pill_changed(before: &Settings, after: &Settings) -> bool {
        before.theme != after.theme
            || before.appearance != after.appearance
            || before.colourways != after.colourways
            || before.recording.show_pill != after.recording.show_pill
    }

    /// Every setting, with the words and the names, which have files of their own.
    pub(super) fn export_settings(&self, request: &Request) -> Answer {
        let path = path_in(request)?;
        let exported = || {
            let mut document = self.core.config.read(|data| data.0.clone());
            document.insert("dictionary".into(), self.core.dictionary.to_edit()?.to_json());
            document.insert("people".into(), json!(self.core.people.to_edit()?.terms));
            std::fs::write(&path, with_windows_lines(&format!("{:#}\n", Value::Object(document))))
        };
        exported()
            .map_err(|error| Refusal::new(400, format!("Couldn't export your settings. {}", in_words(&error))))?;
        Reply::done()
    }

    pub(super) fn import_settings(&self, request: &Request) -> Answer {
        let path = path_in(request)?;
        self.refuse_while_busy()?;
        let before = self.core.settings();
        let before_pos = (self.core.config.get("overlay.position.x"), self.core.config.get("overlay.position.y"));
        self.import(&path).map_err(|error| Refusal::new(400, format!("Couldn't import those settings. {error}")))?;
        self.repaint_icon_if_changed(&before);
        let after = self.core.settings();
        let after_pos = (self.core.config.get("overlay.position.x"), self.core.config.get("overlay.position.y"));
        if Self::look_or_pill_changed(&before, &after) || before_pos != after_pos {
            self.host.look_changed();
        }
        // The words and names in the file work from the next dictation on.
        self.put_into_effect(Changes { output_changed: true, ..Changes::between(&before, &after) });
        self.publish_settings();
        Reply::done()
    }

    /// Take over a file's settings, words and names. Words that only this PC has stay, as does where a copy with a home of
    /// its own keeps its history. Nothing is saved when a part of the file can't be used.
    fn import(&self, path: &Path) -> Result<(), String> {
        let mut imported = read_object(path).map_err(|error| match error {
            ReadError::Closed(error) => in_words(&error),
            ReadError::Damaged(_) => "That isn't a file with Skryb's settings, or it's damaged.".to_owned(),
        })?;
        let unreadable = || "The words or names in it can't be read.".to_owned();
        let words = match imported.shift_remove("dictionary") {
            None | Some(Value::Null) => None,
            Some(Value::Object(words)) => Some(words),
            Some(_) => return Err(unreadable()),
        };
        let names = match imported.shift_remove("people") {
            None | Some(Value::Null) => None,
            Some(Value::Array(names)) => Some(names),
            Some(_) => return Err(unreadable()),
        };
        let words = words
            .map(|words| {
                let works = |pattern: &str, replacement: &str| self.pattern_works(pattern, replacement);
                Dictionary::from_whole(words.get("options"), words.get("rules"), "type", works)
            })
            .transpose()?;
        let names = names.map(|names| terms_from_json(&names)).transpose()?;
        if let Some(words) = words {
            let saved = self.core.dictionary.update(|here| words.with_missing_rules(here));
            saved.map_err(|error| in_words(&error))?;
        }
        if let Some(names) = names {
            let with_both = |here: People| {
                let both = joined(names, here.terms.clone());
                Some(here.with_terms(both))
            };
            self.core.people.update(with_both).map_err(|error| in_words(&error))?;
        }
        self.core.config.change(|data| {
            let in_use = data.text("transcription.model_size").unwrap_or_default().to_owned();
            let history = data.text("diagnostics.directory").unwrap_or_default().to_owned();
            *data = Data::over_defaults(imported);
            if self.core.paths.is_own_home() {
                data.set("diagnostics.directory", history);
            }
            migrations::bring_up_to_date(data, |_| in_use);
        });
        self.core.forget_missing_engine(&self.host.engine_descriptors(), self.host.hardware_profile().as_ref());
        self.core.config.save().map_err(|error| in_words(&error))
    }

    pub(super) fn reset_pill_position(&self) -> Answer {
        self.core.config.change(|data| {
            data.set("overlay.position.x", PILL_POSITION.0);
            data.set("overlay.position.y", PILL_POSITION.1);
        });
        // A pill that can't remember its place still works.
        if let Err(error) = self.core.config.save() {
            log::warn!("Saving the pill position failed: {error}");
        }
        self.host.look_changed();
        Reply::done()
    }

    pub(super) fn open_logs(&self) -> Answer {
        self.host.open_folder(self.core.history.root());
        Reply::done()
    }

    pub(super) fn set_logs_folder(&self, request: &Request) -> Answer {
        let folder = tidy(&path_in(request)?);
        if !folder.is_absolute() || !folder.is_dir() {
            return Err(Refusal::new(400, format!("{} isn't a folder on this PC.", folder.display())));
        }
        self.core.config.set("diagnostics.directory", folder.to_string_lossy());
        let saved = self.core.config.save();
        saved.map_err(|error| Refusal::new(400, format!("Couldn't change the folder. {}", in_words(&error))))?;
        Reply::done()
    }

    // -- words --

    pub(super) fn dictionary(&self) -> Answer {
        let people = self.core.people.to_edit()?;
        let dictionary = self.core.dictionary.to_edit()?;
        let fired = self.core.rule_counts.of(&dictionary.rules);
        let rules = dictionary.rules.iter().zip(fired).map(|(rule, fired)| {
            let mut row = rule.json("kind");
            row.insert("fired".into(), fired.into());
            row
        });
        Reply::json(&json!({
            "options": dictionary.options,
            "rules": rules.collect::<Vec<Map<_, _>>>(),
            "people": people.terms,
            "suggestions": people.suggestions,
        }))
    }

    pub(super) fn put_dictionary(&self, request: &Request) -> Answer {
        let works = |pattern: &str, replacement: &str| self.pattern_works(pattern, replacement);
        let sent = Fields::new(&request.body, "dictionary").and_then(|document| {
            let dictionary = Dictionary::from_window(&document, works)?;
            Ok((dictionary, terms_from_json(document.items("people")?)?))
        });
        let (dictionary, terms) =
            sent.map_err(|error| Refusal::new(400, "Skryb couldn't read that dictionary.").with_detail(error))?;
        self.core.dictionary.save(&dictionary)?;
        self.core.people.update(|people| Some(people.with_terms(terms)))?;
        self.now_in_effect(ONLY_THE_WORDS);
        Reply::done()
    }

    /// One that is saved already stays, whatever comes of it: nobody loses a rule by saving another.
    fn pattern_works(&self, pattern: &str, replacement: &str) -> bool {
        let is_this = |rule: &Rule| matches!(rule, Rule::Regex { pattern: saved, replacement: with, .. } if saved == pattern && with == replacement);
        self.host.pattern_works(pattern, replacement) || self.core.dictionary.load().rules.iter().any(is_this)
    }

    pub(super) fn settle(&self, change: impl FnOnce(People) -> Option<People>) -> Answer {
        if self.core.people.update(change)?.is_none() {
            return Err(Refusal::new(404, "That suggestion is gone."));
        }
        self.now_in_effect(ONLY_THE_WORDS);
        Reply::done()
    }

    // -- models and what runs them --

    pub(super) fn models(&self) -> Answer {
        let descriptors = self.host.engine_descriptors();
        let hardware = self.host.hardware_profile();
        let folder = self.core.paths.models();
        let current = self.core.settings();
        let active_model = self.active_dictation_model();
        let meeting_catalog = self.meeting_models_for(
            &current.meetings.language,
            &active_model,
            hardware.as_ref(),
            &descriptors,
            &folder,
        );
        let runs_well = |model: &Model| {
            !model.candidates_with(hardware.as_ref(), &descriptors).first().is_some_and(|c| c.last_resort)
        };
        let only_if_here = |model: &Model| model.only_if_here || !runs_well(model);
        let is_visible = |model: &Model, hidden: bool| {
            self.host.is_model_installed(model, &folder)
                || !hidden
                || !self.download_shown(model.name).is_null()
                || has_files_on_disk(&folder, model)
        };
        let is_setup = self.is_first_run();
        let models: Vec<&'static Model> = if is_setup {
            let mut list: Vec<&'static Model> =
                self.offered_in_setup().into_iter().filter(|m| is_visible(m, only_if_here(m))).collect();
            // Setup lists this computer's selected default first.
            list.sort_by_key(|model| model.name != current.model_size);
            list
        } else {
            let is_offered = |model: &&Model, mode| model.is_offered_with(mode, hardware.as_ref(), &descriptors);
            // Models that only write while you talk come last.
            let batch = MODELS.iter().filter(|model| is_offered(model, TranscriptionMode::Batch));
            let others = MODELS.iter().filter(|model| {
                is_offered(model, TranscriptionMode::Streaming) && !is_offered(model, TranscriptionMode::Batch)
            });
            batch.chain(others).filter(|model| is_visible(model, only_if_here(model))).collect()
        };
        let shown = models.into_iter().map(|model| {
            let well = runs_well(model);
            let hidden = only_if_here(model);
            let extra_mb = (self.host.comes_along_bytes(model) / 1_000_000) as u32;
            let installed = self.host.is_model_installed(model, &folder);
            let mut row = json!({
                "name": model.name,
                "label": model.label,
                "display_size": crate::models::display_size(model.size_mb.saturating_add(extra_mb)),
                "description": model.description,
                "installed": installed,
                "supports_batch": model_supports_batch(model, &descriptors),
                "supports_streaming": model_supports_streaming(model, &descriptors),
                "license_id": self.core.licenses.license_id_for(model.name),
                "tier": model.tier,
                "needs": if well { model.needs } else { None },
                "languages": model.languages,
                "only_if_here": hidden,
                "needed_for_meetings": meeting_catalog.needs(model.name),
                "download": self.download_shown(model.name),
            });
            if is_setup {
                let (is_recommended, blocked) = self.fit(model);
                (row["recommended"], row["blocked"]) = (is_recommended.into(), blocked);
            }
            row
        });
        Reply::json(&shown.collect::<Vec<_>>())
    }

    pub(super) fn engines(&self, request: &Request) -> Answer {
        let Some(name) = request.query("model") else {
            return Err(Refusal::new(400, "Say which model to list engines for."));
        };
        let hardware = self.host.hardware_profile();
        let descriptors = self.host.engine_descriptors();
        let candidates =
            Model::find(name).map(|model| model.candidates_with(hardware.as_ref(), &descriptors)).unwrap_or_default();
        Reply::json(&json!({"candidates": candidates, "hardware": self.hardware(), "pytorch": null}))
    }

    pub(super) fn pytorch_refused(&self) -> Answer {
        Err(Refusal::new(409, PYTORCH_NOT_NEEDED))
    }

    pub(super) fn hardware(&self) -> Value {
        shown_hardware(self.host.hardware_profile().as_ref(), self.host.streaming_supported())
    }

    pub(super) fn probe_hardware(&self) -> Answer {
        // Requests made while one is running share it.
        if !self.is_probing.swap(true, Ordering::AcqRel) {
            let (hub, host, is_probing) =
                (Arc::clone(&self.hub), Arc::downgrade(&self.host), Arc::clone(&self.is_probing));
            self.host.probe_hardware(Box::new(move || {
                is_probing.store(false, Ordering::Release);
                let (profile, streaming) =
                    host.upgrade().map_or((None, false), |host| (host.hardware_profile(), host.streaming_supported()));
                hub.publish("hardware", &shown_hardware(profile.as_ref(), streaming));
            }));
        }
        Reply::accepted()
    }

    // -- microphones, sounds and shortcuts --

    pub(super) fn microphones(&self, request: &Request) -> Answer {
        let connected = self.host.microphones(request.query("rescan") == Some("1"));
        let chosen = self.core.settings().input_device;
        // One that is unplugged stays listed, so that a save that doesn't touch the picker doesn't forget it.
        let is_missing = !chosen.is_empty() && connected.iter().all(|microphone| microphone.name != chosen);
        let mut shown: Vec<Value> = connected
            .into_iter()
            .map(|microphone| {
                json!({
                    "name": microphone.name,
                    "label": microphone.label,
                    "connected": true,
                    "is_default": microphone.is_default,
                    "bluetooth": microphone.is_bluetooth,
                })
            })
            .collect();
        if is_missing {
            shown.push(json!({
                "name": chosen, "label": chosen, "connected": false, "is_default": false, "bluetooth": false,
            }));
        }
        Reply::json(&shown)
    }

    pub(super) fn set_meter(&self, request: &Request) -> Answer {
        let (device, is_on) = read(request, "Say which microphone and whether to listen.", |body| {
            Ok((body.text("device")?.to_owned(), body.flag("on")?))
        })?;
        if is_on {
            self.host.start_meter(&device, self.meter())?;
        } else {
            self.host.stop_meter();
        }
        Reply::done()
    }

    pub(super) fn open_windows_settings(&self, request: &Request) -> Answer {
        let which = "Say which page of Windows' settings to open.";
        let page = read(request, which, |body| body.one_of("page", &WINDOWS_PAGES))?;
        self.host.open_windows_settings(&format!("ms-settings:{page}"));
        Reply::done()
    }

    pub(super) fn preview_cue(&self, request: &Request) -> Answer {
        let (cue, volume) = read(request, "Say which sound to play, start or stop, and how loud.", |body| {
            let cue = if body.one_of("cue", &["start", "stop"])? == "start" { Cue::Start } else { Cue::Stop };
            let volume = body.number("volume")?;
            if !(0.0..=1.0).contains(&volume) {
                return Err("body.volume must be between 0 and 1.".into());
            }
            Ok((cue, volume))
        })?;
        self.host.preview_cue(cue, volume);
        Reply::done()
    }

    pub(super) fn set_capture(&self, request: &Request) -> Answer {
        if read(request, "Say whether to record a shortcut.", |body| body.flag("on"))? {
            self.capture.start().map_err(|error| {
                log::error!("Could not start recording a shortcut: {error}");
                Refusal::new(500, "Couldn't record a shortcut. Try again.").with_detail(error)
            })?;
        } else {
            self.capture.stop();
        }
        Reply::done()
    }

    pub(super) fn check_shortcuts(&self, request: &Request) -> Answer {
        let bindings = read(request, "Skryb couldn't read those shortcuts.", |body| {
            bindings_from_window(body.items("bindings")?)
        })?;
        check(&bindings)?;
        Reply::json(&json!({"ok": true}))
    }

    pub(super) fn dictate(&self, action: &str) -> Answer {
        if self.is_first_run() {
            return Err(Refusal::new(404, "Skryb can't do that with a dictation."));
        }
        self.host.dictate(match action {
            "toggle" => Dictate::Toggle,
            "start" => Dictate::Start,
            "stop" => Dictate::Stop,
            "cancel" => Dictate::Cancel,
            _ => return Err(Refusal::new(404, "Skryb can't do that with a dictation.")),
        });
        Reply::done()
    }
}

impl From<MicrophoneRefused> for Refusal {
    fn from(refused: MicrophoneRefused) -> Self {
        Self { settings: refused.settings, ..Self::new(400, refused.message) }
    }
}

fn check(shortcuts: &[Binding]) -> Result<(), Refusal> {
    bindings::check(shortcuts).map_err(|error| Refusal::new(400, error))
}

fn shown_hardware(hardware: Option<&HardwareProfile>, streaming_supported: bool) -> Value {
    json!({
        "probe_pending": hardware.is_none(),
        "streaming_supported": streaming_supported,
        "kind": hardware.map_or("", |hardware| hardware.kind.name()),
        "device_name": hardware.map_or("", |hardware| hardware.device_name.as_str()),
    })
}
