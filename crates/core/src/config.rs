//! `config.json`: every setting under a dotted key, with a history of what changed when.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use serde_json::{Map, Value, json};

use crate::files::{ReadError, read_object, write_whole};
use crate::time::Stamp;
use crate::unpoisoned;

const HISTORY_FILE: &str = "config-history.jsonl";
const HISTORY_LINES: usize = 200;

static DEFAULTS: LazyLock<Map<String, Value>> = LazyLock::new(|| {
    let defaults = json!({
        "hotkey": {
            "bindings": [{"keys": "ctrl+alt+m", "mode": "toggle", "action": "dictate"}],
            "double_tap_locks_hold": true,
        },
        "output": {
            "mode": "direct_paste",
            "paste_method_overrides": {},
            "wait_for_slow_apps": true,
            "keep_out_of_clipboard_history": false,
        },
        "overlay": {"enabled": true, "position": {"x": 0.5, "y": 1.0}},
        "transcription": {
            "device": "auto",
            "language": "en",
            "beam_size": 5,
            "mode": "batch",
            "wake_after_idle_seconds": 60.0,
            "rest_after_idle_seconds": 600.0,
            "question_marks": true,
        },
        "audio": {
            "sample_rate": 16000,
            "warn_when_silent": true,
            "preferred_devices": [],
            "cues_enabled": true,
            "cue_volume": 0.6,
            "duck_other_audio": "off",
            "duck_level": 0.2,
        },
        "recording": {"max_duration_seconds": 600.0, "warn_before_cap_seconds": 30.0},
        "diagnostics": {
            "enabled": true,
            "capture_content": false,
            "capture_edits": false,
            "capture_profile": false,
            "retain_sessions": 50,
            "directory": "",
        },
        "history": {"retention_days": 0},
        "updates": {"check_automatically": true},
        "meetings": {"folder": "", "record_microphone": true, "language": "en"},
        "agents": {"enabled": false, "dictation_history": false},
        "coach": {
            "enabled": false,
            "model": crate::settings::DEFAULT_COACH_MODEL,
            "interval_seconds": 25,
            "max_cost_usd": 2.5,
            "auto_summarize": false,
        },
        "translation": {"show_english": false},
        "telemetry": {"enabled": false},
        "ui": {
            "theme": "default",
            "appearance": "system",
            "colourways": {"default": "ink", "glass": "ink", "material": "ink", "paper": "green"},
        },
    });
    match defaults {
        Value::Object(defaults) => defaults,
        _ => Map::new(),
    }
});

/// The settings as they are at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Data(pub Map<String, Value>);

pub struct Config {
    path: PathBuf,
    app_version: String,
    session: Mutex<String>,
    inner: Mutex<Inner>,
}

struct Inner {
    data: Data,
    /// Changed since it was last saved, or never saved at all.
    unsaved: bool,
}

impl Data {
    pub fn defaults() -> Self {
        Self(DEFAULTS.clone())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        let mut parts = key.split('.');
        let first = self.0.get(parts.next()?)?;
        parts.try_fold(first, |value, part| value.as_object()?.get(part))
    }

    pub fn set(&mut self, key: &str, value: impl Into<Value>) {
        let mut current = &mut self.0;
        let mut parts = key.split('.').peekable();
        while let Some(part) = parts.next() {
            if parts.peek().is_none() {
                current.insert(part.to_owned(), value.into());
                return;
            }
            let section = current.entry(part).or_insert_with(|| Value::Object(Map::new()));
            if !section.is_object() {
                *section = Value::Object(Map::new());
            }
            let Value::Object(section) = section else { return };
            current = section;
        }
    }

    pub fn remove(&mut self, section: &str, key: &str) -> Option<Value> {
        self.0.get_mut(section)?.as_object_mut()?.shift_remove(key)
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// On only where it says so.
    pub fn is_on(&self, key: &str) -> bool {
        self.get(key) == Some(&Value::Bool(true))
    }

    /// On unless it says otherwise.
    pub fn is_not_off(&self, key: &str) -> bool {
        self.get(key) != Some(&Value::Bool(false))
    }

    /// The number at `key` between `low` and `high`, or `default` where there is none.
    pub fn number(&self, key: &str, default: f64, low: f64, high: f64) -> f64 {
        self.get(key).and_then(Value::as_f64).map_or(default, |value| value.clamp(low, high))
    }

    /// `saved` laid over the defaults, except for values of another kind than belongs there: nothing could use those.
    pub fn over_defaults(saved: Map<String, Value>) -> Self {
        let mut data = DEFAULTS.clone();
        merge(&mut data, saved);
        Self(data)
    }
}

fn merge(base: &mut Map<String, Value>, over: Map<String, Value>) {
    for (key, value) in over {
        match (base.get_mut(&key), value) {
            (Some(Value::Object(section)), Value::Object(values)) => merge(section, values),
            (Some(default), value) if std::mem::discriminant(default) != std::mem::discriminant(&value) => {
                log::warn!("The setting {key:?} keeps its default, because it can't be {value}.");
            }
            (Some(place), value) => *place = value,
            (None, value) => {
                base.insert(key, value);
            }
        }
    }
}

impl Config {
    /// The settings in `path`, or the defaults where there is no such file.
    pub fn load(path: PathBuf, app_version: &str) -> Result<Self, ReadError> {
        let (data, unsaved) = match read_object(&path) {
            Ok(saved) => (Data::over_defaults(saved), false),
            Err(ReadError::Closed(error)) if error.kind() == io::ErrorKind::NotFound => (Data::defaults(), true),
            Err(error) => return Err(error),
        };
        Ok(Self {
            path,
            app_version: app_version.to_owned(),
            session: Mutex::default(),
            inner: Mutex::new(Inner { data, unsaved }),
        })
    }

    /// Name the run of Skryb that changes are noted under.
    pub fn set_session(&self, id: &str) {
        id.clone_into(&mut unpoisoned(&self.session));
    }

    pub fn app_version(&self) -> &str {
        &self.app_version
    }

    pub fn read<T>(&self, read: impl FnOnce(&Data) -> T) -> T {
        read(&unpoisoned(&self.inner).data)
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        self.read(|data| data.get(key).cloned())
    }

    /// Change the settings in memory. `save` puts them on disk.
    pub fn change<T>(&self, change: impl FnOnce(&mut Data) -> T) -> T {
        let mut inner = unpoisoned(&self.inner);
        inner.unsaved = true;
        change(&mut inner.data)
    }

    pub fn set(&self, key: &str, value: impl Into<Value>) {
        self.change(|data| data.set(key, value));
    }

    pub fn save(&self) -> io::Result<()> {
        let mut inner = unpoisoned(&self.inner);
        let before = self.on_disk(&inner.data);
        write_whole(&self.path, &serde_json::to_string_pretty(&inner.data.0)?)?;
        inner.unsaved = false;
        if let Err(error) = self.note_changes(&before, &inner.data.0) {
            log::warn!("Config history write failed: {error}");
        }
        Ok(())
    }

    /// Save only what changed in memory or was never on disk.
    pub fn save_if_changed(&self) -> io::Result<()> {
        if unpoisoned(&self.inner).unsaved { self.save() } else { Ok(()) }
    }

    fn on_disk(&self, now: &Data) -> Map<String, Value> {
        match read_object(&self.path) {
            Ok(saved) => saved,
            Err(ReadError::Closed(error)) if error.kind() == io::ErrorKind::NotFound => Map::new(),
            Err(error) => {
                log::warn!("Config history read failed: {error}");
                now.0.clone()
            }
        }
    }

    fn note_changes(&self, before: &Map<String, Value>, after: &Map<String, Value>) -> io::Result<()> {
        let changes = changes(before, after);
        if changes.is_empty() {
            return Ok(());
        }
        let line = json!({
            "at": Stamp::now().utc_iso(),
            "session": *unpoisoned(&self.session),
            "app_version": self.app_version,
            "changes": changes,
        });
        let path = self.path.with_file_name(HISTORY_FILE);
        File::options().append(true).create(true).open(&path)?.write_all(format!("{line}\r\n").as_bytes())?;
        keep_newest_lines(&path)
    }
}

fn keep_newest_lines(path: &Path) -> io::Result<()> {
    let content = fs::read(path)?;
    let lines: Vec<&[u8]> = content.split_inclusive(|byte| *byte == b'\n').collect();
    if lines.len() <= HISTORY_LINES {
        return Ok(());
    }
    fs::write(path, lines[lines.len() - HISTORY_LINES..].concat())
}

fn changes(before: &Map<String, Value>, after: &Map<String, Value>) -> Vec<Value> {
    let mut keys: BTreeMap<String, [Option<&Value>; 2]> = BTreeMap::new();
    for (side, settings) in [before, after].into_iter().enumerate() {
        flatten(settings, "", &mut |key, value| keys.entry(key).or_default()[side] = Some(value));
    }
    keys.into_iter()
        .filter(|(_, [from, to])| from != to)
        .map(|(key, [from, to])| json!({"key": key, "from": from, "to": to}))
        .collect()
}

fn flatten<'a>(settings: &'a Map<String, Value>, prefix: &str, found: &mut impl FnMut(String, &'a Value)) {
    for (key, value) in settings {
        let dotted = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
        match value {
            Value::Object(section) if !section.is_empty() => flatten(section, &dotted, found),
            _ => found(dotted, value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    fn loaded(folder: &Path, saved: &str) -> Config {
        fs::write(folder.join("config.json"), saved).unwrap();
        Config::load(folder.join("config.json"), "1.2.3").unwrap()
    }

    #[test]
    fn a_new_profile_has_every_default_and_no_model() {
        let folder = Scratch::new();
        let config = Config::load(folder.join("config.json"), "1").unwrap();
        assert_eq!(config.get("audio.cue_volume"), Some(json!(0.6)));
        assert_eq!(config.get("transcription.model_size"), None);
        assert_eq!(config.get("overlay.position"), Some(json!({"x": 0.5, "y": 1.0})));
        assert!(!folder.join("config.json").exists());
        config.save_if_changed().unwrap();
        assert!(folder.join("config.json").exists());
    }

    #[test]
    fn where_another_kind_belongs_only_that_setting_keeps_its_default() {
        let folder = Scratch::new();
        let config = loaded(
            &folder,
            r#"{"audio": {"cue_volume": true, "duck_level": 1, "cues_enabled": "yes", "preferred_devices": {}, "input_device": "Büro 🎙"},
                "output": "paste", "recording": {"max_duration_seconds": 90}, "later": {"thing": [1, 2.50]}}"#,
        );
        for (key, value) in [
            ("audio.cue_volume", json!(0.6)),
            ("audio.duck_level", json!(1)),
            ("audio.cues_enabled", json!(true)),
            ("audio.preferred_devices", json!([])),
            ("audio.input_device", json!("Büro 🎙")),
            ("output.mode", json!("direct_paste")),
            ("recording.max_duration_seconds", json!(90)),
            ("later.thing", json!([1, 2.5])),
        ] {
            assert_eq!(config.get(key), Some(value), "{key}");
        }
    }

    #[test]
    fn a_setting_can_be_saved_where_something_of_another_kind_was() {
        let folder = Scratch::new();
        let config = loaded(&folder, r#"{"licenses": "none"}"#);
        config.set("licenses.example.digest", "abc");
        config.save().unwrap();
        let again = Config::load(folder.join("config.json"), "1").unwrap();
        assert_eq!(again.get("licenses.example.digest"), Some(json!("abc")));
    }

    #[test]
    fn each_save_notes_what_changed_and_an_unchanged_one_notes_nothing() {
        let folder = Scratch::new();
        let config = loaded(&folder, "{}");
        config.set_session("0123abcd");
        config.save().unwrap();
        config.set("audio.cue_volume", 0.25);
        config.change(|data| data.remove("ui", "theme"));
        config.save().unwrap();
        config.save().unwrap();
        let history = fs::read_to_string(folder.join(HISTORY_FILE)).unwrap();
        let lines: Vec<Value> = history.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1]["session"], "0123abcd");
        assert_eq!(lines[1]["app_version"], "1.2.3");
        assert_eq!(
            lines[1]["changes"],
            json!([
                {"key": "audio.cue_volume", "from": 0.6, "to": 0.25},
                {"key": "ui.theme", "from": "default", "to": null},
            ])
        );
    }

    #[test]
    fn only_the_newest_two_hundred_changes_are_kept() {
        let folder = Scratch::new();
        fs::write(folder.join(HISTORY_FILE), "{\"old\": \"é\"}\r\n".repeat(HISTORY_LINES)).unwrap();
        let config = loaded(&folder, "{}");
        for days in 1..=3 {
            config.set("history.retention_days", days);
            config.save().unwrap();
        }
        let history = fs::read_to_string(folder.join(HISTORY_FILE)).unwrap();
        assert_eq!(history.lines().count(), HISTORY_LINES);
        assert_eq!(history.lines().filter(|line| line.contains("\"old\"")).count(), HISTORY_LINES - 3);
    }

    #[test]
    fn settings_are_saved_even_when_their_history_cannot_be() {
        let folder = Scratch::new();
        fs::create_dir(folder.join(HISTORY_FILE)).unwrap();
        let config = loaded(&folder, "{}");
        config.set("ui.theme", "paper");
        config.save().unwrap();
        assert!(fs::read_to_string(folder.join("config.json")).unwrap().contains("paper"));
    }

    #[test]
    fn a_damaged_file_is_not_taken_for_an_empty_one() {
        let folder = Scratch::new();
        for damaged in ["", "[1]", "{\"a\": ", "\u{0}\u{0}\u{0}\u{0}"] {
            fs::write(folder.join("config.json"), damaged).unwrap();
            let refused = Config::load(folder.join("config.json"), "1");
            assert!(matches!(refused, Err(ReadError::Damaged(_))), "{damaged:?}");
        }
    }
}
