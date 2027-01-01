//! What the settings window shows and saves, read from and written to the config.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::bindings::{self, Action, Binding, Mode};
use crate::config::Data;
use crate::fields::Fields;
use crate::models::DEFAULT_MODEL;
use crate::names::named;
use crate::paths::tidy;
use crate::words::{rounded, strip};

pub const THEMES: [&str; 4] = ["default", "glass", "material", "paper"];
pub const APPEARANCES: [&str; 3] = ["system", "light", "dark"];
pub const COLOURWAYS: [&str; 5] = ["green", "terracotta", "ink", "plum", "graphite"];
pub const DUCK_MODES: [&str; 3] = ["off", "lower", "mute"];
pub const PILL_POSITION: (f64, f64) = (0.5, 1.0);
const MEETING_LANGUAGES: [&str; 4] = ["en", "ur", "auto", "ar"];
/// The 15 languages dictation can be held to. Hindi is accepted from config files, not offered in the picker.
pub const LANGUAGES: [(&str, &str); 15] = [
    ("en", "English"),
    ("ar", "Arabic"),
    ("zh", "Chinese"),
    ("nl", "Dutch"),
    ("fr", "French"),
    ("de", "German"),
    ("el", "Greek"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("es", "Spanish"),
    ("vi", "Vietnamese"),
    ("hi", "Hindi"),
];
/// The 14 languages offered on the Model page.
pub const OFFERED_LANGUAGES: [(&str, &str); 14] = [
    ("en", "English"),
    ("ar", "Arabic"),
    ("zh", "Chinese"),
    ("nl", "Dutch"),
    ("fr", "French"),
    ("de", "German"),
    ("el", "Greek"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("es", "Spanish"),
    ("vi", "Vietnamese"),
];

const COACH_MODELS: [&str; 4] = ["claude-sonnet-5-6", "claude-opus-5-5", "claude-opus-5-6", "claude-fable-5-2"];
pub(crate) const DEFAULT_COACH_MODEL: &str = COACH_MODELS[1];
const REPLACED_COACH_MODEL: (&str, &str) = ("claude-sonnet-5-5", COACH_MODELS[0]);
const COACH_INTERVALS: (i64, i64) = (10, 120);

named! {
    pub enum OutputMode {
        DirectPaste = "direct_paste",
        PasteAndClipboard = "paste_and_clipboard",
        ClipboardOnly = "clipboard_only",
    }
}

named! {
    pub enum TranscriptionMode { Batch = "batch", Streaming = "streaming" }
}

named! {
    pub enum PasteMethod { CtrlV = "ctrl_v", CtrlShiftV = "ctrl_shift_v", ShiftInsert = "shift_insert", Type = "type" }
}

impl OutputMode {
    /// A saved mode, an old or unknown one brought to what it is now.
    pub fn from_saved(saved: Option<&str>) -> Self {
        match saved {
            Some("auto_paste") => Self::PasteAndClipboard,
            other => other.and_then(Self::from_name).unwrap_or(Self::DirectPaste),
        }
    }
}

/// Every setting the window carries, in the shape it carries them.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Settings {
    pub model_size: String,
    pub language: String,
    pub device: String,
    pub engine: String,
    pub output_mode: OutputMode,
    pub transcription_mode: TranscriptionMode,
    pub question_marks: bool,
    pub capture_content: bool,
    pub capture_edits: bool,
    pub capture_profile: bool,
    /// Empty for the one Windows uses.
    pub input_device: String,
    pub boost_quiet_speech: bool,
    pub hotkey_bindings: Vec<Binding>,
    pub double_tap_locks_hold: bool,
    pub recording: Recording,
    /// 0 keeps history forever.
    pub history_retention_days: i64,
    /// Program and how to paste into it, by program.
    pub paste_method_overrides: Vec<(String, PasteMethod)>,
    pub reliable_paste: bool,
    pub keep_out_of_clipboard_history: bool,
    pub check_for_updates: bool,
    pub meetings: Meetings,
    pub agents: Agents,
    pub coach: Coach,
    pub show_english: bool,
    pub telemetry: bool,
    pub theme: String,
    pub appearance: String,
    pub colourways: Colourways,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Recording {
    pub warn_when_silent: bool,
    /// Full microphone names, most wanted first.
    pub preferred_devices: Vec<String>,
    pub cues_enabled: bool,
    pub cue_volume: f64,
    pub duck_other_audio: String,
    /// The share of its volume another app keeps while it is lowered.
    pub duck_level: f64,
    pub max_duration_seconds: f64,
    pub warn_before_cap_seconds: f64,
    pub show_pill: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Meetings {
    pub folder: String,
    pub record_microphone: bool,
    pub language: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Agents {
    pub enabled: bool,
    pub dictation_history: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Coach {
    pub enabled: bool,
    pub model: String,
    pub interval_seconds: i64,
    pub max_cost_usd: f64,
    pub auto_summarize: bool,
}

/// Each theme's own accent colour.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Colourways {
    pub default: String,
    pub glass: String,
    pub material: String,
    pub paper: String,
}

/// Which groups of settings differ between two versions of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Changes {
    pub engine_reload_required: bool,
    pub hotkey_changed: bool,
    pub output_changed: bool,
    pub mode_changed: bool,
    pub diagnostics_changed: bool,
    pub history_retention_changed: bool,
}

impl Changes {
    pub fn between(before: &Settings, after: &Settings) -> Self {
        let mode_changed = before.transcription_mode != after.transcription_mode;
        let model_changed = before.model_size != after.model_size;
        Self {
            engine_reload_required: model_changed
                || mode_changed
                || before.device != after.device
                || before.engine != after.engine
                || before.question_marks != after.question_marks,
            hotkey_changed: before.hotkey_bindings != after.hotkey_bindings
                || before.double_tap_locks_hold != after.double_tap_locks_hold,
            output_changed: before.output_mode != after.output_mode || mode_changed || model_changed,
            mode_changed,
            diagnostics_changed: before.capture_content != after.capture_content
                || before.capture_edits != after.capture_edits,
            history_retention_changed: before.history_retention_days != after.history_retention_days,
        }
    }
}

impl Recording {
    pub fn from_config(data: &Data) -> Self {
        Self {
            warn_when_silent: data.is_not_off("audio.warn_when_silent"),
            preferred_devices: distinct(
                data.get("audio.preferred_devices")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .filter(|name| !strip(name).is_empty()),
            ),
            cues_enabled: data.is_not_off("audio.cues_enabled"),
            cue_volume: data.number("audio.cue_volume", 0.6, 0.0, 1.0),
            duck_other_audio: chosen(data.text("audio.duck_other_audio"), &DUCK_MODES, "off").to_owned(),
            duck_level: data.number("audio.duck_level", 0.2, 0.0, 1.0),
            max_duration_seconds: data.number("recording.max_duration_seconds", 600.0, 1.0, f64::MAX),
            warn_before_cap_seconds: data.number("recording.warn_before_cap_seconds", 30.0, 0.0, f64::MAX),
            show_pill: data.is_not_off("overlay.enabled"),
        }
    }

    fn save_to(&self, data: &mut Data) {
        data.set("audio.warn_when_silent", self.warn_when_silent);
        data.set("audio.preferred_devices", self.preferred_devices.clone());
        data.set("audio.cues_enabled", self.cues_enabled);
        data.set("audio.cue_volume", self.cue_volume);
        data.set("audio.duck_other_audio", self.duck_other_audio.as_str());
        data.set("audio.duck_level", self.duck_level);
        data.set("recording.max_duration_seconds", self.max_duration_seconds);
        data.set("recording.warn_before_cap_seconds", self.warn_before_cap_seconds);
        data.set("overlay.enabled", self.show_pill);
    }
}

impl Colourways {
    pub fn from_config(data: &Data) -> Self {
        let of =
            |theme: &str, own: &str| chosen(data.text(&format!("ui.colourways.{theme}")), &COLOURWAYS, own).to_owned();
        Self {
            default: of("default", "ink"),
            glass: of("glass", "ink"),
            material: of("material", "ink"),
            paper: of("paper", "green"),
        }
    }

    pub fn of(&self, theme: &str) -> &str {
        match theme {
            "glass" => &self.glass,
            "material" => &self.material,
            "paper" => &self.paper,
            _ => &self.default,
        }
    }
}

impl Coach {
    fn from_config(data: &Data) -> Self {
        let model = data.text("coach.model").unwrap_or_default();
        let model = if model == REPLACED_COACH_MODEL.0 { REPLACED_COACH_MODEL.1 } else { model };
        let (shortest, longest) = COACH_INTERVALS;
        let cost = data.get("coach.max_cost_usd").and_then(Value::as_f64).filter(|cost| *cost >= 0.0);
        Self {
            enabled: data.is_on("coach.enabled"),
            model: chosen(Some(model), &COACH_MODELS, DEFAULT_COACH_MODEL).to_owned(),
            interval_seconds: data.number("coach.interval_seconds", 25.0, shortest as f64, longest as f64) as i64,
            max_cost_usd: cost.map_or(2.5, |cost| rounded(cost, 4)),
            auto_summarize: data.is_on("coach.auto_summarize"),
        }
    }
}

impl Settings {
    pub fn from_config(data: &Data) -> Self {
        let text = |key: &str, default: &str| data.text(key).unwrap_or(default).to_owned();
        let folder = strip(data.text("meetings.folder").unwrap_or_default());
        let folder = if folder.is_empty() { default_meetings_folder() } else { tidy(Path::new(folder)) };
        Self {
            model_size: text("transcription.model_size", DEFAULT_MODEL),
            language: text("transcription.language", "en"),
            device: text("transcription.device", "auto"),
            engine: text("transcription.engine", "auto"),
            output_mode: OutputMode::from_saved(data.text("output.mode")),
            transcription_mode: data
                .text("transcription.mode")
                .and_then(TranscriptionMode::from_name)
                .unwrap_or(TranscriptionMode::Batch),
            question_marks: data.is_not_off("transcription.question_marks"),
            capture_content: saves_dictations(data),
            capture_edits: data.is_on("diagnostics.capture_edits"),
            capture_profile: data.is_on("diagnostics.capture_profile"),
            input_device: text("audio.input_device", ""),
            boost_quiet_speech: data.is_not_off("audio.boost_quiet_speech"),
            hotkey_bindings: bindings::from_config(data),
            double_tap_locks_hold: data.is_not_off("hotkey.double_tap_locks_hold"),
            recording: Recording::from_config(data),
            history_retention_days: retention_days(data),
            paste_method_overrides: paste_method_overrides(data),
            reliable_paste: waits_for_slow_apps(data),
            keep_out_of_clipboard_history: data.is_on("output.keep_out_of_clipboard_history"),
            check_for_updates: data.is_not_off("updates.check_automatically"),
            meetings: Meetings {
                folder: folder.to_string_lossy().into_owned(),
                record_microphone: data.is_not_off("meetings.record_microphone"),
                language: chosen(data.text("meetings.language"), &MEETING_LANGUAGES, "en").to_owned(),
            },
            agents: Agents {
                enabled: data.is_on("agents.enabled"),
                dictation_history: data.is_on("agents.dictation_history"),
            },
            coach: Coach::from_config(data),
            show_english: data.is_on("translation.show_english"),
            telemetry: data.is_on("telemetry.enabled"),
            theme: chosen(data.text("ui.theme"), &THEMES, "default").to_owned(),
            appearance: chosen(data.text("ui.appearance"), &APPEARANCES, "system").to_owned(),
            colourways: Colourways::from_config(data),
        }
    }

    pub fn save_to(&self, data: &mut Data) {
        data.set("diagnostics.capture_content", self.capture_content);
        data.set("diagnostics.capture_edits", self.capture_edits);
        data.set("diagnostics.capture_profile", self.capture_profile);
        if self.capture_content {
            data.set("diagnostics.enabled", true);
        }
        data.set("transcription.model_size", self.model_size.as_str());
        data.set("transcription.language", self.language.as_str());
        data.set("transcription.device", self.device.as_str());
        data.set("transcription.engine", self.engine.as_str());
        data.set("hotkey.bindings", json!(self.hotkey_bindings));
        data.set("hotkey.double_tap_locks_hold", self.double_tap_locks_hold);
        data.set("output.mode", self.output_mode.name());
        data.set("output.wait_for_slow_apps", self.reliable_paste);
        data.set("output.keep_out_of_clipboard_history", self.keep_out_of_clipboard_history);
        data.set("audio.input_device", self.input_device.as_str());
        data.set("audio.boost_quiet_speech", self.boost_quiet_speech);
        self.recording.save_to(data);
        data.set("transcription.mode", self.transcription_mode.name());
        data.set("transcription.question_marks", self.question_marks);
        data.set("history.retention_days", self.history_retention_days);
        data.set("updates.check_automatically", self.check_for_updates);
        data.set("meetings.folder", strip(&self.meetings.folder));
        data.set("meetings.record_microphone", self.meetings.record_microphone);
        data.set("meetings.language", self.meetings.language.as_str());
        data.set("agents.enabled", self.agents.enabled);
        data.set("agents.dictation_history", self.agents.dictation_history);
        data.set("coach.enabled", self.coach.enabled);
        data.set("coach.model", self.coach.model.as_str());
        data.set("coach.interval_seconds", self.coach.interval_seconds);
        data.set("coach.max_cost_usd", self.coach.max_cost_usd);
        data.set("coach.auto_summarize", self.coach.auto_summarize);
        data.set("translation.show_english", self.show_english);
        data.set("telemetry.enabled", self.telemetry);
        data.set("ui.theme", self.theme.as_str());
        data.set("ui.appearance", self.appearance.as_str());
        data.set("ui.colourways", json!(self.colourways));
        // A program's name holds a dot, so the map is set whole.
        let overrides: Map<String, Value> =
            self.paste_method_overrides.iter().map(|(program, method)| (program.clone(), json!(method))).collect();
        data.set("output.paste_method_overrides", overrides);
    }

    /// The settings the window sent, or which part of them can't be read.
    pub(crate) fn from_window(document: &Value, saved: &Self) -> Result<Self, String> {
        let settings = Fields::new(document, "settings")?;
        let recording = settings.section("recording")?;
        let meetings = settings.section("meetings")?;
        let agents = settings.section("agents")?;
        let coach = settings.has("coach").then(|| settings.section("coach")).transpose()?;
        let colourways = settings.section("colourways")?;
        let folder = strip(meetings.text("folder")?);
        if folder.is_empty() {
            return Err("settings.meetings.folder cannot be blank.".into());
        }
        let history_retention_days = settings.whole("history_retention_days")?;
        if history_retention_days < 0 {
            return Err("settings.history_retention_days cannot be negative.".into());
        }
        let text = |key: &str| settings.text(key).map(str::to_owned);
        let colourway = |theme: &str| colourways.one_of(theme, &COLOURWAYS).map(str::to_owned);
        Ok(Self {
            model_size: text("model_size")?,
            language: text("language")?,
            device: text("device")?,
            engine: text("engine")?,
            output_mode: OutputMode::from_saved(Some(settings.one_of("output_mode", OutputMode::NAMES)?)),
            transcription_mode: match settings.one_of("transcription_mode", TranscriptionMode::NAMES)? {
                "streaming" => TranscriptionMode::Streaming,
                _ => TranscriptionMode::Batch,
            },
            question_marks: settings.flag("question_marks")?,
            capture_content: settings.flag("capture_content")?,
            capture_edits: settings.flag("capture_edits")?,
            capture_profile: if settings.has("capture_profile") {
                settings.flag("capture_profile")?
            } else {
                saved.capture_profile
            },
            input_device: text("input_device")?,
            boost_quiet_speech: settings.flag("boost_quiet_speech")?,
            hotkey_bindings: bindings_from_window(settings.items("hotkey_bindings")?)?,
            double_tap_locks_hold: settings.flag("double_tap_locks_hold")?,
            recording: Recording {
                warn_when_silent: recording.flag("warn_when_silent")?,
                preferred_devices: distinct(
                    recording.texts("preferred_devices")?.into_iter().map(strip).filter(|name| !name.is_empty()),
                ),
                cues_enabled: recording.flag("cues_enabled")?,
                cue_volume: recording.number("cue_volume")?.clamp(0.0, 1.0),
                duck_other_audio: recording.one_of("duck_other_audio", &DUCK_MODES)?.to_owned(),
                duck_level: recording.number("duck_level")?.clamp(0.0, 1.0),
                max_duration_seconds: recording.number("max_duration_seconds")?.max(1.0),
                warn_before_cap_seconds: recording.number("warn_before_cap_seconds")?.max(0.0),
                show_pill: recording.flag("show_pill")?,
            },
            history_retention_days,
            paste_method_overrides: overrides_from_window(settings.items("paste_method_overrides")?)?,
            reliable_paste: settings.flag("reliable_paste")?,
            keep_out_of_clipboard_history: settings.flag("keep_out_of_clipboard_history")?,
            check_for_updates: settings.flag("check_for_updates")?,
            meetings: Meetings {
                folder: folder.to_owned(),
                record_microphone: meetings.flag("record_microphone")?,
                language: meetings.one_of("language", &MEETING_LANGUAGES)?.to_owned(),
            },
            agents: Agents { enabled: agents.flag("enabled")?, dictation_history: agents.flag("dictation_history")? },
            coach: match coach {
                Some(coach) => Coach {
                    enabled: coach.flag("enabled")?,
                    model: coach.one_of("model", &COACH_MODELS)?.to_owned(),
                    interval_seconds: coach.whole("interval_seconds")?.clamp(COACH_INTERVALS.0, COACH_INTERVALS.1),
                    max_cost_usd: rounded(coach.number("max_cost_usd")?.max(0.0), 4),
                    auto_summarize: coach.flag("auto_summarize")?,
                },
                None => saved.coach.clone(),
            },
            show_english: settings.flag("show_english")?,
            telemetry: settings.flag("telemetry")?,
            theme: settings.one_of("theme", &THEMES)?.to_owned(),
            appearance: settings.one_of("appearance", &APPEARANCES)?.to_owned(),
            colourways: Colourways {
                default: colourway("default")?,
                glass: colourway("glass")?,
                material: colourway("material")?,
                paper: colourway("paper")?,
            },
        })
    }
}

/// The shortcuts sent, leaving out any with no keys: that turns it off.
pub(crate) fn bindings_from_window(rows: &[Value]) -> Result<Vec<Binding>, String> {
    let mut bindings = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let fields = Fields::new(row, format!("hotkey_bindings[{index}]"))?;
        let keys = strip(fields.text("keys")?);
        let action = Action::from_name(fields.one_of("action", Action::NAMES)?);
        let mode = fields.one_of("mode", Mode::NAMES)?;
        if let Some(action) = action.filter(|_| !keys.is_empty()) {
            let keys: Vec<String> = keys.split('+').map(|part| strip(part).to_lowercase()).collect();
            bindings.push(Binding::new(keys.join("+"), mode, action));
        }
    }
    Ok(bindings)
}

fn overrides_from_window(rows: &[Value]) -> Result<Vec<(String, PasteMethod)>, String> {
    let mut overrides = std::collections::BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        let pair = match row.as_array().map(Vec::as_slice) {
            Some([Value::String(program), Value::String(method)]) => {
                PasteMethod::from_name(method).map(|method| (program_name(program), method))
            }
            _ => None,
        };
        let (program, method) = pair
            .ok_or_else(|| format!("paste_method_overrides[{index}] must be [process, method] with a known method."))?;
        if !program.is_empty() {
            overrides.insert(program, method);
        }
    }
    Ok(overrides.into_iter().collect())
}

pub fn paste_method_overrides(data: &Data) -> Vec<(String, PasteMethod)> {
    let saved = data.get("output.paste_method_overrides").and_then(Value::as_object);
    let overrides: std::collections::BTreeMap<_, _> = saved
        .into_iter()
        .flatten()
        .filter_map(|(program, method)| Some((program_name(program), PasteMethod::from_name(method.as_str()?)?)))
        .filter(|(program, _)| !program.is_empty())
        .collect();
    overrides.into_iter().collect()
}

/// `"Mintty"` and `" mintty.EXE "` both become `"mintty.exe"`.
pub fn program_name(name: &str) -> String {
    let mut program = strip(name).to_lowercase();
    if !program.is_empty() && !program.ends_with(".exe") {
        program.push_str(".exe");
    }
    program
}

/// Whether paste waits for the target app to read the clipboard instead of using a fixed delay.
pub fn waits_for_slow_apps(data: &Data) -> bool {
    data.is_not_off("output.wait_for_slow_apps")
}

/// Whether what is said is kept: its text and its sound.
pub fn saves_dictations(data: &Data) -> bool {
    data.is_on("diagnostics.enabled") && data.is_on("diagnostics.capture_content")
}

/// Days to keep history for; 0, and anything unreadable, keeps it forever.
pub fn retention_days(data: &Data) -> i64 {
    data.get("history.retention_days").and_then(Value::as_i64).unwrap_or(0).max(0)
}

pub fn pill_position(data: &Data) -> (f64, f64) {
    (
        data.number("overlay.position.x", PILL_POSITION.0, 0.0, 1.0),
        data.number("overlay.position.y", PILL_POSITION.1, 0.0, 1.0),
    )
}

/// `D:\Meetings` on a PC with a D: drive, else `Skryb Meetings` in Documents.
fn default_meetings_folder() -> PathBuf {
    if Path::new("D:/").exists() {
        return PathBuf::from(r"D:\Meetings");
    }
    std::env::home_dir().unwrap_or_default().join("Documents").join("Skryb Meetings")
}

fn chosen<'a>(saved: Option<&'a str>, choices: &[&str], default: &'a str) -> &'a str {
    saved.filter(|value| choices.contains(value)).unwrap_or(default)
}

fn distinct<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut kept: Vec<String> = Vec::new();
    for name in names {
        if !kept.iter().any(|known| known == name) {
            kept.push(name.to_owned());
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved() -> Settings {
        Settings::from_config(&Data::defaults())
    }

    #[test]
    fn settings_come_back_as_they_were_saved() {
        let mut settings = saved();
        settings.model_size = "qwen3-asr-1.7b".into();
        settings.language = "ar".into();
        settings.input_device = "Mikrofon – Büro 🎙".into();
        settings.hotkey_bindings = vec![
            Binding::new("mouse4", "hold", Action::Dictate),
            Binding::new("ctrl+shift+v", "press", Action::PasteLast),
        ];
        settings.recording.preferred_devices = vec!["Desk Mic 300".into(), "Headset".into()];
        settings.recording.show_pill = false;
        settings.paste_method_overrides = vec![("mintty.exe".into(), PasteMethod::ShiftInsert)];
        settings.capture_content = true;
        settings.history_retention_days = 90;
        settings.colourways.glass = "plum".into();
        settings.meetings.folder = r"E:\Gespräche".into();
        let mut data = Data::defaults();
        data.set("diagnostics.enabled", false);
        settings.save_to(&mut data);
        assert_eq!(Settings::from_config(&data), settings);
        let sent = serde_json::to_value(&settings).unwrap();
        assert_eq!(Settings::from_window(&sent, &saved()), Ok(settings));
    }

    #[test]
    fn values_this_version_does_not_know_read_back_as_the_default() {
        let mut data = Data::defaults();
        for (key, value) in [
            ("ui.theme", json!("neon")),
            ("ui.appearance", json!(7)),
            ("ui.colourways", json!({"default": "mauve", "glass": "plum"})),
            ("output.mode", json!("auto_paste")),
            ("transcription.mode", json!("telepathy")),
            ("history.retention_days", json!(-3)),
            ("audio.cue_volume", json!(7)),
            ("audio.preferred_devices", json!(["Headset", " ", 4, "Headset", "Desk Mic"])),
            ("output.paste_method_overrides", json!({"PuTTY": "shift_insert", "x": "telepathy", " ": "type"})),
            ("coach.model", json!("claude-sonnet-5-5")),
            ("coach.interval_seconds", json!(3.9)),
            ("coach.max_cost_usd", json!(-1)),
        ] {
            data.set(key, value);
        }
        let settings = Settings::from_config(&data);
        assert_eq!(settings.theme, "default");
        assert_eq!(settings.appearance, "system");
        assert_eq!((settings.colourways.of("default"), settings.colourways.of("glass")), ("ink", "plum"));
        assert_eq!(settings.colourways.of("paper"), "green");
        assert_eq!(settings.output_mode, OutputMode::PasteAndClipboard);
        assert_eq!(settings.transcription_mode, TranscriptionMode::Batch);
        assert_eq!(settings.history_retention_days, 0);
        assert_eq!(settings.recording.cue_volume, 1.0);
        assert_eq!(settings.recording.preferred_devices, ["Headset", "Desk Mic"]);
        assert_eq!(settings.paste_method_overrides, [("putty.exe".to_owned(), PasteMethod::ShiftInsert)]);
        assert_eq!(settings.coach.model, "claude-sonnet-5-6");
        assert_eq!((settings.coach.interval_seconds, settings.coach.max_cost_usd), (10, 2.5));
    }

    #[test]
    fn what_the_window_sends_is_refused_naming_the_field() {
        let good = serde_json::to_value(saved()).unwrap();
        for (path, value, named) in [
            ("/language", json!(5), "settings.language must be text."),
            ("/question_marks", json!("yes"), "settings.question_marks must be true or false."),
            ("/recording/cue_volume", json!(true), "settings.recording.cue_volume must be a number."),
            (
                "/recording/preferred_devices",
                json!(["a", 1]),
                "settings.recording.preferred_devices must be a list of text.",
            ),
            (
                "/recording/duck_other_audio",
                json!("quiet"),
                "settings.recording.duck_other_audio must be one of off, lower, mute.",
            ),
            ("/history_retention_days", json!(7.5), "settings.history_retention_days must be a whole number."),
            ("/history_retention_days", json!(-1), "settings.history_retention_days cannot be negative."),
            ("/meetings/folder", json!("  "), "settings.meetings.folder cannot be blank."),
            ("/meetings", json!([]), "settings.meetings must be an object."),
            ("/hotkey_bindings/0/mode", json!("sing"), "hotkey_bindings[0].mode must be one of toggle, hold, press."),
            (
                "/paste_method_overrides",
                json!([["a", "b"]]),
                "paste_method_overrides[0] must be [process, method] with a known method.",
            ),
            (
                "/colourways/glass",
                json!("mauve"),
                "settings.colourways.glass must be one of green, terracotta, ink, plum, graphite.",
            ),
        ] {
            let mut sent = good.clone();
            *sent.pointer_mut(path).unwrap() = value;
            assert_eq!(Settings::from_window(&sent, &saved()), Err(named.to_owned()));
        }
        let mut sent = good.clone();
        sent.as_object_mut().unwrap().remove("capture_edits");
        assert_eq!(Settings::from_window(&sent, &saved()), Err("settings.capture_edits is missing.".into()));
        assert_eq!(Settings::from_window(&json!(null), &saved()), Err("settings must be an object.".into()));
    }

    #[test]
    fn what_the_window_sends_is_tidied_before_it_is_saved() {
        let mut sent = serde_json::to_value(saved()).unwrap();
        sent["hotkey_bindings"] = json!([
            {"keys": " Ctrl + ALT+M ", "mode": "toggle", "action": "dictate"},
            {"keys": "  ", "mode": "press", "action": "copy_last"},
        ]);
        sent["recording"]["cue_volume"] = json!(4);
        sent["recording"]["max_duration_seconds"] = json!(0);
        sent["paste_method_overrides"] =
            json!([["Zed", "type"], ["CODE.exe", "ctrl_v"], ["zed.exe", "ctrl_v"], ["", "type"]]);
        sent.as_object_mut().unwrap().remove("coach");
        let settings = Settings::from_window(&sent, &saved()).unwrap();
        assert_eq!(settings.hotkey_bindings, [Binding::new("ctrl+alt+m", "toggle", Action::Dictate)]);
        assert_eq!((settings.recording.cue_volume, settings.recording.max_duration_seconds), (1.0, 1.0));
        assert_eq!(
            settings.paste_method_overrides,
            [("code.exe".to_owned(), PasteMethod::CtrlV), ("zed.exe".to_owned(), PasteMethod::CtrlV)]
        );
        assert_eq!(settings.coach, saved().coach);
    }

    #[test]
    fn each_change_says_what_has_to_start_again() {
        let before = saved();
        let changed = |change: fn(&mut Settings)| {
            let mut after = before.clone();
            change(&mut after);
            Changes::between(&before, &after)
        };
        assert_eq!(changed(|_| ()), Changes::default());
        assert_eq!(changed(|s| s.theme = "paper".into()), Changes::default());
        assert_eq!(
            changed(|s| s.model_size = "jais-asr".into()),
            Changes { engine_reload_required: true, output_changed: true, ..Changes::default() }
        );
        assert_eq!(
            changed(|s| s.double_tap_locks_hold = false),
            Changes { hotkey_changed: true, ..Changes::default() }
        );
        assert_eq!(
            changed(|s| s.question_marks = false),
            Changes { engine_reload_required: true, ..Changes::default() }
        );
        assert_eq!(changed(|s| s.capture_edits = true), Changes { diagnostics_changed: true, ..Changes::default() });
    }
}
