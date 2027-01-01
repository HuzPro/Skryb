//! What an older Skryb saved, rewritten to what this one reads: at the start, and in settings that are imported.

use serde_json::{Map, Value};

use crate::bindings;
use crate::config::Data;
use crate::models::{DEFAULT_MODEL, Engine, EngineDescriptor, SMALLEST_MODEL};
use crate::settings::{COLOURWAYS, LANGUAGES, OutputMode};

/// Bring `data` up to date. `best_left` names the model for somebody whose own is gone without a clear successor.
pub fn bring_up_to_date(data: &mut Data, best_left: impl FnOnce(&Data) -> String) {
    replace_removed_model(data, best_left);
    forget_unknown_engine(data, Engine::from_name);
    let mode = OutputMode::from_saved(data.text("output.mode")).name();
    if data.text("output.mode") != Some(mode) {
        log::info!("Migrating output mode to '{mode}'.");
        data.set("output.mode", mode);
    }
    let language = data.text("transcription.language");
    if !LANGUAGES.iter().any(|(known, _)| Some(*known) == language) {
        log::info!("Migrating transcription language {language:?} to 'en'.");
        data.set("transcription.language", "en");
    }
    if data.0.shift_remove("batch").is_some() {
        log::info!("Removing the stale 'batch' settings block.");
    }
    if data.remove("output", "reliable_paste").is_some() {
        log::info!("Removing the superseded 'output.reliable_paste' key.");
    }
    if bindings::fold_single_hotkey(data) {
        log::info!("Migrated the hotkey to shortcut bindings.");
    }
    fold_paper_colourway(data);
}

/// Go back to automatic when the engine picked isn't one `known` finds.
pub(crate) fn forget_unknown_engine(data: &mut Data, known: impl Fn(&str) -> Option<Engine>) {
    let engine = data.text("transcription.engine");
    if engine.is_none_or(|engine| engine != "auto" && known(engine).is_none()) {
        log::info!("Switching from engine {engine:?}, which Skryb doesn't have, to 'auto'.");
        data.set("transcription.engine", "auto");
    }
}

/// Go back to automatic when the engine picked under "Runs on" isn't among `here`, such as the PyTorch of an older Skryb.
/// With `may_get_openvino` that one stays picked, as an NPU gets it once it is needed.
pub(crate) fn forget_missing_engine(data: &mut Data, here: &[EngineDescriptor], may_get_openvino: bool) {
    let is_here = |engine: Engine| here.iter().any(|one| one.id == engine && one.available);
    forget_unknown_engine(data, |name| {
        Engine::from_name(name).filter(|&engine| is_here(engine) || engine.is_openvino() && may_get_openvino)
    });
}

fn replace_removed_model(data: &mut Data, best_left: impl FnOnce(&Data) -> String) {
    let Some(current) = data.text("transcription.model_size") else { return };
    let streams = data.text("transcription.mode") == Some("streaming");
    let replacement = match current {
        "crisperwhisper-2.0-turbo" | "crisperwhisper-2.0-large" => best_left(data),
        "tiny"
        | "base"
        | "small"
        | "medium"
        | "large-v3"
        | "large-v3-turbo"
        | "granite-speech-4.1-2b"
        | "granite-speech-5.0-470m-turboctc"
        | "ark-asr-3b"
        | "parakeet-tdt-0.6b-v2"
        | "parakeet-tdt-0.6b-v3" => DEFAULT_MODEL.to_owned(),
        "nemotron-streaming-compare" => "nemotron-speech-streaming-en-0.6b".to_owned(),
        "underdog-bark-3.0" | "underdog-bark-3.0-plus" | "underdog-bark-3.0-clean" | "underdog-bark-3.0-pro" => {
            // Writing while you talk needs a model that can; the small one only takes whole clips.
            if streams { DEFAULT_MODEL } else { SMALLEST_MODEL }.to_owned()
        }
        "phonon-2" => SMALLEST_MODEL.to_owned(),
        _ => return,
    };
    log::warn!("Model '{current}' has been removed; switching to '{replacement}'.");
    data.set("transcription.model_size", replacement);
    // An engine pinned for the removed model may not run its replacement.
    data.set("transcription.engine", "auto");
}

fn fold_paper_colourway(data: &mut Data) {
    let Some(paper) = data.remove("ui", "paper_colourway") else { return };
    log::info!("Moved Paper's colourway into the colourways of every theme.");
    if !data.get("ui.colourways").is_some_and(Value::is_object) {
        data.set("ui.colourways", Map::new());
    }
    if paper.as_str().is_some_and(|paper| COLOURWAYS.contains(&paper)) {
        data.set("ui.colourways.paper", paper);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn migrated(saved: Value) -> Data {
        let Value::Object(saved) = saved else { panic!("an object") };
        let mut data = Data::over_defaults(saved);
        bring_up_to_date(&mut data, |_| "the best one left".into());
        data
    }

    #[test]
    fn settings_from_an_old_skryb_are_all_brought_up_to_date_in_one_go_and_the_rest_stays() {
        let data = migrated(json!({
            "hotkey": {"combination": "ctrl+shift+space", "mode": "push_to_talk"},
            "output": {"mode": "auto_paste"},
            "transcription": {"model_size": "large-v3", "engine": "faster_whisper", "language": "auto"},
            "batch": {"size": 8},
            "ui": {"paper_colourway": "plum"},
            "history": {"retention_days": 30},
        }));
        assert_eq!(
            data.get("hotkey"),
            Some(&json!({
                "bindings": [{"keys": "ctrl+shift+space", "mode": "hold", "action": "dictate"}],
                "double_tap_locks_hold": true,
            }))
        );
        assert_eq!(data.text("output.mode"), Some("paste_and_clipboard"));
        assert_eq!(data.text("transcription.model_size"), Some(DEFAULT_MODEL));
        assert_eq!(data.text("transcription.engine"), Some("auto"));
        assert_eq!(data.text("transcription.language"), Some("en"));
        assert_eq!(data.get("batch"), None);
        assert_eq!(data.get("ui.paper_colourway"), None);
        assert_eq!(data.text("ui.colourways.paper"), Some("plum"));
        assert_eq!(data.text("ui.colourways.glass"), Some("ink"));
        assert_eq!(data.get("history.retention_days"), Some(&json!(30)));
        let mut again = data.clone();
        bring_up_to_date(&mut again, |_| unreachable!());
        assert_eq!(again, data);
    }

    #[test]
    fn an_engine_that_is_not_here_gives_way_to_automatic_unless_openvino_may_yet_come() {
        let here =
            |engine: Engine| EngineDescriptor { available: engine == Engine::CpuParakeet, ..engine.descriptor() };
        let here = [Engine::CpuParakeet, Engine::NanoParakeet, Engine::OpenvinoParakeet].map(here);
        for (picked, may_get_openvino, kept) in [
            ("cpu_parakeet", false, "cpu_parakeet"),
            ("nano_parakeet", true, "auto"),
            ("qwen3_asr", true, "auto"),
            ("openvino_parakeet", false, "auto"),
            ("openvino_parakeet", true, "openvino_parakeet"),
            ("auto", false, "auto"),
        ] {
            let mut data = migrated(json!({"transcription": {"engine": picked}}));
            forget_missing_engine(&mut data, &here, may_get_openvino);
            assert_eq!(
                data.text("transcription.engine"),
                Some(kept),
                "{picked}, OpenVINO may come: {may_get_openvino}"
            );
        }
    }

    #[test]
    fn a_removed_model_gives_way_to_its_successor() {
        for (model, mode, successor) in [
            ("crisperwhisper-2.0-turbo", "batch", "the best one left"),
            ("underdog-bark-3.0-plus", "batch", SMALLEST_MODEL),
            ("underdog-bark-3.0-plus", "streaming", DEFAULT_MODEL),
            ("phonon-2", "streaming", SMALLEST_MODEL),
            ("qwen3-asr-1.7b", "batch", "qwen3-asr-1.7b"),
        ] {
            let data = migrated(json!({"transcription": {"model_size": model, "mode": mode}}));
            assert_eq!(data.text("transcription.model_size"), Some(successor), "{model}");
        }
    }

    #[test]
    fn saved_shortcuts_win_over_leftover_old_keys_and_an_old_mode_alone_keeps_the_old_keys() {
        let rows = json!([{"keys": "f9", "mode": "toggle", "action": "dictate"}]);
        let data = migrated(json!({"hotkey": {"combination": "ctrl+q", "bindings": rows}}));
        assert_eq!(data.get("hotkey.bindings"), Some(&rows));
        assert_eq!(data.get("hotkey.combination"), None);
        let data = migrated(json!({"hotkey": {"mode": "push_to_talk"}}));
        assert_eq!(data.text("hotkey.mode"), None);
        assert_eq!(
            data.get("hotkey.bindings"),
            Some(&json!([{"keys": "ctrl+alt+m", "mode": "hold", "action": "dictate"}]))
        );
    }

    #[test]
    fn all_fifteen_languages_are_kept_and_unknown_ones_become_english() {
        for (saved, kept) in [
            ("en", "en"),
            ("ar", "ar"),
            ("zh", "zh"),
            ("nl", "nl"),
            ("fr", "fr"),
            ("de", "de"),
            ("el", "el"),
            ("it", "it"),
            ("ja", "ja"),
            ("ko", "ko"),
            ("pl", "pl"),
            ("pt", "pt"),
            ("es", "es"),
            ("vi", "vi"),
            ("hi", "hi"),
            ("auto", "en"),
            ("ur", "en"),
            ("sv", "en"),
        ] {
            let data = migrated(json!({"transcription": {"language": saved}}));
            assert_eq!(data.text("transcription.language"), Some(kept), "{saved}");
        }
    }

    #[test]
    fn legacy_reliable_paste_false_migrates_to_wait_for_slow_apps_true_unless_explicitly_off() {
        let from_old_default = migrated(json!({"output": {"reliable_paste": false}}));
        assert_eq!(from_old_default.get("output.reliable_paste"), None);
        assert!(crate::settings::waits_for_slow_apps(&from_old_default));

        let explicit_off = migrated(json!({"output": {"reliable_paste": false, "wait_for_slow_apps": false}}));
        assert_eq!(explicit_off.get("output.reliable_paste"), None);
        assert!(!crate::settings::waits_for_slow_apps(&explicit_off));
    }
}
