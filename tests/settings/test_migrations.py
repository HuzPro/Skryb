import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.settings.migrations import (
    bring_up_to_date,
    migrate_hotkey_bindings,
    migrate_language,
    migrate_output_mode,
    migrate_paper_colourway,
    migrate_stale_batch_block,
)
from tests.fakes.config import FakeConfig


def test_settings_from_an_old_skryb_are_all_brought_up_to_date_in_one_go_and_the_rest_stays(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "transcription": {
            "model_size": "parakeet-tdt-0.6b-v3", "engine": "faster_whisper", "language": "auto", "device": "cuda",
        },
        "output": {"mode": "auto_paste"},
        "hotkey": {"combination": "ctrl+shift+alt+m", "mode": "push_to_talk"},
        "batch": {"cleanup": "none"},
        "ui": {"theme": "paper", "paper_colourway": "plum"},
        "audio": {"input_device": "USB Microphone (Røde NT-USB Mini)"},
        "future": {"setting": [1, 2]},
    }), encoding="utf-8")
    config = JsonConfigAdapter(path)
    config.load()

    bring_up_to_date(config)

    saved = JsonConfigAdapter(path)
    saved.load()
    assert saved.get_all() == config.get_all()
    assert {key: saved.get(key) for key in (
        "transcription.model_size", "transcription.engine", "transcription.language", "transcription.device",
        "output.mode", "hotkey.bindings", "hotkey.combination", "batch", "ui.colourways.paper", "ui.paper_colourway",
        "audio.input_device", "future.setting",
    )} == {
        "transcription.model_size": "parakeet-ultra", "transcription.engine": "auto",
        "transcription.language": "en", "transcription.device": "cuda",
        "output.mode": "paste_and_clipboard",
        "hotkey.bindings": [{"keys": "ctrl+shift+alt+m", "mode": "hold", "action": "dictate"}],
        "hotkey.combination": None, "batch": None, "ui.colourways.paper": "plum", "ui.paper_colourway": None,
        "audio.input_device": "USB Microphone (Røde NT-USB Mini)", "future.setting": [1, 2],
    }

    written = path.stat().st_mtime_ns
    bring_up_to_date(saved)
    assert path.stat().st_mtime_ns == written


class TestMigrateOutputMode:
    def test_should_rewrite_auto_paste_to_paste_and_clipboard(self):
        config = MagicMock()
        config.get.return_value = "auto_paste"

        migrate_output_mode(config)

        config.set.assert_called_once_with("output.mode", "paste_and_clipboard")
        config.save.assert_called_once()

    def test_should_leave_direct_paste_unchanged(self):
        config = MagicMock()
        config.get.return_value = "direct_paste"

        migrate_output_mode(config)

        config.set.assert_not_called()
        config.save.assert_not_called()

    def test_should_leave_clipboard_only_unchanged(self):
        config = MagicMock()
        config.get.return_value = "clipboard_only"

        migrate_output_mode(config)

        config.set.assert_not_called()
        config.save.assert_not_called()

    def test_should_leave_paste_and_clipboard_unchanged(self):
        config = MagicMock()
        config.get.return_value = "paste_and_clipboard"

        migrate_output_mode(config)

        config.set.assert_not_called()
        config.save.assert_not_called()


class TestMigrateLanguage:
    def test_should_rewrite_none_language_to_en(self):
        config = MagicMock()
        config.get.return_value = None

        migrate_language(config)

        config.set.assert_called_once_with("transcription.language", "en")
        config.save.assert_called_once()

    def test_should_rewrite_legacy_auto_language_to_en(self):
        config = MagicMock()
        config.get.return_value = "auto"

        migrate_language(config)

        config.set.assert_called_once_with("transcription.language", "en")
        config.save.assert_called_once()

    def test_should_leave_english_unchanged(self):
        config = MagicMock()
        config.get.return_value = "en"

        migrate_language(config)

        config.set.assert_not_called()
        config.save.assert_not_called()

    @pytest.mark.parametrize("language", ["ar", "hi", "fr", "zh", "vi"])
    def test_a_language_dictation_can_be_set_to_and_the_urdu_route_are_left_as_they_are(self, language: str) -> None:
        config = MagicMock()
        config.get.return_value = language

        migrate_language(config)

        config.set.assert_not_called()
        config.save.assert_not_called()

    @pytest.mark.parametrize("language", ["sv", "yue", "", "AR"])
    def test_a_language_that_always_dictated_english_is_saved_as_english(self, language: str) -> None:
        config = MagicMock()
        config.get.return_value = language

        migrate_language(config)

        config.set.assert_called_once_with("transcription.language", "en")
        config.save.assert_called_once()


class TestMigrateHotkeyBindings:
    @pytest.mark.parametrize(("mode", "migrated_mode"), [
        ("push_to_talk", "hold"), ("toggle", "toggle"), ("nonsense", "toggle"),
    ])
    def test_an_old_single_hotkey_becomes_one_dictation_shortcut_and_the_old_keys_go(
        self, tmp_path: Path, mode: str, migrated_mode: str,
    ):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({
            "hotkey": {"combination": "ctrl+shift+alt+m", "mode": mode},
            "output": {"mode": "direct_paste"},
        }), encoding="utf-8")
        config = JsonConfigAdapter(path)
        config.load()

        migrate_hotkey_bindings(config)

        saved = json.loads(path.read_text(encoding="utf-8"))["hotkey"]
        assert saved["bindings"] == [
            {"keys": "ctrl+shift+alt+m", "mode": migrated_mode, "action": "dictate"},
        ]
        assert "combination" not in saved and "mode" not in saved
        assert saved["double_tap_locks_hold"] is True

    def test_an_old_mode_without_a_combination_keeps_the_old_default_keys(
        self, tmp_path: Path,
    ):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"hotkey": {"mode": "push_to_talk"}}), encoding="utf-8")
        config = JsonConfigAdapter(path)
        config.load()

        migrate_hotkey_bindings(config)

        assert config.get("hotkey.bindings") == [
            {"keys": "ctrl+alt+m", "mode": "hold", "action": "dictate"},
        ]

    def test_saved_bindings_win_over_leftover_old_keys(self, tmp_path: Path):
        bindings = [
            {"keys": "mouse4", "mode": "hold", "action": "dictate"},
            {"keys": "f13", "mode": "press", "action": "paste_last"},
        ]
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"hotkey": {
            "bindings": bindings, "combination": "f12", "mode": "toggle",
        }}), encoding="utf-8")
        config = JsonConfigAdapter(path)
        config.load()

        migrate_hotkey_bindings(config)

        assert config.get("hotkey.bindings") == bindings
        assert config.get("hotkey.combination") is None

    def test_a_config_already_on_bindings_is_not_rewritten(self, tmp_path: Path):
        path = tmp_path / "config.json"
        config = JsonConfigAdapter(path)
        config.load()

        migrate_hotkey_bindings(config)

        assert not path.exists()


class TestMigratePaperColourway:
    def test_an_old_paper_colourway_is_saved_as_papers_colourway_and_the_old_key_goes(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"ui": {"theme": "paper", "paper_colourway": "graphite"}}), encoding="utf-8")
        config = JsonConfigAdapter(path)
        config.load()

        migrate_paper_colourway(config)

        saved = json.loads(path.read_text(encoding="utf-8"))["ui"]
        assert saved == {
            "theme": "paper",
            "appearance": "system",
            "colourways": {"default": "ink", "glass": "ink", "material": "ink", "paper": "graphite"},
        }

    def test_a_config_without_the_old_key_is_not_rewritten(self, tmp_path: Path):
        path = tmp_path / "config.json"
        config = JsonConfigAdapter(path)
        config.load()

        migrate_paper_colourway(config)

        assert not path.exists()


class TestMigrateStaleBatchBlock:
    def test_the_stale_batch_block_is_dropped_and_history_is_left_alone(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({
            "batch": {"cleanup": "none", "deadline_seconds": 2, "model_path": "C:/old.gguf"},
            "history": {"keep_days": 30},
            "hotkey": {"combination": "ctrl+shift+alt+m"},
        }), encoding="utf-8")
        config = JsonConfigAdapter(path)
        config.load()

        migrate_stale_batch_block(config)

        saved = json.loads(path.read_text(encoding="utf-8"))
        assert "batch" not in saved
        assert saved["history"]["keep_days"] == 30
        assert config.get("hotkey.combination") == "ctrl+shift+alt+m"

    def test_a_config_without_a_batch_block_is_not_rewritten(self):
        config = FakeConfig({"hotkey.combination": "f9"})

        migrate_stale_batch_block(config)

        assert config.save_count == 0
