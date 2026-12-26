"""The UI contract, end to end over loopback HTTP, against real services on fakes."""

import importlib.util
import json
import logging
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dataclasses import dataclass, replace

import pytest

from tests.fakes.installs import without_openvino
from tests.fakes.hardware import FakeHardwareDetector
from tests.fakes.locked_files import lock
from tests.ui.rig import GATED, GATED_LICENCE, NEMOTRON, PARAKEET, QWEN, Rig, add_gated_model
from skryb.core.events import (
    DownloadProgressEvent, DownloadStateChangedEvent, EngineLoadCompletedEvent, EngineLoadFailedEvent, EngineLoadStartedEvent,
)
from skryb.core.release_update import UpdateStatus
from skryb.transcription import engine_factory
from skryb.core.state_machine import AppState
from skryb.output.output_mode import OutputMode
from skryb.recording.pill import DEFAULT_PILL_POSITION
from skryb.settings.settings_draft import SettingsDraft
from skryb.transcription.engine_types import HardwareProfile
from skryb.people.terms import suggest
from skryb.ui.api_server import ApiError
from skryb.ui.shapes import draft_from_json

NANO = "cohere-transcribe-2.0-nano"
_SETTINGS_KEYS = {
    "model_size", "language", "device", "engine", "output_mode", "transcription_mode",
    "question_marks", "capture_content", "input_device", "boost_quiet_speech",
    "hotkey_bindings", "double_tap_locks_hold", "recording",
    "history_retention_days", "paste_method_overrides", "check_for_updates", "meetings", "theme", "appearance",
    "colourways", "show_english", "telemetry", "capture_edits", "capture_profile", "agents", "coach",
    "reliable_paste", "keep_out_of_clipboard_history",
}
_RECORDING_KEYS = {
    "warn_when_silent", "preferred_devices", "cues_enabled", "cue_volume",
    "duck_other_audio", "duck_level", "max_duration_seconds", "warn_before_cap_seconds", "show_pill",
}
_CHANGE_KEYS = {
    "engine_reload_required", "hotkey_changed", "output_changed", "mode_changed",
    "diagnostics_changed",
    "history_retention_changed",
}


def _settings(rig: Rig) -> dict[str, Any]:
    status, settings = rig.call("GET", "/api/settings")
    assert status == 200
    return settings


# -- transport ------------------------------------------------------------------


def test_a_request_without_the_apps_token_is_refused(rig: Rig) -> None:
    assert rig.call("GET", "/api/app", token="")[0] == 401
    assert rig.call("GET", "/api/settings", token="not-" + rig.server.token)[0] == 401
    assert rig.call("PUT", "/api/settings", {"model_size": "x"}, token="")[0] == 401
    with pytest.raises(urllib.error.HTTPError) as refused:
        rig.events(token="wrong")
    with refused.value:
        assert refused.value.code == 401
    assert rig.call("GET", "/api/app")[0] == 200


def test_a_refused_request_is_answered_only_once_all_of_it_has_been_sent_so_the_answer_arrives(rig: Rig) -> None:
    with socket.create_connection(("127.0.0.1", rig.server.port), timeout=0.3) as shell:
        shell.sendall(b"PUT /api/settings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 22\r\n\r\n" + b'{"language"')
        with pytest.raises(TimeoutError):
            shell.recv(1)
        shell.settimeout(10)
        shell.sendall(b': "German"}')
        assert shell.recv(12) == b"HTTP/1.1 401"


def test_the_token_never_reaches_the_session_log(rig: Rig, app_caplog) -> None:
    app_caplog.set_level(logging.DEBUG, logger="skryb")

    stream = rig.events()
    stream.until("app")
    rig.call("GET", "/api/app")
    stream.close()

    assert "GET /api/events?token=" in app_caplog.text
    assert rig.server.token not in app_caplog.text


def test_the_shells_preflight_is_answered_without_a_token_and_allows_its_origin(rig: Rig) -> None:
    request = urllib.request.Request(rig.url("/api/settings"), method="OPTIONS")
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 204
        assert response.headers["Access-Control-Allow-Origin"] == "*"
        assert "Authorization" in response.headers["Access-Control-Allow-Headers"]


def test_an_unknown_address_and_a_body_that_is_not_json_get_plain_errors(rig: Rig) -> None:
    status, body = rig.call("GET", "/api/nothing-here")
    assert status == 404 and body["error"]

    request = urllib.request.Request(
        rig.url("/api/settings"), data=b"{not json", method="PUT",
        headers={"Authorization": f"Bearer {rig.server.token}"},
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=10)
    with refused.value:
        assert refused.value.code == 400
        assert json.loads(refused.value.read())["error"] == "The request body is not valid JSON."


# -- app, settings ------------------------------------------------------------------


def test_the_app_and_its_settings_answer_in_the_contracts_shapes(rig: Rig) -> None:
    status, app = rig.call("GET", "/api/app")

    assert status == 200
    assert app["state"] == "idle"
    assert app["first_run"] is False
    assert set(app["engine"]) == {"ready", "loading", "error", "model", "device", "device_note"}
    assert app["engine"]["model"] == PARAKEET
    assert app["history_directory"] == str(rig.history_dir)
    assert app["pill_default_position"] == list(DEFAULT_PILL_POSITION)
    assert isinstance(app["version"], str) and app["version"]
    assert app["update"] is None

    settings = _settings(rig)
    assert set(settings) == _SETTINGS_KEYS
    assert set(settings["recording"]) == _RECORDING_KEYS
    assert set(settings["meetings"]) == {"folder", "record_microphone", "language"}
    assert settings["agents"] == {"enabled": False, "dictation_history": False}
    assert settings["coach"] == {
        "enabled": False,
        "model": "claude-opus-5-5",
        "interval_seconds": 25,
        "max_cost_usd": 2.5,
        "auto_summarize": False,
    }
    assert settings["model_size"] == PARAKEET
    assert settings["output_mode"] == "direct_paste"
    assert all(set(binding) == {"keys", "mode", "action"} for binding in settings["hotkey_bindings"])


def test_saving_settings_applies_them_and_tells_every_open_window(rig: Rig) -> None:
    stream = rig.events()
    settings = _settings(rig)
    settings["output_mode"] = "clipboard_only"
    settings["hotkey_bindings"] = [
        {"keys": "Ctrl + Alt + Space", "mode": "hold", "action": "dictate"},
        {"keys": "f13", "mode": "toggle", "action": "dictate"},
        {"keys": "", "mode": "toggle", "action": "paste_last"},
        {"keys": "ctrl+alt+c", "mode": "hold", "action": "copy_last"},
    ]
    settings["recording"]["preferred_devices"] = ["Maono PD300X", " ", "Maono PD300X", "Jabra"]
    settings["paste_method_overrides"] = [["Mintty", "shift_insert"], ["code.exe", "ctrl_v"]]

    status, reply = rig.call("PUT", "/api/settings", settings)

    assert status == 200
    assert set(reply["changes"]) == _CHANGE_KEYS
    assert reply["changes"]["output_changed"] is True
    assert reply["changes"]["hotkey_changed"] is True
    assert reply["changes"]["engine_reload_required"] is False
    assert reply["engine_reload_started"] is False
    assert len(rig.saved) == 1 and rig.saved[0].hotkey_changed and rig.saved[0].output_changed
    assert rig.config.get("output.mode") == "clipboard_only"
    assert rig.config.get("audio.preferred_devices") == ["Maono PD300X", "Jabra"]
    pushed = stream.until("settings")
    stream.close()
    assert pushed["output_mode"] == "clipboard_only"
    assert pushed["hotkey_bindings"] == [
        {"keys": "ctrl+alt+space", "mode": "hold", "action": "dictate"},
        {"keys": "f13", "mode": "toggle", "action": "dictate"},
        {"keys": "ctrl+alt+c", "mode": "press", "action": "copy_last"},
    ]
    assert rig.config.get_all()["output"]["paste_method_overrides"] == {
        "code.exe": "ctrl_v", "mintty.exe": "shift_insert",
    }


def test_the_recording_pill_can_be_switched_off_and_on_without_loading_anything(rig: Rig) -> None:
    for shown in (False, True):
        settings = _settings(rig)
        settings["recording"]["show_pill"] = shown

        status, reply = rig.call("PUT", "/api/settings", settings)

        assert (status, reply["engine_reload_started"]) == (200, False)
        assert rig.config.get("overlay.enabled") is shown
        assert _settings(rig)["recording"]["show_pill"] is shown


def test_a_gated_model_is_refused_until_its_licence_is_accepted_then_it_loads(make_rig, monkeypatch) -> None:
    add_gated_model(monkeypatch)
    rig = make_rig(installed=(PARAKEET, GATED))
    stream = rig.events()
    settings = _settings(rig)
    settings["model_size"] = GATED

    status, refused = rig.call("PUT", "/api/settings", settings)

    assert status == 409
    assert refused["license"]["id"] == GATED_LICENCE
    assert "Example Licence" in refused["license"]["text"]
    assert refused["license"]["title"]
    assert rig.config.get("transcription.model_size") == PARAKEET
    assert rig.saved == []

    assert rig.call("POST", "/api/license/accept", {"id": GATED_LICENCE})[0] == 204
    status, reply = rig.call("PUT", "/api/settings", settings)

    assert status == 200
    assert reply["engine_reload_started"] is True
    assert stream.until("engine") == {
        "state": "loading", "loading": True, "ready": False, "error": None, "model": GATED,
    }
    assert stream.until("engine")["state"] == "ready"
    stream.close()
    assert [changes.engine_reload_required for changes in rig.saved] == [True]
    assert rig.call("GET", "/api/app")[1]["engine"] == {
        "loading": False, "ready": True, "error": None, "model": GATED, "device": None, "device_note": None,
    }


@pytest.mark.parametrize("old_model", [EngineLoadFailedEvent(error="Not enough graphics memory."), EngineLoadCompletedEvent()])
def test_what_is_saved_with_another_model_takes_effect_with_it_however_the_old_one_does_meanwhile(
    make_rig, old_model: EngineLoadFailedEvent | EngineLoadCompletedEvent,
) -> None:
    rig = make_rig(installed=(PARAKEET, QWEN))
    saved_too_soon: list[object] = []

    def dictate_with_the_old_model(_event: EngineLoadStartedEvent) -> None:
        rig.bus.publish(old_model)
        saved_too_soon.extend(rig.saved)

    rig.bus.subscribe(EngineLoadStartedEvent, dictate_with_the_old_model)
    settings = _settings(rig)
    settings["model_size"], settings["output_mode"] = QWEN, "clipboard_only"

    status, reply = rig.call("PUT", "/api/settings", settings)

    assert (status, reply["engine_reload_started"]) == (200, True)
    assert saved_too_soon == []
    assert [changes.output_changed for changes in rig.saved] == [True]
    engine = rig.call("GET", "/api/app")[1]["engine"]
    assert (engine["model"], engine["ready"], engine["error"]) == (QWEN, True, None)


def test_an_unknown_licence_cannot_be_accepted(rig: Rig) -> None:
    assert rig.call("POST", "/api/license/accept", {"id": "no-such-licence"})[0] == 404
    assert rig.call("POST", "/api/license/accept", {})[0] == 400


@pytest.mark.parametrize(
    ("bindings", "message"),
    [
        (
            [{"keys": "ctrl+alt+m", "mode": "toggle", "action": "dictate"},
             {"keys": "ctrl+alt+m", "mode": "hold", "action": "copy_last"}],
            "You've used Ctrl + Alt + M twice. Pick different keys for one of them.",
        ),
        (
            [{"keys": "ctrl+tab", "mode": "toggle", "action": "dictate"}],
            "Ctrl + Tab can't be a shortcut. Unknown key: tab.",
        ),
        (
            [{"keys": "ctrl+é", "mode": "toggle", "action": "dictate"}],
            "Ctrl + É can't be a shortcut. Unknown key: é.",
        ),
        (
            [{"keys": "shift", "mode": "hold", "action": "dictate"}],
            "Shift needs another key with it. On its own it would go off every time you press it.",
        ),
        (
            [{"keys": "", "mode": "toggle", "action": "dictate"},
             {"keys": "f9", "mode": "toggle", "action": "paste_last"}],
            "You need at least one shortcut for dictating.",
        ),
    ],
    ids=["twice", "unknown-key", "unicode-key", "modifier-alone", "no-dictation"],
)
def test_shortcuts_that_cannot_work_are_refused_with_the_reason(
    rig: Rig, bindings: list[dict[str, str]], message: str,
) -> None:
    settings = _settings(rig)
    settings["hotkey_bindings"] = bindings

    assert rig.call("PUT", "/api/settings", settings) == (400, {"error": message})
    assert rig.call("POST", "/api/shortcuts/validate", {"bindings": bindings}) == (400, {"error": message})
    assert rig.saved == []


def test_shortcuts_that_work_together_validate(rig: Rig) -> None:
    bindings = [
        {"keys": "ctrl+alt+m", "mode": "toggle", "action": "dictate"},
        {"keys": "mouse4", "mode": "hold", "action": "dictate"},
        {"keys": "ctrl+alt+v", "mode": "press", "action": "paste_last"},
    ]
    assert rig.call("POST", "/api/shortcuts/validate", {"bindings": bindings}) == (200, {"ok": True})


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda settings: settings.pop("language"), "settings.language is missing."),
        (
            lambda settings: settings.update(capture_content="yes"),
            "settings.capture_content must be true or false.",
        ),
        (lambda settings: settings.update(output_mode="fax"), "settings.output_mode must be one of"),
        (lambda settings: settings.update(history_retention_days=-7), "cannot be negative"),
        (lambda settings: settings.update(theme="Glass ✨"), "settings.theme must be one of"),
        (lambda settings: settings["colourways"].update(glass="Teal"), "settings.colourways.glass must be one of"),
        (lambda settings: settings["colourways"].pop("paper"), "settings.colourways.paper is missing."),
        (
            lambda settings: settings["recording"].update(cue_volume=True),
            "settings.recording.cue_volume must be a number.",
        ),
        (
            lambda settings: settings.update(paste_method_overrides=[["code.exe", "shout"]]),
            "paste_method_overrides[0]",
        ),
    ],
    ids=["missing", "wrong-type", "unknown-choice", "negative", "unknown-theme", "unknown-colourway", "missing-colourway", "bool-as-number", "bad-override"],
)
def test_settings_that_cannot_be_read_are_refused_naming_the_field(rig: Rig, change, named: str) -> None:
    settings = _settings(rig)
    change(settings)

    status, body = rig.call("PUT", "/api/settings", settings)

    assert status == 400
    assert body["error"] == "Skryb couldn't read those settings."
    assert named in body["detail"]
    assert rig.saved == []


@dataclass(frozen=True)
class _DraftWithALaterSetting(SettingsDraft):
    pill_size: str = "large"


def test_a_setting_the_shell_does_not_send_yet_keeps_its_saved_value(rig: Rig) -> None:
    saved = _DraftWithALaterSetting(
        model_size=PARAKEET, language="en", device="auto", engine="auto",
        output_mode=OutputMode.DIRECT_PASTE, pill_size="small",
    )
    sent = _settings(rig)
    sent["language"] = "de"

    draft = draft_from_json(sent, saved)

    assert isinstance(draft, _DraftWithALaterSetting)
    assert (draft.pill_size, draft.language) == ("small", "de")


def test_a_chosen_theme_is_saved_and_comes_back_as_chosen(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["theme"] == "default"
    settings["theme"] = "paper"

    assert rig.call("PUT", "/api/settings", settings)[0] == 200

    assert rig.config.get("ui.theme") == "paper"
    assert _settings(rig)["theme"] == "paper"


def test_show_english_starts_off_and_switched_on_is_saved_and_comes_back_on(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["show_english"] is False
    settings["show_english"] = True

    assert rig.call("PUT", "/api/settings", settings)[0] == 200

    assert rig.config.get("translation.show_english") is True
    assert _settings(rig)["show_english"] is True


@pytest.mark.parametrize("switch", ["reliable_paste", "keep_out_of_clipboard_history"])
def test_each_clipboard_switch_starts_off_is_saved_on_and_goes_off_again(rig: Rig, switch: str) -> None:
    settings = _settings(rig)
    assert settings[switch] is False

    assert rig.call("PUT", "/api/settings", {**settings, switch: True})[0] == 200
    assert rig.config.get(f"output.{switch}") is True
    assert _settings(rig)[switch] is True

    assert rig.call("PUT", "/api/settings", {**settings, switch: False})[0] == 200
    assert rig.config.get(f"output.{switch}") is False


@pytest.mark.parametrize("switch", ["reliable_paste", "keep_out_of_clipboard_history"])
def test_a_clipboard_switch_that_is_not_true_or_false_is_refused_and_stays_off(rig: Rig, switch: str) -> None:
    settings = _settings(rig)
    for wrong in ("yes", 1, None):
        assert rig.call("PUT", "/api/settings", {**settings, switch: wrong})[0] == 400

    assert rig.config.get(f"output.{switch}", False) is False


def test_a_config_file_from_before_the_clipboard_switches_reads_both_as_off(rig: Rig) -> None:
    rig.config.set("output", {"mode": "direct_paste", "paste_method_overrides": {"notepad.exe": "shift_insert"}})

    settings = _settings(rig)

    assert settings["reliable_paste"] is False
    assert settings["keep_out_of_clipboard_history"] is False


def test_edit_capture_starts_off_and_switched_on_is_saved_and_comes_back_on(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["capture_edits"] is False
    settings["capture_content"] = True
    settings["capture_edits"] = True

    assert rig.call("PUT", "/api/settings", settings)[0] == 200

    assert rig.config.get("diagnostics.capture_edits") is True
    assert _settings(rig)["capture_edits"] is True


def test_edit_capture_switched_off_again_is_saved_off(rig: Rig) -> None:
    rig.config.set("diagnostics.capture_content", True)
    rig.config.set("diagnostics.capture_edits", True)
    settings = _settings(rig)
    assert settings["capture_edits"] is True
    settings["capture_edits"] = False

    assert rig.call("PUT", "/api/settings", settings)[0] == 200

    assert rig.config.get("diagnostics.capture_edits") is False
    assert rig.config.get("diagnostics.capture_content") is True


def test_settings_without_the_edit_capture_switch_are_refused_and_nothing_changes(rig: Rig) -> None:
    settings = _settings(rig)
    for wrong in ("yes", 1, None):
        status, body = rig.call("PUT", "/api/settings", {**settings, "capture_edits": wrong})
        assert status == 400 and body["error"]
    del settings["capture_edits"]
    assert rig.call("PUT", "/api/settings", settings)[0] == 400
    assert rig.config.get("diagnostics.capture_edits", False) is False


def test_timing_profile_starts_off_and_toggles_cleanly(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["capture_profile"] is False

    assert rig.call("PUT", "/api/settings", {**settings, "capture_profile": True})[0] == 200
    assert rig.config.get("diagnostics.capture_profile") is True
    assert _settings(rig)["capture_profile"] is True

    assert rig.call("PUT", "/api/settings", {**settings, "capture_profile": False})[0] == 200
    assert rig.config.get("diagnostics.capture_profile") is False
    assert _settings(rig)["capture_profile"] is False

    for wrong in ("yes", 1, None):
        status, body = rig.call("PUT", "/api/settings", {**settings, "capture_profile": wrong})
        assert status == 400 and body["error"]


def test_appearance_starts_following_windows_and_a_chosen_one_is_saved_and_comes_back(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["appearance"] == "system"
    for chosen in ("dark", "light", "system"):
        settings["appearance"] = chosen

        assert rig.call("PUT", "/api/settings", settings)[0] == 200

        assert rig.config.get("ui.appearance") == chosen
        assert _settings(rig)["appearance"] == chosen


def test_an_appearance_that_is_not_light_dark_or_system_is_refused_and_a_saved_one_follows_windows(rig: Rig) -> None:
    settings = _settings(rig)
    for wrong in ("Dark", "", "dark ", "夜", 1, None, ["dark"]):
        status, body = rig.call("PUT", "/api/settings", {**settings, "appearance": wrong})
        assert status == 400 and body["error"]
    rig.config.set("ui.appearance", "sepia")

    assert _settings(rig)["appearance"] == "system"


def test_a_theme_this_version_does_not_know_reads_back_as_the_default(rig: Rig) -> None:
    rig.config.set("ui.theme", "neon")

    assert _settings(rig)["theme"] == "default"


def test_each_theme_starts_in_its_own_colourway_and_a_chosen_one_is_saved_and_comes_back(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["colourways"] == {"default": "ink", "glass": "ink", "material": "ink", "paper": "green"}
    settings.update(theme="material", colourways={"default": "graphite", "glass": "ink", "material": "plum", "paper": "terracotta"})

    assert rig.call("PUT", "/api/settings", settings)[0] == 200

    assert rig.config.get_all()["ui"]["colourways"] == settings["colourways"]
    assert _settings(rig)["colourways"] == settings["colourways"]


def test_a_colourway_this_version_does_not_know_reads_back_as_the_themes_own(rig: Rig) -> None:
    rig.config.set("ui.colourways", {"default": "Neon pink", "glass": "plum", "paper": 7})

    assert _settings(rig)["colourways"] == {"default": "ink", "glass": "plum", "material": "ink", "paper": "green"}


def test_settings_wait_while_a_dictation_is_in_progress(rig: Rig) -> None:
    rig.state_machine.transition_to(AppState.RECORDING)
    settings = _settings(rig)
    settings["output_mode"] = "clipboard_only"

    status, body = rig.call("PUT", "/api/settings", settings)

    assert status == 409
    assert "recording" in body["error"]
    assert rig.config.get("output.mode") == "direct_paste"


def test_a_model_that_is_not_installed_cannot_be_chosen(rig: Rig) -> None:
    settings = _settings(rig)
    settings["model_size"] = QWEN

    assert rig.call("PUT", "/api/settings", settings) == (
        400, {"error": "Qwen3-ASR 1.7B isn't downloaded yet. Download it first."},
    )


def test_a_choice_made_outside_the_window_loads_the_model_and_reaches_an_open_window(make_rig) -> None:
    rig = make_rig(installed=(PARAKEET, QWEN))
    stream = rig.events()

    rig.api.change_settings(lambda draft: replace(draft, model_size=QWEN, language="ar"))

    assert stream.until("engine")["state"] == "loading"
    assert stream.until("engine") == {
        "state": "ready", "loading": False, "ready": True, "error": None, "model": QWEN,
    }
    pushed = stream.until("settings")
    stream.close()
    assert (pushed["model_size"], pushed["language"]) == (QWEN, "ar")
    assert [changes.engine_reload_required for changes in rig.saved] == [True]
    assert rig.config.get("transcription.model_size") == QWEN


def test_a_choice_made_outside_the_window_is_refused_when_a_save_in_it_would_be(make_rig, monkeypatch) -> None:
    add_gated_model(monkeypatch)
    rig = make_rig(installed=(PARAKEET, GATED))

    def refusal(**change: object) -> str:
        with pytest.raises(ApiError) as refused:
            rig.api.change_settings(lambda draft: replace(draft, **change))
        return refused.value.error

    assert refusal(model_size=QWEN) == "Qwen3-ASR 1.7B isn't downloaded yet. Download it first."
    assert "accept the licence" in refusal(model_size=GATED)
    monkeypatch.setattr(rig.service, "is_engine_swapping", lambda: True)
    assert refusal(language="ar") == "A model is still loading. Try again when it's done."
    rig.state_machine.transition_to(AppState.RECORDING)
    assert refusal(language="ar") == "Skryb is busy recording or writing. Try again when it's done."
    assert rig.config.get("transcription.model_size") == PARAKEET
    assert rig.config.get("transcription.language") == "en"
    assert rig.saved == []


def test_a_microphone_picked_outside_the_window_is_saved_even_mid_recording_and_reaches_an_open_window(rig: Rig) -> None:
    stream = rig.events()
    rig.state_machine.transition_to(AppState.RECORDING)

    rig.api.choose_microphone("Mikrofon – Büro 🎙")

    pushed = stream.until("settings")
    stream.close()
    assert pushed["input_device"] == rig.config.get("audio.input_device") == "Mikrofon – Büro 🎙"
    assert pushed["hotkey_bindings"] == _settings(rig)["hotkey_bindings"]


def test_a_microphone_picked_while_the_window_saves_waits_for_it_so_that_neither_is_lost(rig: Rig) -> None:
    saving, go_on = threading.Event(), threading.Event()

    def in_the_middle_of_a_save(draft: SettingsDraft) -> SettingsDraft:
        saving.set()
        assert go_on.wait(5)
        return replace(draft, question_marks=False)

    window = threading.Thread(target=rig.api.change_settings, args=(in_the_middle_of_a_save,))
    menu = threading.Thread(target=rig.api.choose_microphone, args=("Headset (Jabra Evolve 20 MS Ste",))
    window.start()
    assert saving.wait(5)
    menu.start()
    menu.join(0.2)
    waited = menu.is_alive()
    go_on.set()
    window.join(5)
    menu.join(5)

    assert waited
    assert rig.config.get("audio.input_device") == "Headset (Jabra Evolve 20 MS Ste"
    assert rig.config.get("transcription.question_marks") is False


def test_settings_export_and_import_round_trip_through_a_file_and_apply_at_once(
    rig: Rig, tmp_path: Path,
) -> None:
    exported = tmp_path / "Réglages exportés.json"
    assert rig.call("POST", "/api/settings/export", {"path": str(exported)})[0] == 204
    document = json.loads(exported.read_text(encoding="utf-8"))
    assert document["transcription"]["model_size"] == PARAKEET

    assert document["people"] == [] and document["dictionary"]["rules"] == []
    document["people"] = [{"written": "Skryb", "heard_as": ["scribe"]}]
    document["output"]["mode"] = "paste_and_clipboard"
    document["hotkey"] = {"bindings": [{"keys": "ctrl+shift+f9", "mode": "hold", "action": "dictate"}]}
    exported.write_text(json.dumps(document), encoding="utf-8")
    stream = rig.events()
    assert rig.call("POST", "/api/settings/import", {"path": str(exported)})[0] == 204
    assert stream.until("settings")["output_mode"] == "paste_and_clipboard"
    stream.close()
    assert [(c.output_changed, c.hotkey_changed, c.engine_reload_required) for c in rig.saved] == [
        (True, True, False),
    ]

    # A file that changes no setting still puts its names into effect.
    assert rig.call("GET", "/api/dictionary")[1]["people"][0]["heard_as"] == ["scribe"]
    assert rig.call("POST", "/api/settings/import", {"path": str(exported)})[0] == 204
    assert (rig.saved[-1].output_changed, rig.saved[-1].hotkey_changed) == (True, False)

    rig.state_machine.transition_to(AppState.RECORDING)
    assert rig.call("POST", "/api/settings/import", {"path": str(exported)})[0] == 409
    rig.state_machine.transition_to(AppState.TRANSCRIBING)
    rig.state_machine.transition_to(AppState.IDLE)

    broken = tmp_path / "broken.json"
    for content in ("{", "[]"):
        broken.write_text(content, encoding="utf-8")
        status, body = rig.call("POST", "/api/settings/import", {"path": str(broken)})
        assert (status, body["error"]) == (
            400, "Couldn't import those settings. That isn't a file with Skryb's settings, or it's damaged.",
        )
    assert rig.call("POST", "/api/settings/export", {"path": "  "})[0] == 400


def test_the_logs_folder_the_pill_and_setup_are_one_call_each(rig: Rig) -> None:
    rig.config.set("overlay.position.x", 0.1)

    assert rig.call("POST", "/api/logs/open")[0] == 204
    assert rig.call("POST", "/api/pill/reset-position")[0] == 204
    assert rig.call("POST", "/api/setup/done")[0] == 204

    assert rig.opened == [rig.history_dir]
    position = (rig.config.get("overlay.position.x"), rig.config.get("overlay.position.y"))
    assert position == DEFAULT_PILL_POSITION


def test_a_new_logs_folder_is_kept_for_the_next_start_and_one_that_is_not_there_is_refused(
    rig: Rig, tmp_path: Path,
) -> None:
    chosen = tmp_path / "Journaux dictée"
    chosen.mkdir()
    (chosen / "notes.txt").write_text("x", encoding="utf-8")
    running_in = rig.call("GET", "/api/app")[1]["diagnostics_directory"]

    for refused in (tmp_path / "missing", "relative\\logs", "   ", chosen / "notes.txt"):
        assert rig.call("PUT", "/api/logs/directory", {"path": str(refused)})[0] == 400
    assert rig.config.get("diagnostics.directory", "") == ""

    assert rig.call("PUT", "/api/logs/directory", {"path": str(chosen)})[0] == 204

    assert rig.config.get("diagnostics.directory") == str(chosen)
    assert rig.call("GET", "/api/app")[1]["diagnostics_directory"] == running_in


def test_first_run_setup_needs_a_model_and_has_no_history_yet(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())
    settings = _settings(rig)

    assert rig.call("GET", "/api/app")[1]["first_run"] is True
    assert rig.call("PUT", "/api/settings", settings) == (
        400, {"error": "Download a model first."},
    )
    assert rig.call("GET", "/api/history")[0] == 404
    assert rig.call("POST", "/api/setup/done")[0] == 204
    assert rig.setup_done.is_set()


# -- models, engines, hardware ---------------------------------------------------------


def test_models_list_all_that_are_offered_with_what_each_can_do(make_rig, monkeypatch, tmp_path) -> None:
    # The rig's GPU is a gfx1200, so the native engine only needs its DLL.
    monkeypatch.setattr(engine_factory, "native_engine_dll", lambda: tmp_path / "qasr.dll")
    rig = make_rig()
    rig.bus.publish(DownloadProgressEvent(job_id=NEMOTRON, bytes_done=512, bytes_total=2048, eta_seconds=190.0))

    status, models = rig.call("GET", "/api/models")

    assert status == 200
    by_name = {model["name"]: model for model in models}
    assert set(by_name) == {PARAKEET, "phonon-2.5-english", NEMOTRON, QWEN, NANO, "cohere-transcribe-2.0"}
    assert by_name[PARAKEET]["installed"] is True
    assert by_name[PARAKEET]["license_id"] is None
    assert [by_name[name]["tier"] for name in ("phonon-2.5-english", NANO, "cohere-transcribe-2.0", PARAKEET)] == [
        "Small", "Medium", "Large", None,
    ]
    assert by_name[QWEN]["languages"] == ["en", "ar", "hi"] and len(by_name[NANO]["languages"]) == 14
    assert by_name[QWEN]["needs"] and by_name[NEMOTRON]["needs"] is None
    assert (by_name[NEMOTRON]["supports_streaming"], by_name[NEMOTRON]["supports_batch"]) == (True, False)
    assert by_name[NEMOTRON]["download"] == {
        "state": "downloading", "bytes_done": 512, "bytes_total": 2048, "minutes_left": 3, "silent": False, "error": "",
    }
    assert by_name[PARAKEET]["download"] is None
    assert set(by_name[PARAKEET]) == {
        "name", "label", "display_size", "description", "installed", "supports_batch",
        "supports_streaming", "license_id", "tier", "needs", "languages", "only_if_here", "needed_for_meetings", "download",
    }


def test_the_model_meetings_cant_do_without_is_marked_and_none_is_where_there_are_no_meetings(make_rig) -> None:
    def marked(rig: Rig) -> list[str]:
        return [model["name"] for model in rig.call("GET", "/api/models")[1] if model["needed_for_meetings"]]

    meetings = SimpleNamespace(routes=list, recording=lambda: False, needs=lambda name: name == PARAKEET)

    assert marked(make_rig(meetings=meetings)) == [PARAKEET]
    assert marked(make_rig()) == []


def test_jais_is_listed_only_for_who_has_it_or_while_an_arabic_meeting_fetches_it(make_rig, tmp_path, monkeypatch) -> None:
    def listed(rig: Rig) -> bool:
        return "jais-asr" in {model["name"] for model in rig.call("GET", "/api/models")[1]}

    monkeypatch.setattr("skryb.transcription.engine_factory.native_engine_dll", lambda cuda=False: tmp_path / "qasr.dll")
    rig = make_rig()

    assert listed(owner := make_rig(installed=(PARAKEET, "jais-asr")))
    assert [model["name"] for model in owner.call("GET", "/api/models")[1] if model["only_if_here"]] == ["jais-asr"]
    assert not listed(rig)
    rig.bus.publish(DownloadProgressEvent(job_id="jais-asr", bytes_done=512, bytes_total=2048, eta_seconds=None))
    assert listed(rig)
    rig.bus.publish(DownloadStateChangedEvent(job_id="jais-asr", state="cancelled"))
    assert not listed(rig)


@pytest.mark.parametrize("here", [{}, {"openvino": SimpleNamespace()}])  # which another model brought along
def test_on_a_processor_without_avx2_only_who_has_qwen_or_a_part_of_it_still_sees_it_and_not_that_3_gb_of_memory_will_do(
    make_rig, tmp_path, monkeypatch, here: dict[str, object],
) -> None:
    monkeypatch.setattr(engine_factory, "FOR_THIS_PYTHON", True)
    monkeypatch.setattr(engine_factory, "native_cpu_dll", {name: tmp_path / f"{name}_cpu_sse41.dll" for name in ("npk", "ct")}.get)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_rest: here.get(name))
    processor = FakeHardwareDetector(HardwareProfile(kind="cpu", device_name="", gfx_arch=None))
    (tmp_path / "models" / "models--Qwen--Qwen3-ASR-1.7B-hf").mkdir(parents=True)

    somebody, owner, half_way = (
        make_rig(hardware=processor, **has) for has in ({}, {"installed": (PARAKEET, QWEN)}, {"models_dir": tmp_path / "models"})
    )
    listed = [{model["name"]: model for model in rig.call("GET", "/api/models")[1]} for rig in (somebody, owner, half_way)]

    assert QWEN not in listed[0] and {"phonon-2.5-english", PARAKEET, NANO} <= set(listed[0])
    assert [(models[QWEN]["needs"], models[QWEN]["only_if_here"]) for models in listed[1:]] == [(None, True), (None, True)]
    assert listed[0][PARAKEET]["needs"] and not listed[0][PARAKEET]["only_if_here"]
    assert [rig.service.can_be_used(QWEN) for rig in (somebody, owner)] == [False, True]
    assert somebody.service.can_be_used(PARAKEET) and not somebody.service.can_be_used("jais-asr")


def test_first_run_setup_lists_this_computers_default_model_first(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())
    rig.config.set("transcription.model_size", "phonon-2.5-english")

    names = [model["name"] for model in rig.call("GET", "/api/models")[1]]

    assert names[0] == "phonon-2.5-english"
    assert names[1:3] == [PARAKEET, QWEN]
    assert len(names) == len(set(names))


def test_the_settings_window_keeps_the_catalogue_order(rig: Rig) -> None:
    rig.config.set("transcription.model_size", QWEN)

    names = [model["name"] for model in rig.call("GET", "/api/models")[1]]

    assert names[:3] == ["phonon-2.5-english", PARAKEET, QWEN]


def test_model_downloads_and_deletes_answer_at_once_and_report_over_the_stream(make_rig, monkeypatch) -> None:
    add_gated_model(monkeypatch)
    rig = make_rig(installed=(PARAKEET, NEMOTRON))
    stream = rig.events()

    assert rig.call("POST", f"/api/models/{NEMOTRON}/download")[0] == 202
    assert rig.call("POST", f"/api/models/{NEMOTRON}/pause")[0] == 202
    assert rig.call("POST", f"/api/models/{NEMOTRON}/resume")[0] == 202
    assert rig.call("POST", f"/api/models/{NEMOTRON}/cancel")[0] == 202
    assert rig.call("POST", f"/api/models/{QWEN}/cancel")[0] == 202
    assert rig.manager.download_calls == [NEMOTRON]
    assert rig.manager.download_commands == [("pause", NEMOTRON), ("resume", NEMOTRON), ("cancel", NEMOTRON), ("cancel", QWEN)]

    status, refused = rig.call("POST", f"/api/models/{GATED}/download")
    assert status == 409 and refused["license"]["id"] == GATED_LICENCE
    assert rig.call("POST", f"/api/models/{PARAKEET}/delete")[0] == 409
    assert rig.call("POST", "/api/models/no-such-model/download")[0] == 404

    assert rig.call("POST", f"/api/models/{NEMOTRON}/delete")[0] == 202
    assert stream.until("download") == {
        "name": NEMOTRON, "state": "deleted", "bytes_done": 0, "bytes_total": 0, "minutes_left": None, "silent": False, "error": "",
    }
    stream.close()
    assert rig.manager.delete_calls == [NEMOTRON]


def test_a_model_in_use_until_another_has_loaded_is_not_deleted_and_the_refusal_says_until_when(make_rig) -> None:
    rig = make_rig(installed=(PARAKEET, NEMOTRON))
    rig.service.trigger_engine_swap()
    rig.config.set("transcription.model_size", NEMOTRON)

    assert rig.call("POST", f"/api/models/{PARAKEET}/delete") == (409, {
        "error": "Skryb still uses Parakeet Ultra until the model you picked has loaded. Delete it after that.",
    })
    assert rig.manager.delete_calls == []


def test_a_download_still_looking_for_its_files_on_the_internet_holds_up_no_save(rig: Rig, monkeypatch) -> None:
    looking, found = threading.Event(), threading.Event()

    def on_a_slow_line(name: str) -> None:
        looking.set()
        found.wait(10)

    monkeypatch.setattr(rig.manager, "download", on_a_slow_line)
    draft = rig.call("GET", "/api/settings")[1]
    click = threading.Thread(target=rig.call, args=("POST", f"/api/models/{NEMOTRON}/download"))
    click.start()
    try:
        assert looking.wait(5)
        saving = threading.Thread(target=rig.call, args=("PUT", "/api/settings", draft))
        saving.start()
        saving.join(3)
        assert not saving.is_alive()
    finally:
        found.set()
        click.join(5)


def test_deleting_a_model_that_is_helping_the_running_one_says_so_instead_of_failing(make_rig, monkeypatch) -> None:
    rig = make_rig(installed=(PARAKEET, NEMOTRON))

    def in_use(name: str) -> None:
        raise PermissionError(13, "Access is denied", name)

    monkeypatch.setattr(rig.manager, "delete", in_use)

    status, body = rig.call("POST", f"/api/models/{NEMOTRON}/delete")

    assert status == 409
    assert body["error"].startswith("Nemotron Streaming is helping with what's running now, so nothing was deleted.")


def test_engines_answer_before_the_gpu_probe_and_the_probe_reports_later(make_rig, monkeypatch) -> None:
    monkeypatch.setattr("skryb.settings.service.can_run_pytorch", lambda hardware: hardware is not None)
    profile = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200")
    detector = FakeHardwareDetector(profile, probed=False)
    with without_openvino():
        rig = make_rig(hardware=detector)
    stream = rig.events()

    status, engines = rig.call("GET", f"/api/engines?model={QWEN}")

    assert status == 200
    assert engines["hardware"] == {
        "probe_pending": True, "streaming_supported": False, "kind": "", "device_name": "",
    }
    ranked = [candidate["id"] for candidate in engines["candidates"]]
    assert ranked == ["qwen3_asr"]
    assert set(engines["candidates"][0]) == {"id", "label", "recommended", "reason"}
    assert detector.detect_calls == 0

    assert rig.call("POST", "/api/hardware/probe")[0] == 202
    assert stream.until("hardware") == {
        "probe_pending": False, "streaming_supported": True,
        "kind": "amd_rocm", "device_name": "AMD Radeon RX 9060 XT",
    }
    stream.close()
    assert rig.call("GET", "/api/engines")[0] == 400


# -- microphones and shortcuts -------------------------------------------------------------


def test_microphones_list_the_connected_ones_and_a_chosen_one_now_unplugged_but_not_the_windows_default(
    rig: Rig,
) -> None:
    status, with_default_chosen = rig.call("GET", "/api/microphones")
    rig.config.set("audio.input_device", "USB Mic (unplugged) ✓")

    microphones = rig.call("GET", "/api/microphones")[1]
    rig.call("GET", "/api/microphones?rescan=1")

    assert status == 200
    assert with_default_chosen == microphones[:2]
    assert microphones == [
        _microphone("Microphone (Maono PD300X)", "Microphone (Maono PD300X)", connected=True),
        _microphone(
            "Headset (Jabra Evolve2 65 Mon", "Headset (Jabra Evolve2 65 Mono)", connected=True,
        ),
        _microphone("USB Mic (unplugged) ✓", "USB Mic (unplugged) ✓", connected=False),
    ]
    assert rig.microphones.rescans == 1


def test_the_microphone_list_says_which_one_windows_uses_right_now(rig: Rig, monkeypatch) -> None:
    names = ["Microphone (Maono PD300X)", "Headset (Jabra Evolve2 65 Mon"]
    rig.config.set("audio.input_device", "USB Mic (unplugged) ✓")

    for default in (1, 0, -1):
        monkeypatch.setattr("skryb.recording.input_devices._windows_inputs", lambda number=default: (number, names))
        listed = rig.call("GET", "/api/microphones")[1]
        assert [microphone["is_default"] for microphone in listed] == [default == 0, default == 1, False]


def test_the_microphone_list_says_which_ones_are_on_bluetooth(rig: Rig, monkeypatch) -> None:
    rig.config.set("audio.input_device", "Headset (unplugged) ✓")
    monkeypatch.setattr("skryb.ui.api_handlers.is_bluetooth", lambda name: name.startswith("Headset"))

    listed = rig.call("GET", "/api/microphones")[1]

    assert [microphone["bluetooth"] for microphone in listed] == [False, True, False]


def _microphone(name: str, label: str, *, connected: bool) -> dict[str, Any]:
    return {"name": name, "label": label, "connected": connected, "is_default": False, "bluetooth": False}


def test_the_volume_slider_plays_the_tone_it_asks_for_at_its_unsaved_volume(rig: Rig) -> None:
    assert rig.call("POST", "/api/sounds/preview", {"cue": "start", "volume": 0.35})[0] == 204
    assert rig.call("POST", "/api/sounds/preview", {"cue": "stop", "volume": 1})[0] == 204
    assert rig.call("POST", "/api/sounds/preview", {"cue": "start", "volume": 0})[0] == 204

    assert rig.previewed == [("start", 0.35), ("stop", 1.0), ("start", 0.0)]


def test_a_sound_preview_with_a_bad_tone_or_volume_is_refused(rig: Rig) -> None:
    for body in (
        {"cue": "ready", "volume": 0.5}, {"cue": "START", "volume": 0.5}, {"cue": "start", "volume": 1.01},
        {"cue": "start", "volume": -0.1}, {"cue": "start", "volume": True}, {"cue": "start"}, {"volume": 0.5},
        {"cue": "start", "volume": "0.5"}, [],
    ):
        assert rig.call("POST", "/api/sounds/preview", body)[0] == 400

    assert rig.previewed == []


def test_the_level_meter_streams_the_loudest_level_and_stops_when_asked(rig: Rig) -> None:
    stream = rig.events()
    maono = {"device": "Microphone (Maono PD300X)", "on": True}

    assert rig.call("POST", "/api/microphones/meter", maono)[0] == 204
    assert rig.microphones.metered == "Microphone (Maono PD300X)"
    assert rig.microphones.level is not None
    rig.microphones.level(0.42)
    assert stream.until("meter") == {"level": 0.42}

    assert rig.call("POST", "/api/microphones/meter", {"device": "", "on": False})[0] == 204
    stream.close()
    assert rig.microphones.level is None


def test_a_level_meter_that_can_not_listen_says_why_in_plain_words(rig: Rig) -> None:
    rig.microphones.refusal = OSError("Error opening InputStream: Device unavailable [PaErrorCode -9985]", -9985)

    assert rig.call("POST", "/api/microphones/meter", {"device": "", "on": True}) == (
        400, {"error": "Another app is using the microphone."},
    )


def test_a_reason_that_windows_settings_can_mend_comes_with_the_page_that_opens_there(rig: Rig, monkeypatch) -> None:
    monkeypatch.setattr("skryb.recording.microphone_trouble.is_blocked_by_windows", lambda: True)
    rig.microphones.refusal = OSError(-9999, "Unanticipated host error")

    answer = rig.call("POST", "/api/microphones/meter", {"device": "", "on": True})

    assert answer == (
        400, {"error": "Windows is blocking the microphone for Skryb.", "settings": "privacy-microphone"},
    )
    assert rig.call("POST", "/api/windows-settings", {"page": answer[1]["settings"]})[0] == 204
    assert rig.opened == ["ms-settings:privacy-microphone"]


def test_the_window_can_open_no_other_page_of_windows_settings(rig: Rig) -> None:
    for body in ({"page": "windowsupdate"}, {"page": "sound&x=1"}, {"page": ""}, {"page": None}, {}, []):
        assert rig.call("POST", "/api/windows-settings", body)[0] == 400

    assert rig.opened == []


def test_recording_a_shortcut_pauses_the_apps_shortcuts_and_streams_each_combo(rig: Rig) -> None:
    stream = rig.events()

    assert rig.call("POST", "/api/shortcuts/capture", {"on": True})[0] == 204
    assert rig.call("POST", "/api/shortcuts/capture", {"on": True})[0] == 204
    assert (rig.listener.pause_calls, rig.bridge.running) == (1, True)

    rig.bridge.press("ctrl", "ctrl", "shift", "m")
    captured = [stream.until("capture") for _ in range(3)]

    assert rig.call("POST", "/api/shortcuts/capture", {"on": False})[0] == 204
    stream.close()
    assert captured == [
        {"keys": "ctrl", "display": "Ctrl"},
        {"keys": "ctrl+shift", "display": "Ctrl + Shift"},
        {"keys": "ctrl+shift+m", "display": "Ctrl + Shift + M"},
    ]
    assert (rig.listener.resume_calls, rig.bridge.running) == (1, False)


def test_escape_cancels_recording_a_shortcut_and_gives_the_keys_back(rig: Rig) -> None:
    stream = rig.events()
    rig.call("POST", "/api/shortcuts/capture", {"on": True})

    rig.bridge.press("alt", "esc", "m")

    assert stream.until("capture") == {"keys": "alt", "display": "Alt"}
    assert stream.until("capture") == {"error": "Recording the shortcut was cancelled.", "cancelled": True}
    stream.close()
    assert (rig.bridge.running, rig.listener.resume_calls) == (False, 1)


def test_a_shell_that_goes_away_mid_recording_leaves_no_hook_or_meter_behind(make_rig) -> None:
    rig = make_rig(heartbeat_seconds=0.05)
    stream = rig.events()
    stream.until("app")
    rig.call("POST", "/api/shortcuts/capture", {"on": True})
    rig.call("POST", "/api/microphones/meter", {"device": "", "on": True})

    stream.close()

    _wait_for(lambda: not rig.bridge.running and rig.microphones.level is None)
    assert rig.listener.resume_calls == 1


# -- dictionary ------------------------------------------------------------------------------

_DICTIONARY: dict[str, Any] = {
    "options": {
        "cleanup": False, "remove_fillers": True, "spoken_commands": False, "numbers": True,
        "punctuation_model": False, "texting_shortcuts": False, "trailing_off": True,
    },
    "rules": [
        {"kind": "literal", "spoken": ["aisha", "ayesha"], "replacement": "Aïsha", "case_sensitive": False,
         "whole_words": True, "phonetic": True, "enabled": True, "fired": 0},
        {"kind": "literal", "spoken": ["farhan"], "replacement": "Farhān", "case_sensitive": False,
         "whole_words": True, "phonetic": False, "enabled": True, "fired": 0},
        {"kind": "literal", "spoken": ["tokyo"], "replacement": "東京", "case_sensitive": True,
         "whole_words": False, "phonetic": False, "enabled": False, "fired": 0},
        {"kind": "regex", "pattern": r"\bteh\b", "replacement": "the", "enabled": True, "fired": 0},
    ],
    "people": [
        {"written": "Skryb", "note": "the app I'm building", "heard_as": ["Skribe"], "phonetic": False},
        {"written": "Ngozi Adébáyọ̀", "note": "", "heard_as": [], "phonetic": True},
        {"written": "Ümit O'Neil", "note": "", "heard_as": ["Umit O'Neil"], "phonetic": False},
    ],
    "suggestions": [],
}


def test_the_dictionary_round_trips_with_the_people_and_terms_list_and_rebuilds_the_pipeline(rig: Rig) -> None:
    status, empty = rig.call("GET", "/api/dictionary")
    assert status == 200
    assert empty == {
        "options": {
            "cleanup": True, "remove_fillers": False, "spoken_commands": False, "numbers": False,
            "punctuation_model": False, "texting_shortcuts": True, "trailing_off": False,
        },
        "rules": [],
        "people": [],
        "suggestions": [],
    }

    assert rig.call("PUT", "/api/dictionary", _DICTIONARY)[0] == 204

    assert rig.call("GET", "/api/dictionary") == (200, _DICTIONARY)
    assert [changes.output_changed for changes in rig.saved] == [True]


@pytest.mark.parametrize("name", ["dictionary.json", "people.json"])
def test_words_or_names_that_cant_be_opened_just_now_are_not_shown_as_an_empty_list_the_window_would_save(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)

    with monkeypatch.context() as patch:
        lock(patch, name)
        assert rig.call("GET", "/api/dictionary")[0] == 500

    assert rig.call("GET", "/api/dictionary") == (200, _DICTIONARY)


def test_each_rule_shows_how_many_times_it_has_fired(rig: Rig) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)
    aisha, _farhan, _tokyo, teh = rig.service.dictionary_rules().rules

    rig.rule_counts.add([aisha, teh])
    rig.rule_counts.add([teh])

    rules = rig.call("GET", "/api/dictionary")[1]["rules"]
    assert [rule["fired"] for rule in rules] == [1, 0, 0, 2]


def test_accepting_a_suggestion_makes_it_a_heard_as_spelling_and_rebuilds_the_pipeline(rig: Rig) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)
    suggest(rig.people_path, "Umit O'Neal", "Ümit O'Neil")
    suggest(rig.people_path, "Scribe", "Skryb")
    rig.saved.clear()

    assert rig.call("POST", "/api/people/suggestions/Umit%20O'Neal/accept")[0] == 204

    dictionary = rig.call("GET", "/api/dictionary")[1]
    assert dictionary["people"][2]["heard_as"] == ["Umit O'Neil", "Umit O'Neal"]
    assert dictionary["suggestions"] == [{"heard": "Scribe", "written": "Skryb", "times": 1}]
    assert [changes.output_changed for changes in rig.saved] == [True]


def test_a_dismissed_suggestion_goes_and_is_never_offered_again(rig: Rig) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)
    suggest(rig.people_path, "Scribe", "Skryb")

    assert rig.call("DELETE", "/api/people/suggestions/scribe")[0] == 204
    suggest(rig.people_path, "Scribe", "Skryb")

    dictionary = rig.call("GET", "/api/dictionary")[1]
    assert dictionary["suggestions"] == []
    assert dictionary["people"][0]["heard_as"] == ["Skribe"]


def test_accepting_a_suggestion_for_a_new_term_creates_the_entry_and_survives_other_edits(rig: Rig) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)
    suggest(rig.people_path, "cloud", "Kestrel")
    suggest(rig.people_path, "rep", "Account Manager")
    # Saving other dictionary edits keeps pending new-term suggestions intact.
    assert rig.call("PUT", "/api/dictionary", _DICTIONARY)[0] == 204
    assert len(rig.call("GET", "/api/dictionary")[1]["suggestions"]) == 2
    rig.saved.clear()

    assert rig.call("POST", "/api/people/suggestions/cloud/accept")[0] == 204
    assert rig.call("DELETE", "/api/people/suggestions/rep")[0] == 204

    dictionary = rig.call("GET", "/api/dictionary")[1]
    assert dictionary["people"][-1] == {"written": "Kestrel", "note": "", "heard_as": ["cloud"], "phonetic": False}
    assert dictionary["suggestions"] == []
    assert [changes.output_changed for changes in rig.saved] == [True, True]


def test_a_suggestion_that_is_gone_answers_not_found_and_changes_nothing(rig: Rig) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)
    rig.saved.clear()

    assert rig.call("POST", "/api/people/suggestions/nobody/accept")[0] == 404
    assert rig.call("DELETE", "/api/people/suggestions/nobody")[0] == 404

    assert rig.call("GET", "/api/dictionary") == (200, _DICTIONARY)
    assert rig.saved == []


@pytest.mark.parametrize(("people", "reason"), [
    ([{"written": "Mara", "note": "", "heard_as": [], "phonetic": False},
      {"written": "mara", "note": "", "heard_as": [], "phonetic": False}], "“mara” is in the list twice."),
    ([{"written": "Mara", "note": "", "heard_as": [], "phonetic": False},
      {"written": "Marra", "note": "", "heard_as": ["Mara"], "phonetic": False}],
     "“Mara” has its own line in the list, so it can't become “Marra”."),
    ([{"written": "Mara", "note": "", "heard_as": ["Mora"], "phonetic": False},
      {"written": "Marra", "note": "", "heard_as": ["mora"], "phonetic": False}],
     "“mora” can't become both “Mara” and “Marra”."),
    ([{"written": "   ", "note": "", "heard_as": [], "phonetic": False}],
     "Entry 1 needs how it is written, a note, heard-as spellings and sounds-alike."),
])
def test_a_people_list_that_would_swap_one_name_for_another_is_refused_and_the_saved_one_is_kept(
    rig: Rig, people: list[dict[str, Any]], reason: str,
) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)

    status, body = rig.call("PUT", "/api/dictionary", {**_DICTIONARY, "people": people})

    assert status == 400
    assert body["detail"] == reason
    assert rig.call("GET", "/api/dictionary") == (200, _DICTIONARY)


def test_a_dictionary_with_a_broken_rule_is_refused_and_the_saved_one_is_kept(rig: Rig) -> None:
    rig.call("PUT", "/api/dictionary", _DICTIONARY)
    unclosed = {"kind": "regex", "pattern": "(", "replacement": "x", "enabled": True}
    broken = {**_DICTIONARY, "rules": [*_DICTIONARY["rules"], unclosed]}

    status, body = rig.call("PUT", "/api/dictionary", broken)

    assert status == 400
    assert body["detail"] == "Replacement 5 doesn't work. Check its pattern."
    assert rig.call("GET", "/api/dictionary") == (200, _DICTIONARY)


def _wait_for(condition, seconds: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        time.sleep(0.01)


# -- updates -------------------------------------------------------------------------


class _Updates:
    """Stands in for the release updater: a 0.3.0 download that is ready, or nothing yet."""

    def __init__(self, ready: str = "") -> None:
        self.ready = ready
        self.checks = 0
        self.installs = 0

    def status(self) -> UpdateStatus:
        if self.ready:
            return UpdateStatus(state="ready", version=self.ready)
        return UpdateStatus(state="up_to_date")

    def offered_version(self) -> str:
        return self.ready

    def check_now(self) -> None:
        self.checks += 1

    def install(self) -> None:
        self.installs += 1


def test_a_git_checkout_says_it_updates_through_git(rig: Rig) -> None:
    status, body = rig.call("POST", "/api/updates/check")

    assert status == 404
    assert "update it with git" in body["error"]
    assert rig.call("POST", "/api/updates/install")[0] == 404


def test_an_installed_copy_reports_its_update_in_the_app_info(make_rig) -> None:
    rig = make_rig(updates=_Updates(ready="0.3.0"))

    update = rig.call("GET", "/api/app")[1]["update"]

    assert update == {"state": "ready", "version": "0.3.0", "bytes_done": 0, "bytes_total": 0, "error": ""}


def test_checking_by_hand_asks_the_updater_every_time(make_rig) -> None:
    updates = _Updates()
    rig = make_rig(updates=updates)

    statuses = [rig.call("POST", "/api/updates/check")[0] for _ in range(20)]

    assert statuses == [202] * 20
    assert updates.checks == 20


def test_installing_with_nothing_downloaded_is_refused(make_rig) -> None:
    updates = _Updates()
    rig = make_rig(updates=updates)

    status, body = rig.call("POST", "/api/updates/install")

    assert status == 409
    assert body["error"] == "There's no update to install yet."
    assert updates.installs == 0


def test_installing_a_downloaded_update_hands_it_to_the_updater(make_rig) -> None:
    updates = _Updates(ready="0.3.0")
    rig = make_rig(updates=updates)

    assert rig.call("POST", "/api/updates/install")[0] == 202
    assert updates.installs == 1


def test_turning_automatic_checks_off_is_saved(rig: Rig) -> None:
    settings = _settings(rig)
    assert settings["check_for_updates"] is True

    status, _ = rig.call("PUT", "/api/settings", {**settings, "check_for_updates": False})

    assert status == 200
    assert rig.config.get("updates.check_automatically") is False
    assert _settings(rig)["check_for_updates"] is False


@pytest.mark.parametrize("value", ["false", 0, None, "no"])
def test_automatic_checks_take_only_true_or_false(rig: Rig, value: object) -> None:
    settings = _settings(rig)

    status, body = rig.call("PUT", "/api/settings", {**settings, "check_for_updates": value})

    assert status == 400
    assert body["detail"] == "settings.check_for_updates must be true or false."
    assert rig.config.get("updates.check_automatically") is None


def test_the_app_info_says_which_device_runs_dictation_and_why_when_it_is_not_the_npu(make_rig) -> None:
    note = "Getting your NPU ready for the first time. Your processor is doing the work until then."
    rig = make_rig(engine_device=lambda: ("CPU", note))

    engine = rig.call("GET", "/api/app")[1]["engine"]

    assert engine["device"] == "CPU" and engine["device_note"] == note


def test_the_app_info_follows_the_device_as_it_changes(make_rig) -> None:
    device = [("CPU", "Preparing the NPU")]
    rig = make_rig(engine_device=lambda: device[0])

    first = rig.call("GET", "/api/app")[1]["engine"]
    device[0] = ("NPU", None)
    then = rig.call("GET", "/api/app")[1]["engine"]

    assert (first["device"], then["device"], then["device_note"]) == ("CPU", "NPU", None)


def test_an_engine_that_does_not_say_where_it_runs_leaves_the_device_empty(rig: Rig) -> None:
    engine = rig.call("GET", "/api/app")[1]["engine"]

    assert engine["device"] is None and engine["device_note"] is None


def test_the_api_server_reuses_one_http_11_connection_across_multiple_requests(rig: Rig) -> None:
    import http.client
    import json

    conn = http.client.HTTPConnection("127.0.0.1", rig.server.port, timeout=3.0)
    try:
        headers = {"Authorization": f"Bearer {rig.server.token}"}
        for path in ("/api/app", "/api/settings", "/api/microphones"):
            conn.request("GET", path, headers=headers)
            response = conn.getresponse()
            body = response.read()
            assert response.version == 11
            assert response.status == 200
            assert json.loads(body) is not None
        assert conn.sock is not None
    finally:
        conn.close()


# -- dictating from another program -----------------------------------------------


def test_another_program_can_dictate_while_settings_are_being_saved(make_rig: Callable[..., Rig]) -> None:
    saving, saved, asked = threading.Event(), threading.Event(), []

    def slow_save(_changes: object) -> None:
        saving.set()
        assert saved.wait(10)

    rig = make_rig(on_save=slow_save, dictation={"start": lambda: asked.append("start")})
    draft = {**_settings(rig), "boost_quiet_speech": False}
    save = threading.Thread(target=rig.call, args=("PUT", "/api/settings", draft))
    save.start()
    try:
        assert saving.wait(10)
        assert rig.call("POST", "/api/dictation/start") == (204, None)
        assert asked == ["start"]
    finally:
        saved.set()
        save.join()


def test_something_skryb_cannot_do_with_a_dictation_is_refused(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(dictation={"start": lambda: None})

    assert rig.call("POST", "/api/dictation/explode") == (404, {"error": "Skryb can't do that with a dictation."})
    assert rig.call("POST", "/api/dictation/start", token="")[0] == 401
