import copy
import json
import logging
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from skryb.core.build_info import app_version as _fast_app_version
from skryb.core.config import ConfigurationStore, ConfigValue
from skryb.core.startup_log import session_id
from skryb.core.text_file import read_patiently, write_whole

_HISTORY_FILE_NAME = "config-history.jsonl"
_HISTORY_LINE_LIMIT = 200
_logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "hotkey": {
        "bindings": [
            {"keys": "ctrl+alt+m", "mode": "toggle", "action": "dictate"},
        ],
        "double_tap_locks_hold": True,
    },
    "output": {
        "mode": "direct_paste",
        "paste_method_overrides": {},
        # Gives the clipboard back once the target app has read the paste rather than after a fixed wait; it only
        # matters for "direct_paste". Settings files that say "reliable_paste": false instead were written while
        # that was the default, so nobody chose it and it doesn't count.
        "wait_for_slow_apps": True,
        # Marks each dictation so Windows keeps it out of Win+V history and cloud clipboard sync. Off until asked for.
        "keep_out_of_clipboard_history": False,
    },
    "overlay": {
        "enabled": True,
        "position": {"x": 0.5, "y": 1.0},
    },
    "transcription": {
        "device": "auto",
        "language": "en",
        "beam_size": 5,
        "mode": "batch",
        "wake_after_idle_seconds": 60.0,
        # A native model's graphics memory goes back to the PC after this long; 0 keeps it.
        "rest_after_idle_seconds": 600.0,
        "question_marks": True,
    },
    "audio": {
        "sample_rate": 16000,
        "warn_when_silent": True,
        "preferred_devices": [],
        "cues_enabled": True,
        "cue_volume": 0.6,
        "duck_other_audio": "off",
        "duck_level": 0.2,
    },
    "recording": {
        "max_duration_seconds": 600.0,
        "warn_before_cap_seconds": 30.0,
    },
    "diagnostics": {
        "enabled": True,
        "capture_content": False,
        # What is typed into a window after a dictation lands in it, with that window's title; needs capture_content.
        "capture_edits": False,
        # Opt-in timing spans (ms per stage, cache hits, hook delays) in profile.jsonl; never holds text or audio.
        "capture_profile": False,
        "retain_sessions": 50,
        "directory": "",
    },
    "history": {
        "retention_days": 0,
    },
    "updates": {
        "check_automatically": True,
    },
    # A blank folder is D:\Meetings, or Documents\Skryb Meetings without a D: drive.
    "meetings": {
        "folder": "",
        "record_microphone": True,
        "language": "en",
    },
    # What `skryb mcp` lets coding agents read: meetings when enabled, dictation history only with both on.
    "agents": {
        "enabled": False,
        "dictation_history": False,
    },
    # Optional live meeting coach and post-meeting summaries; off until enabled and an API key is saved.
    "coach": {
        "enabled": False,
        "model": "claude-opus-5-5",
        "interval_seconds": 25,
        "max_cost_usd": 2.5,
        "auto_summarize": False,
    },
    # Arabic lines in meetings and History shown with their English and a word-by-word gloss.
    "translation": {
        "show_english": False,
    },
    # Off until asked for: which pages, controls and settings are used, kept on this computer.
    "telemetry": {
        "enabled": False,
    },
    "ui": {
        "theme": "default",
        "appearance": "system",
        "colourways": {"default": "ink", "glass": "ink", "material": "ink", "paper": "green"},
    },
}


def load_json_object(path: Path) -> dict[str, object]:
    raw = cast(object, json.loads(read_patiently(path)))  # bytes, as an editor may have saved it as UTF-16
    if not isinstance(raw, dict):
        raise ValueError(f"'{path}' must contain a JSON object")
    return cast(dict[str, object], raw)


def deep_merge_config(
    base: dict[str, object],
    override: dict[str, object],
) -> dict[str, object]:
    """*override* laid over *base*, except for values of another kind than *base* has there: nothing could use those."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and not _same_kind(result[key], value):
            _logger.warning("The setting %r keeps its default, because it can't be %r.", key, value)
        elif key in result and isinstance(value, dict):
            result[key] = deep_merge_config(
                cast(dict[str, object], result[key]),
                cast(dict[str, object], value),
            )
        else:
            result[key] = copy.deepcopy(value)
    return result


def _same_kind(default: object, value: object) -> bool:
    numbers = (int, float)  # not bool, which isinstance() would count as an int
    return type(value) in numbers if type(default) in numbers else isinstance(value, type(default))


def _flatten_config(
    data: dict[str, object],
    prefix: str = "",
) -> dict[str, object]:
    flattened: dict[str, object] = {}
    for key, value in data.items():
        dotted_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and value:
            flattened.update(
                _flatten_config(cast(dict[str, object], value), dotted_key)
            )
        else:
            flattened[dotted_key] = value
    return flattened


def _config_changes(
    before: dict[str, object],
    after: dict[str, object],
) -> list[dict[str, object]]:
    previous = _flatten_config(before)
    updated = _flatten_config(after)
    changes: list[dict[str, object]] = []
    for key in sorted(previous.keys() | updated.keys()):
        if (
            key in previous
            and key in updated
            and json.dumps(previous[key], sort_keys=True, ensure_ascii=False)
            == json.dumps(updated[key], sort_keys=True, ensure_ascii=False)
        ):
            continue
        changes.append({
            "key": key,
            "from": previous.get(key),
            "to": updated.get(key),
        })
    return changes


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def version(distribution: str) -> str:
    if distribution == "skryb":
        found = _fast_app_version()
        if found != "unknown":
            return found
    from importlib.metadata import version as dist_version

    return dist_version(distribution)


def _app_version() -> str:
    try:
        return version("skryb")
    except LookupError:
        return "unknown"


class JsonConfigAdapter(ConfigurationStore):

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._data: dict[str, object] = {}
        self._lock = threading.Lock()
        self._dirty = False
        self._loaded_from_disk = False

    def load(self) -> None:
        with self._lock:
            if self._path.exists():
                self._data = deep_merge_config(DEFAULT_CONFIG, load_json_object(self._path))
                self._loaded_from_disk = True
            else:
                self._loaded_from_disk = False
                self._data = copy.deepcopy(DEFAULT_CONFIG)
            self._dirty = False

    def save(self) -> None:
        with self._lock:
            previous = self._history_baseline()
            write_whole(self._path, json.dumps(self._data, indent=2, ensure_ascii=False))
            self._dirty = False
            self._loaded_from_disk = True
            self._record_history(previous)

    def save_if_changed(self) -> None:
        """Persist only when config changed in memory or has never been written to disk."""
        with self._lock:
            needs_write = self._dirty or not self._loaded_from_disk
        if needs_write:
            self.save()

    def get(self, key: str, default: ConfigValue = None) -> ConfigValue:
        with self._lock:
            parts = key.split(".")
            current = self._data
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return default
            return current

    def set(self, key: str, value: ConfigValue) -> None:
        with self._lock:
            parts = key.split(".")
            current = self._data
            for part in parts[:-1]:
                if not isinstance(current.get(part), dict):
                    current[part] = {}
                current = current[part]
            current[parts[-1]] = value
            self._dirty = True

    def get_all(self) -> dict[str, object]:
        with self._lock:
            return copy.deepcopy(self._data)

    def replace_all(self, data: dict[str, object]) -> None:
        with self._lock:
            self._data = copy.deepcopy(data)
            self._dirty = True

    def _history_baseline(self) -> dict[str, object]:
        if not self._path.exists():
            return {}
        try:
            return load_json_object(self._path)
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Config history read failed: %s", exc)
            return copy.deepcopy(self._data)

    def _record_history(self, previous: dict[str, object]) -> None:
        try:
            self._append_history(previous)
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Config history write failed: %s", exc)

    def _append_history(self, previous: dict[str, object]) -> None:
        changes = _config_changes(previous, self._data)
        if not changes:
            return
        entry: dict[str, object] = {
            "at": _utc_now(),
            "session": session_id(),
            "app_version": _app_version(),
            "changes": changes,
        }
        history_path = self._path.with_name(_HISTORY_FILE_NAME)
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        self._trim_history(history_path)

    @staticmethod
    def _trim_history(history_path: Path) -> None:
        with history_path.open("r", encoding="utf-8") as stream:
            newest: deque[str] = deque(
                stream,
                maxlen=_HISTORY_LINE_LIMIT + 1,
            )
        if len(newest) <= _HISTORY_LINE_LIMIT:
            return
        with history_path.open("w", encoding="utf-8") as stream:
            stream.writelines(list(newest)[-_HISTORY_LINE_LIMIT:])
