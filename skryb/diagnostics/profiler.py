"""Opt-in performance and latency profiling for diagnosing slowdowns on any PC.

Off by default. When turned on in Settings, writes structured millisecond timing
breakdowns for each dictation (start path, microphone wake, work-ahead runs and
cache hits, stop-to-paste path), engine loads/wakes, pill renders, and hotkey
hook anomalies to ``profile.jsonl`` in the session diagnostics folder.

Never records dictated text, audio, window titles, or typed letters.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

from skryb.core.timestamps import utc_iso, utc_now
from skryb.diagnostics.jsonl import JsonlWriter

_logger = logging.getLogger(__name__)

PROFILE_FILE_NAME = "profile.jsonl"
PROFILE_FORMAT = "skryb-profile/1"
# Rate-limit repetitive hook delay spikes so a busy burst doesn't flood the file.
_ANOMALY_MIN_INTERVAL_SECONDS = 1.0


def _always_off() -> bool:
    return False


def _empty_context() -> dict[str, object]:
    return {}


class LatencyProfiler:
    """Zero-overhead-when-off structured JSONL latency profiler for one Skryb session."""

    def __init__(
        self,
        path: Path | None,
        enabled: Callable[[], bool] = _always_off,
        session_context: Callable[[], dict[str, object]] = _empty_context,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._path = path
        self._enabled = enabled
        self._session_context = session_context
        self._clock = clock
        self._writer = JsonlWriter(path) if path is not None else None
        self._lock = threading.Lock()
        self._header_written = False
        self._last_hotkey_at = 0.0
        self._last_hotkey_late_ms = 0.0
        self._last_anomaly_at: dict[str, float] = {}
        self._copilot_repeats_ignored = 0

    @classmethod
    def disabled(cls) -> LatencyProfiler:
        return cls(None, _always_off, _empty_context)

    def is_enabled(self) -> bool:
        return self._writer is not None and self._enabled()

    def note_shortcut_triggered(self, late_by_seconds: float) -> None:
        """Remember when a shortcut fired on the hook thread so dispatch delay can be measured."""
        now = self._clock()
        late_ms = max(0.0, late_by_seconds * 1000.0)
        with self._lock:
            self._last_hotkey_at = now
            self._last_hotkey_late_ms = late_ms
        if self.is_enabled() and late_ms >= 30.0:
            self.record_hotkey_anomaly("late_shortcut", late_by_ms=round(late_ms, 1))

    def consume_shortcut_trigger(self) -> tuple[float, float]:
        """Return ``(triggered_at, late_ms)`` from the most recent shortcut, or ``(0.0, 0.0)``."""
        with self._lock:
            at, late_ms = self._last_hotkey_at, self._last_hotkey_late_ms
            self._last_hotkey_at = 0.0
            self._last_hotkey_late_ms = 0.0
            return at, late_ms

    def note_copilot_repeat_ignored(self) -> None:
        if not self.is_enabled():
            return
        with self._lock:
            self._copilot_repeats_ignored += 1

    def take_copilot_repeats_ignored(self) -> int:
        with self._lock:
            count, self._copilot_repeats_ignored = self._copilot_repeats_ignored, 0
            return count

    def record_dictation(self, record: dict[str, object]) -> None:
        if not self.is_enabled():
            return
        copilot_repeats = self.take_copilot_repeats_ignored()
        payload: dict[str, object] = {
            "event": "dictation",
            "at": utc_iso(utc_now()),
            **record,
        }
        if copilot_repeats:
            payload["copilot_f23_repeats_ignored"] = copilot_repeats
        self._append(payload)

    def record_hotkey_anomaly(self, kind: str, **details: object) -> None:
        if not self.is_enabled():
            return
        now = self._clock()
        with self._lock:
            if kind == "late_hook" and now - self._last_anomaly_at.get(kind, float("-inf")) < _ANOMALY_MIN_INTERVAL_SECONDS:
                return
            self._last_anomaly_at[kind] = now
        self._append({
            "event": "hotkey_anomaly",
            "at": utc_iso(utc_now()),
            "kind": kind,
            **details,
        })

    def record_pill_show(self, *, scale: float, prepare_ms: float, cold: bool) -> None:
        if not self.is_enabled():
            return
        self._append({
            "event": "pill_show",
            "at": utc_iso(utc_now()),
            "scale": scale,
            "prepare_ms": round(prepare_ms, 2),
            "cold": cold,
        })

    def record_engine_event(self, kind: str, **details: object) -> None:
        if not self.is_enabled():
            return
        self._append({
            "event": kind,
            "at": utc_iso(utc_now()),
            **details,
        })

    def _append(self, event: dict[str, object]) -> None:
        if self._writer is None:
            return
        with self._lock:
            if not self._header_written:
                self._write_header_locked()
            self._write_event_locked(event)

    def _write_header_locked(self) -> None:
        context = self._collect_context()
        header: dict[str, object] = {
            "event": "profile_session",
            "format": PROFILE_FORMAT,
            "at": utc_iso(utc_now()),
            **context,
        }
        if self._write_event_locked(header):
            self._header_written = True

    def _collect_context(self) -> dict[str, object]:
        try:
            return dict(self._session_context())
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Profile session context failed: %s", exc)
            return {}

    def _write_event_locked(self, event: dict[str, object]) -> bool:
        try:
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
            self._writer.append(event)
            return True
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Profile write failed for %s: %s", event.get("event"), exc)
            return False


NULL_PROFILER = LatencyProfiler.disabled()
