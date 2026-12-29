import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from skryb.bootstrap import _profile_session_context
from skryb.core.action_dispatcher import ActionDispatcher
from skryb.core.event_bus import SimpleEventBus
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.profiler import PROFILE_FILE_NAME, PROFILE_FORMAT, LatencyProfiler
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase


class _InlineDispatcher(ActionDispatcher):
    def dispatch(self, action) -> None:
        action()


def _read_lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_disabled_profiler_creates_no_file_and_never_reads_context(tmp_path: Path) -> None:
    context_calls = 0

    def context() -> dict[str, object]:
        nonlocal context_calls
        context_calls += 1
        return {"model": "cohere"}

    path = tmp_path / PROFILE_FILE_NAME
    profiler = LatencyProfiler(path, enabled=lambda: False, session_context=context)

    profiler.note_shortcut_triggered(0.1)
    profiler.note_copilot_repeat_ignored()
    profiler.record_dictation({"outcome": "completed"})
    profiler.record_hotkey_anomaly("late_hook", late_by_ms=80)
    profiler.record_pill_show(scale=1.5, prepare_ms=12.3, cold=True)
    profiler.record_engine_event("engine_loaded", seconds=0.5)

    assert not path.exists()
    assert context_calls == 0


def test_enabled_profiler_writes_header_once_and_respects_live_toggle(tmp_path: Path) -> None:
    on = True
    now = [10.0]
    path = tmp_path / PROFILE_FILE_NAME
    profiler = LatencyProfiler(
        path,
        enabled=lambda: on,
        session_context=lambda: {"model": "cohere-transcribe-2.0", "screen_scale": 1.5},
        clock=lambda: now[0],
    )

    profiler.note_copilot_repeat_ignored()
    profiler.note_copilot_repeat_ignored()
    profiler.record_dictation({"outcome": "completed", "audio_seconds": 4.2, "word_count": 9})
    profiler.record_pill_show(scale=1.5, prepare_ms=0.95, cold=False)
    profiler.record_hotkey_anomaly("late_hook", late_by_ms=70)
    # Second late_hook within 1s is rate-limited.
    now[0] += 0.2
    profiler.record_hotkey_anomaly("late_hook", late_by_ms=85)
    # Turning off stops writes immediately.
    on = False
    profiler.record_dictation({"outcome": "completed", "audio_seconds": 1.0, "word_count": 2})

    events = _read_lines(path)
    assert [e["event"] for e in events] == ["profile_session", "dictation", "pill_show", "hotkey_anomaly"]
    assert events[0]["format"] == PROFILE_FORMAT
    assert events[0]["screen_scale"] == 1.5
    assert events[1]["copilot_f23_repeats_ignored"] == 2
    assert events[2] == {
        "event": "pill_show", "at": events[2]["at"], "scale": 1.5, "prepare_ms": 0.95, "cold": False,
    }
    assert events[3]["kind"] == "late_hook"
    assert events[3]["late_by_ms"] == 70


def test_profiler_swallows_write_failures_without_breaking_dictation(tmp_path: Path, app_caplog) -> None:
    # Point at a directory so opening it as a file fails with OSError.
    bad_path = tmp_path / "already_a_dir"
    bad_path.mkdir()
    profiler = LatencyProfiler(bad_path, enabled=lambda: True, session_context=lambda: {})

    profiler.record_dictation({"outcome": "completed"})

    assert "Profile write failed" in app_caplog.text


def test_use_case_records_full_start_and_stop_spans_with_zero_dictated_text(tmp_path: Path) -> None:
    secret_phrase = "top secret dictation phrase never logged"
    path = tmp_path / PROFILE_FILE_NAME
    profiler = LatencyProfiler(path, enabled=lambda: True, session_context=lambda: {"os": "Windows-11"})
    bus = SimpleEventBus()
    sm = AppStateMachine(bus, initial_state=AppState.IDLE)

    audio = AudioSegment(np.full(16_000 * 2, 0.2, dtype=np.float32), 16_000)
    recorder = MagicMock()
    recorder.wait_for_sound.return_value = True
    recorder.stop_recording.return_value = audio

    engine = SimpleNamespace(
        works_ahead=False,
        encoder_device="NPU",
        second_reader=None,
        recording_begins=lambda: None,
        is_resting=lambda: False,
        transcribe=lambda _a: TranscriptionResult(secret_phrase, "en", 0.99, 0.12),
    )
    diagnostics = MagicMock()
    diagnostics.active_model = "cohere-transcribe-2.0"
    diagnostics.active_engine = "openvino_cohere"
    diagnostics.active_device = "NPU"
    diagnostics.estimate_transcription_seconds.return_value = 0.2

    use_case = RecordAndTranscribeUseCase(
        recorder=recorder,
        engine=engine,
        output=MagicMock(),
        state_machine=sm,
        event_bus=bus,
        action_dispatcher=_InlineDispatcher(),
        diagnostics=diagnostics,
        profiler=profiler,
    )

    profiler.note_shortcut_triggered(0.005)
    use_case.on_hotkey_activated()
    profiler.note_shortcut_triggered(0.008)
    use_case.on_hotkey_activated()

    raw_text = path.read_text(encoding="utf-8")
    assert secret_phrase not in raw_text
    events = _read_lines(path)
    assert [e["event"] for e in events] == ["profile_session", "dictation"]
    dictation = events[1]
    assert dictation["outcome"] == "completed"
    assert dictation["model"] == "cohere-transcribe-2.0"
    assert dictation["engine"] == "openvino_cohere"
    assert dictation["device"] == "NPU"
    assert dictation["word_count"] == 6
    assert dictation["start"]["hotkey_late_ms"] == 5.0
    assert dictation["stop"]["hotkey_late_ms"] == 8.0
    assert dictation["stop"]["engine_ms"] == 120.0
    assert dictation["start"]["total_start_ms"] >= 0.0
    assert dictation["stop"]["total_stop_to_typed_ms"] >= 0.0


def test_profiler_creates_missing_session_directory_on_first_write(tmp_path: Path) -> None:
    path = tmp_path / "diagnostics" / "deferred-session" / PROFILE_FILE_NAME
    profiler = LatencyProfiler(path, enabled=lambda: True, session_context=lambda: {"app_version": "0.40.0"})

    profiler.record_pill_show(scale=1.5, prepare_ms=2.1, cold=True)

    events = _read_lines(path)
    assert [e["event"] for e in events] == ["profile_session", "pill_show"]
    assert events[1]["scale"] == 1.5


def test_the_first_line_describes_this_pc() -> None:
    described = _profile_session_context(MagicMock(), MagicMock(), lambda: None)

    assert described["cpu_logical"]
