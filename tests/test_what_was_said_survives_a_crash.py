"""Skryb crashes, closes or loses its model before a dictation has its text. The next start still has what was said."""

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.action_dispatcher import ActionDispatcher, ThreadedActionDispatcher
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import DictationBroughtBackEvent
from skryb.core.paths import AppPaths
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.history.entries import FAILED, load_history
from skryb.recording.audio_segment import AudioSegment, load_recording
from skryb.recording.unfinished import UnfinishedRecording, bring_back, unfinished_file
from skryb.transcription.engine_factory import build_engine_registry
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from skryb.tray.app import SystemTrayApp
from tests.fakes import (
    FakeAudioRecorder, FakeConfig, FakeTextOutputHandler, FakeTranscriptionEngine, InlineActionDispatcher, RecordingEventBus,
)
from tests.fakes.hardware import FakeHardwareDetector

REPO = Path(__file__).resolve().parents[1]
RATE = 16000
BLOCK = 1024
SAID = "Können wir das auf Dienstag, 14:30 Uhr verschieben?"
THE_START_THAT_CRASHED = "20261222T091500Z-9f8e7d6c"


def _sound(seconds: float, after: float = 0.0) -> np.ndarray:
    """Sound that tells for every sample when it was said, which 16 bits hold exactly."""
    first = round(after * RATE)
    return ((np.arange(first, first + round(seconds * RATE)) % 30011) - 15005).astype(np.float32) / 32768


def _until(happened: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not happened():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.001)


class Desk:
    """Skryb for somebody who saves their dictations, if the test doesn't say otherwise, with a microphone the test talks into."""

    def __init__(
        self, folder: Path, threads: ActionDispatcher | None = None, piece_seconds: float = 0.01, saves: bool = True,
        **settings: object,
    ) -> None:
        self._folder = folder
        self.microphone, self.model, self.typed = FakeAudioRecorder(), FakeTranscriptionEngine(), FakeTextOutputHandler()
        self.model.will_return(TranscriptionResult(SAID, "de", 1.0, 0.1))
        self.history = MagicMock(spec=SessionDiagnostics)
        if not saves:
            self.history.transcription_finished.return_value = None
        self.events = RecordingEventBus()
        self.state = AppStateMachine(self.events)
        self._said = 0.0
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=self.model, output=self.typed, state_machine=self.state,
            event_bus=self.events, action_dispatcher=threads or InlineActionDispatcher(), diagnostics=self.history,
            unfinished_recording=lambda: UnfinishedRecording(
                unfinished_file(folder, THE_START_THAT_CRASHED), piece_seconds=piece_seconds, wanted=lambda: saves,
            ),
            **settings,
        )

    def press(self) -> None:
        self.skryb.on_hotkey_activated()

    def say(self, seconds: float) -> np.ndarray:
        """Into the recording under way, which then holds all of it."""
        sound = _sound(seconds, after=self._said)
        self._said += seconds
        for start in range(0, sound.size, BLOCK):
            self.microphone.captured_on_frame(sound[start:start + BLOCK])
        self.microphone.will_return(AudioSegment(sound, RATE))
        return sound

    def files(self) -> list[Path]:
        return sorted((self._folder / "unfinished").glob("*"))

    def on_disk(self) -> list[np.ndarray]:
        return [np.fromfile(path, "<i2") / np.float32(32768) for path in self.files()]


class NextStart:
    """What Skryb does with it once it runs again, with its real history."""

    def __init__(self, base: Path) -> None:
        self.paths = AppPaths(base=base)
        self.paths.ensure_dirs()
        session = self.paths.diagnostics_dir / "20261223T143000Z-0a1b2c3d"
        session.mkdir()
        self.paths.activate_session(session)
        self.settings = FakeConfig({
            "diagnostics.capture_content": True, "transcription.engine": "native_qwen3_asr", "transcription.device": "cpu",
        })
        self.history = SessionDiagnostics(
            self.paths, self.settings, build_engine_registry(), FakeHardwareDetector(), defer_startup_io=True,
        )

    def bring_back(self) -> tuple[Path, float] | None:
        closed = RuntimeError("Skryb closed before it wrote this down.")
        return bring_back(
            self.paths.diagnostics_dir, self.paths.session_dir.name,
            lambda audio, at: self.history.transcription_finished(audio, closed, at),
        )


def _end_with_the_stop_key(desk: Desk) -> None:
    desk.press()


def _model_that_fails(desk: Desk) -> None:
    desk.model.will_fail(RuntimeError("Out of graphics memory."))
    desk.press()


def _model_that_hears_nothing(desk: Desk) -> None:
    desk.model.will_return(TranscriptionResult("", "de", 0.0, 0.1))
    desk.press()


def _cancel(desk: Desk) -> None:
    desk.skryb.on_cancel()


def _cancel_while_the_microphone_is_stuck(desk: Desk) -> None:
    desk.microphone.will_fail_stop(RuntimeError("Unanticipated host error"))
    desk.skryb.on_cancel()


def _stop_after_a_tap(desk: Desk) -> None:
    desk.microphone.will_return(AudioSegment(_sound(0.05), RATE))
    desk.press()


@pytest.mark.parametrize("end", [
    _end_with_the_stop_key, _model_that_fails, _model_that_hears_nothing, _cancel,
    _cancel_while_the_microphone_is_stuck, _stop_after_a_tap,
], ids=lambda end: end.__name__.strip("_").replace("_", " "))
def test_nothing_is_left_on_disk_once_a_dictation_is_over(tmp_path: Path, end: Callable[[Desk], None]) -> None:
    desk = Desk(tmp_path)
    there_when_history_got_it: list[int] = []
    for kept in (desk.history.transcription_finished, desk.history.recording_cancelled):
        kept.side_effect = lambda *_args, **_kwargs: there_when_history_got_it.append(len(desk.files()))
    desk.press()
    desk.say(3.0)
    _until(lambda: desk.files() != [])

    end(desk)

    _until(lambda: desk.files() == [])
    assert set(there_when_history_got_it) <= {1}
    assert desk.state.state is AppState.IDLE


def test_a_microphone_that_sends_no_sound_leaves_no_file(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    desk.microphone.wait_for_sound = lambda seconds: False

    desk.press()

    assert desk.state.state is AppState.IDLE
    assert desk.files() == []


def test_live_text_puts_no_sound_on_disk_as_its_words_are_typed_already(tmp_path: Path) -> None:
    asked = MagicMock()
    live = MagicMock()
    skryb = RecordAndTranscribeUseCase(
        recorder=FakeAudioRecorder(), engine=FakeTranscriptionEngine(), output=FakeTextOutputHandler(),
        state_machine=AppStateMachine(SimpleEventBus()), event_bus=SimpleEventBus(),
        action_dispatcher=InlineActionDispatcher(), diagnostics=MagicMock(spec=SessionDiagnostics),
        streaming_controller=live, is_streaming_mode=lambda: True, unfinished_recording=asked,
    )

    skryb.on_hotkey_activated()
    skryb.on_hotkey_activated()

    live.start.assert_called_once()
    live.stop.assert_called_once()
    asked.assert_not_called()


def test_quitting_in_the_middle_of_a_sentence_keeps_every_word_of_it(tmp_path: Path) -> None:
    desk = Desk(tmp_path, piece_seconds=60.0)
    desk.press()
    said = desk.say(4.3)

    desk.skryb.dispose()

    assert len(desk.on_disk()) == 1 and np.array_equal(desk.on_disk()[0], said)


@pytest.mark.parametrize("skryb_is_closed", [True, False])
def test_a_text_that_never_comes_leaves_the_whole_recording_from_the_stop_key_on(tmp_path: Path, skryb_is_closed: bool) -> None:
    desk, answered = Desk(tmp_path, ThreadedActionDispatcher(), piece_seconds=60.0), threading.Event()
    desk.model.transcribe = lambda audio: answered.wait(10) and TranscriptionResult(SAID, "de", 1.0, 0.1)
    desk.press()
    _until(lambda: desk.state.state is AppState.RECORDING)
    said = desk.say(2.6)
    desk.press()

    _until(lambda: desk.state.state is AppState.TRANSCRIBING)
    if skryb_is_closed:
        desk.skryb.dispose()
    _until(lambda: [sound.size for sound in desk.on_disk()] == [said.size])

    assert np.array_equal(desk.on_disk()[0], said)
    answered.set()


def test_a_microphone_that_cannot_be_closed_leaves_what_it_heard_for_the_next_start(tmp_path: Path) -> None:
    desk = Desk(tmp_path, piece_seconds=60.0)
    desk.press()
    said = desk.say(3.0)
    desk.microphone.will_fail_stop(RuntimeError("Unanticipated host error"))

    desk.press()

    _until(lambda: [sound.size for sound in desk.on_disk()] == [said.size])
    assert np.array_equal(desk.on_disk()[0], said)


def test_the_next_dictation_has_a_file_of_its_own_while_the_last_text_is_still_worked_out(tmp_path: Path) -> None:
    desk, may_answer = Desk(tmp_path, ThreadedActionDispatcher()), threading.Semaphore(0)
    desk.model.transcribe = lambda audio: may_answer.acquire(timeout=10) and TranscriptionResult(SAID, "de", 1.0, 0.1)
    said = []
    for _ in range(2):
        desk.press()
        _until(lambda: desk.state.state is AppState.RECORDING)
        said.append(desk.say(1.5))
        desk.press()
        _until(lambda: desk.state.state is AppState.TRANSCRIBING)
    _until(lambda: [sound.size for sound in desk.on_disk()] == [sound.size for sound in said])
    assert all(np.array_equal(kept, sound) for kept, sound in zip(desk.on_disk(), said, strict=True))
    first, second = desk.files()

    may_answer.release()
    _until(lambda: not first.exists())
    assert second.exists()

    may_answer.release()
    _until(lambda: not second.exists())
    assert desk.typed.outputs == [SAID, SAID]


def quit_before_the_text_is_there(folder: str, seconds_after_the_stop_key: str) -> None:
    """Runs in a process of its own: Skryb is closed from its menu while the model still works on what was said."""
    desk, menu = Desk(Path(folder), ThreadedActionDispatcher(), piece_seconds=60.0), {}
    desk.model.transcribe = lambda audio: threading.Event().wait()
    SystemTrayApp(
        use_case=desk.skryb, state_machine=desk.state, event_bus=SimpleEventBus(), hotkey_listener=MagicMock(),
        tray_factory=lambda **clicked: menu.update(clicked) or MagicMock(),
    ).run()
    desk.press()
    _until(lambda: desk.state.state is AppState.RECORDING)
    desk.say(7.3)
    desk.press()
    _until(lambda: desk.state.state is AppState.TRANSCRIBING)
    time.sleep(float(seconds_after_the_stop_key))
    menu["on_quit_clicked"]()


@pytest.mark.skipif(sys.platform != "win32", reason="Skryb ends itself in Windows' own way, and runs nowhere else")
@pytest.mark.parametrize("seconds_after_the_stop_key", ["0", "0.5"])
def test_quitting_between_the_stop_key_and_the_text_offers_every_word_of_it_at_the_next_start(
    tmp_path: Path, seconds_after_the_stop_key: str,
) -> None:
    from skryb import bootstrap

    next_start, offered, bus, nobody = NextStart(tmp_path), [], SimpleEventBus(), MagicMock()
    bus.subscribe(DictationBroughtBackEvent, offered.append)
    nobody.is_dictating.return_value = False
    closed = subprocess.run(
        [sys.executable, "-c",
         "import sys, tests.test_what_was_said_survives_a_crash as crash; crash.quit_before_the_text_is_there(*sys.argv[1:])",
         str(next_start.paths.diagnostics_dir), seconds_after_the_stop_key],
        cwd=REPO, env={**os.environ, "APPDATA": str(tmp_path)}, timeout=60,
    )
    assert closed.returncode == 0

    bootstrap._bring_back_unfinished(next_start.settings, next_start.paths, next_start.history, nobody, bus)

    event, = offered
    assert np.array_equal(load_recording(event.recording).data, _sound(7.3))
    entry, = load_history(next_start.paths.diagnostics_dir)
    assert (entry.audio_path, entry.status) == (event.recording, FAILED)


def talk_until_killed(folder: str) -> None:
    """Runs in a process of its own: talks on and on, and prints how many seconds it has said."""
    desk = Desk(Path(folder), piece_seconds=0.05)
    desk.press()
    for tenths in range(1, 10_000):
        desk.say(0.1)
        print(tenths / 10, flush=True)
        time.sleep(0.005)


def test_a_skryb_killed_in_the_middle_of_a_sentence_has_it_in_history_at_the_next_start_to_play_and_to_type(
    tmp_path: Path,
) -> None:
    next_start = NextStart(tmp_path)
    folder = next_start.paths.diagnostics_dir
    talking = subprocess.Popen(
        [sys.executable, "-c", "import sys, tests.test_what_was_said_survives_a_crash as crash; crash.talk_until_killed(sys.argv[1])",
         str(folder)],
        cwd=REPO, stdout=subprocess.PIPE, text=True,
    )

    def seconds_on_disk() -> float:
        return sum(path.stat().st_size for path in folder.glob("unfinished/*")) / (2 * RATE)  # 16 bits a sample

    while seconds_on_disk() < 1 and talking.stdout.readline():
        pass
    on_disk = seconds_on_disk()
    talking.kill()
    talking.communicate()

    newest = next_start.bring_back()

    assert newest is not None
    recording, seconds = newest
    assert seconds >= on_disk
    entry, = load_history(folder)
    assert (entry.status, entry.error) == (FAILED, "Skryb closed before it wrote this down.")
    assert entry.audio_path == recording and entry.audio_seconds == seconds
    assert np.array_equal(load_recording(recording).data, _sound(seconds))
    assert next_start.bring_back() is None and len(load_history(folder)) == 1

    desk = Desk(tmp_path / "another desk")
    desk.skryb.transcribe_saved(recording)

    assert np.array_equal(desk.model.transcribe_calls[0].data, _sound(seconds))
    assert desk.typed.outputs == [SAID]
