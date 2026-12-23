"""A dictation whose text is worked out while it is spoken, from the hotkey to the text box and History."""

import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import RecordingCancelledEvent
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.speech_level import boost_quiet_speech
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes.dispatcher import InlineActionDispatcher
from tests.fakes.output import FakeTextOutputHandler
from tests.fakes.recording import FakeAudioRecorder
from tests.fakes.transcription import FakeTranscriptionEngine

BLOCK = 1024


class QuickQwen(FakeTranscriptionEngine):
    """Quick enough to read a recording at every pause; writes how many blocks it read and notes what each call got.

    While ``held``, a run goes on until it is told to stop.
    """

    works_ahead = True

    def __init__(self) -> None:
        super().__init__()
        self.read: list[AudioSegment] = []
        self.known: list[TextSoFar | None] = []
        self.held = False
        self._called = threading.Condition()

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        with self._called:
            self.read.append(AudioSegment(audio.data.copy(), audio.sample_rate))
            self.known.append(so_far)
            self._called.notify_all()
        while self.held and not so_far.drop.value:
            time.sleep(0.001)
        return TranscriptionResult(f"{audio.sample_count // BLOCK} blocks", "en", 1.0, 0.1)

    def wait_for_calls(self, count: int) -> None:
        with self._called:
            assert self._called.wait_for(lambda: len(self.read) >= count, timeout=10)


class Microphone(FakeAudioRecorder):
    """Hands each block over as the real one does, and notes whether it closed at once."""

    def __init__(self) -> None:
        super().__init__()
        self.tails: list[bool] = []
        self.on_close: Callable[[], None] = lambda: None
        self._heard: list[np.ndarray] = []

    def hears(self, level: float, blocks: int) -> None:
        for _ in range(blocks):
            self._heard.append(np.full(BLOCK, level, np.float32))
            if self.captured_on_frame is not None:
                self.captured_on_frame(self._heard[-1])

    def stop_recording(self, tail: bool = True) -> AudioSegment | None:
        self.tails.append(tail)
        self.on_close()
        self.will_return(AudioSegment(np.concatenate(self._heard), 16000))
        return super().stop_recording(tail)


class Desk:
    """The use case with a microphone, an engine that is quick enough, a text box and History."""

    def __init__(
        self, on_transcription_starting: Callable[[], None] = lambda: None,
        prepare_audio: Callable[[AudioSegment], AudioSegment] = lambda audio: audio,
    ) -> None:
        self.microphone, self.engine, self.typed = Microphone(), QuickQwen(), FakeTextOutputHandler()
        self.history = MagicMock(spec=SessionDiagnostics)
        self.events = SimpleEventBus()
        self.state = AppStateMachine(self.events, initial_state=AppState.IDLE)
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=self.engine, output=self.typed,
            state_machine=self.state, event_bus=self.events,
            action_dispatcher=InlineActionDispatcher(), diagnostics=self.history,
            on_transcription_starting=on_transcription_starting, prepare_audio=prepare_audio,
        )


def _workers() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "work-ahead"]


def _work_ends_by_itself() -> bool:
    for worker in _workers():
        worker.join(timeout=10)
    return not _workers()


def test_history_keeps_exactly_the_audio_the_text_was_read_from() -> None:
    desk = Desk()
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.microphone.hears(0.002, 40)
    desk.engine.wait_for_calls(1)

    desk.skryb.on_hotkey_activated()

    assert desk.typed.outputs == ["17 blocks"]
    assert len(desk.engine.read) == 1
    saved = desk.history.transcription_finished.call_args.args[0]
    assert np.array_equal(saved.data, desk.engine.read[0].data)
    assert desk.microphone.tails == [False]


@pytest.mark.parametrize(("silence", "text"), [
    pytest.param(40, "22 blocks", id="text from the last pause"),
    pytest.param(0, "20 blocks", id="text made after the stop key"),
])
def test_with_quiet_speech_made_louder_the_text_still_comes_from_exactly_the_saved_audio(silence: int, text: str) -> None:
    desk = Desk(prepare_audio=boost_quiet_speech)
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.03, 15)
    desk.microphone.hears(0.06, 5)
    desk.microphone.hears(0.002, silence)

    desk.skryb.on_hotkey_activated()

    assert desk.typed.outputs == [text]
    saved = desk.history.transcription_finished.call_args.args[0]
    assert np.array_equal(desk.engine.read[-1].data, boost_quiet_speech(saved).data)


def test_the_text_box_is_read_from_the_stop_key_on_because_the_text_can_be_ready_when_the_microphone_closes() -> None:
    order: list[str] = []
    desk = Desk(on_transcription_starting=lambda: order.append("text box read"))
    desk.microphone.on_close = lambda: order.append("microphone closed")
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)

    desk.skryb.on_hotkey_activated()

    assert order == ["text box read", "microphone closed"]
    assert desk.typed.outputs == ["15 blocks"]


def test_pausing_has_everything_said_so_far_read_at_once_and_resuming_adds_to_it() -> None:
    desk = Desk()
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.skryb.on_pause_toggled()
    desk.engine.wait_for_calls(1)
    desk.skryb.on_pause_toggled()
    desk.microphone.hears(0.2, 5)
    desk.skryb.on_pause_toggled()
    desk.engine.wait_for_calls(2)

    desk.skryb.on_hotkey_activated()

    assert [audio.sample_count // BLOCK for audio in desk.engine.read] == [15, 20]
    assert desk.typed.outputs == ["20 blocks"]


def test_a_history_retry_while_they_speak_does_not_share_what_can_stop_the_recordings_own_runs(tmp_path: Path) -> None:
    saved = tmp_path / "0007.wav"
    with wave.open(str(saved), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(np.full(BLOCK * 50, 3000, dtype="<i2").tobytes())
    desk = Desk()
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.microphone.hears(0.002, 2)
    desk.engine.wait_for_calls(1)
    retried: list[str | Exception] = []

    desk.skryb.retranscribe(saved, retried.append)
    desk.skryb.on_cancel()

    assert retried == ["50 blocks"]
    assert desk.engine.known[0] is not None
    assert desk.engine.known[1] is None
    assert _work_ends_by_itself()


def test_cancelling_types_nothing_leaves_nothing_working_and_keeps_the_whole_recording_for_a_retry() -> None:
    desk = Desk()
    cancelled: list[RecordingCancelledEvent] = []
    desk.events.subscribe(RecordingCancelledEvent, cancelled.append)
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.microphone.hears(0.002, 10)

    desk.skryb.on_cancel()

    assert desk.typed.outputs == []
    assert _work_ends_by_itself()
    assert [event.recoverable for event in cancelled] == [True]
    desk.skryb.retry_last_recording()
    assert desk.typed.outputs == ["25 blocks"]


@pytest.mark.parametrize("ending", ["Esc", "nothing in it", "the microphone does not close"])
def test_a_recording_that_comes_to_nothing_stops_the_run_it_has_under_way(ending: str) -> None:
    desk = Desk()
    desk.engine.held = True
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.microphone.hears(0.002, 2)
    desk.engine.wait_for_calls(1)
    if ending == "nothing in it":
        desk.microphone.stop_recording = lambda tail=True: None
    elif ending == "the microphone does not close":
        desk.microphone.will_fail_stop(RuntimeError("The device is gone."))

    desk.skryb.on_cancel() if ending == "Esc" else desk.skryb.on_hotkey_activated()

    assert _work_ends_by_itself()
    assert desk.typed.outputs == []


def test_a_retry_reads_the_text_box_again_and_never_goes_by_what_a_stray_tap_left_behind() -> None:
    reads: list[str] = []
    desk = Desk(on_transcription_starting=lambda: reads.append("text box"))
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.skryb.on_cancel()
    assert reads == []

    desk.skryb.retry_last_recording()

    assert reads == ["text box"]


def test_a_recording_that_ended_some_other_way_is_not_read_on_beside_the_next_one() -> None:
    assert _work_ends_by_itself()
    desk = Desk()
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    [left_behind] = _workers()
    desk.state.transition_to(AppState.IDLE)

    desk.skryb.on_hotkey_activated()

    left_behind.join(timeout=10)
    assert not left_behind.is_alive()
    desk.skryb.on_cancel()
    assert _work_ends_by_itself()


def test_letting_go_before_the_microphone_sends_anything_leaves_nothing_waiting_to_read() -> None:
    desk = Desk()
    desk.microphone.wait_for_sound = lambda seconds: desk.skryb.on_hotkey_deactivated()
    desk.microphone.stop_recording = lambda tail=True: None

    desk.skryb.on_hotkey_activated()

    assert _work_ends_by_itself()
    assert desk.engine.read == []


def test_closing_the_app_mid_recording_stops_the_reading_before_the_engine_goes() -> None:
    desk = Desk()
    working_when_disposed: list[int] = []
    desk.engine.dispose = lambda: working_when_disposed.append(len(_workers()))
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 60)

    desk.skryb.dispose()

    assert working_when_disposed == [0]


def test_an_engine_that_reads_only_at_pauses_is_left_alone_while_they_talk_on() -> None:
    desk = Desk()
    desk.engine.works_ahead_only_at_pauses = True
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 60)
    desk.microphone.hears(0.002, 40)
    desk.engine.wait_for_calls(1)

    desk.skryb.on_hotkey_activated()

    assert [audio.sample_count // BLOCK for audio in desk.engine.read] == [62]
    assert desk.typed.outputs == ["62 blocks"]


def test_an_engine_too_slow_for_it_is_left_alone_until_the_stop_key() -> None:
    desk = Desk()
    desk.engine.works_ahead = False
    desk.skryb.on_hotkey_activated()
    desk.microphone.hears(0.2, 15)
    desk.microphone.hears(0.002, 40)
    assert desk.engine.read == []

    desk.skryb.on_hotkey_activated()

    assert desk.typed.outputs == ["55 blocks"]
    assert desk.microphone.tails == [True]
