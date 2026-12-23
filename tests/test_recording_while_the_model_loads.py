"""A dictation that begins before the first model is there, from the shortcut to the text box and the window."""

import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.events import (
    EngineLoadFailedEvent,
    RecordingStartedEvent,
    SessionChange,
    SessionChangedEvent,
    TranscriptionEmptyEvent,
    TranscriptionFailedEvent,
)
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.recording_cue_player import EngineReadyBeeper
from skryb.recording.speech_level import is_silent_or_accidental_tap
from skryb.transcription.placeholder_engine import PlaceholderEngine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from skryb.ui.event_hub import EventHub
from tests.fakes import (
    DeferredActionDispatcher,
    FakeAudioRecorder,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    RecordingEventBus,
)

SAID = "Können wir das Treffen auf Dienstag, 14:30 Uhr verschieben?"


def _sound(seconds: float, loudness: float = 0.1) -> AudioSegment:
    return AudioSegment(np.full(round(seconds * 16000), loudness, np.float32), 16000)


def _model() -> FakeTranscriptionEngine:
    model = FakeTranscriptionEngine()
    model.will_return(TranscriptionResult(SAID, "de", 1.0, 0.1))
    return model


class StartingUp:
    """Skryb with its tray up and the first model still loading."""

    def __init__(self) -> None:
        self.events = RecordingEventBus()
        self.state = AppStateMachine(self.events, initial_state=AppState.LOADING)
        self.microphone, self.typed = FakeAudioRecorder(), FakeTextOutputHandler()
        self.chime = MagicMock()
        EngineReadyBeeper(self.events, self.chime)
        self.window = EventHub(self.events)
        self.window.use(MagicMock(), model="qwen3-asr-1.7b", loading=True)
        self.threads = DeferredActionDispatcher()
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=PlaceholderEngine(), output=self.typed,
            state_machine=self.state, event_bus=self.events, action_dispatcher=self.threads,
            diagnostics=MagicMock(spec=SessionDiagnostics), is_silent=is_silent_or_accidental_tap,
        )

    def press(self) -> None:
        self.skryb.on_hotkey_activated()
        self.threads.drain_next()

    def dictate(self, sound: AudioSegment) -> None:
        """Press, talk, press. The text is left for *work_it_out*."""
        self.microphone.will_return(sound)
        self.press()
        self.press()

    def work_it_out(self) -> threading.Thread:
        worker = threading.Thread(target=self.threads.drain_all, daemon=True)
        worker.start()
        return worker

    def model_arrives(self) -> None:
        """What the thread that loads the model does last; tests/test_bootstrap.py has the thread itself."""
        self.skryb.set_engine(_model())
        self.state.end_loading()

    def model_fails(self, reason: str) -> None:
        self.events.publish(EngineLoadFailedEvent(model_name="qwen3-asr-1.7b", error=reason))
        self.state.end_loading(failed=True)

    def failures(self) -> list[TranscriptionFailedEvent]:
        return self.events.events_of(TranscriptionFailedEvent)


def test_the_shortcut_records_at_once_even_though_the_model_is_still_loading() -> None:
    desk = StartingUp()

    desk.press()

    assert desk.microphone.is_recording()
    assert desk.state.state is AppState.RECORDING
    assert len(desk.events.events_of(RecordingStartedEvent)) == 1


def test_what_was_said_before_the_model_was_there_waits_for_it_and_is_typed() -> None:
    desk = StartingUp()
    desk.dictate(_sound(2.0))
    worker = desk.work_it_out()
    worker.join(timeout=0.1)
    assert worker.is_alive()
    assert desk.state.state is AppState.TRANSCRIBING

    desk.model_arrives()
    worker.join(timeout=10)

    assert desk.typed.outputs == [SAID]
    assert desk.failures() == []
    assert desk.state.state is AppState.IDLE


def test_everything_said_before_the_model_was_there_is_typed_in_the_order_it_was_said() -> None:
    desk = StartingUp()
    texts = []
    for seconds in (2, 5, 3):
        desk.dictate(_sound(seconds))
        texts.append(threading.Thread(target=desk.threads.pending.pop(), daemon=True))
        texts[-1].start()
    assert desk.typed.outputs == []
    model = FakeTranscriptionEngine()
    model.transcribe = lambda audio: TranscriptionResult(f"{audio.duration_seconds:.0f} seconds", "en", 1.0, 0.1)

    desk.skryb.set_engine(model)
    desk.state.end_loading()
    for text in texts:
        text.join(timeout=10)

    assert desk.typed.outputs == ["2 seconds", "5 seconds", "3 seconds"]
    assert desk.state.state is AppState.IDLE


def test_a_model_that_arrives_in_the_middle_of_a_recording_leaves_it_alone_and_reads_it_afterwards() -> None:
    desk = StartingUp()
    desk.microphone.will_return(_sound(6.0))
    desk.press()

    desk.model_arrives()

    assert desk.state.state is AppState.RECORDING
    assert desk.microphone.is_recording()
    desk.chime.play_ready.assert_not_called()
    desk.press()
    desk.threads.drain_all()
    assert desk.typed.outputs == [SAID]


def test_a_model_that_arrives_while_the_microphone_still_opens_is_taken() -> None:
    desk = StartingUp()
    desk.microphone.will_return(_sound(2.0))
    desk.microphone.wait_for_sound = lambda _seconds: desk.model_arrives() or True

    desk.press()
    desk.press()
    desk.threads.drain_all()

    assert desk.typed.outputs == [SAID]


def test_the_window_says_ready_after_a_dictation_that_began_before_the_model_was_there() -> None:
    desk = StartingUp()
    desk.dictate(_sound(2.0))
    desk.model_arrives()

    desk.threads.drain_all()

    status = desk.window.engine_status()
    assert (status["ready"], status["loading"], status["error"]) == (True, False, None)


@pytest.mark.parametrize("sound", [
    pytest.param(None, id="nothing"), pytest.param(_sound(0.05), id="a brush of the key"),
    pytest.param(_sound(3.0, loudness=0.0), id="three silent seconds"),
])
def test_a_recording_with_nothing_in_it_leaves_skryb_loading_not_ready(sound: AudioSegment | None) -> None:
    desk = StartingUp()

    desk.dictate(sound)

    assert desk.state.state is AppState.LOADING
    assert desk.window.engine_status()["ready"] is False
    desk.model_arrives()
    assert desk.state.state is AppState.IDLE
    desk.chime.play_ready.assert_called_once()
    assert desk.window.engine_status()["ready"] is True


def test_a_recording_cancelled_while_the_model_loads_can_still_be_transcribed_once_it_is_there() -> None:
    desk = StartingUp()
    desk.microphone.will_return(_sound(4.0))
    desk.press()
    desk.skryb.on_cancel()
    desk.threads.drain_next()
    assert desk.state.state is AppState.LOADING

    desk.skryb.retry_last_recording()
    worker = desk.work_it_out()
    desk.model_arrives()
    worker.join(timeout=10)

    assert desk.typed.outputs == [SAID]


def test_a_quiet_recording_made_while_the_model_loads_is_kept_to_be_tried_again() -> None:
    desk = StartingUp()
    desk.dictate(_sound(8.0, loudness=0.0005))
    desk.model_arrives()
    desk.threads.drain_all()

    [empty] = desk.events.events_of(TranscriptionEmptyEvent)
    assert empty.recoverable
    desk.skryb.retry_last_recording()
    desk.threads.drain_all()
    assert desk.typed.outputs == [SAID]


def test_what_was_said_is_kept_when_the_model_fails_in_the_middle_of_a_recording() -> None:
    desk = StartingUp()
    desk.microphone.will_return(_sound(12.0))
    desk.press()

    desk.model_fails("The model isn't completely downloaded.")

    assert desk.state.state is AppState.RECORDING
    assert desk.microphone.is_recording()

    desk.press()
    desk.threads.drain_all()
    assert desk.typed.outputs == []
    [lost] = desk.failures()
    assert lost.recoverable
    assert lost.error == "The model isn't loaded. Pick one on the Model page."
    status = desk.window.engine_status()
    assert (status["ready"], status["error"]) == (False, "The model isn't completely downloaded.")

    desk.skryb.set_engine(_model())  # the person picks another one
    desk.skryb.retry_last_recording()
    desk.threads.drain_all()
    assert desk.typed.outputs == [SAID]


@pytest.mark.parametrize("left", [SessionChange.LOCKED, SessionChange.ASLEEP])
def test_leaving_the_pc_ends_a_recording_begun_while_the_model_loads_and_its_text_still_comes(left: SessionChange) -> None:
    desk = StartingUp()
    desk.microphone.will_return(_sound(5.0))
    desk.press()

    desk.events.publish(SessionChangedEvent(change=left))
    desk.threads.drain_next()

    assert not desk.microphone.is_recording()
    desk.model_arrives()
    desk.threads.drain_all()
    assert desk.typed.outputs == [SAID]
