"""A model picked in Settings can be ready in the middle of a sentence. It waits until that dictation is over."""

import threading
from unittest.mock import MagicMock

import numpy as np

from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.events import EngineLoadCompletedEvent, EngineLoadFailedEvent
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.audio_segment import AudioSegment
from skryb.settings.engine_hot_swap import EngineHotSwapCoordinator
from skryb.transcription.engine_install import EngineInstaller, make_engine_installer
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes import (
    DeferredActionDispatcher,
    FakeAudioRecorder,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    RecordingEventBus,
)

LONG_ENOUGH_TO_SEE_IT_WAIT = 0.35


class Model(FakeTranscriptionEngine):
    """Answers with its own words, and only as long as it hasn't been let go."""

    def __init__(self, words: str) -> None:
        super().__init__()
        self.will_return(TranscriptionResult(words, "en", 1.0, 0.1))
        self.is_let_go, self.may_go = threading.Event(), threading.Event()
        self.may_go.set()

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        assert not self.dispose_called, "asked for text after it was let go"
        return super().transcribe(audio)

    def dispose(self) -> None:
        super().dispose()
        self.is_let_go.set()
        assert self.may_go.wait(10)


class Desk:
    """Skryb, ready to dictate, with the Settings window open beside it."""

    def __init__(self) -> None:
        self.events = RecordingEventBus()
        self.state = AppStateMachine(self.events)
        self.microphone, self.typed = FakeAudioRecorder(), FakeTextOutputHandler()
        self.microphone.will_return(AudioSegment(np.full(2 * 16000, 0.1, np.float32), 16000))
        self.threads = DeferredActionDispatcher()
        self.old, self.new = Model("Heard by the old model."), Model("Heard by the new model.")
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=self.old, output=self.typed, state_machine=self.state,
            event_bus=self.events, action_dispatcher=self.threads, diagnostics=MagicMock(spec=SessionDiagnostics),
        )
        self.settings_has_an_answer = threading.Event()
        for answer in (EngineLoadCompletedEvent, EngineLoadFailedEvent):
            self.events.subscribe(answer, lambda _event: self.settings_has_an_answer.set())

    def pick_the_new_model(self) -> None:
        """In Settings. It loads in no time here, so all that is left is its wait."""

        def load() -> EngineInstaller:
            return make_engine_installer(self.new, lambda skryb, model: skryb.set_engine(model))

        EngineHotSwapCoordinator(
            self.skryb, self.events, load, ThreadedActionDispatcher(),
        ).start_swap("parakeet-ultra")

    def new_model_waits(self) -> bool:
        return not self.settings_has_an_answer.wait(LONG_ENOUGH_TO_SEE_IT_WAIT)

    def new_model_is_in_use(self) -> bool:
        return (
            self.settings_has_an_answer.wait(10)
            and self.events.events_of(EngineLoadFailedEvent) == []
            and self.skryb.current_engine() is self.new
        )

    def press(self) -> None:
        self.skryb.on_hotkey_activated()
        self.threads.drain_next()

    def dictate(self) -> None:
        self.press()
        self.press()
        self.threads.drain_all()


def test_a_model_that_is_ready_in_the_middle_of_a_recording_is_used_from_the_next_one_on() -> None:
    desk = Desk()
    desk.press()

    desk.pick_the_new_model()
    assert desk.new_model_waits()
    desk.press()
    desk.threads.drain_all()
    assert desk.new_model_is_in_use()
    desk.dictate()

    assert desk.typed.outputs == ["Heard by the old model.", "Heard by the new model."]
    assert desk.old.dispose_called
    assert not desk.new.dispose_called


def test_it_also_waits_for_a_text_that_is_still_being_worked_out() -> None:
    desk = Desk()
    desk.press()
    desk.press()
    assert desk.state.state is AppState.TRANSCRIBING

    desk.pick_the_new_model()
    assert desk.new_model_waits()
    desk.threads.drain_all()

    assert desk.new_model_is_in_use()
    assert desk.typed.outputs == ["Heard by the old model."]


def test_cancelling_the_next_recording_does_not_let_it_in_before_the_older_text_is_typed() -> None:
    desk = Desk()
    desk.press()
    desk.press()
    older = desk.threads.pending.pop()
    desk.press()
    assert desk.microphone.is_recording()
    desk.pick_the_new_model()

    desk.skryb.on_cancel()
    desk.threads.drain_next()

    assert desk.new_model_waits()
    older()
    assert desk.new_model_is_in_use()
    assert desk.typed.outputs == ["Heard by the old model."]


def test_a_recording_that_is_cancelled_lets_it_in_too() -> None:
    desk = Desk()
    desk.press()

    desk.pick_the_new_model()
    assert desk.new_model_waits()
    desk.skryb.on_cancel()
    desk.threads.drain_all()

    assert desk.new_model_is_in_use()


def test_a_recording_begun_while_the_old_model_is_let_go_starts_at_once_and_is_heard_by_the_new_one() -> None:
    desk = Desk()
    desk.old.may_go.clear()
    desk.pick_the_new_model()
    assert desk.old.is_let_go.wait(10)

    desk.press()
    assert desk.microphone.is_recording()
    desk.old.may_go.set()
    desk.press()
    desk.threads.drain_all()

    assert desk.new_model_is_in_use()
    assert desk.typed.outputs == ["Heard by the new model."]


def test_quitting_while_it_waits_never_lets_it_in() -> None:
    desk = Desk()
    desk.press()
    desk.pick_the_new_model()
    assert desk.new_model_waits()

    desk.skryb.dispose()
    desk.skryb.on_cancel()
    desk.threads.drain_all()

    assert desk.state.state is AppState.IDLE
    assert desk.new_model_waits()
    assert desk.skryb.current_engine() is desk.old
