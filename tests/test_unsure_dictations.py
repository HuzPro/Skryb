"""A dictation the model is unsure of is read again by a second model. Without one, Skryb is told once that happens often."""

import threading
import time
from collections.abc import Callable
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.events import DomainEvent, EngineLoadStartedEvent, ModelDeletionStartedEvent, OftenUnsureEvent
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import second_reader
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.second_reader import SecondReader
from skryb.transcription.work_ahead import TextSoFar
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes import FakeAudioRecorder, FakeTextOutputHandler, FakeTranscriptionEngine, InlineActionDispatcher, RecordingEventBus

_HEARD, _MISHEARD = "We meet on Friday.", "Cull suba mill tea hain."


class _Qwen(FakeTranscriptionEngine):
    """Hears what the first model doesn't, and notes what it was told."""

    def __init__(self) -> None:
        super().__init__()
        self.told: list[tuple[str | None, str | None]] = []

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        self.told.append((context, language))
        return TranscriptionResult("Kal subah milte hain.", "hi", 0.0, 0.1)


class _Desk:
    def __init__(self, second: SecondReader | None = None, language: str = "en") -> None:
        self.recorder, self.output, self.events = FakeAudioRecorder(), FakeTextOutputHandler(), RecordingEventBus()
        self.recorder.will_return(AudioSegment(np.full(48_000, 0.1, np.float32), 16_000))
        self.model = FakeTranscriptionEngine()
        self.model.second_reader = second
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.recorder, engine=self.model, output=self.output,
            state_machine=AppStateMachine(self.events, initial_state=AppState.IDLE), event_bus=self.events,
            action_dispatcher=InlineActionDispatcher(), diagnostics=MagicMock(spec=SessionDiagnostics),
            terms=lambda: (Term("Zubair"),), language=lambda: language,
        )

    def dictate(self, unsure: bool, language: str = "en", language_chance: float = 1.0) -> str:
        self.model.will_return(TranscriptionResult(_MISHEARD if unsure else _HEARD, language, language_chance, 0.1, unsure=unsure))
        self.skryb.on_hotkey_activated()
        self.skryb.on_hotkey_deactivated()
        return self.output.outputs[-1]

    def signals(self) -> int:
        return len(self.events.events_of(OftenUnsureEvent))


def _second(build: Callable[[], object], installed: bool = True) -> SecondReader:
    return SecondReader(build, lambda: installed, patience=10)


def test_only_an_unsure_dictation_is_read_again_with_the_names_and_in_the_language_the_first_model_heard() -> None:
    qwen = _Qwen()
    desk = _Desk(_second(lambda: qwen), language="de")

    assert [desk.dictate(unsure, "en") for unsure in (False, True, False)] == [_HEARD, "Kal subah milte hain.", _HEARD]
    assert qwen.told == [("Names and terms that may come up: Zubair.", "en")]


def test_a_dictation_that_came_out_in_arabic_is_read_again_too_unless_the_model_is_very_sure_or_arabic_is_set() -> None:
    """It may have been Urdu, which the first model doesn't know."""
    qwen = _Qwen()
    english, arabic = _Desk(_second(lambda: qwen)), _Desk(_second(lambda: qwen), language="ar")

    assert english.dictate(False, "ar", language_chance=0.998) == "Kal subah milte hain."
    assert [english.dictate(False, "ar", 0.99999), arabic.dictate(False, "ar", 0.998)] == [_HEARD] * 2
    assert qwen.told == [("Names and terms that may come up: Zubair.", None)]


def test_who_has_arabic_set_gets_the_second_model_where_the_first_is_unsure_and_did_not_surely_hear_arabic() -> None:
    qwen = _Qwen()
    desk = _Desk(_second(lambda: qwen), language="ar")

    assert [desk.dictate(True, "ar", language_chance=0.6), desk.dictate(True, "en")] == ["Kal subah milte hain."] * 2
    assert [language for _names, language in qwen.told] == [None, "en"]


def test_the_first_text_is_typed_where_the_second_model_fails() -> None:
    qwen = _Qwen()
    qwen.transcribe_prompted = MagicMock(side_effect=RuntimeError("the graphics driver was reset"))
    desk = _Desk(_second(lambda: qwen))

    assert desk.dictate(unsure=True) == _MISHEARD


def test_a_second_reading_nobody_waits_for_any_more_stops_so_that_it_does_not_slow_the_next_dictation_down() -> None:
    stopped = threading.Event()

    class _Slow(_Qwen):
        def transcribe_prompted(
            self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
        ) -> TranscriptionResult:
            while not so_far.drop.value:
                time.sleep(0.005)
            stopped.set()
            return super().transcribe_prompted(audio, context, language)

    desk = _Desk(SecondReader(_Slow, lambda: True, patience=1))

    assert desk.dictate(unsure=True) == _MISHEARD
    assert stopped.wait(10)


@pytest.mark.parametrize("event", [EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"), ModelDeletionStartedEvent(name="qwen3-asr-1.7b")])
def test_the_second_model_goes_as_soon_as_another_one_is_loaded_or_it_is_to_be_deleted(
    monkeypatch: pytest.MonkeyPatch, event: DomainEvent,
) -> None:
    monkeypatch.setattr(second_reader, "_LAST_READING_SECONDS", 60)
    qwen = _Qwen()
    desk = _Desk(_second(lambda: qwen))
    desk.dictate(unsure=True)
    assert not qwen.dispose_called

    desk.events.publish(event)

    assert qwen.dispose_called


@pytest.mark.parametrize("second", [None, _second(lambda: None, installed=False)])
@pytest.mark.parametrize(("sure_between", "signals"), [(8, 1), (9, 0)])
def test_without_a_second_model_two_unsure_dictations_in_ten_give_one_signal(
    second: SecondReader | None, sure_between: int, signals: int,
) -> None:
    desk = _Desk(second)

    for unsure in (True, *[False] * sure_between, True, False):
        desk.dictate(unsure)

    assert desk.signals() == signals


@pytest.mark.parametrize(("language", "language_chance", "signals"), [("ar", 0.6, 0), ("ar", 0.05, 1), ("en", 0.6, 1)])
def test_unsure_texts_give_no_signal_where_arabic_was_heard_because_no_other_model_does_better_in_that(
    language: str, language_chance: float, signals: int,
) -> None:
    desk = _Desk(language="ar")

    for _ in range(2):
        desk.dictate(True, language, language_chance)

    assert desk.signals() == signals


def test_the_next_signal_takes_two_more_unsure_dictations() -> None:
    desk = _Desk()

    for _ in range(3):
        desk.dictate(unsure=True)

    assert desk.signals() == 1
    desk.dictate(unsure=True)
    assert desk.signals() == 2


def test_with_a_second_model_there_is_no_signal_even_when_it_has_no_room() -> None:
    desk = _Desk(_second(lambda: None))

    assert [desk.dictate(unsure=True) for _ in range(5)] == [_MISHEARD] * 5
    assert desk.signals() == 0
