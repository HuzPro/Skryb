"""A recording without words says so, and names the microphone Skryb listened to."""

from collections.abc import Callable, Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.events import MicrophoneStoppedEvent, StateChangedEvent, TranscriptionEmptyEvent
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.microphone_notices import MicrophoneNotices
from skryb.recording.notice import NoticeAction
from skryb.recording.speech_level import is_silent_or_accidental_tap
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes import (
    FakeAudioRecorder,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    InlineActionDispatcher,
    RecordingEventBus,
)


class FakeNotice:
    def __init__(self) -> None:
        self.message = ""
        self.buttons: dict[str, Callable[[], None]] = {}
        self.warning = False
        self.visible = False

    def show(self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False) -> None:
        self.message, self.buttons, self.warning, self.visible = message, dict(buttons), warning, True

    def hide(self) -> None:
        self.visible = False


class Desk:
    """Skryb with a microphone that hears what the test puts in front of it, and a model that finds no words."""

    def __init__(self, microphone: str = "Mikrofon (Büro 🎙 Mono)") -> None:
        self.recorder = FakeAudioRecorder()
        self.bus = RecordingEventBus()
        self.state = AppStateMachine(self.bus)
        self.engine = FakeTranscriptionEngine()
        self.model_hears("")
        self.output = FakeTextOutputHandler()
        self.notice = FakeNotice()
        self.pressed: list[str] = []
        self.use_case = RecordAndTranscribeUseCase(
            recorder=self.recorder, engine=self.engine, output=self.output,
            state_machine=self.state, event_bus=self.bus, action_dispatcher=InlineActionDispatcher(),
            diagnostics=MagicMock(spec=SessionDiagnostics), is_silent=is_silent_or_accidental_tap,
        )
        MicrophoneNotices(
            self.bus, self.notice, lambda show: show(),
            microphone=lambda: microphone,
            choose_microphone=lambda: self.pressed.append("choose"),
        )

    def model_hears(self, text: str) -> None:
        self.engine.will_return(TranscriptionResult(
            text=text, language="de", language_probability=1.0, transcription_seconds=0.2,
        ))

    def record(self, seconds: float, loudness: float) -> None:
        self.recorder.will_return(_sound(seconds, loudness))
        self.use_case.on_hotkey_activated()
        self.use_case.on_hotkey_deactivated()


def _sound(seconds: float, loudness: float) -> AudioSegment:
    noise = np.random.default_rng(7).uniform(-loudness, loudness, round(16000 * seconds))
    return AudioSegment(data=noise.astype(np.float32), sample_rate=16000)


class TestTellingThatNoWordsWereHeard:
    def test_a_recording_too_quiet_to_try_names_the_microphone_and_offers_another(self) -> None:
        desk = Desk()

        desk.record(seconds=1.4, loudness=0.002)

        assert desk.engine.transcribe_calls == []
        assert desk.notice.message == "Skryb didn't hear anything from Büro 🎙 Mono."
        assert desk.notice.warning
        desk.notice.buttons["Choose another"]()
        assert desk.pressed == ["choose"]

    def test_a_recording_the_model_finds_no_words_in_says_the_same_about_words(self) -> None:
        desk = Desk()

        desk.record(seconds=3.0, loudness=0.2)

        assert len(desk.engine.transcribe_calls) == 1
        assert desk.output.outputs == []
        assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."
        assert "Choose another" in desk.notice.buttons

    @pytest.mark.parametrize("loudness", [0.002, 0.2], ids=["quiet", "with a key click in it"])
    def test_brushing_the_shortcut_for_less_than_half_a_second_says_nothing(self, loudness: float) -> None:
        desk = Desk()

        desk.record(seconds=0.49, loudness=loudness)

        assert not desk.notice.visible

    @pytest.mark.parametrize("loudness", [0.002, 0.2], ids=["quiet", "loud"])
    def test_from_half_a_second_on_it_is_said(self, loudness: float) -> None:
        desk = Desk()

        desk.record(seconds=0.5, loudness=loudness)

        assert desk.notice.visible

    @pytest.mark.parametrize("loudness", [0.002, 0.2], ids=["quiet", "loud"])
    def test_the_pill_is_told_to_go_first_so_the_notice_does_not_open_tucked_behind_it(self, loudness: float) -> None:
        desk = Desk()

        desk.record(seconds=1.4, loudness=loudness)

        history = desk.bus.history
        idle = StateChangedEvent(old_state=AppState.TRANSCRIBING.value, new_state=AppState.IDLE.value)
        said = next(event for event in history if isinstance(event, TranscriptionEmptyEvent))
        assert history.index(idle) < history.index(said)

    def test_a_microphone_that_stopped_halfway_stays_the_reason_until_the_next_recording(self) -> None:
        desk = Desk()
        desk.recorder.will_return(_sound(3.0, loudness=0.2))

        desk.use_case.on_hotkey_activated()
        desk.bus.publish(MicrophoneStoppedEvent())

        assert desk.notice.message == "The microphone stopped working, so the recording ended there."
        assert "Choose another" in desk.notice.buttons
        desk.record(seconds=3.0, loudness=0.2)
        assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."

    def test_words_that_were_heard_bring_no_notice(self) -> None:
        desk = Desk()
        desk.model_hears("Bin gleich da ✓")

        desk.record(seconds=1.4, loudness=0.2)

        assert desk.output.outputs == ["Bin gleich da ✓"]
        assert not desk.notice.visible
