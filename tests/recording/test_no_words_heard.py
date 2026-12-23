"""A recording without words says so, names the microphone Skryb listened to, and is kept when it may hold words."""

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
from skryb.transcription.placeholder_engine import PlaceholderEngine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes import (
    FakeAudioRecorder,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    InlineActionDispatcher,
    RecordingEventBus,
)


def _nothing() -> None:
    return None


class FakeNotice:
    def __init__(self) -> None:
        self.message = ""
        self.buttons: dict[str, Callable[[], None]] = {}
        self.warning = False
        self.visible = False
        self.extra_seconds = 0.0
        self._on_gone: Callable[[], None] = _nothing

    def show(
        self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False,
        extra_seconds: float = 0.0, on_gone: Callable[[], None] = _nothing,
    ) -> None:
        self.hide()
        self.message, self.buttons, self.warning, self.visible = message, dict(buttons), warning, True
        self.extra_seconds, self._on_gone = extra_seconds, on_gone

    def hide(self) -> None:
        if self.visible:
            self.visible = False
            self._on_gone()

    def press(self, label: str) -> None:
        action = self.buttons[label]
        self.hide()
        action()


class Desk:
    """Skryb with a microphone that hears what the test puts in front of it, and a model that finds no words."""

    def __init__(self, is_silent: Callable[[AudioSegment], bool] = is_silent_or_accidental_tap) -> None:
        self.recorder = FakeAudioRecorder()
        self.bus = RecordingEventBus()
        self.state = AppStateMachine(self.bus)
        self.engine = FakeTranscriptionEngine()
        self.model_hears("")
        self.output = FakeTextOutputHandler()
        self.notice = FakeNotice()
        self.pressed: list[str] = []
        self.playing: AudioSegment | None = None
        self.muted = False
        self.use_case = RecordAndTranscribeUseCase(
            recorder=self.recorder, engine=self.engine, output=self.output,
            state_machine=self.state, event_bus=self.bus, action_dispatcher=InlineActionDispatcher(),
            diagnostics=MagicMock(spec=SessionDiagnostics), is_silent=is_silent,
        )
        MicrophoneNotices(
            self.bus, self.notice, lambda show: show(),
            microphone=lambda: "Mikrofon (Büro 🎙 Mono)",
            choose_microphone=lambda: self.pressed.append("choose"),
            retry=self.use_case.retry_last_recording,
            play=lambda: self._play(self.use_case.kept_recording()),
            stop_playing=lambda: self._play(None),
            is_muted=lambda: self.muted,
            open_windows_settings=self.pressed.append,
            pill_showing=lambda: True,
        )

    def _play(self, audio: AudioSegment | None) -> None:
        self.playing = audio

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
        assert list(desk.notice.buttons) == ["Choose another"]
        desk.notice.press("Choose another")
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

        kinds = [
            event.new_state if isinstance(event, StateChangedEvent) else type(event) for event in desk.bus.history
        ]
        assert kinds.index(AppState.IDLE.value) < kinds.index(TranscriptionEmptyEvent)

    def test_a_microphone_that_stopped_halfway_stays_the_reason_until_the_next_recording(self) -> None:
        desk = Desk()
        desk.recorder.will_return(_sound(3.0, loudness=0.2))

        desk.use_case.on_hotkey_activated()
        desk.bus.publish(MicrophoneStoppedEvent())

        assert desk.notice.message == "The microphone stopped working, so the recording ended there."
        assert "Choose another" in desk.notice.buttons
        desk.record(seconds=3.0, loudness=0.2)
        assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."

    def test_a_second_try_after_the_microphone_stopped_is_not_blamed_on_the_microphone_again(self) -> None:
        desk = Desk()
        desk.recorder.will_return(_sound(6.0, loudness=0.2))
        desk.use_case.on_hotkey_activated()
        desk.bus.publish(MicrophoneStoppedEvent())

        desk.notice.press("Try again")

        assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."

    def test_words_that_were_heard_bring_no_notice(self) -> None:
        desk = Desk()
        desk.model_hears("Bin gleich da ✓")

        desk.record(seconds=1.4, loudness=0.2)

        assert desk.output.outputs == ["Bin gleich da ✓"]
        assert not desk.notice.visible


def _never_loud_enough(_audio: AudioSegment) -> bool:
    return True


class TestAMicrophoneMutedInWindows:
    def test_a_silent_recording_says_so_and_opens_windows_sound_settings(self) -> None:
        desk = Desk()
        desk.muted = True

        desk.record(seconds=8.0, loudness=0.0)

        assert desk.notice.message == "Your microphone is muted in Windows."
        assert desk.notice.warning
        assert list(desk.notice.buttons) == ["Open Windows settings"]
        desk.notice.press("Open Windows settings")
        assert desk.pressed == ["sound"]

    def test_one_muted_only_after_the_talking_is_not_blamed_for_the_missing_words(self) -> None:
        desk = Desk()
        desk.muted = True

        desk.record(seconds=8.0, loudness=0.2)

        assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."


class TestKeepingWhatMayHoldWords:
    def test_from_five_seconds_on_a_recording_without_words_can_be_tried_again(self) -> None:
        desk = Desk()
        desk.record(seconds=5.0, loudness=0.2)
        assert list(desk.notice.buttons) == ["Try again", "Play", "Choose another"]

        desk.model_hears("Der Termin ist am 3. März – 14 Uhr")
        desk.notice.press("Try again")

        assert desk.output.outputs == ["Der Termin ist am 3. März – 14 Uhr"]
        assert not desk.notice.visible

    def test_a_second_try_that_hears_nothing_either_says_so_and_can_be_repeated(self) -> None:
        desk = Desk()
        desk.record(seconds=12.0, loudness=0.2)

        for _ in range(3):
            desk.notice.press("Try again")
            assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."

        assert [audio.duration_seconds for audio in desk.engine.transcribe_calls] == [12.0] * 4

    def test_a_shorter_one_is_not_kept(self) -> None:
        desk = Desk()

        desk.record(seconds=4.9, loudness=0.2)

        assert list(desk.notice.buttons) == ["Choose another"]
        assert desk.use_case.kept_recording() is None

    def test_one_too_quiet_to_try_is_kept_all_the_same(self) -> None:
        desk = Desk(is_silent=_never_loud_enough)

        desk.record(seconds=5.0, loudness=0.0005)

        assert desk.engine.transcribe_calls == []
        assert desk.notice.message == "Skryb didn't hear anything from Büro 🎙 Mono."
        desk.notice.press("Try again")
        assert len(desk.engine.transcribe_calls) == 1

    @pytest.mark.parametrize(("seconds", "tries"), [(29.9, 0), (30.0, 1), (598.0, 1)])
    def test_half_a_minute_of_talking_is_always_tried_however_quiet(self, seconds: float, tries: int) -> None:
        desk = Desk(is_silent=_never_loud_enough)

        desk.record(seconds, loudness=0.0005)

        assert len(desk.engine.transcribe_calls) == tries

    @pytest.mark.parametrize("seconds", [6.0, 45.0])
    @pytest.mark.parametrize("steps", [0, 1], ids=["zeros", "a step either side of zero"])
    def test_a_microphone_that_sent_no_sound_at_all_leaves_nothing_to_try_or_play(
        self, seconds: float, steps: int,
    ) -> None:
        desk = Desk(is_silent=_never_loud_enough)

        desk.record(seconds, loudness=steps / 32768)

        assert desk.engine.transcribe_calls == []
        assert desk.notice.message == "Skryb didn't hear anything from Büro 🎙 Mono."
        assert list(desk.notice.buttons) == ["Choose another"]

    def test_with_live_text_on_there_is_no_model_to_try_it_with(self) -> None:
        desk = Desk(is_silent=_never_loud_enough)
        desk.use_case.set_engine(PlaceholderEngine())

        desk.record(seconds=8.0, loudness=0.0005)

        assert list(desk.notice.buttons) == ["Choose another"]


class TestListeningToIt:
    def _playing(self) -> Desk:
        desk = Desk()
        desk.record(seconds=20.0, loudness=0.2)
        desk.notice.press("Play")
        return desk

    def test_play_plays_the_recording_and_the_notice_stays_until_it_has_been_heard(self) -> None:
        desk = self._playing()

        assert desk.playing is not None and desk.playing.duration_seconds == 20.0
        assert desk.notice.message == "Skryb didn't hear any words from Büro 🎙 Mono."
        assert list(desk.notice.buttons) == ["Try again", "Stop", "Choose another"]
        assert desk.notice.extra_seconds == 20.0

    def test_stop_ends_it_and_offers_play_again(self) -> None:
        desk = self._playing()

        desk.notice.press("Stop")

        assert desk.playing is None
        assert list(desk.notice.buttons) == ["Try again", "Play", "Choose another"]
        assert desk.notice.extra_seconds == 0.0

    def test_what_was_heard_in_it_can_still_be_tried_again(self) -> None:
        desk = self._playing()
        desk.model_hears("Zoë, ruf bitte zurück ✓")

        desk.notice.press("Try again")

        assert desk.playing is None
        assert desk.output.outputs == ["Zoë, ruf bitte zurück ✓"]

    def test_closing_the_notice_stops_it(self) -> None:
        desk = self._playing()

        desk.notice.hide()

        assert desk.playing is None

    def test_a_new_recording_stops_it_and_leaves_later_notices_alone(self) -> None:
        desk = self._playing()

        desk.use_case.on_hotkey_activated()

        assert desk.playing is None
        assert not desk.notice.visible
        desk.use_case.on_cancel()
        desk.notice.show("Skryb 0.31.0 is ready to install.")
        desk.use_case.on_hotkey_activated()
        assert desk.notice.visible
