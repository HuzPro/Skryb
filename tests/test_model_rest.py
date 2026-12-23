"""A native model gives its graphics memory back while nobody dictates, and nobody who dictates notices."""

import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.events import (
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    TranscriptionFailedEvent,
)
from skryb.core.exceptions import ModelReloadError
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.recording_cue_player import EngineReadyBeeper
from skryb.transcription import load_mark
from skryb.transcription.native_gpu_engine import NativeGpuEngine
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

SAID = "Llámame mañana a las 9:30, por favor."
TEN_MINUTES = 600.0


class Model(NativeGpuEngine):
    """A native engine whose load takes *seconds*, and fails while there is *trouble*."""

    def __init__(self, seconds: float = 0.4) -> None:
        self.seconds = seconds
        self.trouble: Exception | None = None
        self.loads = 0
        self.takes_memory = False
        self.mark_while_loading = False

    def load_model(self) -> None:
        self.loads += 1
        self.mark_while_loading = load_mark._file().exists()
        if self.trouble is not None:
            raise self.trouble
        self._handle, self.load_seconds, self.takes_memory = 1, self.seconds, True

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        self._come_back()
        assert self._handle and self.takes_memory, "the model was asked for text after it was let go"
        return TranscriptionResult(SAID, "es", 1.0, 0.05)

    def _free(self, handle: int) -> None:
        self.takes_memory = False


class Desk:
    """Skryb, ready to dictate, with a clock the test winds forward."""

    def __init__(self, model: object | None = None, wake_after: float = 60.0) -> None:
        self.now = 1000.0
        self.events = RecordingEventBus()
        self.state = AppStateMachine(self.events, initial_state=AppState.LOADING)
        self.microphone, self.typed = FakeAudioRecorder(), FakeTextOutputHandler()
        self.microphone.will_return(AudioSegment(np.full(2 * 16000, 0.1, np.float32), 16000))
        self.window = EventHub(self.events)
        self.window.use(MagicMock(), model="qwen3-asr-1.7b", loading=True)
        self.chime = MagicMock()
        EngineReadyBeeper(self.events, self.chime)
        self.threads = DeferredActionDispatcher()
        self.model = model if model is not None else Model()
        self.model.load_model()
        self.made_room: list[int] = []  # the model's loads so far, each time room was made for it
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=MagicMock(), output=self.typed, state_machine=self.state,
            event_bus=self.events, action_dispatcher=self.threads, diagnostics=MagicMock(spec=SessionDiagnostics),
            wake_after_idle_seconds=lambda: wake_after, clock=lambda: self.now,
            make_room=lambda: self.made_room.append(getattr(self.model, "loads", 0)),
        )
        self.skryb.set_engine(self.model)
        self.state.end_loading()
        self.chime.reset_mock()

    def wait(self, seconds: float, in_meeting: bool = False) -> None:
        """The clock on, with the app's look at it once a minute."""
        for _ in range(round(seconds // 60)):
            self.now += 60
            self.skryb.rest_engine_if_quiet(TEN_MINUTES, in_meeting)
        self.now += seconds % 60

    def press(self) -> None:
        self.skryb.on_hotkey_activated()
        self.threads.drain_next()

    def dictate(self) -> None:
        self.press()
        self.threads.drain_all()
        self.press()
        self.threads.drain_all()

    def write_a_meeting_line(self) -> str:
        with self.skryb.meeting_turn():
            return self.skryb.current_engine().transcribe(AudioSegment(np.zeros(16000, np.float32), 16000)).text

    def said_about_the_model(self) -> list[object]:
        return [event for event in self.events.history
                if isinstance(event, EngineLoadFailedEvent | EngineLoadCompletedEvent)]


def test_after_ten_quiet_minutes_the_graphics_memory_is_free() -> None:
    desk = Desk()

    desk.wait(TEN_MINUTES - 60)
    assert desk.model.takes_memory

    desk.wait(60)
    assert not desk.model.takes_memory


def test_the_ten_minutes_start_again_with_every_dictation() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES - 60)
    desk.dictate()

    desk.wait(TEN_MINUTES - 60)

    assert desk.model.takes_memory


def test_what_can_wait_leaves_the_graphics_memory_before_a_resting_model_comes_back_and_only_then() -> None:
    desk = Desk()
    desk.dictate()
    assert desk.made_room == []

    desk.wait(TEN_MINUTES)
    desk.dictate()
    desk.dictate()

    assert desk.made_room == [1] and desk.model.loads == 2


def test_while_it_rests_skryb_still_says_it_is_ready_everywhere() -> None:
    desk = Desk()
    published = len(desk.events.history)

    desk.wait(TEN_MINUTES)

    assert desk.window.engine_status() == {"loading": False, "ready": True, "error": None, "model": "qwen3-asr-1.7b"}
    assert desk.model.is_model_loaded()
    assert desk.state.state is AppState.IDLE
    assert len(desk.events.history) == published


def test_the_next_press_brings_it_back_while_the_person_is_still_talking() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES)

    desk.press()
    desk.threads.drain_all()

    assert desk.state.state is AppState.RECORDING
    assert desk.model.takes_memory
    desk.press()
    desk.threads.drain_all()
    assert desk.typed.outputs == [SAID]
    assert desk.model.loads == 2
    assert desk.said_about_the_model() == []
    desk.chime.play_ready.assert_not_called()


def test_with_waking_switched_off_it_comes_back_for_the_text() -> None:
    desk = Desk(wake_after=0.0)
    desk.wait(TEN_MINUTES)

    desk.dictate()

    assert desk.typed.outputs == [SAID]


def test_after_the_next_ten_quiet_minutes_it_rests_again() -> None:
    desk = Desk()
    for _ in range(3):
        desk.wait(TEN_MINUTES)
        assert not desk.model.takes_memory
        desk.dictate()
        assert desk.model.takes_memory

    assert desk.typed.outputs == [SAID] * 3


@pytest.mark.parametrize("seconds", [3.0, 14.0])
def test_a_model_this_pc_takes_long_to_load_stays(seconds: float) -> None:
    desk = Desk(Model(seconds))

    desk.wait(6 * TEN_MINUTES)

    assert desk.model.takes_memory


def test_a_model_that_took_long_to_come_back_once_stays_from_then_on() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES)
    desk.model.seconds = 3.8
    desk.dictate()

    desk.wait(6 * TEN_MINUTES)

    assert desk.model.takes_memory


def test_a_model_of_another_engine_stays() -> None:
    desk = Desk(FakeTranscriptionEngine())

    desk.wait(6 * TEN_MINUTES)

    assert not desk.model.dispose_called


def test_it_never_rests_while_somebody_records_or_has_paused() -> None:
    desk = Desk()
    desk.press()
    desk.wait(2 * TEN_MINUTES)
    assert desk.model.takes_memory

    desk.skryb.on_pause_toggled()
    desk.threads.drain_all()
    desk.wait(2 * TEN_MINUTES)
    assert desk.model.takes_memory

    desk.press()
    assert desk.state.state is AppState.TRANSCRIBING
    desk.wait(2 * TEN_MINUTES)
    assert desk.model.takes_memory


def test_it_never_rests_while_an_older_text_is_still_to_come_and_the_next_recording_was_cancelled() -> None:
    desk = Desk()
    desk.press()
    desk.press()
    older = desk.threads.pending.pop()
    desk.press()
    assert desk.microphone.is_recording()
    desk.skryb.on_cancel()
    desk.threads.drain_next()

    desk.wait(2 * TEN_MINUTES)

    assert desk.model.takes_memory
    older()
    assert desk.typed.outputs == [SAID]


def test_it_never_rests_between_try_again_and_the_text_that_brings() -> None:
    desk = Desk()
    desk.press()
    desk.skryb.on_cancel()
    desk.threads.drain_all()
    desk.wait(TEN_MINUTES - 60)
    desk.now += 60

    def made_louder(recording: AudioSegment) -> AudioSegment:
        assert desk.state.state is AppState.IDLE
        desk.skryb.rest_engine_if_quiet(TEN_MINUTES, in_meeting=False)
        return recording

    desk.skryb._prepare_audio = made_louder
    desk.skryb.retry_last_recording()
    desk.threads.drain_all()

    assert desk.typed.outputs == [SAID]
    assert desk.model.loads == 1


def test_it_never_rests_from_the_moment_of_the_press_on_however_long_the_microphone_takes_to_open() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES - 60)
    desk.now += 60
    seen = []

    def look() -> None:
        desk.skryb.rest_engine_if_quiet(TEN_MINUTES, in_meeting=False)
        seen.append(desk.model.takes_memory)

    def no_sound_yet(_seconds: float) -> bool:
        desk.now += TEN_MINUTES
        look()
        return True

    desk.microphone.start_recording = lambda on_frame=None: look()
    desk.microphone.wait_for_sound = no_sound_yet
    desk.press()

    assert seen == [True, True]


def test_it_never_rests_during_a_meeting_or_a_file_and_the_ten_minutes_start_when_that_is_over() -> None:
    desk = Desk()

    desk.wait(6 * TEN_MINUTES, in_meeting=True)
    desk.wait(TEN_MINUTES - 60)
    assert desk.model.takes_memory

    desk.wait(60)
    assert not desk.model.takes_memory


def test_a_meeting_that_borrows_it_while_it_rests_gets_its_text() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES)

    assert desk.write_a_meeting_line() == SAID


def test_the_last_lines_of_a_stopped_meeting_keep_it_awake_however_long_they_take() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES, in_meeting=True)

    for _ in range(40):
        desk.wait(120)
        desk.write_a_meeting_line()

    assert desk.model.loads == 1
    desk.wait(TEN_MINUTES)
    assert not desk.model.takes_memory


def test_a_meeting_line_that_comes_as_skryb_closes_never_touches_the_model_that_was_let_go() -> None:
    desk = Desk()
    desk.skryb.dispose()
    assert not desk.model.takes_memory

    late = threading.Thread(target=desk.write_a_meeting_line, daemon=True)
    late.start()
    late.join(0.2)

    assert late.is_alive()
    assert desk.model.loads == 1


def test_a_driver_that_fails_as_the_model_goes_leaves_no_dead_model_behind() -> None:
    desk = Desk()
    desk.model._free = MagicMock(side_effect=OSError("exception: access violation reading 0x0000000000000018"))
    with pytest.raises(OSError):
        desk.wait(TEN_MINUTES)

    desk.dictate()

    assert desk.typed.outputs == [SAID]


def test_transcribing_an_old_recording_again_brings_it_back(tmp_path: Path) -> None:
    import soundfile

    desk = Desk()
    desk.wait(TEN_MINUTES)
    soundfile.write(tmp_path / "recording.wav", np.full(16000, 0.1, np.float32), 16000)
    got: list[object] = []

    desk.skryb.retranscribe(tmp_path / "recording.wav", got.append)
    desk.threads.drain_all()

    assert got == [SAID]


class TestAModelThatCannotComeBack:
    """Another program can hold the graphics memory by then."""

    REASON = "There isn't enough graphics memory. Close a game or another program that uses it, then try again."

    @pytest.fixture
    def desk(self) -> Desk:
        desk = Desk()
        desk.wait(TEN_MINUTES)
        desk.model.trouble = RuntimeError("Qwen3-ASR didn't start on your graphics card. hipMalloc(&p, bytes): out of memory")
        return desk

    def test_skryb_says_so_once_and_keeps_what_was_said(self, desk: Desk) -> None:
        desk.dictate()

        assert [(type(event), event.error) for event in desk.said_about_the_model()] == [
            (EngineLoadFailedEvent, self.REASON),
        ]
        assert desk.window.engine_status() == {
            "loading": False, "ready": False, "error": self.REASON, "model": "qwen3-asr-1.7b",
        }
        assert [(event.error, event.recoverable) for event in desk.events.events_of(TranscriptionFailedEvent)] == [
            (self.REASON, True),
        ]
        assert desk.skryb.kept_recording() is not None
        assert desk.state.state is AppState.IDLE

    def test_try_again_types_it_once_the_memory_is_free_and_the_window_is_ready_again(self, desk: Desk) -> None:
        desk.dictate()
        desk.model.trouble = None

        desk.skryb.retry_last_recording()
        desk.threads.drain_all()

        assert desk.typed.outputs == [SAID]
        assert desk.window.engine_status() == {
            "loading": False, "ready": True, "error": None, "model": "qwen3-asr-1.7b",
        }

    def test_the_next_dictation_tries_again_by_itself(self, desk: Desk) -> None:
        desk.dictate()
        desk.model.trouble = None

        desk.dictate()

        assert desk.typed.outputs == [SAID]
        assert [type(event) for event in desk.said_about_the_model()] == [EngineLoadFailedEvent, EngineLoadCompletedEvent]

    def test_a_meeting_line_says_so_once_too_and_the_next_one_tries_again(self, desk: Desk) -> None:
        for _ in range(3):
            with pytest.raises(ModelReloadError):
                desk.write_a_meeting_line()
        assert [(type(event), event.error) for event in desk.said_about_the_model()] == [(EngineLoadFailedEvent, self.REASON)]
        assert desk.window.engine_status()["error"] == self.REASON

        desk.model.trouble = None

        assert desk.write_a_meeting_line() == SAID
        assert desk.window.engine_status()["ready"]
        assert [type(event) for event in desk.said_about_the_model()] == [EngineLoadFailedEvent, EngineLoadCompletedEvent]
        desk.chime.play_ready.assert_not_called()

    def test_that_says_nothing_about_another_model_that_is_loading_in_its_place(self, desk: Desk) -> None:
        loading = {"loading": True, "ready": False, "error": None, "model": "parakeet-ultra"}
        desk.events.publish(EngineLoadStartedEvent(model_name="parakeet-ultra"))

        desk.dictate()
        assert len(desk.said_about_the_model()) == 1
        assert desk.window.engine_status() == loading

        desk.model.trouble = None
        desk.dictate()
        assert len(desk.said_about_the_model()) == 2
        assert desk.window.engine_status() == loading

        desk.events.publish(EngineLoadCompletedEvent(model_name="parakeet-ultra"))
        assert desk.window.engine_status() == {**loading, "loading": False, "ready": True}
        desk.chime.play_ready.assert_called_once_with()

    def test_another_model_picked_in_its_place_works_and_nothing_more_is_said_about_the_old_one(self, desk: Desk) -> None:
        desk.dictate()
        other = Model()
        other.load_model()
        desk.skryb.set_engine(other)

        desk.dictate()

        assert desk.typed.outputs == [SAID]
        assert len(desk.said_about_the_model()) == 1


def test_a_resting_model_that_is_replaced_never_comes_back() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES)
    resting, other = desk.model, Model()
    other.load_model()

    desk.skryb.set_engine(other)
    desk.dictate()

    assert not resting.is_model_loaded()
    assert resting.loads == 1
    assert desk.typed.outputs == [SAID]


def test_a_model_picked_after_a_long_quiet_spell_gets_ten_minutes_of_its_own() -> None:
    desk = Desk()
    desk.wait(3 * TEN_MINUTES)
    other = Model()
    other.load_model()
    desk.skryb.set_engine(other)

    desk.wait(TEN_MINUTES - 60)
    assert other.takes_memory
    desk.wait(60)
    assert not other.takes_memory


def test_a_graphics_driver_that_crashes_as_it_comes_back_leaves_the_mark_the_next_start_looks_for() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES)

    desk.dictate()

    assert desk.model.mark_while_loading
    assert not load_mark._file().exists()


def test_a_press_in_the_moment_it_goes_to_rest_still_gets_its_text() -> None:
    desk = Desk()
    desk.wait(TEN_MINUTES - 60)
    desk.now += 60
    let_go = desk.model._free
    going, pressed = threading.Event(), threading.Event()

    def slowly(handle: int) -> None:
        going.set()
        assert pressed.wait(5)
        let_go(handle)

    desk.model._free = slowly
    resting = threading.Thread(target=desk.skryb.rest_engine_if_quiet, args=(TEN_MINUTES, False), daemon=True)
    resting.start()
    assert going.wait(5)
    desk.press()
    talking = threading.Thread(target=desk.threads.drain_all, daemon=True)
    talking.start()
    pressed.set()
    resting.join(5)
    talking.join(5)
    desk.press()
    desk.threads.drain_all()

    assert desk.typed.outputs == [SAID]
