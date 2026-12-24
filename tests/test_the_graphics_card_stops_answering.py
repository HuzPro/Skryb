"""The graphics card stops answering while somebody dictates, as one does after its driver had to start anew."""

import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.events import EngineLoadFailedEvent, TranscriptionFailedEvent
from skryb.core.exceptions import EngineSwapError, GpuEngineError
from skryb.core.state_machine import AppState
from skryb.history.entries import load_history
from skryb.recording.audio_segment import load_recording
from skryb.transcription.lost_card import LostCard
from skryb.transcription.result import TranscriptionResult
from tests.test_model_rest import Model
from tests.test_what_was_said_survives_a_crash import SAID, Desk, NextStart, _until

RESTARTING = "Your graphics card stopped answering, so Skryb is restarting."
WHEN_YOU_CAN = "Your graphics card stopped answering. Restart Skryb when you can."
SAVED = " Your recording is saved."
GONE = GpuEngineError("Parakeet stopped with an error. hipMemcpyAsync(pcm_d, pcm, n * 4, hipMemcpyHostToDevice, s): unspecified launch failure")
FULL = GpuEngineError("Parakeet stopped with an error. hipMalloc(&slot.first, bytes): out of memory")


class LostCardDesk(Desk):
    """Its app counts as busy only while somebody dictates."""

    def __init__(self, folder: Path, **settings: object) -> None:
        self.app = MagicMock()
        super().__init__(folder, lost_card=LostCard(
            folder / "restarted", is_busy=lambda: self.skryb.is_dictating(), restart=self.app.restart,
            use_the_processor=self.app.use_the_processor, tell=self.app.tell, on_gui_thread=lambda action: action(),
            sleep=self.app.sleep,
        ), **settings)
        self.model.load_model()

    def dictate(self, seconds: float = 3.0) -> np.ndarray:
        self.press()
        said = self.say(seconds)
        self.press()
        return said

    def told(self) -> list[str]:
        return [call.args[0] for call in self.app.tell.call_args_list]


def test_skryb_restarts_and_its_next_start_has_every_word_of_the_recording_once(tmp_path: Path) -> None:
    next_start = NextStart(tmp_path)
    folder = next_start.paths.diagnostics_dir
    desk = LostCardDesk(folder, piece_seconds=60.0)
    desk.model.will_fail(GONE)

    said = desk.dictate(4.3)

    assert desk.told() == [RESTARTING + SAVED]
    desk.app.restart.assert_called_once_with()
    assert len(desk.model.transcribe_calls) == 2, "one more try, before it counts as gone"
    assert desk.events.events_of(TranscriptionFailedEvent) == [], "a second message about the same"
    assert desk.state.state is AppState.IDLE
    desk.history.transcription_finished.assert_not_called()

    recording, seconds = next_start.bring_back()

    assert seconds == 4.3 and np.array_equal(load_recording(recording).data, said)
    assert len(load_history(folder)) == 1 and next_start.bring_back() is None


@pytest.mark.parametrize("answers", [
    [FULL, FULL], [GONE, FULL], [FULL, GONE], [GONE, TranscriptionResult("", "en", 1.0, 0.1)],
    [GpuEngineError("Parakeet stopped with an error. text buffer too small")] * 2, [RuntimeError("bad allocation")] * 2,
], ids=["full", "full at the second try", "full at the first try", "back at the second try", "its own fault", "the processor's"])
def test_a_card_that_is_only_full_or_failed_once_restarts_nothing(tmp_path: Path, answers: list[object]) -> None:
    desk = LostCardDesk(tmp_path)
    desk.model.transcribe = MagicMock(side_effect=answers)

    desk.dictate()

    assert desk.app.mock_calls == []
    assert [event.recoverable for event in desk.events.events_of(TranscriptionFailedEvent)] == [True]
    desk.history.transcription_finished.assert_called_once()
    _until(lambda: desk.files() == [])


def test_whoever_saves_no_dictations_is_not_promised_a_recording(tmp_path: Path) -> None:
    desk = LostCardDesk(tmp_path, saves=False)
    desk.model.will_fail(GONE)

    desk.dictate()

    assert desk.told() == [RESTARTING]
    desk.app.restart.assert_called_once_with()
    assert desk.files() == []


def test_one_short_word_goes_into_history_at_once_as_the_next_start_takes_it_for_a_brush_of_the_shortcut(tmp_path: Path) -> None:
    next_start = NextStart(tmp_path)
    desk = LostCardDesk(next_start.paths.diagnostics_dir)
    desk.model.will_fail(GONE)

    desk.dictate(0.4)

    assert desk.told() == [RESTARTING + SAVED]
    desk.history.transcription_finished.assert_called_once()
    assert next_start.bring_back() is None


def test_a_recording_that_is_tried_again_is_saved_in_history(tmp_path: Path) -> None:
    desk = LostCardDesk(tmp_path)
    desk.model.will_fail(GONE)
    desk.press()
    desk.say(2.0)
    desk.skryb.on_cancel()

    desk.skryb.retry_last_recording()

    assert desk.told() == [RESTARTING + SAVED]
    desk.history.transcription_finished.assert_called_once()


def test_a_card_that_was_lost_while_the_model_rested_is_told_of_in_one_message(tmp_path: Path) -> None:
    desk, model = LostCardDesk(tmp_path), Model()
    model.load_model()
    desk.skryb.set_engine(model)
    model.rest()
    model.trouble = GpuEngineError(
        "Parakeet didn't start on your graphics card. hipStreamCreateWithFlags(&s, hipStreamNonBlocking): unspecified launch failure",
    )

    desk.dictate()

    assert desk.told() == [RESTARTING + SAVED]
    assert desk.events.events_of(EngineLoadFailedEvent) == []


def test_somebody_who_already_says_the_next_sentence_is_not_cut_off_and_both_are_kept(tmp_path: Path) -> None:
    desk, may_fail = LostCardDesk(tmp_path, threads=ThreadedActionDispatcher(), piece_seconds=60.0), threading.Event()

    def fail(_audio: object) -> TranscriptionResult:
        may_fail.wait(10)
        raise GONE

    desk.model.transcribe = fail
    desk.press()
    _until(lambda: desk.state.state is AppState.RECORDING)
    first = desk.say(1.5)
    desk.press()
    _until(lambda: desk.state.state is AppState.TRANSCRIBING)
    desk.press()
    _until(lambda: desk.state.state is AppState.RECORDING)
    second = desk.say(2.5)
    may_fail.set()

    _until(lambda: desk.told() == [WHEN_YOU_CAN + SAVED])
    assert desk.state.state is AppState.RECORDING
    desk.app.restart.assert_not_called()

    desk.press()

    _until(lambda: desk.app.restart.called)
    assert desk.told() == [WHEN_YOU_CAN + SAVED, RESTARTING + SAVED]
    assert all(np.array_equal(kept, said) for kept, said in zip(desk.on_disk(), (first, second), strict=True))


@pytest.mark.parametrize("restarts", [True, False], ids=["and that one fails too", "and cancels that"])
def test_whoever_begins_to_speak_while_skryb_is_about_to_restart_is_told_that_it_does_not_yet(tmp_path: Path, restarts: bool) -> None:
    desk = LostCardDesk(tmp_path, piece_seconds=60.0)
    desk.model.will_fail(GONE)

    def speak_meanwhile(_seconds: float) -> None:
        desk.app.sleep.side_effect = None
        desk.press()
        desk.say(2.5)

    desk.app.sleep.side_effect = speak_meanwhile
    desk.dictate(1.5)

    assert desk.told() == [RESTARTING + SAVED, WHEN_YOU_CAN + SAVED]
    assert desk.state.state is AppState.RECORDING and not desk.app.restart.called

    if restarts:
        desk.press()
    else:
        desk.skryb.on_cancel()

    assert desk.told()[2:] == [RESTARTING + SAVED] * restarts
    assert desk.app.restart.call_count == restarts


def test_right_after_such_a_restart_the_processor_takes_over_and_what_was_said_can_be_tried_again(tmp_path: Path) -> None:
    desk = LostCardDesk(tmp_path)
    (tmp_path / "restarted").touch()
    desk.model.will_fail(GONE)
    desk.app.use_the_processor.side_effect = lambda: desk.model.will_return(TranscriptionResult(SAID, "de", 1.0, 0.1))

    desk.dictate()

    assert desk.told() == [] and not desk.app.restart.called
    assert [event.recoverable for event in desk.events.events_of(TranscriptionFailedEvent)] == [True]

    desk.skryb.retry_last_recording()

    assert desk.typed.outputs == [SAID]
    _until(lambda: desk.files() == [])


@pytest.mark.parametrize("on_disk", ["the last restart was just now", "a disk that takes no note of a restart"])
def test_a_dictation_ends_and_can_be_tried_again_whatever_goes_wrong_instead_of_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_disk: str,
) -> None:
    desk = LostCardDesk(tmp_path)
    (tmp_path / "restarted").touch()
    if "takes no note" in on_disk:
        monkeypatch.setattr(Path, "touch", MagicMock(side_effect=PermissionError(13, "Access is denied")))
    desk.app.use_the_processor.side_effect = EngineSwapError("Skryb is still loading a model. Try again in a moment.")
    desk.model.will_fail(GONE)

    desk.dictate()

    assert desk.state.state is AppState.IDLE and not desk.skryb.is_dictating()
    assert [event.recoverable for event in desk.events.events_of(TranscriptionFailedEvent)] == [True]
    assert desk.told() == [] and not desk.app.restart.called
