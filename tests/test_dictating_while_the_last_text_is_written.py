"""The next dictation can begin while Skryb still writes the last one. Every text lands once, in the order it was spoken."""

import queue
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.action_dispatcher import ActionDispatcher
from skryb.core.events import (
    DeliveryFailedEvent,
    RecordingCancelledEvent,
    RecordingCappedEvent,
    RecordingPausedEvent,
    RecordingStartedEvent,
    RecordingStoppedEvent,
    SessionChange,
    SessionChangedEvent,
    StateChangedEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
)
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.output import clipboard_preserving_decorator
from skryb.output.clipboard_preserver import ClipboardPreserver
from skryb.output.clipboard_preserving_decorator import ClipboardPreservingDecorator
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.gui_thread_output_decorator import GuiThreadOutputDecorator
from skryb.output.handler import TextOutputHandler
from skryb.output.last_dictation import LastDictation, LastDictationDecorator
from skryb.output.paste_memory import PasteMemory
from skryb.recording.audio_ducking import AudioDucking, AudioSession
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.recovery_notices import RecoveryNotices
from skryb.recording.speech_level import is_silent_or_accidental_tap
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from skryb.tray.app import SystemTrayApp
from tests.fakes import FakeAudioRecorder, FakeTextOutputHandler, FakeTranscriptionEngine, RecordingEventBus

FIRST, SECOND, THIRD = "Können wir das auf Dienstag, 14:30 Uhr verschieben?", "No.", "東京の天気は晴れです。"
TROUBLE = "Out of graphics memory."
LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN = 0.1


def _sound(seconds: float, loudness: float = 0.1) -> AudioSegment:
    return AudioSegment(np.full(round(seconds * 16000), loudness, np.float32), 16000)


def _until(happened: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not happened():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.001)


class Threads(ActionDispatcher):
    """A thread for every action, as in the app."""

    def __init__(self) -> None:
        self._started: list[threading.Thread] = []

    def dispatch(self, action: Callable[[], None]) -> None:
        thread = threading.Thread(target=action, daemon=True)
        self._started.append(thread)
        thread.start()

    def do(self, ask: Callable[[], None]) -> None:
        """Ask Skryb for one thing and wait until it is done, but not for what that has set going."""
        before = len(self._started)
        ask()
        self._started[before].join(timeout=10)
        assert not self._started[before].is_alive()

    def wait_for_all(self) -> None:
        for thread in self._started:
            thread.join(timeout=10)
            assert not thread.is_alive()


class Engine(FakeTranscriptionEngine):
    """Writes down what was said, one recording at a time. While it is slow, each text waits for the test's *finish*."""

    works_ahead = False

    def __init__(self) -> None:
        super().__init__()
        self.said: dict[int, str] = {}  # by the length of the recording, which tells one from another
        self.warmup = MagicMock()
        self.slow = True
        self.fails_at: set[str] = set()
        self.asked: list[str] = []
        self._may_finish = threading.Semaphore(0)
        self._busy = threading.Lock()

    def transcribe(self, audio: AudioSegment, so_far: object = None) -> TranscriptionResult:
        assert self._busy.acquire(blocking=False), "two recordings at once"
        try:
            words = self.said[max(length for length in self.said if length <= audio.sample_count)]
            self.asked.append(words)
            if self.slow:
                assert self._may_finish.acquire(timeout=10)
            if words in self.fails_at:
                raise RuntimeError(TROUBLE)
            return TranscriptionResult(words, "en", 1.0, 0.1)
        finally:
            self._busy.release()

    def finish(self, texts: int = 1) -> None:
        self._may_finish.release(texts)


class Desk:
    """Skryb with a microphone, an icon by the clock and a text box."""

    def __init__(self, output: TextOutputHandler | None = None, **settings: object) -> None:
        self.events = RecordingEventBus()
        self.state = AppStateMachine(self.events)
        self.microphone, self.engine, self.typed = FakeAudioRecorder(), Engine(), FakeTextOutputHandler()
        self.history = MagicMock(spec=SessionDiagnostics)
        self.threads = Threads()
        self.skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=self.engine, output=output or self.typed,
            state_machine=self.state, event_bus=self.events, action_dispatcher=self.threads,
            diagnostics=self.history, is_silent=is_silent_or_accidental_tap, **settings,
        )
        self.icon = MagicMock()
        self.icon.run.side_effect = lambda setup: setup(self.icon)
        SystemTrayApp(
            use_case=self.skryb, state_machine=self.state, event_bus=self.events, hotkey_listener=MagicMock(),
            tray_factory=lambda **_kwargs: self.icon,
        ).run()

    def press(self) -> None:
        self.threads.do(self.skryb.on_hotkey_activated)

    def let_go(self) -> None:
        self.threads.do(self.skryb.on_hotkey_deactivated)

    def esc(self) -> None:
        self.threads.do(self.skryb.on_cancel)

    def pause(self) -> None:
        self.threads.do(self.skryb.on_pause_toggled)

    def say(self, words: str) -> AudioSegment:
        """Into the recording under way. The next *press* ends it with this in it."""
        recording = _sound(2.0 + 0.1 * len(self.engine.said))
        self.engine.said[recording.sample_count] = words
        self.microphone.will_return(recording)
        if self.engine.works_ahead:
            self.microphone.captured_on_frame(recording.data)
        return recording

    def dictate(self, *texts: str) -> None:
        for words in texts:
            self.press()
            self.say(words)
            self.press()

    def finish_writing(self) -> None:
        self.engine.slow = False
        self.engine.finish(len(self.engine.said))
        self.threads.wait_for_all()

    def icon_says(self) -> str:
        shown = self.icon.update_state.call_args_list
        return shown[-1].args[1] if shown else "Ready"

    def states_after(self, count: int) -> list[str]:
        return [event.new_state for event in self.events.history[count:] if isinstance(event, StateChangedEvent)]


@pytest.mark.parametrize("shortcut", ["tapped", "held"])
def test_a_press_while_the_last_text_is_worked_out_starts_a_recording_like_any_other(shortcut: str) -> None:
    desk = Desk()
    end = desk.press if shortcut == "tapped" else desk.let_go
    desk.press()
    desk.say(FIRST)
    end()
    assert desk.icon_says() == "Transcribing…"

    desk.press()

    assert desk.microphone.is_recording()
    assert desk.state.state is AppState.RECORDING
    assert desk.icon_says() == "Recording…"
    assert len(desk.events.events_of(RecordingStartedEvent)) == 2
    desk.say(SECOND)
    end()
    assert not desk.microphone.is_recording()
    assert len(desk.events.events_of(RecordingStoppedEvent)) == 2
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST, SECOND]
    assert desk.icon_says() == "Ready"


def test_as_many_as_somebody_can_say_land_once_each_in_the_order_they_were_spoken() -> None:
    desk = Desk()
    texts = [FIRST, SECOND, SECOND, THIRD, "um", FIRST]

    desk.dictate(*texts)
    assert desk.typed.outputs == []
    assert desk.state.state is AppState.TRANSCRIBING
    desk.finish_writing()

    assert desk.typed.outputs == texts
    assert [event.text for event in desk.events.events_of(TranscriptionCompletedEvent)] == texts
    assert desk.state.state is AppState.IDLE


def test_history_gets_a_line_for_each_with_its_own_recording() -> None:
    desk = Desk()
    recordings = []
    for words in (FIRST, SECOND, THIRD):
        desk.press()
        recordings.append(desk.say(words))
        desk.press()

    desk.finish_writing()

    lines = [call.args[:2] for call in desk.history.transcription_finished.call_args_list]
    assert [audio for audio, _ in lines] == recordings
    assert [result.text for _, result in lines] == [FIRST, SECOND, THIRD]


def test_the_older_text_is_typed_in_the_middle_of_the_next_recording_which_runs_on_untouched() -> None:
    desk = Desk()
    desk.dictate(FIRST)
    desk.press()
    so_far = len(desk.events.history)

    desk.engine.finish()
    _until(lambda: desk.events.events_of(TranscriptionCompletedEvent) != [])

    assert desk.typed.outputs == [FIRST]
    assert desk.state.state is AppState.RECORDING
    assert desk.states_after(so_far) == []
    assert desk.microphone.is_recording()
    assert not desk.microphone.paused
    assert desk.microphone.stop_calls == 1
    desk.say(SECOND)
    desk.press()
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST, SECOND]


def test_skryb_knows_from_the_stop_key_on_whether_a_text_is_the_last_one_which_the_pill_leaves_with() -> None:
    at_the_stop_key, when_typed = [], []

    class Paste(TextOutputHandler):
        def output(self, text: str) -> None:
            when_typed.append(desk.skryb.has_more_to_write())

    desk = Desk(Paste())
    desk.events.subscribe(RecordingStoppedEvent, lambda _event: at_the_stop_key.append(desk.skryb.has_more_to_write()))
    desk.dictate(FIRST, SECOND)
    desk.engine.finish()
    _until(lambda: len(desk.events.events_of(TranscriptionCompletedEvent)) == 1)
    desk.press()
    desk.engine.finish()
    _until(lambda: len(desk.events.events_of(TranscriptionCompletedEvent)) == 2)
    desk.say(THIRD)
    desk.press()
    desk.finish_writing()

    assert at_the_stop_key == [False, True, False]
    assert when_typed == [True, True, False]


@pytest.mark.parametrize(("ended_with", "sound"), [
    pytest.param(Desk.esc, _sound(4.0), id="Esc"),
    pytest.param(Desk.press, _sound(0.05), id="a brush of the key"),
    pytest.param(Desk.let_go, _sound(3.0, loudness=0.0), id="three silent seconds"),
    pytest.param(Desk.press, None, id="nothing"),
])
def test_a_recording_that_ends_without_text_leaves_skryb_transcribing_until_the_older_one_is_there(
    ended_with: Callable[[Desk], None], sound: AudioSegment | None,
) -> None:
    desk = Desk()
    desk.dictate(FIRST)
    desk.press()
    so_far = len(desk.events.history)
    desk.microphone.will_return(sound)

    ended_with(desk)

    assert desk.states_after(so_far) == ["transcribing"]
    assert desk.icon_says() == "Transcribing…"
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST]
    assert desk.state.state is AppState.IDLE
    assert desk.icon_says() == "Ready"


def test_a_microphone_that_will_not_stop_or_open_is_reported_and_the_older_text_still_comes() -> None:
    desk = Desk()
    desk.dictate(FIRST)
    desk.press()

    desk.microphone.will_fail_stop(RuntimeError("The device is gone."))
    desk.press()
    desk.microphone.will_fail_start(RuntimeError("The device is gone."))
    desk.press()

    assert desk.state.state is AppState.TRANSCRIBING
    assert desk.icon.notify.call_count == 2
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST]
    assert desk.state.state is AppState.IDLE


class TestAnOlderTextThatFails:
    @pytest.fixture
    def desk(self) -> Desk:
        """The older text has just failed in the middle of the next recording."""
        desk = Desk()
        desk.engine.fails_at.add(FIRST)
        desk.dictate(FIRST)
        desk.press()
        self.so_far = len(desk.events.history)
        desk.engine.finish()
        _until(lambda: desk.events.events_of(TranscriptionFailedEvent) != [])
        return desk

    def test_is_told_as_always_while_the_recording_goes_on(self, desk: Desk) -> None:
        [lost] = desk.events.events_of(TranscriptionFailedEvent)

        assert (lost.error, lost.recoverable) == (TROUBLE, True)
        desk.icon.notify.assert_called_once_with("Skryb", f"Skryb couldn't turn that into text. {TROUBLE}")
        assert desk.states_after(self.so_far) == []
        assert desk.microphone.is_recording()
        assert desk.icon_says() == "Recording…"

    def test_can_be_tried_again_in_the_middle_of_it(self, desk: Desk) -> None:
        desk.engine.fails_at.clear()
        desk.engine.finish()

        desk.threads.do(desk.skryb.retry_last_recording)

        assert desk.typed.outputs == [FIRST]
        assert desk.state.state is AppState.RECORDING
        desk.say(SECOND)
        desk.press()
        desk.finish_writing()
        assert desk.typed.outputs == [FIRST, SECOND]
        assert desk.icon_says() == "Ready"

    def test_tried_again_still_lands_before_the_recording_it_was_asked_for_in(self, desk: Desk) -> None:
        desk.engine.fails_at.clear()
        put_in = desk.typed.output
        desk.typed.output = lambda text: (time.sleep(0.05 if text == FIRST else 0.0), put_in(text))

        desk.skryb.retry_last_recording()
        _until(lambda: desk.engine.asked == [FIRST, FIRST])
        desk.say(SECOND)
        desk.press()
        desk.finish_writing()

        assert desk.typed.outputs == [FIRST, SECOND]
        assert desk.state.state is AppState.IDLE

    def test_shows_on_the_icon_once_nobody_dictates_any_more_and_until_somebody_does_again(self, desk: Desk) -> None:
        desk.say(SECOND)
        desk.press()
        assert desk.icon_says() == "Transcribing…"
        desk.finish_writing()

        assert desk.typed.outputs == [SECOND]
        assert desk.state.state is AppState.IDLE
        assert desk.icon_says() == "Something went wrong"
        desk.press()
        assert desk.icon_says() == "Recording…"


def test_a_text_that_fails_with_another_still_to_come_does_not_hold_that_one_up() -> None:
    desk = Desk()
    desk.engine.fails_at.add(FIRST)
    desk.dictate(FIRST, SECOND, THIRD)
    so_far = len(desk.events.history)

    desk.finish_writing()

    assert desk.typed.outputs == [SECOND, THIRD]
    assert len(desk.events.events_of(TranscriptionFailedEvent)) == 1
    assert desk.states_after(so_far) == ["idle"]


def test_a_cancelled_recording_that_is_wanted_after_all_waits_for_the_texts_spoken_before_it() -> None:
    desk = Desk()
    desk.dictate(FIRST, SECOND)
    desk.press()
    desk.say(THIRD)
    desk.esc()

    desk.skryb.retry_last_recording()
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    desk.finish_writing()

    assert desk.typed.outputs == [FIRST, SECOND, THIRD]
    assert desk.state.state is AppState.IDLE


def test_the_notice_that_comes_last_is_about_the_recording_that_is_kept() -> None:
    desk = Desk()
    desk.engine.fails_at.add(FIRST)
    desk.dictate(FIRST)
    desk.press()
    cancelled = desk.say(SECOND)
    closing, may_close = threading.Event(), threading.Event()
    close = desk.microphone.stop_recording

    def slowly(tail: bool = True) -> AudioSegment | None:
        closing.set()
        assert may_close.wait(10)
        return close(tail)

    desk.microphone.stop_recording = slowly
    escaping = threading.Thread(target=desk.esc, daemon=True)
    escaping.start()
    assert closing.wait(10)
    desk.engine.finish()
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    may_close.set()
    escaping.join(10)
    desk.threads.wait_for_all()

    told = [event for event in desk.events.history if isinstance(event, TranscriptionFailedEvent | RecordingCancelledEvent)]
    kept = desk.skryb.kept_recording()
    assert (kept is cancelled) is isinstance(told[-1], RecordingCancelledEvent)


def test_an_update_or_another_model_waits_from_the_press_until_the_last_text_is_typed() -> None:
    desk = Desk()
    while_the_microphone_opens = []

    def no_sound_yet(_seconds: float) -> bool:
        while_the_microphone_opens.append((desk.state.state, desk.skryb.is_dictating()))
        return True

    desk.microphone.wait_for_sound = no_sound_yet
    assert not desk.skryb.is_dictating()
    desk.dictate(FIRST, SECOND)
    assert while_the_microphone_opens[0] == (AppState.IDLE, True)
    assert desk.skryb.is_dictating()
    desk.finish_writing()

    assert desk.typed.outputs == [FIRST, SECOND]
    assert not desk.skryb.is_dictating()


def test_an_update_or_another_model_waits_for_a_recording_that_is_tried_again() -> None:
    desk = Desk()
    desk.press()
    desk.say(FIRST)
    desk.esc()
    assert not desk.skryb.is_dictating()

    desk.skryb.retry_last_recording()
    _until(lambda: desk.engine.asked == [FIRST])

    assert desk.state.state is AppState.IDLE
    assert desk.skryb.is_dictating()
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST]
    assert not desk.skryb.is_dictating()


def test_pause_and_esc_act_on_the_recording_and_never_on_the_text_being_written() -> None:
    desk = Desk()
    desk.dictate(FIRST)
    desk.pause()
    desk.esc()
    assert desk.events.events_of(RecordingPausedEvent) == desk.events.events_of(RecordingCancelledEvent) == []

    desk.press()
    desk.pause()
    desk.engine.finish()
    _until(lambda: desk.events.events_of(TranscriptionCompletedEvent) != [])
    assert desk.microphone.paused
    assert desk.state.state is AppState.RECORDING
    desk.say(SECOND)
    desk.esc()

    assert desk.typed.outputs == [FIRST]
    assert desk.state.state is AppState.IDLE
    [cancelled] = desk.events.events_of(RecordingCancelledEvent)
    assert cancelled.recoverable


def test_the_recording_limit_ends_the_recording_it_belongs_to() -> None:
    limit = [600.0]
    desk = Desk(max_recording_seconds=lambda: limit[0])
    desk.dictate(FIRST)
    limit[0] = 0.05

    desk.say(SECOND)
    desk.press()
    _until(lambda: desk.state.state is AppState.TRANSCRIBING)

    assert len(desk.events.events_of(RecordingCappedEvent)) == 1
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST, SECOND]


@pytest.mark.parametrize("left", [SessionChange.LOCKED, SessionChange.ASLEEP])
def test_leaving_the_pc_ends_the_recording_and_both_texts_still_come(left: SessionChange) -> None:
    desk = Desk()
    desk.dictate(FIRST)
    desk.press()
    desk.say(SECOND)

    desk.threads.do(lambda: desk.events.publish(SessionChangedEvent(change=left)))

    assert not desk.microphone.is_recording()
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST, SECOND]


def test_other_apps_are_turned_down_for_each_recording_and_back_up_once_after_it(tmp_path: Path) -> None:
    desk = Desk()
    volumes = [0.8]
    ducking = AudioDucking(
        desk.events, mode=lambda: "lower", level=lambda: 0.25, notes=tmp_path / "lowered.json", own_pid=1,
        list_sessions=lambda: [AudioSession("music", 2, lambda: volumes[-1], volumes.append)],
    )

    desk.dictate(FIRST)
    desk.press()
    desk.engine.finish()
    _until(lambda: desk.typed.outputs == [FIRST])
    desk.say(SECOND)
    desk.press()
    desk.finish_writing()
    ducking.dispose()

    assert desk.typed.outputs == [FIRST, SECOND]
    assert volumes == pytest.approx([0.8, 0.2, 0.8, 0.2, 0.8])


@pytest.mark.parametrize("the_second", ["is recorded", "is worked out"])
def test_paste_again_undo_and_undo_the_clean_up_act_on_the_last_text_that_landed(the_second: str) -> None:
    memory = PasteMemory(lambda: 101, lambda: 0, 0x56325458)
    last, box, erased = LastDictation(), FakeTextOutputHandler(), []
    put_in = box.output
    box.output = lambda text: (memory.remember(text), put_in(text))
    last.route(paste=box, copy=FakeTextOutputHandler(), erase=erased.append, paste_memory=memory)
    desk = Desk(LastDictationDecorator(box, last), last_dictation=last)
    desk.dictate(FIRST)
    desk.press()
    if the_second == "is worked out":
        desk.say(SECOND)
        desk.press()
    desk.engine.finish()
    _until(lambda: len(desk.events.events_of(TranscriptionCompletedEvent)) == 1)

    desk.threads.do(desk.skryb.paste_last)
    desk.threads.do(desk.skryb.undo_last)

    assert box.outputs == [FIRST, FIRST]
    assert erased == [len(FIRST)]
    if the_second == "is recorded":
        desk.say(SECOND)
        desk.press()
    desk.finish_writing()
    desk.threads.do(desk.skryb.undo_last)
    assert box.outputs == [FIRST, FIRST, SECOND]
    assert erased == [len(FIRST), len(SECOND)]


def test_a_text_that_found_no_text_box_can_still_be_pasted_once_the_next_one_has_landed() -> None:
    last, box, notice = LastDictation(), FakeTextOutputHandler(), MagicMock()
    last.route(paste=box, copy=FakeTextOutputHandler())

    class Delivery(TextOutputHandler):
        def output(self, text: str) -> None:
            if text == FIRST:
                desk.events.publish(DeliveryFailedEvent(reason="no_text_field", text=text))
            else:
                box.output(text)

    desk = Desk(LastDictationDecorator(Delivery(), last), last_dictation=last)
    RecoveryNotices(
        desk.events, notice, lambda show: show(), paste_again=desk.skryb.paste_last,
        retry=MagicMock(), transcribe=MagicMock(), always_paste_in=MagicMock(), open_history=MagicMock(),
        other_models=MagicMock(), choose_model=MagicMock(),
    )
    desk.dictate(FIRST, SECOND)
    desk.finish_writing()
    assert box.outputs == [SECOND]

    _message, buttons = notice.show.call_args.args
    desk.threads.do(dict(buttons)["Paste again"])

    assert box.outputs == [SECOND, FIRST]


class WindowThread(GuiThreadDispatcher):
    """Does what it is given one after the other, on a thread of its own, while ``free``."""

    def __init__(self) -> None:
        self.free = threading.Event()
        self.free.set()
        self._actions: queue.Queue[Callable[[], None]] = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            action = self._actions.get()
            self.free.wait()
            action()

    def dispatch(self, action: Callable[[], None]) -> None:
        self._actions.put(action)

    def dispatch_after(self, seconds: float, action: Callable[[], None]) -> None:
        timer = threading.Timer(seconds, self.dispatch, (action,))
        timer.daemon = True
        timer.start()


def test_a_text_is_worked_out_and_fitted_to_the_text_box_only_once_the_one_before_it_is_in_there() -> None:
    """The paste is up to the window thread, and takes it a second when a shortcut is held down."""
    window, box, happened = WindowThread(), [], []

    class FittedToTheBox(TextOutputHandler):
        def output(self, text: str) -> None:
            happened.append(f"{text} follows {''.join(box) or 'nothing'}")
            window.dispatch(lambda: box.append(text))

    desk = Desk(
        FittedToTheBox(), once_typed=window.dispatch,
        on_transcription_starting=lambda: happened.append(f"box read with {len(box)} texts in it"),
    )
    desk.engine.slow = False
    window.free.clear()

    desk.dictate("A", "B")
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    assert desk.engine.asked == ["A"]
    assert desk.state.state is AppState.TRANSCRIBING
    window.free.set()
    desk.finish_writing()

    assert happened == [
        "box read with 0 texts in it", "A follows nothing", "box read with 1 texts in it", "B follows A",
    ]
    assert box == ["A", "B"]
    assert desk.state.state is AppState.IDLE


def test_the_persons_own_copy_comes_back_and_never_the_first_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard_preserving_decorator, "PASTE_CONSUME_DELAY_SECONDS", 0.05)
    window, box, clipboard, saved = WindowThread(), [], ["their own copy"], []

    class Paste(TextOutputHandler):
        def output(self, text: str) -> None:
            clipboard.append(text)
            box.append(clipboard[-1])

    class Preserver(ClipboardPreserver):
        def save(self) -> None:
            saved.append(clipboard[-1])

        def mark_as_ours(self) -> None:
            pass

        def restore(self) -> None:
            clipboard.append(saved[-1])

    chain = GuiThreadOutputDecorator(ClipboardPreservingDecorator(Paste(), Preserver(), window), window)
    desk = Desk(chain, once_typed=window.dispatch)

    desk.dictate(FIRST, SECOND, THIRD)
    desk.finish_writing()
    _until(lambda: clipboard[-1] == "their own copy" and box == [FIRST, SECOND, THIRD])

    assert saved == ["their own copy"] * 3


def test_the_next_recording_is_read_along_only_once_the_text_before_it_is_typed() -> None:
    window = WindowThread()
    desk = Desk(once_typed=window.dispatch)
    desk.engine.works_ahead = True
    desk.dictate(FIRST)
    desk.press()
    desk.say(SECOND)

    window.free.clear()
    desk.engine.finish()
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    desk.microphone.captured_on_frame(_sound(0.064, loudness=0.0).data)
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    assert desk.engine.asked == [FIRST]
    window.free.set()
    _until(lambda: desk.events.events_of(TranscriptionCompletedEvent) != [])
    desk.microphone.captured_on_frame(_sound(0.064, loudness=0.0).data)

    _until(lambda: desk.engine.asked == [FIRST, SECOND])
    assert desk.state.state is AppState.RECORDING
    desk.press()
    desk.finish_writing()
    assert desk.typed.outputs == [FIRST, SECOND]


def test_the_next_recording_wakes_no_engine_the_older_texts_are_still_waiting_for() -> None:
    now = [1000.0]
    desk = Desk(wake_after_idle_seconds=lambda: 60.0, clock=lambda: now[0])
    desk.dictate(FIRST, SECOND)
    now[0] += 61.0

    desk.dictate(THIRD)
    desk.finish_writing()

    desk.engine.warmup.assert_not_called()
    assert desk.typed.outputs == [FIRST, SECOND, THIRD]


def test_quitting_in_the_middle_of_it_waits_for_nobody_and_takes_no_model_from_a_run() -> None:
    desk = Desk()
    desk.engine.works_ahead = True
    desk.press()
    desk.say(FIRST)
    desk.press()
    _until(lambda: desk.engine.asked == [FIRST])
    desk.press()
    assert desk.microphone.is_recording()
    desk.say(SECOND)

    quitting = threading.Thread(target=desk.skryb.dispose, daemon=True)
    quitting.start()
    quitting.join(timeout=5)

    assert not quitting.is_alive()
    assert not desk.engine.dispose_called
    assert desk.engine.asked == [FIRST]
    desk.finish_writing()


@pytest.mark.parametrize("read_along", [False, True])
def test_a_text_still_in_line_when_skryb_closes_never_gets_to_the_model_that_was_let_go(read_along: bool) -> None:
    window = WindowThread()
    desk = Desk(once_typed=window.dispatch)
    desk.engine.slow, desk.engine.works_ahead = False, read_along
    window.free.clear()
    desk.dictate(FIRST, SECOND)
    _until(lambda: desk.typed.outputs == [FIRST])

    desk.skryb.dispose()
    assert desk.engine.dispose_called
    window.free.set()
    _until(lambda: desk.events.events_of(TranscriptionCompletedEvent) != [])
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)

    assert desk.engine.asked == [FIRST]
    assert desk.events.events_of(TranscriptionFailedEvent) == []


@pytest.mark.parametrize("seed", range(6))
def test_whatever_somebody_presses_every_dictation_lands_once_in_order_and_skryb_ends_up_ready(seed: int) -> None:
    chance = random.Random(seed)
    for _ in range(50):
        desk = Desk()
        desk.engine.slow = False
        takes = [chance.choice((0.0, 0.0, 0.001, 0.003)) for _ in range(20)]
        work_out = desk.engine.transcribe

        def slowly(audio: AudioSegment, takes: list[float] = takes, work_out: Callable = work_out) -> TranscriptionResult:
            time.sleep(takes.pop())
            return work_out(audio)

        desk.engine.transcribe = slowly
        spoken, recording, paused = [], False, False
        for step in range(chance.randint(4, 16)):
            key = chance.choice(("press", "press", "press", "let go", "esc", "pause", "wait"))
            ends = recording and key in ("press", "let go")
            if ends:
                words = f"{chance.choice((FIRST, SECOND, THIRD))} {step}"
                desk.say(words)
                spoken.append(words)
                if chance.random() < 0.2:
                    desk.engine.fails_at.add(words)
            {
                "press": desk.press, "let go": desk.let_go, "esc": desk.esc, "pause": desk.pause,
                "wait": lambda: time.sleep(0.002),
            }[key]()
            paused = (paused != (key == "pause")) if recording else False
            recording = key == "press" if not recording else not ends and key != "esc"
            assert (desk.state.state is AppState.RECORDING) is recording is desk.microphone.is_recording(), key
            assert desk.microphone.paused is paused or not recording
        if recording:
            desk.esc()
        desk.threads.wait_for_all()

        assert desk.typed.outputs == [words for words in spoken if words not in desk.engine.fails_at]
        assert len(desk.events.events_of(TranscriptionFailedEvent)) == len(desk.engine.fails_at)
        assert desk.state.state is AppState.IDLE
        assert desk.icon_says() == "Ready" or desk.engine.fails_at
