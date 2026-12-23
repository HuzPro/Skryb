"""Paste-last, copy-last and transcribing a cancelled or failed recording again."""

from unittest.mock import MagicMock

import numpy as np

from tests.fakes import FakeTextOutputHandler, FakeTranscriptionEngine
from tests.fakes.dispatcher import InlineActionDispatcher
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    NoLastDictationEvent,
    RecordingCancelledEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
    UndoUnavailableEvent,
)
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.output.dictionary_config import DictionaryConfig, DictionaryOptions
from skryb.output.last_dictation import LastDictation, LastDictationDecorator
from skryb.output.paste_memory import PasteMemory
from skryb.output.text_filter_decorator import TextFilterDecorator
from skryb.output.text_pipeline import PipelineMode, build_pipeline
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from skryb.tray.app import SystemTrayApp


def _audio(seconds: float) -> AudioSegment:
    samples = int(16000 * seconds)
    return AudioSegment(
        data=np.linspace(-0.2, 0.2, samples, dtype=np.float32), sample_rate=16000,
    )


def _result(text: str) -> TranscriptionResult:
    return TranscriptionResult(
        text=text, language="en", language_probability=0.97, transcription_seconds=0.3,
    )


class _MemoryRecordingOutput(FakeTextOutputHandler):
    """Records every delivered paste into *memory* the way DeliveryRecordingDecorator does."""

    def __init__(self, memory: PasteMemory) -> None:
        super().__init__()
        self._memory = memory

    def output(self, text: str) -> None:
        self._memory.remember(text)
        super().output(text)


class App:
    """The use case with its output chain split the way bootstrap splits it."""

    def __init__(self, *, with_pipeline: bool = False) -> None:
        self.event_bus = SimpleEventBus()
        self.state_machine = AppStateMachine(self.event_bus, initial_state=AppState.IDLE)
        self.recorder = MagicMock()
        self.engine = FakeTranscriptionEngine()
        self.window = 101
        self.clicks = 0
        self.memory = PasteMemory(lambda: self.window, lambda: self.clicks, 0x56325458)
        self.pasted = _MemoryRecordingOutput(self.memory)
        self.copied = FakeTextOutputHandler()
        self.erased: list[int] = []
        self.diagnostics = MagicMock(spec=SessionDiagnostics)
        self.diagnostics.estimate_transcription_seconds.return_value = None
        last = LastDictation()
        last.route(
            paste=self.pasted,
            copy=self.copied,
            erase=self.erased.append,
            paste_memory=self.memory,
        )
        chain: object = LastDictationDecorator(self.pasted, last)
        if with_pipeline:
            pipeline = build_pipeline(
                DictionaryConfig(options=DictionaryOptions(remove_fillers=True)),
                PipelineMode.BATCH,
            )
            chain = TextFilterDecorator(chain, pipeline)
        self.use_case = RecordAndTranscribeUseCase(
            recorder=self.recorder,
            engine=self.engine,
            output=chain,
            state_machine=self.state_machine,
            event_bus=self.event_bus,
            action_dispatcher=InlineActionDispatcher(),
            diagnostics=self.diagnostics,
            last_dictation=last,
        )
        self.events: list[object] = []
        for event_type in (
            NoLastDictationEvent, RecordingCancelledEvent,
            TranscriptionCompletedEvent, TranscriptionFailedEvent,
            UndoUnavailableEvent,
        ):
            self.event_bus.subscribe(event_type, self.events.append)

    def dictate(self, audio: AudioSegment, text: str | Exception) -> None:
        if isinstance(text, Exception):
            self.engine.will_fail(text)
        else:
            self.engine.will_return(_result(text))
        self.recorder.stop_recording.return_value = audio
        self.use_case.on_hotkey_activated()
        self.use_case.on_hotkey_activated()

    def cancel(self, audio: AudioSegment | None) -> None:
        self.recorder.stop_recording.return_value = audio
        self.use_case.on_hotkey_activated()
        self.use_case.on_cancel()

    def of_type(self, event_type: type) -> list:
        return [event for event in self.events if isinstance(event, event_type)]


def test_paste_last_resends_the_final_text_and_copy_last_only_writes_the_clipboard() -> None:
    app = App()
    app.dictate(_audio(2.0), "Ship the build — naïve café ✓")

    app.use_case.paste_last()
    app.use_case.copy_last()

    assert app.pasted.outputs == ["Ship the build — naïve café ✓"] * 2
    assert app.copied.outputs == ["Ship the build — naïve café ✓"]
    assert app.of_type(NoLastDictationEvent) == []


def test_copy_last_leaves_out_the_spaces_that_fitted_it_to_the_caret_and_paste_last_keeps_them(
) -> None:
    app = App()
    app.dictate(_audio(2.0), " and then naïve café ✓ 東京. ")

    app.use_case.paste_last()
    app.use_case.copy_last()

    assert app.pasted.outputs == [" and then naïve café ✓ 東京. "] * 2
    assert app.copied.outputs == ["and then naïve café ✓ 東京."]


def test_asking_for_the_last_dictation_before_any_notifies_once_per_ask() -> None:
    app = App()

    app.use_case.paste_last()
    app.use_case.copy_last()

    assert app.pasted.outputs == [] and app.copied.outputs == []
    assert len(app.of_type(NoLastDictationEvent)) == 2


def test_an_empty_result_does_not_replace_the_last_dictation() -> None:
    app = App()
    app.dictate(_audio(1.5), "Keep this one.")
    app.dictate(_audio(1.5), "   ")

    app.use_case.paste_last()

    assert app.pasted.outputs == ["Keep this one.", "Keep this one."]


def test_a_cancelled_recording_can_still_be_transcribed_and_pasted() -> None:
    app = App()
    kept = _audio(3.0)
    app.cancel(kept)
    app.engine.will_return(_result("I did mean to send this"))

    app.use_case.retry_last_recording()

    assert app.of_type(RecordingCancelledEvent)[0].recoverable is True
    assert app.engine.transcribe_calls == [kept]
    assert app.pasted.outputs == ["I did mean to send this"]
    assert app.of_type(TranscriptionCompletedEvent)[-1].text == "I did mean to send this"
    assert app.state_machine.state == AppState.IDLE


def test_transcribing_it_again_a_second_time_does_nothing() -> None:
    app = App()
    app.cancel(_audio(3.0))
    app.engine.will_return(_result("once"))

    app.use_case.retry_last_recording()
    app.use_case.retry_last_recording()

    assert app.pasted.outputs == ["once"]


def test_a_cancel_with_no_usable_audio_offers_nothing() -> None:
    for audio in (None, _audio(0.05)):
        app = App()
        app.cancel(audio)
        app.use_case.retry_last_recording()

        assert app.of_type(RecordingCancelledEvent)[0].recoverable is False
        assert app.engine.transcribe_calls == []


def test_a_failed_transcription_can_be_retried_and_a_second_failure_is_offered_again(
) -> None:
    app = App()
    audio = _audio(4.0)
    app.dictate(audio, RuntimeError("CUDA failed with error out of memory"))

    app.use_case.retry_last_recording()
    app.engine.will_return(_result("worked the third time"))
    app.use_case.retry_last_recording()

    failures = app.of_type(TranscriptionFailedEvent)
    assert [failure.recoverable for failure in failures] == [True, True]
    assert app.engine.transcribe_calls == [audio, audio, audio]
    assert app.pasted.outputs == ["worked the third time"]
    assert app.state_machine.state == AppState.IDLE


def test_the_tray_icon_leaves_the_error_colour_after_a_successful_retry() -> None:
    app = App()
    icon = MagicMock()
    icon.run.side_effect = lambda setup: setup(icon)
    SystemTrayApp(
        use_case=app.use_case,
        state_machine=app.state_machine,
        event_bus=app.event_bus,
        hotkey_listener=MagicMock(),
        tray_factory=lambda **_kwargs: icon,
    ).run()
    app.dictate(_audio(4.0), RuntimeError("CUDA failed with error out of memory"))
    app.use_case.retry_last_recording()
    assert icon.update_state.call_args.args == (AppState.ERROR, "Something went wrong")

    app.engine.will_return(_result("worked the third time"))
    app.use_case.retry_last_recording()

    assert app.pasted.outputs == ["worked the third time"]
    assert icon.update_state.call_args.args == (AppState.IDLE, "Ready")


def test_a_retry_failure_never_disturbs_a_recording_in_progress() -> None:
    app = App()
    app.dictate(_audio(2.0), RuntimeError("model is still loading"))
    app.use_case.on_hotkey_activated()
    assert app.state_machine.state == AppState.RECORDING

    app.use_case.retry_last_recording()

    assert app.state_machine.state == AppState.RECORDING
    assert len(app.of_type(TranscriptionFailedEvent)) == 2


def test_undo_last_before_any_dictation_notifies_and_sends_no_backspaces() -> None:
    app = App()

    app.use_case.undo_last()

    assert app.erased == []
    assert len(app.of_type(NoLastDictationEvent)) == 1
    assert app.of_type(UndoUnavailableEvent) == []


def test_undo_last_erases_the_exact_paste_once_and_refuses_a_second_undo() -> None:
    app = App()
    app.dictate(_audio(2.0), "Line one\r\nnaïve café ✓")

    app.use_case.undo_last()
    app.use_case.undo_last()

    assert app.erased == [len("Line one\nnaïve café ✓")]
    assert len(app.of_type(UndoUnavailableEvent)) == 1


def test_undo_last_refuses_to_delete_after_a_click_or_window_switch() -> None:
    app = App()
    app.dictate(_audio(2.0), "Keep this text safe.")
    app.clicks += 1

    app.use_case.undo_last()

    assert app.erased == []
    assert len(app.of_type(UndoUnavailableEvent)) == 1


def test_tray_notifies_when_undo_is_unavailable() -> None:
    app = App()
    icon = MagicMock()
    icon.run.side_effect = lambda setup: setup(icon)
    SystemTrayApp(
        use_case=app.use_case,
        state_machine=app.state_machine,
        event_bus=app.event_bus,
        hotkey_listener=MagicMock(),
        tray_factory=lambda **_kwargs: icon,
    ).run()
    app.dictate(_audio(2.0), "Keep this.")
    app.window = 202

    app.use_case.undo_last()

    icon.notify.assert_called_with("Skryb", "Nothing to undo here.")


def test_restore_raw_before_any_dictation_notifies_and_pastes_nothing() -> None:
    app = App(with_pipeline=True)

    app.use_case.restore_raw()

    assert app.pasted.outputs == []
    assert app.erased == []
    assert len(app.of_type(NoLastDictationEvent)) == 1


def test_restore_raw_replaces_cleaned_dictation_in_place_is_idempotent_and_can_be_undone() -> None:
    app = App(with_pipeline=True)
    raw = "Um, I want, I want to go to the café."
    app.dictate(_audio(2.0), raw)
    assert app.pasted.outputs == ["I want to go to the café. "]

    app.use_case.restore_raw()
    app.use_case.restore_raw()

    assert app.erased == [len("I want to go to the café. ")]
    assert app.pasted.outputs == ["I want to go to the café. ", raw + " "]

    app.use_case.undo_last()

    assert app.erased == [len("I want to go to the café. "), len(raw + " ")]


def test_restore_raw_preserves_leading_space_mid_sentence_and_pastes_without_erasing_after_a_click() -> None:
    app = App()
    app.use_case._last_dictation.remember(" okay", raw="Um, okay")
    app.memory.remember(" okay")

    app.use_case.restore_raw()
    assert app.erased == [5]
    assert app.pasted.outputs == [" Um, okay"]

    app.clicks += 1
    app.use_case.restore_raw()
    assert app.erased == [5]
    assert app.pasted.outputs == [" Um, okay", "Um, okay"]


def test_restore_raw_works_after_retrying_a_cancelled_recording() -> None:
    app = App(with_pipeline=True)
    app.cancel(_audio(2.0))
    raw = "Uh, send send the invoice."
    app.engine.will_return(_result(raw))

    app.use_case.retry_last_recording()
    app.use_case.restore_raw()

    assert app.pasted.outputs == ["Send the invoice. ", raw + " "]
    assert app.erased == [len("Send the invoice. ")]
