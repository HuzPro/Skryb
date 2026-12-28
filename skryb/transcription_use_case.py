import ctypes
import functools
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.action_dispatcher import ActionDispatcher
from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DomainEvent,
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    ErrorOccurredEvent,
    MicrophoneFailedEvent,
    MicrophoneLateEvent,
    MicrophoneStoppedEvent,
    ModelDeletionStartedEvent,
    NoLastDictationEvent,
    OftenUnsureEvent,
    RecordingCancelledEvent,
    RecordingCapWarningEvent,
    RecordingCappedEvent,
    RecordingPausedEvent,
    RecordingResumedEvent,
    RecordingStartedEvent,
    RecordingStoppedEvent,
    RecordingStoppingEvent,
    RetryStartedEvent,
    SessionChange,
    SessionChangedEvent,
    StateChangedEvent,
    TranscriptionCompletedEvent,
    TranscriptionEmptyEvent,
    TranscriptionFailedEvent,
    TranscriptionStartedEvent,
    UndoUnavailableEvent,
)
from skryb.core.exceptions import EngineSwapError, MicrophoneError, ModelReloadError
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.profiler import NULL_PROFILER, LatencyProfiler
from skryb.diagnostics.session import SessionDiagnostics
from skryb.downloads.failure import graphics_driver_refused, in_words
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.dictation_trace import DictationTrace, begin_trace, end_trace
from skryb.output.handler import TextOutputHandler
from skryb.output.last_dictation import LastDictation, UndoOutcome
from skryb.people.hints import hears_arabic, may_be_urdu, read_again, transcribe_with_terms
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment, load_recording
from skryb.recording.recorder import AudioRecorder
from skryb.recording.speech_level import has_no_sound
from skryb.recording.unfinished import UnfinishedRecording
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_turns import EngineTurns
from skryb.transcription.lost_card import LostCard
from skryb.transcription.placeholder_engine import PlaceholderEngine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.streaming.live_streaming_controller import (
    LiveStreamingController,
)
from skryb.transcription.streaming.streaming_engine import (
    StreamingTranscriptionEngine,
)
from skryb.transcription.work_ahead import TextSoFar, WorkAhead

if TYPE_CHECKING:
    import numpy as np

_logger = logging.getLogger(__name__)
_MIN_DURATION_SECONDS = 0.1
# A shorter recording without words is somebody brushing the shortcut, and needs no message.
_BRUSH_SECONDS = 0.5
# From here on one without words is kept, to be played or tried again.
_KEEP_SECONDS = 5.0
# This long, it is always tried, however quiet.
_ALWAYS_TRY_SECONDS = 30.0
_DEFAULT_MAX_RECORDING_SECONDS = 600.0
# How long an open microphone may send nothing before Skryb says so, and before it gives
# up. Bluetooth headsets have taken three seconds.
_LATE_SOUND_SECONDS = 1.0
_NO_SOUND_SECONDS = 10.0
# What closing Skryb in the middle of a dictation waits for the disk to have the last of it. A slow one took 72 ms.
_LAST_PIECE_SECONDS = 1.0
# The model is often unsure when it was of so many of the last so many dictations.
_OFTEN_UNSURE, _OF_THE_LAST = 2, 10


def _default_cap() -> float:
    return _DEFAULT_MAX_RECORDING_SECONDS


def _no_warning() -> float:
    return 0.0


def _never_wake() -> float:
    return 0.0


def _no_terms() -> Sequence[Term]:
    return ()


def _english() -> str:
    return "en"


def _as_heard(text: str, _language: str | None) -> str:
    return text


def _no_prefetch() -> None:
    return None


def _nothing_in_the_way() -> None:
    return None


def _no_short_selection() -> bool:
    return False


_ALTERNATIVES_MAX_SECONDS = 3.0


class _Opening:
    """A microphone Windows has opened that hasn't sent a block of sound yet."""

    def __init__(self) -> None:
        self.since = time.monotonic()
        self.late = False


class _DictationSpan:
    """Per-stage millisecond timestamps for one dictation when opt-in profiling is active."""

    def __init__(self, *, idle_before_seconds: float | None, hotkey_at: float, hotkey_late_ms: float, dispatched_at: float) -> None:
        self.idle_before_seconds = idle_before_seconds
        self.started_from_at = hotkey_at if hotkey_at > 0.0 else dispatched_at
        self.start_hotkey_late_ms = hotkey_late_ms
        self.start_dispatch_ms = max(0.0, (dispatched_at - hotkey_at) * 1000.0) if hotkey_at > 0.0 else 0.0
        self.mic_open_ms = 0.0
        self.mic_opened_at = 0.0
        self.mic_first_sound_ms = 0.0
        self.announce_ms = 0.0
        self.total_start_ms = 0.0
        self.stop_from_at = 0.0
        self.stop_hotkey_late_ms = 0.0
        self.stop_dispatch_ms = 0.0
        self.close_mic_ms = 0.0
        self.queue_wait_ms = 0.0
        self.transcribe_ms = 0.0
        self.engine_ms = 0.0
        self.output_ms = 0.0
        self.wait_typed_ms = 0.0
        self.total_stop_to_typed_ms = 0.0
        self.work_ahead: dict[str, object] | None = None

    def to_record(
        self,
        *,
        outcome: str,
        model: str,
        engine: str,
        device: str,
        audio_seconds: float,
        word_count: int = 0,
    ) -> dict[str, object]:
        record: dict[str, object] = {
            "outcome": outcome,
            "model": model,
            "engine": engine,
            "device": device,
            "audio_seconds": round(audio_seconds, 3),
            "word_count": word_count,
            "idle_before_seconds": None if self.idle_before_seconds is None else round(self.idle_before_seconds, 2),
            "start": {
                "hotkey_late_ms": round(self.start_hotkey_late_ms, 1),
                "hotkey_to_dispatch_ms": round(self.start_dispatch_ms, 1),
                "mic_open_ms": round(self.mic_open_ms, 1),
                "mic_first_sound_ms": round(self.mic_first_sound_ms, 1),
                "announce_ms": round(self.announce_ms, 1),
                "total_start_ms": round(self.total_start_ms, 1),
            },
            "stop": {
                "hotkey_late_ms": round(self.stop_hotkey_late_ms, 1),
                "hotkey_to_dispatch_ms": round(self.stop_dispatch_ms, 1),
                "close_mic_ms": round(self.close_mic_ms, 1),
                "queue_wait_ms": round(self.queue_wait_ms, 1),
                "transcribe_ms": round(self.transcribe_ms, 1),
                "engine_ms": round(self.engine_ms, 1),
                "output_ms": round(self.output_ms, 1),
                "wait_typed_ms": round(self.wait_typed_ms, 1),
                "total_stop_to_typed_ms": round(self.total_stop_to_typed_ms, 1),
            },
        }
        if self.work_ahead is not None:
            record["work_ahead"] = self.work_ahead
        return record


class RecordAndTranscribeUseCase:

    def __init__(
        self,
        recorder: AudioRecorder,
        engine: TranscriptionEngine,
        output: TextOutputHandler,
        state_machine: AppStateMachine,
        event_bus: EventBus,
        action_dispatcher: ActionDispatcher,
        diagnostics: SessionDiagnostics,
        max_recording_seconds: Callable[[], float] = _default_cap,
        streaming_controller: LiveStreamingController | None = None,
        is_streaming_mode: Callable[[], bool] | None = None,
        prepare_audio: Callable[[AudioSegment], AudioSegment] | None = None,
        warn_before_cap_seconds: Callable[[], float] = _no_warning,
        last_dictation: LastDictation | None = None,
        wake_after_idle_seconds: Callable[[], float] = _never_wake,
        clock: Callable[[], float] = time.monotonic,
        engine_turns: EngineTurns | None = None,
        terms: Callable[[], Sequence[Term]] = _no_terms,
        language: Callable[[], str] = _english,
        clean_up: Callable[[str, str | None], str] = _as_heard,
        make_room: Callable[[], None] = _nothing_in_the_way,
        on_transcription_starting: Callable[[], None] = _no_prefetch,
        is_silent: Callable[[AudioSegment], bool] | None = None,
        into_password_box: Callable[[], bool] = lambda: False,
        once_typed: Callable[[Callable[[], None]], None] = lambda action: action(),
        unfinished_recording: Callable[[], UnfinishedRecording] = UnfinishedRecording,
        lost_card: LostCard | None = None,
        profiler: LatencyProfiler = NULL_PROFILER,
        has_short_selection: Callable[[], bool] = _no_short_selection,
    ) -> None:
        self._recorder = recorder
        self._engine = engine
        self._output = output
        self._state_machine = state_machine
        self._event_bus = event_bus
        self._dispatcher = action_dispatcher
        self._diagnostics = diagnostics
        self._profiler = profiler
        self._span: _DictationSpan | None = None
        self._last_dictation_ended_at: float | None = None
        # Both limits are asked at every start, so a saved change applies to
        # the next recording.
        self._max_recording_seconds = max_recording_seconds
        self._warn_before_cap_seconds = warn_before_cap_seconds
        self._streaming = streaming_controller
        self._is_streaming_mode = is_streaming_mode or (lambda: False)
        # Runs on the audio the engine hears only; history keeps the original.
        self._prepare_audio = prepare_audio or (lambda audio: audio)
        self._streaming_active = False
        self._stream_requested_at: datetime | None = None
        # What goes into a password box is kept nowhere. Live text and a recording that is never typed don't read the box on
        # their way, so they ask.
        self._into_password_box = into_password_box
        self._stream_is_secret = False
        # Re-entrant, because a dispatcher may work a text out on the thread that ended its recording.
        self._action_lock = threading.RLock()
        # What was asked for and isn't done yet, such as a begin and its end, oldest first.
        self._steps: deque[Callable[[], Callable[[], None] | None]] = deque()
        # One for each text that is still to come, oldest first, and set once it is typed. Each waits for
        # the one before it, so they land in the order they were spoken.
        self._unwritten: list[threading.Event] = []
        # Runs an action as soon as everything given to the output so far is typed.
        self._once_typed = once_typed
        # A retry from history runs beside live dictation, and a meeting can
        # share the model; one model must never decode two recordings at once.
        self.engine_turns = engine_turns or EngineTurns()
        # Live text can't start before its model is there. A press that
        # comes earlier is replayed on ``LOADING → IDLE``, once however
        # often it came: the user's intent is "start the moment you're
        # ready", not "start N times".
        self._queued_activation = False
        # ``threading.Timer`` is one-shot: scheduled at recording start
        # to enforce the duration cap, cancelled when the user stops
        # normally or replaced when the recording finishes auto-stopped.
        self._cap_timer: threading.Timer | None = None
        self._cap_warning_timer: threading.Timer | None = None
        self._opening: _Opening | None = None
        # Paused time does not count towards the cap: the cap bounds the
        # audio, and a pause records none.
        self._paused = False
        # Reads the recording under way at every pause, when the engine is quick enough for that.
        self._ahead: WorkAhead | None = None
        # The last recording as it is on disk until its text is there, in case Skryb never gets that far.
        self._unfinished_recording = unfinished_recording
        self._on_disk = UnfinishedRecording()
        self._cap_seconds = _DEFAULT_MAX_RECORDING_SECONDS
        self._warn_seconds = 0.0
        self._cap_warned = False
        self._cap_remaining = self._cap_seconds
        self._cap_started_at = 0.0
        self._last_dictation = last_dictation or LastDictation()
        # The last recording that was cancelled or failed to transcribe,
        # kept in memory so the notice beside it can still transcribe it.
        self._unfinished: tuple[AudioSegment, UnfinishedRecording] | None = None
        self._unfinished_lock = threading.Lock()
        # Empties the graphics memory of what can wait, before a resting model comes back to it.
        self._make_room = make_room
        # After a quiet spell the first decode ran several times slower in
        # the logs, most likely the GPU clocking down and the driver paging
        # the idle model out. A recording that starts after this long wakes
        # the engine while the speaker is still talking. Zero turns it off.
        self._wake_after_idle_seconds = wake_after_idle_seconds
        self._clock = clock
        self._engine_used_at = clock()
        self._needs_wake = False
        # The model gave its memory back in a quiet spell, and the last try to have it again failed.
        self._model_missing = False
        self._lost_card = lost_card
        self._unsure: deque[bool] = deque(maxlen=_OF_THE_LAST)
        self._quitting = False
        # The people and terms list, read at each decode so an edit applies to the next dictation.
        self._terms = terms
        self._language = language
        # The cleanup rules switched on now. A dictation meets them in the
        # output chain on its way to the text box; a history retry is shown,
        # never typed, so it takes them from here.
        self._clean_up = clean_up
        self._on_transcription_starting = on_transcription_starting
        self._has_short_selection = has_short_selection
        self._is_silent = is_silent
        event_bus.subscribe(StateChangedEvent, self._on_state_changed)
        event_bus.subscribe(MicrophoneStoppedEvent, self._on_microphone_stopped)
        event_bus.subscribe(SessionChangedEvent, self._on_session_changed)
        event_bus.subscribe(EngineLoadStartedEvent, self._let_the_second_model_go)
        event_bus.subscribe(ModelDeletionStartedEvent, self._let_the_second_model_go)

    def on_hotkey_activated(self) -> None:
        self._do_in_order(self._handle_activate)

    def on_hotkey_deactivated(self) -> None:
        self._do_in_order(self._handle_deactivate)

    def on_pause_toggled(self) -> None:
        self._do_in_order(self._handle_pause_toggle)

    def on_cancel(self) -> None:
        self._do_in_order(self._handle_cancel)

    def _do_in_order(self, step: Callable[[], Callable[[], None] | None]) -> None:
        self._steps.append(step)
        self._dispatcher.dispatch(self._do_the_next_step)

    def _do_the_next_step(self) -> None:
        """The thread that comes first does the first one, or an end could overtake its begin and leave the microphone on."""
        with self._action_lock:
            rest = self._steps.popleft()()
        if rest is not None:
            rest()

    def is_recording(self) -> bool:
        return self._opening is not None or self._state_machine.state == AppState.RECORDING

    def is_dictating(self) -> bool:
        """Whether somebody records or a text is still to come."""
        return self.is_recording() or bool(self._unwritten) or self._state_machine.state is AppState.TRANSCRIBING

    def has_more_to_write(self) -> bool:
        """Whether another text follows the one that is being typed right now."""
        return self.is_recording() or len(self._unwritten) > 1

    def paste_last(self, text: str = "") -> None:
        """Deliver the last dictation's final text again, or the older *text*, as output is set up now."""
        self._dispatcher.dispatch(
            lambda: self._repeat_last_dictation(lambda: self._last_dictation.paste(text)),
        )

    def copy_last(self) -> None:
        """Put the last dictation's final text on the clipboard, nothing more."""
        self._dispatcher.dispatch(
            lambda: self._repeat_last_dictation(self._last_dictation.copy),
        )

    def undo_last(self) -> None:
        """Erase the last dictation from the active box if the cursor has not moved."""
        self._dispatcher.dispatch(self._undo_last_dictation)

    def restore_raw(self) -> None:
        """Replace the last dictation with what the engine heard, or paste it raw."""
        self._dispatcher.dispatch(
            lambda: self._repeat_last_dictation(self._last_dictation.restore_raw),
        )

    def retry_last_recording(self) -> None:
        """Transcribe the last cancelled or failed recording and deliver it."""
        self._dispatcher.dispatch(self._transcribe_unfinished)

    def transcribe_saved(self, recording: Path) -> None:
        """Transcribe a recording that is in history and deliver its text."""
        self._dispatcher.dispatch(lambda: self._transcribe_again(load_recording(recording), UnfinishedRecording()))

    def _repeat_last_dictation(self, send: Callable[[], bool]) -> None:
        if not send():
            self._event_bus.publish(NoLastDictationEvent())

    def _undo_last_dictation(self) -> None:
        outcome = self._last_dictation.undo()
        if outcome is UndoOutcome.NO_DICTATION:
            self._event_bus.publish(NoLastDictationEvent())
        elif outcome is UndoOutcome.NOT_IN_PLACE:
            self._event_bus.publish(UndoUnavailableEvent())

    def _keep_unfinished(self, audio: AudioSegment | None, on_disk: UnfinishedRecording) -> bool:
        if audio is None or audio.duration_seconds < _MIN_DURATION_SECONDS:
            return False
        with self._unfinished_lock:
            self._unfinished = audio, on_disk
        return True

    def kept_recording(self) -> AudioSegment | None:
        """The recording ``retry_last_recording`` would transcribe."""
        with self._unfinished_lock:
            return self._unfinished[0] if self._unfinished else None

    def _transcribe_unfinished(self) -> None:
        with self._unfinished_lock:
            unfinished, self._unfinished = self._unfinished, None
        if unfinished is not None:
            self._transcribe_again(*unfinished)

    def _transcribe_again(self, audio: AudioSegment, on_disk: UnfinishedRecording) -> None:
        self._event_bus.publish(RetryStartedEvent())
        requested_at = datetime.now(UTC)
        self._on_transcription_starting()
        with self._action_lock:
            before, written = self._line_up()
        self._do_transcription(audio, requested_at, None, before, written, on_disk)

    def _transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        return self._read(self._prepare_audio(audio))

    def _read(self, heard: AudioSegment, so_far: TextSoFar | None = None) -> TranscriptionResult:
        self._state_machine.wait_until_loaded()
        terms, language = self._terms(), self._language()
        with self._engine_in_use():
            engine = self._engine
            result = transcribe_with_terms(engine, heard, terms, language, so_far)
        if not (result.unsure or may_be_urdu(result, language)):
            return result
        return read_again(engine, heard, terms, result, lambda: so_far is not None and bool(so_far.drop.value))

    def meeting_turn(self) -> AbstractContextManager[ctypes.c_int]:
        """A turn on the model for a line of a meeting, and how many dictations wait for its end. Each goes before the next line."""
        return self._engine_in_use(self.engine_turns.meeting())

    @contextmanager
    def _engine_in_use(self, turn: AbstractContextManager[ctypes.c_int | None] | None = None) -> Iterator[ctypes.c_int | None]:
        """Dictation's turn on the model, or *turn*. One that rests comes back for it, and Skryb says once when it can't."""
        try:
            with self._noted_as_use(turn or self.engine_turns.dictation()) as waiting:
                yield waiting
        except ModelReloadError as exc:
            if not self._model_missing and (turn is not None or not graphics_driver_refused(exc)):
                self._model_missing = True
                self._event_bus.publish(EngineLoadFailedEvent(error=str(exc)))
            raise
        if self._model_missing:
            self._model_missing = False
            self._event_bus.publish(EngineLoadCompletedEvent())

    @contextmanager
    def _noted_as_use(self, turn: AbstractContextManager[ctypes.c_int | None]) -> Iterator[ctypes.c_int | None]:
        with turn as waiting:
            try:
                if self._engine.is_resting():
                    self._make_room()
                yield waiting
            finally:
                self._engine_used_at = self._clock()

    def rest_engine_if_quiet(self, seconds: float, in_meeting: bool) -> None:
        """Let the model rest once nobody has used it for *seconds*. The next recording has it back by itself."""
        with self.engine_turns.dictation():
            if in_meeting or self.is_dictating():
                self._engine_used_at = self._clock()
            elif self._clock() - self._engine_used_at >= seconds:
                self._engine.rest()

    def _should_wake_engine(self) -> bool:
        if self._unwritten:
            return False  # an older text wakes it, and must not wait for this
        wake_after = self._wake_after_idle_seconds()
        return wake_after > 0 and self._clock() - self._engine_used_at >= wake_after

    def _wake_engine_if_idle(self) -> None:
        if not self._needs_wake:
            return
        self._needs_wake = False
        self._engine_used_at = self._clock()
        self._dispatcher.dispatch(self._wake_engine)

    def _wake_engine(self) -> None:
        # The engine lock makes the dictation's own decode wait for this
        # warmup rather than run beside it on the same GPU.
        started = self._clock()
        try:
            with self._engine_in_use():
                self._engine.warmup()
        except Exception as exc:  # noqa: BLE001 - the dictation decodes anyway
            _logger.warning("Waking the engine after an idle spell failed: %s", exc)
            return
        _logger.info(
            "Engine woken after an idle spell in %.2fs.", self._engine_used_at - started,
        )
        self._profiler.record_engine_event(
            "engine_wake",
            seconds=round(self._engine_used_at - started, 3),
            device=self._engine_device_name(),
        )

    def retranscribe(
        self, recording: Path, on_done: Callable[[str | Exception], None],
    ) -> None:
        """Transcribe a saved recording again, for history; nothing is pasted."""

        def run() -> None:
            try:
                text = self._cleaned_transcript_of(recording)
            except Exception as exc:  # noqa: BLE001 - reported to the window
                on_done(exc)
                return
            on_done(text)

        self._dispatcher.dispatch(run)

    def _cleaned_transcript_of(self, recording: Path) -> str:
        result = self._transcribe(load_recording(recording))
        return self._clean_up(result.text, result.language)

    def _handle_pause_toggle(self) -> None:
        with self._action_lock:
            if self._state_machine.state != AppState.RECORDING:
                return
            self._paused = not self._paused
            self._recorder.set_paused(self._paused)
            if self._ahead is not None:
                self._ahead.set_paused(self._paused)
            if self._paused:
                self._cap_remaining -= time.monotonic() - self._cap_started_at
                self._cancel_cap_timer()
                self._event_bus.publish(RecordingPausedEvent())
                _logger.info("Recording paused.")
            else:
                self._schedule_cap_timer()
                self._event_bus.publish(RecordingResumedEvent())
                _logger.info("Recording resumed.")

    def _handle_cancel(self) -> None:
        with self._action_lock:
            if self._opening is not None:
                self._close_unheard_microphone()
                self._event_bus.publish(RecordingCancelledEvent())
                return
            if self._state_machine.state != AppState.RECORDING:
                return
            if self._streaming_active:
                # Streaming has already typed what it heard; there is
                # nothing left to discard, so cancel just stops.
                self._stop_streaming()
                return
            self._cancel_cap_timer()
            self._paused = False
            ahead = self._ahead
            span, self._span = self._span, None
            self._stop_working_ahead()
            on_disk = self._on_disk
            try:
                audio = self._recorder.stop_recording()
            except Exception as exc:
                on_disk.discard()
                self._report_error(
                    "Failed to stop recording",
                    exc,
                    lambda why: ErrorOccurredEvent(error=f"Skryb couldn't stop the recording. {why}"),
                )
                return
            on_disk.end()
            if span is not None:
                if ahead is not None:
                    span.work_ahead = ahead.profile_stats()
                self._finish_span(span, outcome="cancelled", audio_seconds=audio.duration_seconds if audio is not None else 0.0)
            self._settle()
            self._event_bus.publish(
                RecordingCancelledEvent(recoverable=self._keep_unfinished(audio, on_disk)),
            )
            _logger.info("Recording cancelled.")

            def keep_in_history() -> None:
                self._diagnostics.recording_cancelled(None if self._untyped(on_disk) else audio)
                on_disk.discard()

            self._dispatcher.dispatch(keep_in_history)

    def _handle_activate(self) -> Callable[[], None] | None:
        """What this gives back takes longer, and an end must not have to wait for it."""
        with self._action_lock:
            state = self._state_machine.state
            if state == AppState.LOADING and self._is_streaming_mode():
                self._queued_activation = True
                _logger.info("Hotkey queued - the live text model is still loading.")
                return None
            if self._opening is not None:
                self._give_up_on_sound()
            elif state == AppState.RECORDING:
                self._end_capture()
            elif state in (AppState.IDLE, AppState.LOADING) or self._unwritten:
                self._begin_capture()
            # Ignored while live text works out its last words.
            return functools.partial(self._follow, self._opening) if self._opening is not None else None

    def _follow(self, opening: _Opening) -> None:
        live = self._streaming_active
        self._announce_at_first_sound(opening)
        if live:
            self._stream_is_secret = self._into_password_box()

    def _announce_at_first_sound(self, opening: _Opening) -> None:
        """Say "recording" once the microphone sends sound, however long after Windows opened it.

        The lock is free meanwhile, so letting go, pressing again and Esc all still end it.
        """
        for seconds, nothing_came in (
            (_LATE_SOUND_SECONDS, self._say_no_sound_yet),
            (_NO_SOUND_SECONDS - _LATE_SOUND_SECONDS, self._give_up_on_sound),
        ):
            heard = self._recorder.wait_for_sound(seconds)
            with self._action_lock:
                if self._opening is not opening:
                    return
                if heard:
                    self._announce_recording()
                    return
                nothing_came()

    def _announce_recording(self) -> None:
        announce_started = time.perf_counter()
        waited = time.monotonic() - self._opening.since
        self._opening = None
        self._state_machine.transition_to(AppState.RECORDING)
        self._event_bus.publish(RecordingStartedEvent())
        self._schedule_cap_timer()
        if not self._streaming_active:
            self._wake_engine_if_idle()
        if self._span is not None:
            now = time.perf_counter()
            self._span.mic_first_sound_ms = max(0.0, (announce_started - self._span.mic_opened_at) * 1000.0) if self._span.mic_opened_at else waited * 1000.0
            self._span.announce_ms = (now - announce_started) * 1000.0
            self._span.total_start_ms = max(0.0, (now - self._span.started_from_at) * 1000.0)
        _logger.info(
            "%s started. The first sound came %.2fs after the microphone opened.",
            "Streaming" if self._streaming_active else "Recording", waited,
        )

    def _say_no_sound_yet(self) -> None:
        _logger.warning("No sound from the microphone %.0f s after it opened.", _LATE_SOUND_SECONDS)
        self._opening.late = True
        self._event_bus.publish(MicrophoneLateEvent())

    def _give_up_on_sound(self) -> None:
        self._close_unheard_microphone()
        self._event_bus.publish(MicrophoneFailedEvent(
            message="No sound came from the microphone, so nothing was recorded.",
        ))

    def _close_unheard_microphone(self) -> None:
        self._opening = None
        self._needs_wake = False
        self._stop_working_ahead()
        try:
            if self._streaming_active:
                self._streaming.stop()
            else:
                self._on_disk.discard()
                self._recorder.stop_recording()
        except Exception:  # noqa: BLE001 - there is nothing in it to save
            _logger.warning("Closing a microphone that sent no sound failed.", exc_info=True)
        self._streaming_active = False
        _logger.info("Recording ended before the microphone sent any sound.")

    def _on_state_changed(self, event: StateChangedEvent) -> None:
        if event.old_state != AppState.LOADING.value:
            return
        if event.new_state != AppState.IDLE.value:
            return
        with self._action_lock:
            if not self._queued_activation:
                return
            self._queued_activation = False
        _logger.info("Engine ready - firing queued hotkey.")
        self._do_in_order(self._handle_activate)

    def _let_the_second_model_go(self, _event: DomainEvent) -> None:
        """The model in use stays until the next one is loaded, but the one that reads after it gives its room to that one.
        It is also kept for a while after it has read something, and until it goes it can't be deleted."""
        if self._engine.second_reader is not None:
            self._engine.second_reader.rest()

    def _on_session_changed(self, event: SessionChangedEvent) -> None:
        if event.change in (SessionChange.LOCKED, SessionChange.ASLEEP):
            self._do_in_order(self._handle_deactivate)

    def _handle_deactivate(self) -> None:
        with self._action_lock:
            # A press still waiting for the model would start a recording that nobody ends any more.
            self._queued_activation = False
            if self._opening is not None:
                # A tap on the shortcut is over before a slow microphone sends anything, and needs no message.
                if self._opening.late:
                    self._give_up_on_sound()
                else:
                    self._close_unheard_microphone()
            elif self._state_machine.state == AppState.RECORDING:
                self._end_capture()

    def dispose_current_engine(self) -> None:
        self._engine.dispose()

    def current_engine(self) -> TranscriptionEngine:
        """The batch engine in use; take a meeting turn before decoding with it."""
        return self._engine

    def set_engine(self, engine: TranscriptionEngine) -> None:
        """Put *engine* in use as soon as nobody dictates, and return then. Never call it on a dictation's own thread."""
        self._swap_between_dictations(engine, None)

    def set_streaming_engine(
        self, engine: StreamingTranscriptionEngine,
    ) -> None:
        """Install the streaming engine and park the batch slot.

        The batch engine is replaced with a :class:`PlaceholderEngine` so
        its model frees its VRAM while streaming mode is active.
        """
        if self._streaming is None:
            engine.dispose()
            raise EngineSwapError("no streaming controller configured")
        self._swap_between_dictations(PlaceholderEngine(), engine)

    def _swap_between_dictations(
        self, engine: TranscriptionEngine, live_text: StreamingTranscriptionEngine | None,
    ) -> None:
        """Wait for the end of a dictation under way: a model picked in Settings can be ready in the middle of one."""
        while not self._swap_if_nobody_dictates(engine, live_text):
            time.sleep(0.1)

    def _swap_if_nobody_dictates(
        self, engine: TranscriptionEngine, live_text: StreamingTranscriptionEngine | None,
    ) -> bool:
        # The turn comes first: a wake or a history retry still decoding
        # finishes before its engine is disposed, and holds up no press.
        with self.engine_turns.dictation():
            with self._action_lock:
                # What was said before the first model was there waits for this one.
                if self._quitting or (self.is_dictating() and not self._state_machine.is_loading()):
                    return False
                old_engine, self._engine = self._engine, engine
                if self._streaming is not None:
                    self._streaming.set_engine(live_text)
                self._engine_used_at = self._clock()
                self._model_missing = False
            old_engine.dispose()
        return True

    def set_output(self, output: TextOutputHandler) -> None:
        self._output = output
        if self._streaming is not None:
            self._streaming.set_output(output)

    def dispose(self) -> None:
        self._quitting = True
        self._on_disk.leave(_LAST_PIECE_SECONDS)
        self._stop_working_ahead(wait=True)
        self._diagnostics.dispose()
        # Taking the model away from a run still going crashes in the graphics driver. Windows frees it with the process.
        if self.engine_turns.close():
            self.dispose_current_engine()
        if self._streaming is not None:
            self._streaming.set_engine(None)

    def _begin_capture(self) -> None:
        if self._streaming_ready():
            self._start_streaming()
        else:
            self._start_recording()

    def _end_capture(self) -> None:
        if self._streaming_active:
            self._stop_streaming()
        else:
            self._stop_and_transcribe()

    def _streaming_ready(self) -> bool:
        return (
            self._streaming is not None
            and self._streaming.has_engine()
            and self._is_streaming_mode()
        )

    def _start_recording(self) -> None:
        dispatched_at = time.perf_counter()
        hotkey_at, hotkey_late_ms = self._profiler.consume_shortcut_trigger()
        idle_before = None if self._last_dictation_ended_at is None else max(0.0, dispatched_at - self._last_dictation_ended_at)
        span = _DictationSpan(
            idle_before_seconds=idle_before,
            hotkey_at=hotkey_at,
            hotkey_late_ms=hotkey_late_ms,
            dispatched_at=dispatched_at,
        )
        self._paused = False
        self._reset_cap()
        self._engine.recording_begins()
        # Mark the engine as active from the hotkey press so idle rest cannot unload it while
        # the microphone opens, while deferring the heavy warmup pass until audio is flowing.
        self._needs_wake = self._should_wake_engine()
        self._engine_used_at = self._clock()
        mic_open_started = time.perf_counter()
        try:
            self._open_microphone()
        except Exception as e:
            self._needs_wake = False
            self._report_no_recording(e)
            return
        mic_opened_at = time.perf_counter()
        span.mic_open_ms = (mic_opened_at - mic_open_started) * 1000.0
        span.mic_opened_at = mic_opened_at
        self._span = span
        self._opening = _Opening()

    def _report_no_recording(self, error: Exception) -> None:
        _logger.error("The recording didn't start: %s", error)
        if isinstance(error, MicrophoneError):
            self._event_bus.publish(MicrophoneFailedEvent(message=str(error), settings=error.settings))
        else:
            self._event_bus.publish(ErrorOccurredEvent(error=f"The recording didn't start. {in_words(error)}"))

    def _open_microphone(self) -> None:
        self._stop_working_ahead()  # however the last recording ended, it is not read on beside this one
        on_disk, ahead = self._unfinished_recording(), None
        if getattr(self._engine, "works_ahead", False) is True:
            ahead = WorkAhead(
                self._read, self._prepare_audio,
                only_at_pauses=getattr(self._engine, "works_ahead_only_at_pauses", False),
                may_read=lambda: not self._unwritten,
            )

        def pass_on(block: "np.ndarray") -> None:
            on_disk.feed(block)
            if ahead is not None:
                ahead.feed(block)

        self._recorder.start_recording(on_frame=pass_on)
        on_disk.start()
        if ahead is not None:
            ahead.start()
        self._on_disk, self._ahead = on_disk, ahead

    def _close_microphone(self, ahead: WorkAhead | None) -> AudioSegment | None:
        if ahead is None:
            return self._recorder.stop_recording()
        ahead.finish()
        return self._recorder.stop_recording(tail=False)

    def _stop_working_ahead(self, wait: bool = False) -> None:
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            ahead.cancel(wait)

    def _start_streaming(self) -> None:
        try:
            self._streaming.start(self._on_stream_complete)
        except Exception as exc:  # noqa: BLE001 - surface to the user
            self._report_no_recording(exc)
            return
        self._paused = False
        self._reset_cap()
        self._stream_is_secret = False
        self._streaming_active = True
        self._opening = _Opening()

    def _stop_streaming(self) -> None:
        self._stream_requested_at = datetime.now(UTC)
        self._finish_streaming()
        self._state_machine.transition_to(AppState.TRANSCRIBING)
        self._event_bus.publish(RecordingStoppedEvent())
        _logger.info("Streaming stopped. Finalizing transcript...")
        # Finalize (a GPU decode of the trailing window) off the action
        # lock, mirroring the batch path's dispatched transcription.
        self._dispatcher.dispatch(self._streaming.stop)

    def _finish_streaming(self) -> None:
        # Tear down the per-run streaming bookkeeping. Idempotent on
        # purpose: the user-stop path runs it, and ``_on_stream_complete``
        # runs it again so a mid-run worker failure - which never passes
        # through ``_stop_streaming`` - cannot leave ``_streaming_active``
        # latched (which would misroute the next stop) or a cap timer
        # pending (which would auto-stop the next run).
        self._cancel_cap_timer()
        self._streaming_active = False
        self._opening = None

    def _on_stream_complete(
        self,
        result: TranscriptionResult | None,
        error: Exception | None,
        audio: AudioSegment | None,
    ) -> None:
        self._finish_streaming()
        requested_at = self._stream_requested_at or datetime.now(UTC)
        self._stream_requested_at = None
        on_disk = UnfinishedRecording()  # live text has none
        trace = DictationTrace(secret=True) if self._stream_is_secret else self._untyped(on_disk)
        if error is not None:
            self._diagnostics.transcription_finished(
                audio, error, requested_at, trace=trace,
            )
            self._report_error(
                "Streaming failed",
                error,
                lambda message: TranscriptionFailedEvent(error=message),
            )
            return
        if self._state_machine.state == AppState.IDLE:
            return  # it ended before the microphone sent any sound
        if result is None:
            self._state_machine.transition_to(AppState.IDLE)
            return
        # The committed text was already pasted live by the streaming
        # writer; this only mirrors the batch path's terminal log and
        # completion event so streaming has the same observability.
        self._diagnostics.transcription_finished(
            audio, result, requested_at, trace=trace,
        )
        self._state_machine.transition_to(AppState.IDLE)
        self._say_if_empty(result, audio, on_disk)
        self._event_bus.publish(
            TranscriptionCompletedEvent(
                text=result.text,
                transcription_seconds=result.transcription_seconds,
            )
        )

    def _untyped(self, on_disk: UnfinishedRecording) -> DictationTrace | None:
        """The trace of a dictation that didn't read the box it was meant for, which the caret may have left by now."""
        now = self._into_password_box()  # asked in any case, as "Record my corrections" goes by it as well
        return DictationTrace(secret=True) if now or on_disk.was_secret() else None

    def _reset_cap(self) -> None:
        self._cap_seconds = self._max_recording_seconds()
        self._warn_seconds = self._warn_before_cap_seconds()
        self._cap_warned = False
        self._cap_remaining = self._cap_seconds

    def _schedule_cap_timer(self) -> None:
        self._cap_started_at = time.monotonic()
        self._cap_timer = threading.Timer(
            max(self._cap_remaining, 0.0),
            self._on_cap_timer_fired,
        )
        self._cap_timer.daemon = True
        self._cap_timer.start()
        if self._warn_seconds > 0 and not self._cap_warned:
            self._cap_warning_timer = threading.Timer(
                max(self._cap_remaining - self._warn_seconds, 0.0),
                self._on_cap_warning_due,
            )
            self._cap_warning_timer.daemon = True
            self._cap_warning_timer.start()

    def _cancel_cap_timer(self) -> None:
        for timer in (self._cap_timer, self._cap_warning_timer):
            if timer is not None:
                timer.cancel()
        self._cap_timer = None
        self._cap_warning_timer = None

    def _on_cap_warning_due(self) -> None:
        self._dispatcher.dispatch(self._warn_of_cap)

    def _warn_of_cap(self) -> None:
        with self._action_lock:
            if (
                self._state_machine.state != AppState.RECORDING
                or self._paused
                or self._cap_warned
            ):
                return
            self._cap_warned = True
            remaining = self._cap_remaining - (time.monotonic() - self._cap_started_at)
            self._event_bus.publish(
                RecordingCapWarningEvent(remaining_seconds=max(remaining, 0.0)),
            )

    def _on_cap_timer_fired(self) -> None:
        # Timer thread → worker thread, so the auto-stop takes the
        # same action lock the hotkey path uses. Without the
        # dispatcher hop, a cap firing mid-stop would race the lock.
        self._dispatcher.dispatch(self._handle_auto_stop)

    def _handle_auto_stop(self) -> None:
        with self._action_lock:
            if self._state_machine.state != AppState.RECORDING:
                # Cap raced a normal stop; the user already released
                # the hotkey or the state moved on. Nothing to do.
                return
            _logger.info(
                "Recording auto-stopped: %.0fs cap reached.",
                self._cap_seconds,
            )
            self._event_bus.publish(
                RecordingCappedEvent(
                    max_duration_seconds=self._cap_seconds,
                )
            )
            self._end_capture()

    def _on_microphone_stopped(self, _event: MicrophoneStoppedEvent) -> None:
        self._dispatcher.dispatch(self._end_with_what_was_heard)

    def _end_with_what_was_heard(self) -> None:
        with self._action_lock:
            if self._state_machine.state != AppState.RECORDING:
                return
            _logger.warning("The microphone sends no more sound; ending the recording.")
            self._event_bus.publish(MicrophoneFailedEvent(
                message="The microphone stopped working, so the recording ended there.",
            ))
            self._end_capture()

    def _stop_and_transcribe(self) -> None:
        stop_dispatched_at = time.perf_counter()
        stop_hotkey_at, stop_hotkey_late_ms = self._profiler.consume_shortcut_trigger()
        requested_at = datetime.now(UTC)
        ahead, on_disk = self._ahead, self._on_disk
        span, self._span = self._span, None
        if span is not None:
            span.stop_from_at = stop_hotkey_at if stop_hotkey_at > 0.0 else stop_dispatched_at
            span.stop_hotkey_late_ms = stop_hotkey_late_ms
            span.stop_dispatch_ms = max(0.0, (stop_dispatched_at - stop_hotkey_at) * 1000.0) if stop_hotkey_at > 0.0 else 0.0
        self._cancel_cap_timer()
        self._paused = False
        self._event_bus.publish(RecordingStoppingEvent())
        if not self._unwritten:
            self._on_transcription_starting()
        close_started = time.perf_counter()
        try:
            audio = self._close_microphone(ahead)
        except Exception as exc:
            self._stop_working_ahead()
            self._report_error(
                "Failed to stop recording",
                exc,
                lambda why: ErrorOccurredEvent(error=f"Skryb couldn't stop the recording. {why}"),
            )
            return
        finally:
            on_disk.end()
        if span is not None:
            span.close_mic_ms = (time.perf_counter() - close_started) * 1000.0
        before, written = self._line_up()
        self._state_machine.transition_to(AppState.TRANSCRIBING)
        self._event_bus.publish(RecordingStoppedEvent())
        if self._audio_is_skippable(audio):
            on_disk.discard()
            self._stop_working_ahead()
            if span is not None:
                if ahead is not None:
                    span.work_ahead = ahead.profile_stats()
                self._finish_span(span, outcome="silent", audio_seconds=audio.duration_seconds if audio is not None else 0.0)
            self._end_text(written)
            self._dispatcher.dispatch(lambda: self._say_no_words_were_heard(audio, on_disk))
            return
        self._ahead = None  # the text needs it from here on, so the next recording must not stop it
        if ahead is not None:
            audio = ahead.cut(audio)
        _logger.info(
            "Recording stopped: %.1fs of audio. Transcribing...",
            audio.duration_seconds,
        )
        self._event_bus.publish(
            TranscriptionStartedEvent(
                audio_seconds=audio.duration_seconds,
                estimated_seconds=self._estimate_seconds(audio.duration_seconds),
            )
        )

        def write_down() -> None:
            self._do_transcription(audio, requested_at, ahead, before, written, on_disk, span)
            on_disk.discard()

        self._dispatcher.dispatch(write_down)

    def _line_up(self) -> tuple[threading.Event | None, threading.Event]:
        """The text to wait for, if one is still to come, and what to set once this one is typed."""
        before, written = self._unwritten[-1] if self._unwritten else None, threading.Event()
        self._unwritten.append(written)
        return before, written

    def _estimate_seconds(self, audio_seconds: float) -> float | None:
        return self._diagnostics.estimate_transcription_seconds(audio_seconds)

    def _audio_is_skippable(self, audio: AudioSegment | None) -> bool:
        if audio is None:
            _logger.info("Recording stopped: no audio captured.")
            return True
        if audio.duration_seconds < _MIN_DURATION_SECONDS:
            _logger.info(
                "Recording stopped: too short (%.2fs).", audio.duration_seconds
            )
            return True
        if self._is_too_quiet(audio):
            _logger.info(
                "Recording stopped: silent or accidental tap (%.2fs).",
                audio.duration_seconds,
            )
            return True
        return False

    def _is_too_quiet(self, audio: AudioSegment) -> bool:
        if self._is_silent is None or not self._is_silent(audio):
            return False
        return audio.duration_seconds < _ALWAYS_TRY_SECONDS or has_no_sound(audio)

    def _do_transcription(
        self, audio: AudioSegment, requested_at: datetime, ahead: WorkAhead | None,
        before: threading.Event | None, written: threading.Event, on_disk: UnfinishedRecording,
        span: _DictationSpan | None = None,
    ) -> None:
        try:
            result = self._transcribe_and_type(audio, requested_at, ahead, before, on_disk, span)
        except Exception as exc:
            _logger.error("Transcription failed: %s", exc)
            if span is not None:
                if ahead is not None:
                    span.work_ahead = ahead.profile_stats()
                self._finish_span(span, outcome="failed", audio_seconds=audio.duration_seconds)
            restart = self._card_is_lost(exc) and self._lost_card.a_restart_helps()
            saved = (restart and on_disk.leave(_LAST_PIECE_SECONDS)) or self._diagnostics.transcription_finished(
                audio, exc, requested_at, trace=self._untyped(on_disk),
            ) is not None
            if restart:
                self._end_text(written)
                self._dispatcher.dispatch(lambda: self._lost_card.restart_soon(saved))
                return
            self._end_text(written, lambda: TranscriptionFailedEvent(
                error=in_words(exc), recoverable=self._keep_unfinished(audio, on_disk),
            ))
        else:
            self._end_text(written)
            self._say_if_empty(result, audio, on_disk)
            self._say_if_often_unsure(result)
            self._event_bus.publish(
                TranscriptionCompletedEvent(
                    text=result.text,
                    transcription_seconds=result.transcription_seconds,
                )
            )
        finally:
            written.set()

    def _card_is_lost(self, error: Exception) -> bool:
        """Whether the graphics card has stopped answering for good, as another try shows. Whatever else goes wrong on it passes."""
        if self._lost_card is None or not graphics_driver_refused(error):
            return False
        try:
            with self._engine_in_use():
                self._engine.warmup()
        except Exception as again:  # noqa: BLE001 - it says why
            return graphics_driver_refused(again)
        return False

    def _transcribe_and_type(
        self, audio: AudioSegment, requested_at: datetime, ahead: WorkAhead | None, before: threading.Event | None,
        on_disk: UnfinishedRecording, span: _DictationSpan | None = None,
    ) -> TranscriptionResult:
        if before is not None:
            wait_started = time.perf_counter()
            before.wait()
            if span is not None:
                span.queue_wait_ms = (time.perf_counter() - wait_started) * 1000.0
            self._on_transcription_starting()  # only now does the text box hold what this one follows
        transcribe_started = time.perf_counter()
        result = self._transcribe(audio) if ahead is None else ahead.text()
        result = self._maybe_add_alternatives(audio, result)
        transcribe_ended = time.perf_counter()
        # The output stage runs the text pipeline on this thread; timing it
        # apart keeps the transcription estimate about transcribing alone.
        output_started = time.monotonic()
        output_perf_started = time.perf_counter()
        trace = self._deliver_transcribed_text(result, on_disk)
        output_perf_ended = time.perf_counter()
        self._diagnostics.transcription_finished(
            audio, result, requested_at,
            output_seconds=time.monotonic() - output_started,
            trace=trace,
        )
        wait_typed_started = time.perf_counter()
        self._wait_until_typed()
        typed_at = time.perf_counter()
        if span is not None:
            span.transcribe_ms = (transcribe_ended - transcribe_started) * 1000.0
            span.engine_ms = result.transcription_seconds * 1000.0
            span.output_ms = (output_perf_ended - output_perf_started) * 1000.0
            span.wait_typed_ms = (typed_at - wait_typed_started) * 1000.0
            span.total_stop_to_typed_ms = max(0.0, (typed_at - span.stop_from_at) * 1000.0) if span.stop_from_at else 0.0
            if ahead is not None:
                span.work_ahead = ahead.profile_stats()
            self._finish_span(
                span,
                outcome="empty" if result.is_empty else "completed",
                audio_seconds=audio.duration_seconds,
                word_count=len(result.text.split()),
            )
        else:
            self._last_dictation_ended_at = typed_at
        return result

    def _finish_span(self, span: _DictationSpan, *, outcome: str, audio_seconds: float, word_count: int = 0) -> None:
        self._last_dictation_ended_at = time.perf_counter()
        if not self._profiler.is_enabled():
            return
        self._profiler.record_dictation(
            span.to_record(
                outcome=outcome,
                model=getattr(self._diagnostics, "active_model", ""),
                engine=getattr(self._diagnostics, "active_engine", ""),
                device=self._engine_device_name(),
                audio_seconds=audio_seconds,
                word_count=word_count,
            )
        )

    def _engine_device_name(self) -> str:
        device = getattr(self._engine, "encoder_device", None)
        return str(device) if device else getattr(self._diagnostics, "active_device", "")

    def _wait_until_typed(self) -> None:
        typed = threading.Event()
        self._once_typed(typed.set)
        typed.wait()

    def _end_text(self, written: threading.Event, failure: Callable[[], DomainEvent] | None = None) -> None:
        with self._action_lock:
            self._unwritten.remove(written)
            self._settle(failure() if failure else None, recording=self._state_machine.state is AppState.RECORDING)

    def _settle(self, failure: DomainEvent | None = None, *, recording: bool = False) -> None:
        """A recording or a text is over: tell its *failure*, and show what still goes on.

        That is a later *recording*, a text still to come, or nothing. Only then is Skryb in an error state.
        """
        state = AppState.RECORDING if recording else AppState.TRANSCRIBING if self._unwritten else AppState.IDLE
        if failure is not None:
            if state is AppState.IDLE:
                self._state_machine.transition_to(AppState.ERROR)
            self._event_bus.publish(failure)
        if self._state_machine.state is not state:
            self._state_machine.transition_to(state)

    def _maybe_add_alternatives(self, audio: AudioSegment, result: TranscriptionResult) -> TranscriptionResult:
        if not self._wants_word_alternatives(audio, result):
            return result
        try:
            alternatives = self._fetch_alternatives(audio, result.language)
        except Exception:  # noqa: BLE001 - alternatives are best-effort; never drop the transcript
            _logger.debug("Fetching single-word alternatives failed.", exc_info=True)
            return result
        return replace(result, alternatives=alternatives) if alternatives else result

    def _wants_word_alternatives(self, audio: AudioSegment, result: TranscriptionResult) -> bool:
        if result.alternatives or result.is_empty or result.language != "en":
            return False
        if audio.duration_seconds > _ALTERNATIVES_MAX_SECONDS or len(result.text.strip().split()) != 1:
            return False
        if getattr(self._engine, "supports_alternatives", False) is not True:
            return False
        return self._has_short_selection()

    def _fetch_alternatives(self, audio: AudioSegment, language: str) -> tuple[str, ...]:
        prepared = self._prepare_audio(audio)
        with self._engine_in_use():
            return self._engine.alternatives_for(prepared, language)  # type: ignore[attr-defined]

    def _deliver_transcribed_text(self, result: TranscriptionResult, on_disk: UnfinishedRecording) -> DictationTrace | None:
        if result.is_empty:
            return self._untyped(on_disk)
        _logger.debug("output.output: calling")
        begin_trace(result.language, result.alternatives).secret = on_disk.was_secret(wait=False)
        try:
            self._output.output(result.text)
        except ClipboardWriteError as exc:
            self._handle_clipboard_write_failure(exc)
        finally:
            trace = end_trace()
        _logger.debug("output.output: returned")
        if trace is not None and on_disk.was_secret():
            trace.secret = True
        return trace

    def _say_if_empty(self, result: TranscriptionResult, audio: AudioSegment | None, on_disk: UnfinishedRecording) -> None:
        if result.is_empty:
            self._say_no_words_were_heard(audio, on_disk, result.transcription_seconds)

    def _say_if_often_unsure(self, result: TranscriptionResult) -> None:
        self._unsure.append(result.unsure and not hears_arabic(result))  # no other model does better in that
        if sum(self._unsure) >= _OFTEN_UNSURE and not ((second := self._engine.second_reader) and second.is_there()):
            self._unsure.clear()
            self._event_bus.publish(OftenUnsureEvent())

    def _say_no_words_were_heard(
        self, audio: AudioSegment | None, on_disk: UnfinishedRecording, transcription_seconds: float = 0.0,
    ) -> None:
        if audio is None or audio.duration_seconds < _BRUSH_SECONDS:
            return
        self._event_bus.publish(TranscriptionEmptyEvent(
            audio_seconds=audio.duration_seconds,
            transcription_seconds=transcription_seconds,
            silent=self._is_too_quiet(audio),
            recoverable=self._may_hold_words(audio) and self._keep_unfinished(audio, on_disk),
        ))

    def _may_hold_words(self, audio: AudioSegment) -> bool:
        if isinstance(self._engine, PlaceholderEngine) and not self._state_machine.is_loading():
            return False  # with live text on, no other model is loaded to try it with
        return audio.duration_seconds >= _KEEP_SECONDS and not has_no_sound(audio)

    def _handle_clipboard_write_failure(self, error: ClipboardWriteError) -> None:
        _logger.warning("Clipboard write failed: %s", error)
        self._event_bus.publish(ErrorOccurredEvent(error=str(error)))

    def _report_error(
        self,
        operation: str,
        error: Exception,
        make_event: Callable[[str], DomainEvent],
    ) -> None:
        _logger.error("%s: %s", operation, error)
        self._settle(make_event(in_words(error)))
