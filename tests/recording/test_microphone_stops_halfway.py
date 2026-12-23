"""What was said before the microphone died is kept, and the user hears that it died."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from skryb.core.events import MicrophoneFailedEvent, MicrophoneStoppedEvent
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.sounddevice_adapter import SoundDeviceAdapter
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.streaming.live_streaming_controller import LiveStreamingController
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes import (
    FakeAudioRecorder,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    InlineActionDispatcher,
    RecordingEventBus,
)

_STOPPED = "The microphone stopped working, so the recording ended there."


def _speech(seconds: float) -> np.ndarray:
    return np.full((int(16000 * seconds), 1), 0.1, dtype=np.float32)


def _dictation(recorder: object, engine: object, live_text: object = None) -> tuple[object, ...]:
    bus = RecordingEventBus()
    state = AppStateMachine(bus)
    use_case = RecordAndTranscribeUseCase(
        recorder=recorder, engine=engine, output=FakeTextOutputHandler(), state_machine=state, event_bus=bus,
        action_dispatcher=InlineActionDispatcher(), diagnostics=MagicMock(spec=SessionDiagnostics),
        streaming_controller=live_text, is_streaming_mode=lambda: live_text is not None,
    )
    return use_case, bus, state


@patch("skryb.recording.sounddevice_adapter.sd")
def test_what_was_said_before_the_microphone_stopped_is_transcribed_and_the_user_is_told_why(
    mock_sd: MagicMock,
) -> None:
    recorder, engine = SoundDeviceAdapter(), FakeTranscriptionEngine()
    recorder.wait_for_sound = lambda _seconds: True
    use_case, bus, state = _dictation(recorder, engine)
    use_case.on_hotkey_activated()
    mock_sd.InputStream.call_args.kwargs["callback"](_speech(3.0), 48000, None, None)

    bus.publish(MicrophoneStoppedEvent())

    [heard] = engine.transcribe_calls
    assert heard.duration_seconds == pytest.approx(3.0)
    assert [event.message for event in bus.events_of(MicrophoneFailedEvent)] == [_STOPPED]
    assert state.state is AppState.IDLE
    assert not recorder.is_recording()


def test_live_text_finishes_what_it_heard_too() -> None:
    recorder, session = FakeAudioRecorder(), MagicMock()
    session.feed.return_value.committed_text = "so far"
    session.finalize.return_value = TranscriptionResult(
        text="so far so good", language="en", language_probability=0.0, transcription_seconds=0.1,
    )
    live_text = LiveStreamingController(recorder, FakeTextOutputHandler())
    live_text.set_engine(MagicMock(start_session=lambda: session))
    use_case, bus, state = _dictation(recorder, FakeTranscriptionEngine(), live_text)
    use_case.on_hotkey_activated()
    recorder.captured_on_frame(_speech(1.0)[:, 0])

    bus.publish(MicrophoneStoppedEvent())

    session.finalize.assert_called_once()
    assert [event.message for event in bus.events_of(MicrophoneFailedEvent)] == [_STOPPED]
    assert state.state is AppState.IDLE


def test_a_microphone_that_stops_as_the_recording_ends_changes_nothing() -> None:
    engine = FakeTranscriptionEngine()
    _use_case, bus, state = _dictation(FakeAudioRecorder(), engine)

    bus.publish(MicrophoneStoppedEvent())

    assert engine.transcribe_calls == []
    assert bus.events_of(MicrophoneFailedEvent) == []
    assert state.state is AppState.IDLE


@patch("skryb.recording.sounddevice_adapter.sd")
def test_an_unplugged_microphone_that_refuses_to_abort_is_still_closed(mock_sd: MagicMock) -> None:
    stream = mock_sd.InputStream.return_value
    stream.stopped = False
    recorder = SoundDeviceAdapter()
    recorder.start_recording()

    recorder.stop_recording()

    assert [call[0] for call in stream.method_calls] == ["start", "abort", "stop", "close"]


@patch("skryb.recording.sounddevice_adapter.sd")
def test_blocks_are_counted_in_a_pause_too_and_a_new_recording_keeps_counting(mock_sd: MagicMock) -> None:
    recorder = SoundDeviceAdapter()
    counts = [recorder.blocks]
    for _ in range(2):
        recorder.start_recording()
        recorder.set_paused(True)
        mock_sd.InputStream.call_args.kwargs["callback"](_speech(0.064), 1024, None, None)
        counts.append(recorder.blocks)
        assert recorder.stop_recording() is None

    assert counts[0] < counts[1] < counts[2]
