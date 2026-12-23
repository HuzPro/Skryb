"""A recording counts from the first block of sound, not from Windows accepting the stream."""

import threading
from collections.abc import Callable, Sequence
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from skryb.core.events import (
    ErrorOccurredEvent,
    MicrophoneAudioResumedEvent,
    MicrophoneFailedEvent,
    MicrophoneLateEvent,
    MicrophoneSilentEvent,
    RecordingCancelledEvent,
    RecordingCapWarningEvent,
    RecordingStartedEvent,
    RecordingStoppedEvent,
    StateChangedEvent,
    TranscriptionEmptyEvent,
    TranscriptionFailedEvent,
)
from skryb.core.exceptions import MicrophoneError
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.microphone_notices import MicrophoneNotices
from skryb.recording.notice import NoticeAction
from skryb.recording.recording_cue_player import CueBeeper
from skryb.recording.sounddevice_adapter import SoundDeviceAdapter
from skryb.transcription.streaming.live_streaming_controller import LiveStreamingController
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes import (
    FakeAudioRecorder,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    InlineActionDispatcher,
    RecordingEventBus,
)

_NOTHING_CAME = "No sound came from the microphone, so nothing was recorded."
_SECOND_OF_SPEECH = AudioSegment(data=np.full(16000, 0.1, dtype=np.float32), sample_rate=16000)


class SlowMicrophone(FakeAudioRecorder):
    """Opens at once, like a Bluetooth headset, and sends its first block after ``first_sound`` seconds."""

    def __init__(self, first_sound: float | None = 0.0) -> None:
        super().__init__()
        self.first_sound = first_sound
        self.waited = 0.0
        # What the user does while it is still quiet, by the seconds that have passed.
        self.meanwhile: dict[float, Callable[[], None]] = {}
        self.will_return(_SECOND_OF_SPEECH)

    def wait_for_sound(self, seconds: float) -> bool:
        until = self.waited + seconds
        comes = self.first_sound is not None and self.first_sound <= until
        for moment in sorted(self.meanwhile):
            if moment < (self.first_sound if comes else until):
                self.meanwhile.pop(moment)()
        self.waited = self.first_sound if comes else until
        return comes


class Dictation:
    def __init__(self, microphone: SlowMicrophone, live_text: LiveStreamingController | None = None) -> None:
        self.bus = RecordingEventBus()
        self.state = AppStateMachine(self.bus)
        self.cues = MagicMock()
        CueBeeper(self.bus, self.cues)
        self.engine = FakeTranscriptionEngine()
        self.use_case = RecordAndTranscribeUseCase(
            recorder=microphone, engine=self.engine, output=FakeTextOutputHandler(),
            state_machine=self.state, event_bus=self.bus, action_dispatcher=InlineActionDispatcher(),
            diagnostics=MagicMock(spec=SessionDiagnostics),
            streaming_controller=live_text, is_streaming_mode=lambda: live_text is not None,
        )

    def told(self) -> list[str]:
        return [event.message for event in self.bus.events_of(MicrophoneFailedEvent)]

    def nothing_was_shown(self) -> bool:
        return not self.bus.events_of(StateChangedEvent) and not self.cues.play_start.called


class TestWaitingForTheFirstSound:
    @pytest.mark.parametrize("live_text", [False, True])
    def test_a_microphone_that_needs_600_ms_shows_no_pill_and_plays_no_start_sound_before_that(
        self, live_text: bool,
    ) -> None:
        microphone = SlowMicrophone(first_sound=0.6)
        dictation = Dictation(microphone, _live_text(microphone) if live_text else None)
        quiet_so_far: list[bool] = []
        microphone.meanwhile[0.59] = lambda: quiet_so_far.append(dictation.nothing_was_shown())

        dictation.use_case.on_hotkey_activated()

        assert quiet_so_far == [True]
        assert dictation.state.state is AppState.RECORDING
        assert len(dictation.bus.events_of(RecordingStartedEvent)) == 1
        dictation.cues.play_start.assert_called_once()
        assert dictation.bus.events_of(MicrophoneLateEvent) == []

    def test_after_a_second_without_sound_it_says_so_and_still_records_once_the_sound_comes(self) -> None:
        microphone = SlowMicrophone(first_sound=2.6)
        dictation = Dictation(microphone)

        dictation.use_case.on_hotkey_activated()

        kinds = [type(event) for event in dictation.bus.history]
        assert kinds.count(MicrophoneLateEvent) == 1
        assert kinds.index(MicrophoneLateEvent) < kinds.index(RecordingStartedEvent)
        dictation.use_case.on_hotkey_deactivated()
        assert len(dictation.engine.transcribe_calls) == 1
        assert dictation.told() == []

    @pytest.mark.parametrize("live_text", [False, True])
    def test_a_microphone_that_never_sends_anything_ends_with_a_message_and_the_next_dictation_works(
        self, live_text: bool,
    ) -> None:
        microphone = SlowMicrophone(first_sound=None)
        dictation = Dictation(microphone, _live_text(microphone) if live_text else None)

        dictation.use_case.on_hotkey_activated()

        assert dictation.told() == [_NOTHING_CAME]
        assert microphone.waited == pytest.approx(10.0)
        assert not microphone.is_recording()
        assert dictation.nothing_was_shown()
        assert not _failures(dictation)

        microphone.first_sound = microphone.waited
        dictation.use_case.on_hotkey_activated()

        assert dictation.state.state is AppState.RECORDING
        assert microphone.is_recording()


class TestLettingGoBeforeTheFirstSound:
    @pytest.mark.parametrize("live_text", [False, True])
    def test_a_quick_press_and_release_ends_it_without_a_word(self, live_text: bool) -> None:
        microphone = SlowMicrophone(first_sound=1.5)
        dictation = Dictation(microphone, _live_text(microphone) if live_text else None)
        microphone.meanwhile[0.3] = dictation.use_case.on_hotkey_deactivated

        dictation.use_case.on_hotkey_activated()

        assert dictation.state.state is AppState.IDLE
        assert dictation.nothing_was_shown()
        assert dictation.told() == []
        assert not microphone.is_recording()
        assert not _failures(dictation)
        assert dictation.bus.events_of(RecordingStoppedEvent) == []

    def test_a_tap_that_ended_before_the_sound_leaves_the_next_recording_alone(self) -> None:
        microphone = SlowMicrophone(first_sound=0.5)
        dictation = Dictation(microphone)

        def tap_again() -> None:
            dictation.use_case.on_hotkey_deactivated()
            dictation.use_case.on_hotkey_activated()

        microphone.meanwhile[0.3] = tap_again

        dictation.use_case.on_hotkey_activated()

        assert dictation.state.state is AppState.RECORDING
        assert microphone.is_recording()
        assert (microphone.start_calls, microphone.stop_calls) == (2, 1)
        assert len(dictation.bus.events_of(RecordingStartedEvent)) == 1

    def test_another_model_can_not_take_over_while_the_microphone_still_opens(self) -> None:
        microphone = SlowMicrophone(first_sound=0.5)
        dictation = Dictation(microphone)
        another = FakeTranscriptionEngine()
        loading = threading.Thread(target=dictation.use_case.set_engine, args=(another,), daemon=True)

        def another_model_is_ready() -> None:
            loading.start()
            loading.join(timeout=0.35)
            assert loading.is_alive()

        microphone.meanwhile[0.3] = another_model_is_ready

        dictation.use_case.on_hotkey_activated()
        dictation.use_case.on_hotkey_deactivated()
        loading.join(timeout=10)

        assert len(dictation.engine.transcribe_calls) == 1
        assert dictation.use_case.current_engine() is another

    def test_letting_go_after_the_no_sound_yet_message_says_nothing_was_recorded(self) -> None:
        microphone = SlowMicrophone(first_sound=None)
        dictation = Dictation(microphone)
        microphone.meanwhile[4.0] = dictation.use_case.on_hotkey_deactivated

        dictation.use_case.on_hotkey_activated()

        assert dictation.told() == [_NOTHING_CAME]
        assert dictation.state.state is AppState.IDLE

    def test_pressing_the_shortcut_again_ends_it_and_says_nothing_was_recorded(self) -> None:
        microphone = SlowMicrophone(first_sound=1.5)
        dictation = Dictation(microphone)
        microphone.meanwhile[0.7] = dictation.use_case.on_hotkey_activated

        dictation.use_case.on_hotkey_activated()

        assert dictation.told() == [_NOTHING_CAME]
        assert dictation.state.state is AppState.IDLE
        assert not microphone.is_recording()

    def test_escape_cancels_it_and_says_nothing(self) -> None:
        microphone = SlowMicrophone(first_sound=None)
        dictation = Dictation(microphone)
        escape_reaches_skryb: list[bool] = []

        def press_escape() -> None:
            escape_reaches_skryb.append(dictation.use_case.is_recording())
            dictation.use_case.on_cancel()

        microphone.meanwhile[3.0] = press_escape

        dictation.use_case.on_hotkey_activated()

        assert escape_reaches_skryb == [True]
        assert dictation.told() == []
        [cancelled] = dictation.bus.events_of(RecordingCancelledEvent)
        assert not cancelled.recoverable
        assert not microphone.is_recording()
        assert not dictation.use_case.is_recording()


class TestAMicrophoneThatWillNotOpen:
    @pytest.mark.parametrize("live_text", [False, True])
    def test_the_reason_is_told_beside_the_pill_and_the_next_dictation_works(self, live_text: bool) -> None:
        microphone = SlowMicrophone()
        dictation = Dictation(microphone, _live_text(microphone) if live_text else None)
        microphone.will_fail_start(
            MicrophoneError("Windows is blocking the microphone for Skryb.", settings="privacy-microphone"),
        )

        dictation.use_case.on_hotkey_activated()

        [told] = dictation.bus.events_of(MicrophoneFailedEvent)
        assert told.message == "Windows is blocking the microphone for Skryb."
        assert told.settings == "privacy-microphone"
        assert _failures(dictation) == []
        assert dictation.nothing_was_shown()

        microphone.will_fail_start(None)
        dictation.use_case.on_hotkey_activated()

        assert dictation.state.state is AppState.RECORDING


class TestTheRecorder:
    @patch("skryb.recording.sounddevice_adapter.sd")
    def test_it_has_heard_nothing_until_the_first_block_even_a_silent_one(self, mock_sd: MagicMock) -> None:
        recorder = SoundDeviceAdapter()
        recorder.start_recording()

        assert not recorder.wait_for_sound(0.0)
        _send_block(mock_sd)
        assert recorder.wait_for_sound(0.0)

    @patch("skryb.recording.sounddevice_adapter.sd")
    def test_each_recording_waits_for_a_block_of_its_own(self, mock_sd: MagicMock) -> None:
        recorder = SoundDeviceAdapter()
        recorder.start_recording()
        _send_block(mock_sd)
        recorder.stop_recording()

        recorder.start_recording()

        assert not recorder.wait_for_sound(0.0)


class FakeNotice:
    def __init__(self) -> None:
        self.message = ""
        self.visible = False
        self.warning = False
        self.buttons: dict[str, Callable[[], None]] = {}

    def show(self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False) -> None:
        self.message, self.visible, self.warning, self.buttons = message, True, warning, dict(buttons)

    def hide(self) -> None:
        self.visible = False


class TestTheNotice:
    def _notices(
        self, open_windows_settings: Callable[[str], None] = MagicMock(), pill_showing: Callable[[], bool] = lambda: True,
    ) -> tuple[RecordingEventBus, FakeNotice, list[Callable[[], None]]]:
        bus, notice, scheduled = RecordingEventBus(), FakeNotice(), []
        MicrophoneNotices(
            bus, notice, scheduled.append, microphone=lambda: "Desk mic", choose_microphone=MagicMock(),
            retry=MagicMock(), play=MagicMock(), stop_playing=MagicMock(), is_muted=lambda: False,
            open_windows_settings=open_windows_settings, pill_showing=pill_showing,
        )
        return bus, notice, scheduled

    @pytest.mark.parametrize(("left", "message"), [
        (29.98, "Recording stops in 30 seconds."), (300.0, "Recording stops in 300 seconds."), (0.4, "Recording stops in 1 second."),
    ])
    def test_without_the_pill_the_limit_is_announced_and_the_message_goes_with_the_recording(self, left, message) -> None:
        bus, notice, scheduled = self._notices(pill_showing=lambda: False)

        bus.publish(RecordingCapWarningEvent(remaining_seconds=left))
        assert not notice.visible  # only the window thread may show it
        _run(scheduled)
        assert (notice.message, notice.visible, notice.warning) == (message, True, True)

        bus.publish(StateChangedEvent(old_state="recording", new_state="transcribing"))
        _run(scheduled)
        assert not notice.visible

    def test_without_the_pill_a_silent_microphone_is_named_until_it_can_be_heard(self) -> None:
        bus, notice, scheduled = self._notices(pill_showing=lambda: False)

        bus.publish(MicrophoneSilentEvent(device_name="Mikrofon (Gerät für Café ✓)", seconds_silent=4.0))
        _run(scheduled)
        assert (notice.message, notice.warning) == ("No sound from Gerät für Café ✓. Check that it isn't muted.", True)

        bus.publish(MicrophoneAudioResumedEvent())
        _run(scheduled)
        assert not notice.visible

    def test_sound_that_comes_back_leaves_the_message_about_the_limit_up(self) -> None:
        bus, notice, scheduled = self._notices(pill_showing=lambda: False)
        bus.publish(MicrophoneSilentEvent(device_name="Blue Yeti"))
        bus.publish(RecordingCapWarningEvent(remaining_seconds=30.0))

        bus.publish(MicrophoneAudioResumedEvent())
        _run(scheduled)

        assert notice.visible and notice.message == "Recording stops in 30 seconds."

    def test_a_recording_that_ends_leaves_other_messages_up(self) -> None:
        bus, notice, scheduled = self._notices(pill_showing=lambda: False)
        bus.publish(RecordingCapWarningEvent(remaining_seconds=30.0))
        _run(scheduled)
        notice.show("Skryb 0.34.0 is ready to install.")

        bus.publish(StateChangedEvent(old_state="recording", new_state="idle"))
        _run(scheduled)

        assert notice.visible

    def test_what_the_pill_shows_itself_needs_no_message(self) -> None:
        showing: list[str] = []
        bus, notice, scheduled = self._notices(pill_showing=lambda: bool(showing))

        bus.publish(MicrophoneSilentEvent(device_name="Blue Yeti"))
        bus.publish(RecordingCapWarningEvent(remaining_seconds=30.0))
        showing.append("the pill, by the time the window thread gets to it")
        _run(scheduled)

        assert notice.message == ""

    def test_no_sound_yet_goes_away_when_the_sound_comes_or_the_user_cancels(self) -> None:
        for end in (RecordingStartedEvent(), RecordingCancelledEvent()):
            bus, notice, scheduled = self._notices()

            bus.publish(MicrophoneLateEvent())
            assert not notice.visible  # only the window thread may show it
            _run(scheduled)
            assert notice.visible and notice.warning
            assert notice.message == "No sound from the microphone yet."

            bus.publish(end)
            _run(scheduled)
            assert not notice.visible

    def test_a_recording_that_starts_leaves_other_messages_up(self) -> None:
        bus, notice, scheduled = self._notices()
        notice.show("Skryb 0.31.0 is ready to install.")

        bus.publish(RecordingStartedEvent())
        _run(scheduled)

        assert notice.visible

    def test_what_went_wrong_is_shown_as_a_warning(self) -> None:
        bus, notice, scheduled = self._notices()

        bus.publish(MicrophoneFailedEvent(message=_NOTHING_CAME))
        _run(scheduled)

        assert notice.visible and notice.warning
        assert notice.message == _NOTHING_CAME
        assert notice.buttons == {}

    def test_one_that_windows_settings_can_mend_has_a_button_to_the_right_page(self) -> None:
        opened: list[str] = []
        bus, notice, scheduled = self._notices(opened.append)

        bus.publish(MicrophoneFailedEvent(
            message="Windows is blocking the microphone for Skryb.", settings="privacy-microphone",
        ))
        _run(scheduled)

        assert notice.message == "Windows is blocking the microphone for Skryb."
        [(label, press)] = notice.buttons.items()
        press()
        assert (label, opened) == ("Open Windows settings", ["privacy-microphone"])


def _live_text(microphone: FakeAudioRecorder) -> LiveStreamingController:
    """Live text with an engine that, like the real one, can't finish a recording without sound."""
    session = MagicMock()
    session.finalize.side_effect = RuntimeError("no audio to finish")
    controller = LiveStreamingController(microphone, FakeTextOutputHandler())
    controller.set_engine(MagicMock(start_session=lambda: session))
    return controller


def _failures(dictation: Dictation) -> list[object]:
    kinds = (ErrorOccurredEvent, TranscriptionFailedEvent, TranscriptionEmptyEvent)
    return [event for kind in kinds for event in dictation.bus.events_of(kind)]


def _send_block(mock_sd: MagicMock) -> None:
    silence = np.zeros((1024, 1), dtype=np.float32)
    mock_sd.InputStream.call_args.kwargs["callback"](silence, len(silence), None, None)


def _run(scheduled: list[Callable[[], None]]) -> None:
    while scheduled:
        scheduled.pop(0)()
