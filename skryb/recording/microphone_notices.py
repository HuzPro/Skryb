from collections.abc import Callable

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DomainEvent,
    MicrophoneAudioResumedEvent,
    MicrophoneFailedEvent,
    MicrophoneLateEvent,
    MicrophoneSilentEvent,
    RecordingCancelledEvent,
    RecordingCapWarningEvent,
    RecordingStartedEvent,
    RetryStartedEvent,
    StateChangedEvent,
    TranscriptionEmptyEvent,
)
from skryb.core.state_machine import AppState
from skryb.recording.input_devices import short_microphone_name
from skryb.recording.microphone_trouble import SOUND_PAGE
from skryb.recording.notice import Notice, NoticeAction
from skryb.recording.recovery_notices import ScheduleOnGuiThread

NO_SOUND_YET = "No sound from the microphone yet."


class MicrophoneNotices:
    """Says where the pill would be what is wrong with the microphone.

    While the pill is hidden it also says what the pill would have: that a
    recording picks up no sound, or is about to reach its limit.
    ``microphone`` names the one the last recording used; ``retry`` and
    ``play`` work on a recording that was kept. Events arrive on whichever
    thread published them; the notice is shown on the GUI thread through
    ``schedule``.
    """

    def __init__(
        self,
        event_bus: EventBus,
        notice: Notice,
        schedule: ScheduleOnGuiThread,
        *,
        microphone: Callable[[], str],
        choose_microphone: Callable[[], None],
        retry: Callable[[], None],
        play: Callable[[], None],
        stop_playing: Callable[[], None],
        is_muted: Callable[[], bool],
        open_windows_settings: Callable[[str], None],
        pill_showing: Callable[[], bool],
    ) -> None:
        self._notice = notice
        self._schedule = schedule
        self._microphone = microphone
        self._choose_microphone = choose_microphone
        self._retry = retry
        self._play = play
        self._stop_playing = stop_playing
        self._is_muted = is_muted
        self._open_windows_settings = open_windows_settings
        self._pill_showing = pill_showing
        self._playing = False
        self._failure = ""
        self._silence = ""
        self._limit = ""
        event_bus.subscribe(MicrophoneLateEvent, self._on_late)
        event_bus.subscribe(MicrophoneFailedEvent, self._on_failed)
        event_bus.subscribe(RecordingStartedEvent, self._on_wait_over)
        event_bus.subscribe(RecordingCancelledEvent, self._on_wait_over)
        event_bus.subscribe(RetryStartedEvent, self._on_wait_over)
        event_bus.subscribe(TranscriptionEmptyEvent, self._on_no_words)
        event_bus.subscribe(MicrophoneSilentEvent, self._on_silent)
        event_bus.subscribe(MicrophoneAudioResumedEvent, self._on_sound_again)
        event_bus.subscribe(RecordingCapWarningEvent, self._on_limit_near)
        event_bus.subscribe(StateChangedEvent, self._on_state_changed)

    def _on_late(self, _event: DomainEvent) -> None:
        self._schedule(lambda: self._notice.show(NO_SOUND_YET, warning=True))

    def _on_failed(self, event: DomainEvent) -> None:
        if isinstance(event, MicrophoneFailedEvent):
            self._failure = event.message
            buttons = [self._to_windows_settings(event.settings)] if event.settings else []
            self._schedule(lambda: self._notice.show(event.message, buttons, warning=True))

    def _to_windows_settings(self, page: str) -> NoticeAction:
        return "Open Windows settings", lambda: self._open_windows_settings(page)

    def _on_no_words(self, event: DomainEvent) -> None:
        if not isinstance(event, TranscriptionEmptyEvent):
            return
        if event.silent and self._is_muted():
            self._schedule(lambda: self._notice.show(
                "Your microphone is muted in Windows.", [self._to_windows_settings(SOUND_PAGE)], warning=True,
            ))
            return
        heard = "anything" if event.silent else "any words"
        message = self._failure or f"Skryb didn't hear {heard} from {short_microphone_name(self._microphone())}."
        self._schedule(lambda: self._show_no_words(message, event))

    def _show_no_words(self, message: str, event: TranscriptionEmptyEvent) -> None:
        buttons = [("Choose another", self._choose_microphone)]
        if event.recoverable:
            buttons = [("Try again", self._retry), ("Play", lambda: self._play_beside(message, event)), *buttons]
        self._notice.show(message, buttons, warning=True)

    def _play_beside(self, message: str, event: TranscriptionEmptyEvent) -> None:
        self._playing = True
        self._play()
        self._notice.show(
            message,
            [("Try again", self._retry), ("Stop", lambda: self._show_no_words(message, event)),
             ("Choose another", self._choose_microphone)],
            warning=True, extra_seconds=event.audio_seconds, on_gone=self._end_playing,
        )

    def _end_playing(self) -> None:
        self._playing = False
        self._stop_playing()

    def _on_silent(self, event: DomainEvent) -> None:
        if isinstance(event, MicrophoneSilentEvent):
            self._silence = f"No sound from {short_microphone_name(event.device_name)}. Check that it isn't muted."
            self._schedule(lambda: self._say_for_the_pill(self._silence))

    def _on_sound_again(self, _event: DomainEvent) -> None:
        self._schedule(lambda: self._take_back(self._silence))

    def _on_limit_near(self, event: DomainEvent) -> None:
        if isinstance(event, RecordingCapWarningEvent):
            seconds = max(round(event.remaining_seconds), 1)
            self._limit = f"Recording stops in {seconds} second{'s' if seconds > 1 else ''}."
            self._schedule(lambda: self._say_for_the_pill(self._limit))

    def _on_state_changed(self, event: DomainEvent) -> None:
        if isinstance(event, StateChangedEvent) and event.old_state == AppState.RECORDING.value:
            self._schedule(lambda: self._take_back(self._silence, self._limit))

    def _say_for_the_pill(self, message: str) -> None:
        if not self._pill_showing():
            self._notice.show(message, warning=True)

    def _take_back(self, *messages: str) -> None:
        if self._notice.message in messages:
            self._notice.hide()

    def _on_wait_over(self, _event: DomainEvent) -> None:
        self._failure = ""
        self._schedule(self._make_way_for_the_recording)

    def _make_way_for_the_recording(self) -> None:
        if self._playing or self._notice.message == NO_SOUND_YET:
            self._notice.hide()
