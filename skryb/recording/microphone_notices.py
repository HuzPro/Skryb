from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DomainEvent,
    MicrophoneFailedEvent,
    MicrophoneLateEvent,
    RecordingCancelledEvent,
    RecordingStartedEvent,
)
from skryb.recording.notice import Notice
from skryb.recording.recovery_notices import ScheduleOnGuiThread

NO_SOUND_YET = "No sound from the microphone yet."


class MicrophoneNotices:
    """Says where the pill would be what is wrong with the microphone.

    Events arrive on whichever thread published them; the notice is shown
    on the GUI thread through ``schedule``.
    """

    def __init__(self, event_bus: EventBus, notice: Notice, schedule: ScheduleOnGuiThread) -> None:
        self._notice = notice
        self._schedule = schedule
        event_bus.subscribe(MicrophoneLateEvent, self._on_late)
        event_bus.subscribe(MicrophoneFailedEvent, self._on_failed)
        event_bus.subscribe(RecordingStartedEvent, self._on_wait_over)
        event_bus.subscribe(RecordingCancelledEvent, self._on_wait_over)

    def _on_late(self, _event: DomainEvent) -> None:
        self._schedule(lambda: self._notice.show(NO_SOUND_YET, warning=True))

    def _on_failed(self, event: DomainEvent) -> None:
        if isinstance(event, MicrophoneFailedEvent):
            self._schedule(lambda: self._notice.show(event.message, warning=True))

    def _on_wait_over(self, _event: DomainEvent) -> None:
        self._schedule(self._stop_saying_no_sound_yet)

    def _stop_saying_no_sound_yet(self) -> None:
        if self._notice.message == NO_SOUND_YET:
            self._notice.hide()
