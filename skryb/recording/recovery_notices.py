import functools
from collections.abc import Callable, Sequence
from typing import Protocol

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DeliveryFailedEvent,
    DomainEvent,
    RecordingCancelledEvent,
    TranscriptionFailedEvent,
)
from skryb.output.app_aware_delivery import DeliveryFailure
from skryb.recording.notice import NoticeAction

ScheduleOnGuiThread = Callable[[Callable[[], None]], None]

# What happened, and the button that tries again where that can help.
_NOT_PASTED = {
    DeliveryFailure.NO_TEXT_FIELD: ("No text box here, so it's on your clipboard.", "Paste again"),
    DeliveryFailure.ADMIN_WINDOW: (
        "Windows doesn't let Skryb paste into an administrator window, so it's on your clipboard.", None,
    ),
    DeliveryFailure.PASTE_FAILED: ("Couldn't paste it, so it's on your clipboard.", "Paste again"),
    DeliveryFailure.CLIPBOARD_BUSY: (
        "Another app is using the clipboard, so your text isn't there yet.", "Try again",
    ),
}

# No text ever goes into the desktop, the taskbar or the lock screen. The last one is the window around
# every Store app, so a rule for it would count for all of them.
_NO_RULE_FOR = ("", "explorer.exe", "lockapp.exe", "applicationframehost.exe")


class NoticeDisplay(Protocol):
    def show(
        self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False,
    ) -> None: ...


class RecoveryNotices:
    """Offers the way back right beside a dictation that went wrong.

    Events arrive on whichever thread published them; the notice is shown
    on the GUI thread through ``schedule``.
    """

    def __init__(
        self,
        event_bus: EventBus,
        notice: NoticeDisplay,
        schedule: ScheduleOnGuiThread,
        *,
        retry: Callable[[], None],
        paste_again: Callable[[str], None],
        always_paste_in: Callable[[str, str], None],
        open_history: Callable[[], None],
    ) -> None:
        self._notice = notice
        self._schedule = schedule
        self._retry = retry
        self._paste_again = paste_again
        self._always_paste_in = always_paste_in
        self._open_history = open_history
        event_bus.subscribe(TranscriptionFailedEvent, self._on_transcription_failed)
        event_bus.subscribe(DeliveryFailedEvent, self._on_delivery_failed)
        event_bus.subscribe(RecordingCancelledEvent, self._on_recording_cancelled)

    def _on_transcription_failed(self, event: DomainEvent) -> None:
        if not isinstance(event, TranscriptionFailedEvent):
            return
        retry: list[NoticeAction] = [("Try again", self._retry)] if event.recoverable else []
        self._show(
            "Skryb couldn't turn that into text.", [*retry, ("Open history", self._open_history)],
            warning=True,
        )

    def _on_delivery_failed(self, event: DomainEvent) -> None:
        if not isinstance(event, DeliveryFailedEvent):
            return
        failure = DeliveryFailure(event.reason)
        message, button = _NOT_PASTED[failure]
        # This very text: a later one may have landed by the time somebody presses it.
        buttons: list[NoticeAction] = [(button, functools.partial(self._paste_again, event.text))] if button else []
        if failure is DeliveryFailure.NO_TEXT_FIELD and event.process not in _NO_RULE_FOR:
            buttons.append(("Always paste here", functools.partial(self._always_paste_in, event.process, event.text)))
        self._show(message, buttons, warning=True)

    def _on_recording_cancelled(self, event: DomainEvent) -> None:
        if isinstance(event, RecordingCancelledEvent) and event.recoverable:
            self._show("Recording cancelled.", [("Transcribe anyway", self._retry)])

    def _show(
        self, message: str, buttons: list[NoticeAction], *, warning: bool = False,
    ) -> None:
        self._schedule(lambda: self._notice.show(message, buttons, warning=warning))
