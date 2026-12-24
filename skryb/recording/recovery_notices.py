import functools
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DeliveryFailedEvent,
    DictationBroughtBackEvent,
    DomainEvent,
    OftenUnsureEvent,
    RecordingCancelledEvent,
    TranscriptionFailedEvent,
)
from skryb.output.app_aware_delivery import SKRYB_WINDOW, DeliveryFailure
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

# No text ever goes into the desktop, the taskbar or the lock screen, and Skryb knows its own window's text
# boxes. The last one is the window around every Store app, so a rule for it would count for all of them.
_NO_RULE_FOR = ("", "explorer.exe", "lockapp.exe", *SKRYB_WINDOW, "applicationframehost.exe")
# Skryb has only just started again, and the text goes to a box that has to be found first.
_TIME_TO_FIND_THE_BOX = 20.0


class NoticeDisplay(Protocol):
    def show(
        self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False, extra_seconds: float = 0.0,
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
        transcribe: Callable[[Path], None],
        paste_again: Callable[[str], None],
        always_paste_in: Callable[[str, str], None],
        open_history: Callable[[], None],
        other_models: Callable[[], str],
        choose_model: Callable[[], None],
    ) -> None:
        self._notice = notice
        self._schedule = schedule
        self._retry = retry
        self._transcribe = transcribe
        self._paste_again = paste_again
        self._always_paste_in = always_paste_in
        self._open_history = open_history
        self._other_models = other_models
        self._choose_model = choose_model
        self._told_of_other_models = False
        event_bus.subscribe(TranscriptionFailedEvent, self._on_transcription_failed)
        event_bus.subscribe(DeliveryFailedEvent, self._on_delivery_failed)
        event_bus.subscribe(RecordingCancelledEvent, self._on_recording_cancelled)
        event_bus.subscribe(DictationBroughtBackEvent, self._on_dictation_brought_back)
        event_bus.subscribe(OftenUnsureEvent, self._on_often_unsure)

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

    def _on_dictation_brought_back(self, event: DomainEvent) -> None:
        if isinstance(event, DictationBroughtBackEvent):
            self._show(
                "Skryb closed before it wrote down your last dictation. "
                f"It saved {_length(event.audio_seconds)} of the recording.",
                [("Transcribe", functools.partial(self._transcribe, event.recording)), ("Open history", self._open_history)],
                warning=True, extra_seconds=_TIME_TO_FIND_THE_BOX,
            )

    def _on_often_unsure(self, event: DomainEvent) -> None:
        """Say which model knows the language spoken, once per start: whoever stays with this one has read it."""
        if not isinstance(event, OftenUnsureEvent) or self._told_of_other_models or not (others := self._other_models()):
            return
        self._told_of_other_models = True
        self._show(
            f"In 2 of your last 10 dictations Skryb wasn't sure what you said. {others}", [("Choose a model", self._choose_model)],
        )

    def _show(
        self, message: str, buttons: list[NoticeAction], *, warning: bool = False, extra_seconds: float = 0.0,
    ) -> None:
        self._schedule(lambda: self._notice.show(message, buttons, warning=warning, extra_seconds=extra_seconds))


def _length(seconds: float) -> str:
    count, unit = (int(seconds // 60), "minute") if seconds >= 60 else (max(int(seconds), 1), "second")
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"
