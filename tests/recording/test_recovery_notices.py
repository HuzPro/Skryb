from collections.abc import Callable, Sequence

import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    DeliveryFailedEvent,
    RecordingCancelledEvent,
    TranscriptionFailedEvent,
)
from skryb.output.app_aware_delivery import DeliveryFailure
from skryb.recording.notice import NoticeAction
from skryb.recording.recovery_notices import RecoveryNotices


class FakeNotice:
    def __init__(self) -> None:
        self.shown: list[tuple[str, list[NoticeAction]]] = []
        self.warnings: list[bool] = []

    def show(
        self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False,
    ) -> None:
        self.shown.append((message, list(buttons)))
        self.warnings.append(warning)

    def labels(self) -> list[str]:
        return [label for label, _action in self.shown[-1][1]]

    def press(self, label: str) -> None:
        dict(self.shown[-1][1])[label]()


class Setup:
    def __init__(self) -> None:
        self.bus = SimpleEventBus()
        self.notice = FakeNotice()
        self.calls: list[str] = []
        self.scheduled: list[Callable[[], None]] = []
        RecoveryNotices(
            self.bus,
            self.notice,
            self.scheduled.append,
            retry=lambda: self.calls.append("retry"),
            paste_again=lambda: self.calls.append("paste"),
            open_history=lambda: self.calls.append("history"),
        )

    def publish_on_worker(self, event) -> None:
        self.bus.publish(event)
        assert self.notice.shown == [] or self.scheduled == []
        for action in self.scheduled:
            action()
        self.scheduled.clear()


def test_a_failed_transcription_offers_another_try_and_history() -> None:
    setup = Setup()

    setup.publish_on_worker(TranscriptionFailedEvent(error="CUDA OOM", recoverable=True))
    setup.notice.press("Try again")

    assert setup.notice.shown[0][0] == "Skryb couldn't turn that into text."
    assert setup.notice.labels() == ["Try again", "Open history"]
    assert setup.calls == ["retry"]


def test_a_failure_with_nothing_to_retry_only_offers_history() -> None:
    setup = Setup()

    setup.publish_on_worker(TranscriptionFailedEvent(error="Streaming failed"))

    assert setup.notice.labels() == ["Open history"]


@pytest.mark.parametrize(("reason", "message", "button"), [
    ("no_text_field", "No text box here, so it's on your clipboard.", "Paste again"),
    ("paste_failed", "Couldn't paste it, so it's on your clipboard.", "Paste again"),
    ("clipboard_busy", "Another app is using the clipboard, so your text isn't there yet.", "Try again"),
])
def test_text_that_was_not_pasted_says_where_it_is_and_can_be_pasted_again(
    reason: str, message: str, button: str,
) -> None:
    setup = Setup()

    setup.publish_on_worker(DeliveryFailedEvent(reason=reason, text="Hi — ✓"))
    setup.notice.press(button)

    assert setup.notice.shown[0][0] == message
    assert setup.notice.labels() == [button]
    assert setup.calls == ["paste"]


def test_an_administrator_window_is_named_and_no_button_offers_what_would_fail_again() -> None:
    setup = Setup()

    setup.publish_on_worker(DeliveryFailedEvent(reason="admin_window", text="Hi — ✓"))

    assert setup.notice.shown == [(
        "Windows doesn't let Skryb paste into an administrator window, so it's on your clipboard.", [],
    )]
    assert setup.notice.warnings == [True]


def test_every_way_a_paste_can_fail_has_a_sentence_of_its_own() -> None:
    messages = set()
    for failure in DeliveryFailure:
        setup = Setup()
        setup.publish_on_worker(DeliveryFailedEvent(reason=failure.value, text="Zoë"))
        messages.add(setup.notice.shown[0][0])

    assert len(messages) == len(DeliveryFailure)


def test_a_cancel_offers_transcribe_anyway_only_when_there_is_audio() -> None:
    setup = Setup()

    setup.publish_on_worker(RecordingCancelledEvent(recoverable=False))
    assert setup.notice.shown == []
    setup.publish_on_worker(RecordingCancelledEvent(recoverable=True))
    setup.notice.press("Transcribe anyway")

    assert setup.notice.shown[0][0] == "Recording cancelled."
    assert setup.calls == ["retry"]


def test_failures_are_marked_as_warnings_and_a_cancel_is_not() -> None:
    warned = []
    for event in (
        TranscriptionFailedEvent(error="CUDA OOM", recoverable=True),
        DeliveryFailedEvent(reason="no_text_field", text="Zoë ✓"),
        RecordingCancelledEvent(recoverable=True),
    ):
        setup = Setup()
        setup.publish_on_worker(event)
        warned.extend(setup.notice.warnings)

    assert warned == [True, True, False]


def test_notices_are_shown_on_the_gui_thread_not_the_publisher() -> None:
    setup = Setup()

    setup.bus.publish(TranscriptionFailedEvent(error="boom", recoverable=True))

    assert setup.notice.shown == []
    assert len(setup.scheduled) == 1
