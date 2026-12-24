from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    DeliveryFailedEvent,
    DictationBroughtBackEvent,
    OftenUnsureEvent,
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
        self.extra_seconds: list[float] = []

    def show(
        self, message: str, buttons: Sequence[NoticeAction] = (), *, warning: bool = False, extra_seconds: float = 0.0,
    ) -> None:
        self.shown.append((message, list(buttons)))
        self.warnings.append(warning)
        self.extra_seconds.append(extra_seconds)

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
        self.other_models = "Qwen3-ASR knows Urdu and Hindi, and Parakeet Ultra 16 other languages."
        RecoveryNotices(
            self.bus,
            self.notice,
            self.scheduled.append,
            retry=lambda: self.calls.append("retry"),
            transcribe=lambda recording: self.calls.append(f"transcribe {recording.name}"),
            paste_again=lambda text: self.calls.append(f"paste {text}"),
            always_paste_in=lambda process, text: self.calls.append(f"always paste in {process}, now {text}"),
            open_history=lambda: self.calls.append("history"),
            other_models=lambda: self.other_models,
            choose_model=lambda: self.calls.append("model page"),
        )

    def publish_on_worker(self, event) -> None:
        self.bus.publish(event)
        assert self.notice.shown == [] or self.scheduled == []
        for action in self.scheduled:
            action()
        self.scheduled.clear()


def test_after_two_unsure_dictations_the_models_that_know_more_languages_are_named_once_until_the_next_start() -> None:
    setup = Setup()

    for _ in range(3):
        setup.publish_on_worker(OftenUnsureEvent())
    setup.notice.press("Choose a model")

    assert setup.notice.shown == [(
        "In 2 of your last 10 dictations Skryb wasn't sure what you said. "
        "Qwen3-ASR knows Urdu and Hindi, and Parakeet Ultra 16 other languages.", setup.notice.shown[0][1],
    )]
    assert setup.notice.labels() == ["Choose a model"] and setup.calls == ["model page"]


def test_where_no_model_that_runs_here_knows_more_languages_nothing_is_said() -> None:
    setup = Setup()
    setup.other_models = ""

    setup.publish_on_worker(OftenUnsureEvent())

    assert setup.notice.shown == []


def test_a_failed_transcription_offers_another_try_and_history() -> None:
    setup = Setup()

    setup.publish_on_worker(TranscriptionFailedEvent(error="CUDA OOM", recoverable=True))
    setup.notice.press("Try again")

    assert setup.notice.shown[0][0] == "Skryb couldn't turn that into text."
    assert setup.notice.labels() == ["Try again", "Open history"]
    assert setup.calls == ["retry"]


@pytest.mark.parametrize(("seconds", "length"), [
    (0.6, "1 second"), (1.9, "1 second"), (42.7, "42 seconds"), (59.99, "59 seconds"),
    (60.0, "1 minute"), (125.0, "2 minutes"), (7265.0, "121 minutes"),
])
def test_a_dictation_skryb_never_wrote_down_can_be_typed_after_all_and_its_notice_leaves_time_to_find_the_box(
    seconds: float, length: str,
) -> None:
    setup = Setup()

    setup.publish_on_worker(DictationBroughtBackEvent(recording=Path("audio") / "0007.flac", audio_seconds=seconds))
    setup.notice.press("Transcribe")
    setup.notice.press("Open history")

    assert setup.notice.shown[0][0] == (
        f"Skryb closed before it wrote down your last dictation. It saved {length} of the recording."
    )
    assert setup.notice.labels() == ["Transcribe", "Open history"]
    assert setup.calls == ["transcribe 0007.flac", "history"]
    assert setup.notice.extra_seconds == [20.0]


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
    assert setup.calls == ["paste Hi — ✓"]


def test_an_app_that_shows_no_text_box_can_be_pasted_into_from_now_on() -> None:
    setup = Setup()

    setup.publish_on_worker(DeliveryFailedEvent(reason="no_text_field", text="Hi — ✓", process="terminal.exe"))
    setup.notice.press("Always paste here")

    assert setup.notice.labels() == ["Paste again", "Always paste here"]
    assert setup.calls == ["always paste in terminal.exe, now Hi — ✓"]


@pytest.mark.parametrize(("reason", "process"), [
    ("no_text_field", ""),  # Windows wouldn't say which app it is
    ("no_text_field", "explorer.exe"),
    ("no_text_field", "lockapp.exe"),  # the PC was locked in the middle of the dictation
    ("no_text_field", "applicationframehost.exe"),  # what every Store app is called
    ("no_text_field", "skryb.exe"),  # Skryb's own window, where the text goes once a box is chosen
    ("no_text_field", "skryb-ui.exe"),
    ("paste_failed", "terminal.exe"),
    ("clipboard_busy", "terminal.exe"),
    ("admin_window", "terminal.exe"),
])
def test_always_pasting_is_not_offered_where_it_would_not_help(reason: str, process: str) -> None:
    setup = Setup()

    setup.publish_on_worker(DeliveryFailedEvent(reason=reason, text="Hi — ✓", process=process))

    assert "Always paste here" not in setup.notice.labels()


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
