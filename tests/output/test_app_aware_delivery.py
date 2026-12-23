from collections.abc import Callable

import pytest

from tests.fakes import FakeTextOutputHandler
from skryb.core.exceptions import OutputError
from skryb.output.app_aware_delivery import AppAwareDelivery, DeliveryFailure
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.dictation_trace import begin_trace, end_trace
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.last_dictation import LastDictation, LastDictationDecorator


class InlineGui(GuiThreadDispatcher):
    def __init__(self) -> None:
        self.dispatched = 0

    def dispatch(self, action: Callable[[], None]) -> None:
        self.dispatched += 1
        action()


class Harness:
    """An app-aware delivery wired to fakes, running every step inline."""

    def __init__(self, *, text_field: bool = True, keys_refused: bool = False) -> None:
        self.pasted = FakeTextOutputHandler()
        self.copied = FakeTextOutputHandler()
        self.failures: list[tuple[DeliveryFailure, str]] = []
        self.forgotten = 0
        self.delivery = AppAwareDelivery(
            self.pasted,
            self.copied,
            InlineGui(),
            lambda failure, text: self.failures.append((failure, text)),
            keys_refused=lambda: keys_refused,
            text_field_focused=lambda: text_field,
            forget_paste=self._forget,
        )

    def _forget(self) -> None:
        self.forgotten += 1


def test_a_target_without_a_text_field_gets_the_clipboard_and_no_paste() -> None:
    harness = Harness(text_field=False)

    harness.delivery.output("Meeting moved to Thursday.")

    assert harness.pasted.outputs == []
    assert harness.copied.outputs == ["Meeting moved to Thursday."]
    assert harness.failures == [
        (DeliveryFailure.NO_TEXT_FIELD, "Meeting moved to Thursday."),
    ]


def test_a_window_windows_keeps_keys_from_gets_no_paste_and_the_text_waits_on_the_clipboard() -> None:
    harness = Harness(keys_refused=True)

    harness.delivery.output("Meeting moved to Thursday.")

    assert harness.pasted.outputs == []
    assert harness.copied.outputs == ["Meeting moved to Thursday."]
    assert harness.failures == [(DeliveryFailure.ADMIN_WINDOW, "Meeting moved to Thursday.")]


def test_a_paste_into_a_text_field_is_pasted_once_and_never_reported_as_lost() -> None:
    harness = Harness()

    for text in ("Zoë said ✓ ", "", "   ", "Grüße aus 東京 🎙️ " * 200):
        harness.delivery.output(text)

    assert harness.pasted.outputs == ["Zoë said ✓ ", "", "   ", "Grüße aus 東京 🎙️ " * 200]
    assert harness.copied.outputs == []
    assert harness.failures == []
    assert harness.forgotten == 0


@pytest.mark.parametrize("error", [OutputError("SendInput injected 0 of 4"), OSError("access denied")])
def test_a_paste_that_fails_leaves_the_text_on_the_clipboard_and_says_so(error: Exception) -> None:
    harness = Harness()
    harness.pasted.will_fail(error)
    dictated = ["Send it to Zoë — naïve café ✓ ", "Grüße aus 東京 🎙️ " * 2_000]

    for text in dictated:
        harness.delivery.output(text)

    assert harness.copied.outputs == dictated
    assert harness.failures == [(DeliveryFailure.PASTE_FAILED, text) for text in dictated]


def test_undo_forgets_a_paste_that_failed_so_it_cannot_delete_other_text() -> None:
    harness = Harness()
    harness.pasted.will_fail(OutputError("SendInput injected 0 of 4"))

    harness.delivery.output("Never reached the document.")

    assert harness.forgotten == 1


@pytest.mark.parametrize("text_field", [True, False])
def test_text_that_cannot_even_be_put_on_the_clipboard_is_never_said_to_be_there(text_field: bool) -> None:
    harness = Harness(text_field=text_field)
    busy = ClipboardWriteError("Another app is using the clipboard.")
    harness.pasted.will_fail(busy)
    harness.copied.will_fail(busy)

    harness.delivery.output("Meeting moved to Thursday.")

    assert harness.failures == [(DeliveryFailure.CLIPBOARD_BUSY, "Meeting moved to Thursday.")]


def test_paste_last_resends_the_final_text_through_the_chain_without_the_pipeline(
) -> None:
    last = LastDictation()
    delivered = FakeTextOutputHandler()
    copied = FakeTextOutputHandler()
    last.route(paste=delivered, copy=copied)
    chain = LastDictationDecorator(delivered, last)

    chain.output("First note. ")
    chain.output("Second — naïve café. ")
    chain.output("   ")

    assert last.paste() is True
    assert delivered.outputs[-1] == "Second — naïve café. "
    assert copied.outputs == []
    assert last.copy() is True
    assert copied.outputs == ["Second — naïve café."]


def test_a_password_is_typed_but_never_what_paste_again_and_copy_give() -> None:
    last = LastDictation()
    delivered = FakeTextOutputHandler()
    last.route(paste=delivered, copy=delivered)
    chain = LastDictationDecorator(delivered, last)
    chain.output("Meeting moved to Thursday. ")

    begin_trace().secret = True
    chain.output("Correct horse battery. ")
    end_trace()

    assert delivered.outputs[-1] == "Correct horse battery. "
    assert last.paste() and delivered.outputs[-1] == "Meeting moved to Thursday. "


def test_nothing_is_repeated_before_the_first_dictation() -> None:
    last = LastDictation()
    delivered = FakeTextOutputHandler()
    last.route(paste=delivered, copy=delivered)

    assert last.paste() is False
    assert last.copy() is False
    assert delivered.outputs == []


def test_a_repeat_follows_the_output_chain_configured_now() -> None:
    last = LastDictation()
    old_chain = FakeTextOutputHandler()
    new_chain = FakeTextOutputHandler()
    last.route(paste=old_chain, copy=old_chain)
    LastDictationDecorator(old_chain, last).output("dictated before Save & Apply")

    last.route(paste=new_chain, copy=new_chain)
    last.paste()

    assert new_chain.outputs == ["dictated before Save & Apply"]
