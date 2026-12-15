"""Reliable paste: when the clipboard may come back, and what happens when it cannot start."""

import pytest

from tests.fakes import FakeTextOutputHandler, InstantSleeper
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.paste_method import PasteMethod
from skryb.output.receipt_paste import (
    FAILED_PASTE_TIMEOUT_SECONDS,
    QUIET_SECONDS,
    RESTORE_TIMEOUT_SECONDS,
    UNSEEN_READ_WAIT_SECONDS,
    PasteReceipts,
    ReceiptPaste,
)

_DICTATED = "Tell Zoë the Q3 figures are in the “Año Nuevo” sheet, cell B12 — thanks 🙂"


def _pasted(at: float = 10.0) -> PasteReceipts:
    """A paste published at 10.0 s whose keys went out at once."""
    return PasteReceipts(published_at=at, paste_sent_at=at, paste_done_at=at)


class TestWhenTheClipboardMayComeBack:
    def test_it_keeps_waiting_while_nothing_has_read_the_clipboard(self) -> None:
        assert not _pasted().is_over(now=10.1)
        assert not _pasted().is_over(now=10.0 + RESTORE_TIMEOUT_SECONDS - 0.001)

    def test_it_is_over_once_the_target_has_read_and_stayed_quiet(self) -> None:
        receipts = _pasted()
        receipts.read_at.append(10.05)

        assert not receipts.is_over(now=10.05 + QUIET_SECONDS - 0.001)
        assert receipts.is_over(now=10.05 + QUIET_SECONDS + 0.001)

    def test_an_app_that_reads_several_times_restarts_the_quiet_wait_each_time(self) -> None:
        receipts = _pasted()
        receipts.read_at.extend([10.02, 10.15, 10.31])

        assert not receipts.is_over(now=10.40)
        assert receipts.is_over(now=10.31 + QUIET_SECONDS + 0.001)

    def test_a_read_before_the_paste_keys_is_not_the_target_so_the_usual_fixed_wait_applies(self) -> None:
        receipts = PasteReceipts(published_at=10.0)
        receipts.read_at.append(10.004)  # a clipboard manager, the moment the clipboard changed
        assert not receipts.is_over(now=13.0)  # the keys are not out yet
        receipts.paste_sent_at = receipts.paste_done_at = 13.1

        assert receipts.last_read_by_the_target() is None
        assert not receipts.is_over(now=13.1 + UNSEEN_READ_WAIT_SECONDS - 0.001)
        assert receipts.is_over(now=13.1 + UNSEEN_READ_WAIT_SECONDS + 0.001)

    def test_a_read_while_the_keys_are_still_held_up_does_not_end_the_wait_early(self) -> None:
        receipts = PasteReceipts(published_at=10.0, paste_sent_at=10.0)
        receipts.read_at.append(10.01)

        assert not receipts.is_over(now=11.5)  # the hotkey's own keys are still down
        receipts.paste_done_at = 11.6
        assert not receipts.is_over(now=11.7)
        assert receipts.is_over(now=11.6 + QUIET_SECONDS + 0.001)

    def test_with_no_read_at_all_it_is_over_at_the_timeout(self) -> None:
        assert _pasted().is_over(now=10.0 + RESTORE_TIMEOUT_SECONDS)

    def test_when_the_paste_keys_failed_it_is_over_within_half_a_second(self) -> None:
        receipts = _pasted()
        receipts.paste_failed = True

        assert not receipts.is_over(now=10.0 + FAILED_PASTE_TIMEOUT_SECONDS - 0.001)
        assert receipts.is_over(now=10.0 + FAILED_PASTE_TIMEOUT_SECONDS)

    @pytest.mark.parametrize("flag", ["ownership_lost", "cancelled"])
    def test_a_newer_copy_or_the_next_paste_ends_it_at_once(self, flag: str) -> None:
        receipts = _pasted()
        setattr(receipts, flag, True)

        assert receipts.is_over(now=10.0)


class _Clipboard:
    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.published: list[str] = []
        self.receipts: list[PasteReceipts] = []
        self.refuses = False

    def publish(self, text: str) -> PasteReceipts:
        if self.refuses:
            raise ClipboardWriteError("Could not open clipboard to promise the text.")
        self._events.append("publish")
        self.published.append(text)
        self.receipts.append(PasteReceipts(published_at=0.0))
        return self.receipts[-1]


class _Keys:
    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.sent: list[tuple[PasteMethod, str]] = []
        self.fails = False

    def send_paste(self, method: PasteMethod, text: str) -> None:
        if self.fails:
            raise OSError("SendInput sent 0 of 4 events")
        self._events.append("keys")
        self.sent.append((method, text))

    def send_backspaces(self, count: int) -> None:
        raise AssertionError("a paste never erases")


class _Rig:
    def __init__(self, *, enabled: bool = True, method: PasteMethod = PasteMethod.CTRL_V) -> None:
        self.events: list[str] = []
        self.enabled = enabled
        self.method = method
        self.usual = FakeTextOutputHandler()
        self.clipboard = _Clipboard(self.events)
        self.keys = _Keys(self.events)
        self.sleeper = InstantSleeper()
        self.recorded: list[str] = []
        self.pasted_reports = 0
        self.now = 50.0
        self.paste = ReceiptPaste(
            usual=self.usual,
            enabled=lambda: self.enabled,
            clipboard=self.clipboard,
            key_sender=self.keys,
            sleeper=self.sleeper,
            paste_method=lambda: self.method,
            record=self._record,
            on_pasted=self._report_pasted,
            clock=lambda: self.now,
            clipboard_owner=lambda: 0,
        )

    def _record(self, text: str) -> None:
        self.events.append("record")
        self.recorded.append(text)

    def _report_pasted(self) -> None:
        self.pasted_reports += 1


class TestReceiptPaste:
    def test_switched_off_every_dictation_takes_the_usual_paste_and_nothing_is_promised(self) -> None:
        rig = _Rig(enabled=False)

        rig.paste.output(_DICTATED)

        assert rig.usual.outputs == [_DICTATED]
        assert rig.clipboard.published == [] and rig.keys.sent == [] and rig.recorded == []

    def test_switched_on_the_text_is_promised_then_recorded_then_pasted_with_the_apps_method(self) -> None:
        rig = _Rig(method=PasteMethod.SHIFT_INSERT)

        rig.paste.output(_DICTATED)

        assert rig.events == ["publish", "record", "keys"]
        assert rig.clipboard.published == [_DICTATED]
        assert rig.keys.sent == [(PasteMethod.SHIFT_INSERT, _DICTATED)]
        assert rig.usual.outputs == []
        assert rig.pasted_reports == 1

    def test_the_paste_waits_for_clipboard_observers_to_settle_but_no_longer_for_a_fixed_quarter_second(self) -> None:
        rig = _Rig()

        rig.paste.output(_DICTATED)

        assert 0 < rig.sleeper.total_requested < 0.05

    def test_the_time_the_keys_went_out_is_noted_so_only_later_reads_count(self) -> None:
        rig = _Rig()

        rig.paste.output(_DICTATED)

        receipts = rig.clipboard.receipts[0]
        assert receipts.paste_sent_at == 50.0 and receipts.paste_done_at == 50.0
        assert not receipts.paste_failed

    def test_when_the_promise_cannot_be_published_the_usual_paste_still_delivers_the_dictation(self) -> None:
        rig = _Rig()
        rig.clipboard.refuses = True

        rig.paste.output(_DICTATED)

        assert rig.usual.outputs == [_DICTATED]
        # The usual paste records its own delivery; a second record here would pair one dictation twice.
        assert rig.recorded == [] and rig.keys.sent == []

    def test_an_app_set_to_typed_text_takes_the_usual_path_because_nothing_reads_the_clipboard(self) -> None:
        rig = _Rig(method=PasteMethod.TYPE)

        rig.paste.output(_DICTATED)

        assert rig.usual.outputs == [_DICTATED]
        assert rig.clipboard.published == []

    def test_keys_that_cannot_be_sent_are_reported_so_the_clipboard_comes_back_quickly(self) -> None:
        rig = _Rig()
        rig.keys.fails = True

        rig.paste.output(_DICTATED)

        receipts = rig.clipboard.receipts[0]
        assert receipts.paste_failed and receipts.paste_done_at == 50.0
        assert rig.pasted_reports == 1

    def test_a_failing_delivery_record_never_blocks_the_paste(self) -> None:
        rig = _Rig()

        def broken(_text: str) -> None:
            raise RuntimeError("edit capture is unwell")

        rig.paste._record = broken

        rig.paste.output(_DICTATED)

        assert rig.keys.sent == [(PasteMethod.CTRL_V, _DICTATED)]

    def test_the_switch_is_asked_at_every_paste_so_it_needs_no_restart(self) -> None:
        rig = _Rig(enabled=False)

        rig.paste.output("first dictation")
        rig.enabled = True
        rig.paste.output("second dictation")
        rig.enabled = False
        rig.paste.output("third dictation")

        assert rig.usual.outputs == ["first dictation", "third dictation"]
        assert rig.clipboard.published == ["second dictation"]
