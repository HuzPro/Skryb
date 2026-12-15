"""Paste, then give the clipboard back once the target app has read it.

The usual direct paste restores the old clipboard after a fixed wait. A busy app can read
the clipboard later than that, and then pastes the old contents. Here the text goes on the
clipboard as a promise that Windows collects only when an app reads it, so each read is
seen and the old clipboard comes back once the reads have gone quiet.

What counts as a read, and the three waits, follow Handy's ``paste_tx``
(https://github.com/cjpais/Handy, MIT, Copyright (c) 2025 CJ Pais; see NOTICE).
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.handler import TextOutputHandler
from skryb.output.key_sender import KeySender
from skryb.output.paste_and_clipboard_adapter import (
    let_clipboard_observers_settle,
    open_clipboard_window,
)
from skryb.output.paste_method import PasteMethod
from skryb.output.sleeper import Sleeper

_logger = logging.getLogger(__name__)

# Some apps read the clipboard several times for one paste (Chromium probes, then reads),
# so the old clipboard comes back this long after the last read.
QUIET_SECONDS = 0.2
# The longest the dictation may sit on the clipboard when nothing reads it. Long enough for a
# loaded app to get to its paste; the cost of waiting is only that the old clipboard returns later.
RESTORE_TIMEOUT_SECONDS = 8.0
# The paste keys could not be sent, so no read is coming.
FAILED_PASTE_TIMEOUT_SECONDS = 0.5
# Windows asks for promised text once. When some other program read it before the paste keys,
# the target's own read goes unseen, and all that is left is the usual paste's fixed wait.
UNSEEN_READ_WAIT_SECONDS = 0.25


@dataclass
class PasteReceipts:
    """What has happened to one promised paste. Written by the paste's own thread and the caller."""

    published_at: float
    paste_sent_at: float | None = None
    # When the call that sends the keys came back; it first waits for the hotkey's own keys to be let go.
    paste_done_at: float | None = None
    paste_failed: bool = False
    read_at: list[float] = field(default_factory=list)
    # Another program put something on the clipboard: that is newer than what was saved.
    ownership_lost: bool = False
    # The next paste wants the clipboard.
    cancelled: bool = False

    def last_read_by_the_target(self) -> float | None:
        # A read before the paste keys is a clipboard manager reacting to the change itself.
        if self.paste_sent_at is None:
            return None
        return next((at for at in reversed(self.read_at) if at >= self.paste_sent_at), None)

    def is_over(self, now: float) -> bool:
        """Whether to stop waiting and settle: restore, or leave a newer clipboard alone."""
        if self.ownership_lost or self.cancelled:
            return True
        last_read = self.last_read_by_the_target()
        if last_read is not None and self.paste_done_at is not None:
            # Never before the keys are out: an early read by some other program must not end the wait.
            if now - max(last_read, self.paste_done_at) >= QUIET_SECONDS:
                return True
        if last_read is None and self.read_at and self.paste_done_at is not None:
            if now - self.paste_done_at >= UNSEEN_READ_WAIT_SECONDS:
                return True
        limit = FAILED_PASTE_TIMEOUT_SECONDS if self.paste_failed else RESTORE_TIMEOUT_SECONDS
        return now - self.published_at >= limit


class DelayedClipboard(Protocol):

    def publish(self, text: str) -> PasteReceipts:
        """Saves the clipboard and promises *text* on it; raises ClipboardWriteError if it cannot.

        Whoever publishes also settles: the caller only fills in when the paste keys went out.
        """
        ...


def _nothing() -> None:
    return None


class ReceiptPaste(TextOutputHandler):
    """Direct paste that waits for the target's read instead of guessing how long it takes.

    Anything that keeps the promise from being published falls back to *usual*, the paste
    that was there before, so switching this on can never cost a dictation.
    """

    def __init__(
        self,
        *,
        usual: TextOutputHandler,
        enabled: Callable[[], bool],
        clipboard: DelayedClipboard,
        key_sender: KeySender,
        sleeper: Sleeper,
        paste_method: Callable[[], PasteMethod],
        record: Callable[[str], None],
        on_pasted: Callable[[], None] = _nothing,
        clock: Callable[[], float] = time.monotonic,
        clipboard_owner: Callable[[], int] = open_clipboard_window,
    ) -> None:
        self._clipboard_owner = clipboard_owner
        self._usual = usual
        self._enabled = enabled
        self._clipboard = clipboard
        self._key_sender = key_sender
        self._sleeper = sleeper
        self._paste_method = paste_method
        self._record = record
        self._on_pasted = on_pasted
        self._clock = clock

    def output(self, text: str) -> None:
        if not self._enabled():
            self._usual.output(text)
            return
        method = self._paste_method()
        # Typed text never passes through the clipboard, so no read would ever come.
        receipts = None if method is PasteMethod.TYPE else self._try_publish(text)
        if receipts is None:
            self._usual.output(text)
            return
        self._record_quietly(text)
        let_clipboard_observers_settle(self._sleeper, self._clipboard_owner)
        self._send_paste(method, text, receipts)
        self._on_pasted()

    def _try_publish(self, text: str) -> PasteReceipts | None:
        try:
            return self._clipboard.publish(text)
        except ClipboardWriteError as exc:
            _logger.warning("Reliable paste could not start (%s); pasting the usual way.", exc)
            return None

    def _record_quietly(self, text: str) -> None:
        try:
            self._record(text)
        except Exception as exc:  # noqa: BLE001 - never block a transcription
            _logger.warning("Could not record the delivery (%s).", exc)

    def _send_paste(self, method: PasteMethod, text: str, receipts: PasteReceipts) -> None:
        # Set before the keys go out: a fast target reads while they are still being sent.
        receipts.paste_sent_at = self._clock()
        try:
            self._key_sender.send_paste(method, text)
        except Exception as exc:  # noqa: BLE001 - the clipboard still has to come back
            receipts.paste_failed = True
            _logger.warning("Auto-paste failed (%s); the clipboard comes back shortly.", exc)
        finally:
            receipts.paste_done_at = self._clock()
