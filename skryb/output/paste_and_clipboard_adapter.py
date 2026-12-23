import ctypes
import logging
import sys
from collections.abc import Callable

from skryb.output.clipboard_writer import ClipboardWriter
from skryb.output.handler import TextOutputHandler
from skryb.output.key_sender import KeySender
from skryb.output.paste_method import PasteMethod
from skryb.output.sleeper import Sleeper


_logger = logging.getLogger(__name__)
# Win32 CloseClipboard is synchronous; 15 ms lets clipboard observers settle
# while avoiding the old 100 ms stall on every dictation.
_CLIPBOARD_SETTLE_DELAY_SECONDS = 0.015
# A clipboard tool reads each change as it comes, and an app that can't open the clipboard when the
# keys arrive pastes nothing. So the keys wait for it, about half a second in all.
_CLIPBOARD_OWNER_POLL_SECONDS = 0.005
_CLIPBOARD_OWNER_MAX_POLLS = 100


def _always_ctrl_v() -> PasteMethod:
    return PasteMethod.CTRL_V


def _nothing() -> None:
    return None


def open_clipboard_window() -> int:
    if sys.platform != "win32":
        return 0
    try:
        return _query_open_clipboard_window()
    except Exception:
        return 0


def _query_open_clipboard_window() -> int:
    return int(ctypes.windll.user32.GetOpenClipboardWindow() or 0)


def let_clipboard_observers_settle(
    sleeper: Sleeper, clipboard_owner: Callable[[], int] = open_clipboard_window,
) -> None:
    """Waits out the programs that open the clipboard the moment it changes, so the paste finds it free."""
    sleeper.sleep(_CLIPBOARD_SETTLE_DELAY_SECONDS)
    for _ in range(_CLIPBOARD_OWNER_MAX_POLLS):
        if not clipboard_owner():
            return
        sleeper.sleep(_CLIPBOARD_OWNER_POLL_SECONDS)


class PasteAndClipboardAdapter(TextOutputHandler):

    def __init__(
        self,
        sleeper: Sleeper,
        writer: ClipboardWriter,
        key_sender: KeySender,
        paste_method: Callable[[], PasteMethod] | None = None,
        on_pasted: Callable[[], None] = _nothing,
        clipboard_owner: Callable[[], int] = open_clipboard_window,
    ) -> None:
        self._sleeper = sleeper
        self._writer = writer
        self._key_sender = key_sender
        self._paste_method = paste_method or _always_ctrl_v
        self._on_pasted = on_pasted
        self._clipboard_owner = clipboard_owner

    def output(self, text: str) -> None:
        _logger.debug("paste_and_clipboard: writer.set_text")
        self._writer.set_text(text)
        _logger.debug("paste_and_clipboard: settle sleep")
        let_clipboard_observers_settle(self._sleeper, self._clipboard_owner)
        method = self._paste_method()
        _logger.debug("paste_and_clipboard: send %s", method.value)
        self._key_sender.send_paste(method, text)
        self._on_pasted()
        _logger.debug("paste_and_clipboard: done")
