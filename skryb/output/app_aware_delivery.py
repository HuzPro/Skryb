"""Paste only where text can go."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.handler import TextOutputHandler
from skryb.output.last_dictation import LastDictation
from skryb.output.paste_method import PasteMethod

_logger = logging.getLogger(__name__)

# The program of Skryb's own window; an installed copy's window is a second process of Skryb itself.
SKRYB_WINDOW = frozenset({"skryb.exe", "skryb-ui.exe"})


class DeliveryFailure(Enum):
    """Why a dictation wasn't pasted. The text is on the clipboard after every one but the last."""

    NO_TEXT_FIELD = "no_text_field"
    ADMIN_WINDOW = "admin_window"
    PASTE_FAILED = "paste_failed"
    CLIPBOARD_BUSY = "clipboard_busy"


OnDeliveryFailed = Callable[[DeliveryFailure, str], None]


@dataclass(frozen=True)
class DeliveryHooks:
    """What the composition root lends the output chain for app-aware delivery."""

    last_dictation: LastDictation
    paste_method: Callable[[], PasteMethod]
    on_failed: OnDeliveryFailed
    # For live text and copying the last dictation, which don't go through AppAwareDelivery.
    on_clipboard_failed: Callable[[ClipboardWriteError], None] | None = None
    # Whether someone has said how to paste into the app in front, which also says that text can go there.
    has_paste_rule: Callable[[], bool] = lambda: False
    on_pasted: Callable[[], None] = lambda: None
    # Both are settings, asked at every paste.
    reliable_paste: Callable[[], bool] = lambda: False
    keep_out_of_clipboard_history: Callable[[], bool] = lambda: False


class AppAwareDelivery(TextOutputHandler):
    """Pastes only into a text field, and never loses a dictation it couldn't paste.

    Runs on the transcription worker, before the hop to the GUI thread:
    asking UI Automation about the focused control can take longer than
    the GUI thread may block. Without a text field the text goes to the
    clipboard and nothing is typed, so a menu, the desktop or a game never
    receives a stray paste. It goes there too when Windows would keep the
    paste from the window in front, and when the paste itself fails. Either
    way the person is told only once it is there.

    A paste is not read back afterwards. Some chat boxes read as empty to
    UI Automation whatever they hold, so a check there reported pastes
    that had landed as lost.
    """

    def __init__(
        self,
        paste: TextOutputHandler,
        copy: TextOutputHandler,
        gui: GuiThreadDispatcher,
        on_failed: OnDeliveryFailed,
        *,
        keys_refused: Callable[[], bool],
        text_field_focused: Callable[[], bool],
        forget_paste: Callable[[], object],
    ) -> None:
        self._paste = paste
        self._copy = copy
        self._gui = gui
        self._on_failed = on_failed
        self._keys_refused = keys_refused
        self._text_field_focused = text_field_focused
        self._forget_paste = forget_paste

    def output(self, text: str) -> None:
        if self._keys_refused():
            self._gui.dispatch(lambda: self._copy_and_report(text, DeliveryFailure.ADMIN_WINDOW))
        elif self._text_field_focused():
            self._gui.dispatch(lambda: self._paste_or_copy(text))
        else:
            self._gui.dispatch(lambda: self._copy_and_report(text, DeliveryFailure.NO_TEXT_FIELD))

    def _paste_or_copy(self, text: str) -> None:
        try:
            self._paste.output(text)
        except Exception as exc:  # noqa: BLE001 - whatever went wrong, the words have to survive it
            _logger.warning("The paste failed (%s).", exc)
            # It was noted before the keys went out; undo would delete that many of the person's own letters.
            self._forget_paste()
            self._copy_and_report(text, DeliveryFailure.PASTE_FAILED)

    def _copy_and_report(self, text: str, failure: DeliveryFailure) -> None:
        try:
            self._copy.output(text)
        except Exception as exc:  # noqa: BLE001 - reported below: the tray still has the text
            _logger.error("The text could not be put on the clipboard (%s).", exc)
            failure = DeliveryFailure.CLIPBOARD_BUSY
        _logger.info("Not pasted: %s.", failure.value)
        self._on_failed(failure, text)
