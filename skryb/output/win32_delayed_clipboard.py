"""The clipboard as a promise: Windows asks for the text only when an app reads it.

``SetClipboardData(CF_UNICODETEXT, NULL)`` from the window that owns the clipboard makes
Windows send that window WM_RENDERFORMAT when a program asks for the text. That message is
the read receipt the usual paste lacks. Ownership and the promise belong to one thread with
a message loop, so each paste runs on a short thread of its own: the caller waits only until
the promise is on the clipboard, and the wait for the read and the restore finish there.

The sequence follows Handy's ``paste_tx/windows.rs`` (https://github.com/cjpais/Handy, MIT,
Copyright (c) 2025 CJ Pais; see NOTICE), with two differences. The old clipboard is saved and
restored by Skryb's own preserver, which only copies formats that are safe to copy. And
"is the clipboard still ours" is asked of its owner, not its sequence number: every copy by
another program changes the owner, whether or not handing over promised text moves the number.
"""

import ctypes
import ctypes.wintypes as _wt
import logging
import queue
import threading
import time
from collections.abc import Callable

from skryb.output.clipboard_preserver import ClipboardPreserver
from skryb.output.clipboard_preserving_decorator import PASTE_CONSUME_DELAY_SECONDS
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.receipt_paste import PasteReceipts
from skryb.output.sleeper import Sleeper
from skryb.output.win32_clipboard_open import open_clipboard_with_retry
from skryb.output.win32_clipboard_preserver import Win32ClipboardPreserver
from skryb.output.win32_clipboard_writer import put_history_opt_out, put_text

_logger = logging.getLogger(__name__)

# Libraries of this module's own, not ``ctypes.windll``: the signatures below would otherwise
# replace the ones other modules set on the shared copy, such as the tray's window class.
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32")
_last_error = ctypes.get_last_error

_CF_UNICODETEXT = 13
_WM_TIMER = 0x0113
_WM_RENDERFORMAT = 0x0305
_WM_RENDERALLFORMATS = 0x0306
_WM_DESTROYCLIPBOARD = 0x0307
# WM_APP + 1: the next paste wants the clipboard, so settle without waiting for the tick.
_WM_SETTLE_NOW = 0x8001
_HANDLED = frozenset({
    _WM_TIMER, _WM_RENDERFORMAT, _WM_RENDERALLFORMATS, _WM_DESTROYCLIPBOARD, _WM_SETTLE_NOW,
})
_HWND_MESSAGE = -3
_CLASS_NAME = "SkrybPaste"
_TICK_MILLISECONDS = 25
# A frozen app that copied last can take ten seconds: five to be told apart from a busy one, and
# five more that Windows gives it when the clipboard is emptied.
_PUBLISH_WAIT_SECONDS = 12.0
_SETTLE_WAIT_SECONDS = 1.0
_POLL_SECONDS = 0.005

_LRESULT = ctypes.c_ssize_t
_WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, _wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM)


class _WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", _wt.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", _wt.HINSTANCE),
        ("hIcon", _wt.HICON),
        ("hCursor", _wt.HANDLE),
        ("hbrBackground", _wt.HBRUSH),
        ("lpszMenuName", _wt.LPCWSTR),
        ("lpszClassName", _wt.LPCWSTR),
    ]


# Handles are pointers: without these, 64-bit Windows gets them cut to 32 bits.
_kernel32.GetModuleHandleW.argtypes = [_wt.LPCWSTR]
_kernel32.GetModuleHandleW.restype = _wt.HMODULE
_user32.RegisterClassW.argtypes = [ctypes.POINTER(_WNDCLASSW)]
_user32.RegisterClassW.restype = _wt.ATOM
_user32.CreateWindowExW.argtypes = [
    _wt.DWORD, _wt.LPCWSTR, _wt.LPCWSTR, _wt.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _wt.HWND, _wt.HMENU, _wt.HINSTANCE, _wt.LPVOID,
]
_user32.CreateWindowExW.restype = _wt.HWND
_user32.DefWindowProcW.argtypes = [_wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM]
_user32.DefWindowProcW.restype = _LRESULT
_user32.DestroyWindow.argtypes = [_wt.HWND]
_user32.DestroyWindow.restype = _wt.BOOL
_user32.SetTimer.argtypes = [_wt.HWND, ctypes.c_size_t, _wt.UINT, ctypes.c_void_p]
_user32.SetTimer.restype = ctypes.c_size_t
_user32.KillTimer.argtypes = [_wt.HWND, ctypes.c_size_t]
_user32.KillTimer.restype = _wt.BOOL
_user32.GetMessageW.argtypes = [ctypes.POINTER(_wt.MSG), _wt.HWND, _wt.UINT, _wt.UINT]
_user32.GetMessageW.restype = ctypes.c_int
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(_wt.MSG)]
_user32.DispatchMessageW.restype = _LRESULT
_user32.PostMessageW.argtypes = [_wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM]
_user32.PostMessageW.restype = _wt.BOOL
_user32.PostQuitMessage.argtypes = [ctypes.c_int]
_user32.PostQuitMessage.restype = None
_user32.OpenClipboard.argtypes = [_wt.HWND]
_user32.OpenClipboard.restype = _wt.BOOL
_user32.CloseClipboard.argtypes = []
_user32.CloseClipboard.restype = _wt.BOOL
_user32.EmptyClipboard.argtypes = []
_user32.EmptyClipboard.restype = _wt.BOOL
_user32.SetClipboardData.argtypes = [_wt.UINT, _wt.HANDLE]
_user32.SetClipboardData.restype = _wt.HANDLE
_user32.GetClipboardOwner.argtypes = []
_user32.GetClipboardOwner.restype = _wt.HWND


class _Transaction:
    """One paste, as the messages its window receives. Everything but ``settle_now`` runs on its thread."""

    def __init__(
        self, text: str, preserver: ClipboardPreserver, sleeper: Sleeper, clock: Callable[[], float],
    ) -> None:
        self._text = text
        self._preserver = preserver
        self._sleeper = sleeper
        self._clock = clock
        self._hwnd = 0
        self._settled = False
        self.receipts = PasteReceipts(published_at=clock())
        # Set once the window is gone and the clipboard is no longer this paste's business.
        self.finished = threading.Event()

    def publish(self, hwnd: int) -> None:
        """Saves the clipboard, then replaces it with a promise of the text, owned by *hwnd*."""
        self._hwnd = hwnd
        self._preserver.save()
        if not open_clipboard_with_retry(_user32, self._sleeper, hwnd):
            raise ClipboardWriteError("Another app is using the clipboard, so Skryb couldn't put your text there.")
        try:
            promised = self._empty_and_promise()
        finally:
            _user32.CloseClipboard()
        if not promised:
            # The clipboard is already empty; the usual paste, tried next, must find what the user had.
            self._preserver.restore()
            raise ClipboardWriteError("Windows refused the promised text.")
        self.receipts.published_at = self._clock()

    def _empty_and_promise(self) -> bool:
        # Opened with this paste's window, so emptying makes that window the owner.
        _user32.EmptyClipboard()
        # Always, whatever the history setting: a clipboard manager that honours the markers
        # does not read the promise, and a read by anything but the target is a false receipt.
        put_history_opt_out()
        # A NULL handle is the promise. Success returns the handle given, so NULL as well; only
        # the thread's error value tells the two apart, and it has to be cleared first.
        ctypes.set_last_error(0)
        _user32.SetClipboardData(_CF_UNICODETEXT, None)
        return _last_error() == 0

    def handle(self, message: int, wparam: int) -> bool:
        """Does what *message* asks; True when that settled the paste and the loop should end."""
        if message == _WM_RENDERFORMAT:
            self._hand_over(wparam)
        elif message == _WM_RENDERALLFORMATS:
            self._hand_over_before_the_window_goes()
        elif message == _WM_DESTROYCLIPBOARD:
            self.receipts.ownership_lost = True
        elif message in (_WM_TIMER, _WM_SETTLE_NOW):
            return self._settle_if_over()
        return False

    def _hand_over(self, fmt: int) -> None:
        self.receipts.read_at.append(self._clock())
        # Windows has the clipboard open on the reader's behalf here; opening it again would fail.
        if fmt == _CF_UNICODETEXT:
            put_text(self._text)

    def _hand_over_before_the_window_goes(self) -> None:
        # Sent as the window is destroyed with the promise unread: nobody is reading, so it is
        # no receipt, and this time the clipboard is not open.
        if not open_clipboard_with_retry(_user32, self._sleeper, self._hwnd):
            return
        try:
            if self._owns_the_clipboard():
                put_text(self._text)
        finally:
            _user32.CloseClipboard()

    def _settle_if_over(self) -> bool:
        if self._settled or not self.receipts.is_over(self._clock()):
            return False
        self._settled = True
        why = self._why_it_is_over()
        # Before asking who owns the clipboard: a copy made while the restore waits for it to be free is newer.
        self._preserver.mark_as_ours()
        # Decided before restoring: emptying the clipboard to restore it also ends this paste's ownership.
        if self.receipts.ownership_lost or not self._owns_the_clipboard():
            _logger.info("reliable paste: %s; the clipboard holds something newer and is left alone", why)
        else:
            self._preserver.restore()
            _logger.info("reliable paste: %s; clipboard restored", why)
        return True

    def _owns_the_clipboard(self) -> bool:
        return (_user32.GetClipboardOwner() or 0) == self._hwnd

    def _why_it_is_over(self) -> str:
        receipts = self.receipts
        last_read = receipts.last_read_by_the_target()
        if receipts.ownership_lost:
            return "another program took the clipboard"
        if last_read is not None and receipts.paste_sent_at is not None:
            return f"read {round((last_read - receipts.paste_sent_at) * 1000)} ms after the paste keys"
        if receipts.cancelled:
            return "the next paste started before any read"
        if receipts.read_at:
            return "another program read the text before the paste keys, so the fixed wait was used"
        return "nothing read the clipboard in time"

    def settle_now(self) -> None:
        """Called by the next paste: gives the clipboard back before that paste saves it."""
        self._let_the_target_finish_reading()
        if self.finished.is_set():
            return
        self.receipts.cancelled = True
        _user32.PostMessageW(self._hwnd, _WM_SETTLE_NOW, 0, 0)
        if not self.wait_until(self.finished.is_set, _SETTLE_WAIT_SECONDS):
            _logger.warning("reliable paste: the paste before this one did not settle in time")

    def _let_the_target_finish_reading(self) -> None:
        # As long as the usual paste holds the next one back. Without it, a second paste close
        # behind would take the text away before a slow app had read the first. Dictations
        # seconds apart never wait: the paste has settled by then.
        sent = self.receipts.paste_sent_at
        if sent is None:
            return
        self.wait_until(
            lambda: self.finished.is_set() or self._clock() - sent >= PASTE_CONSUME_DELAY_SECONDS,
            PASTE_CONSUME_DELAY_SECONDS,
        )

    def wait_until(self, done: Callable[[], bool], seconds: float) -> bool:
        """Waits on the caller's thread, which is the one that moves the pill: never without the sleeper."""
        for _ in range(round(seconds / _POLL_SECONDS)):
            if done():
                return True
            self._sleeper.sleep(_POLL_SECONDS)
        return done()


# The windows share one procedure, so each message is matched to its paste by window.
_transactions: dict[int, _Transaction] = {}


def _handle_and_report(transaction: _Transaction, message: int, wparam: int) -> bool:
    """An exception must not cross back into Windows, so it ends here, in the log."""
    try:
        return transaction.handle(message, wparam)
    except Exception:  # noqa: BLE001
        _logger.exception("reliable paste: handling window message 0x%04X failed", message)
        return False


@_WNDPROC
def _window_procedure(hwnd: int, message: int, wparam: int, lparam: int) -> int:
    transaction = _transactions.get(hwnd or 0)
    if transaction is None or message not in _HANDLED:
        return _user32.DefWindowProcW(hwnd, message, wparam, lparam)
    if _handle_and_report(transaction, message, wparam):
        _user32.PostQuitMessage(0)
    return 0


_class_registered = False


def _create_message_window() -> int:
    global _class_registered
    instance = _kernel32.GetModuleHandleW(None)
    if not _class_registered:
        window_class = _WNDCLASSW()
        window_class.lpfnWndProc = _window_procedure
        window_class.hInstance = instance
        window_class.lpszClassName = _CLASS_NAME
        _user32.RegisterClassW(ctypes.byref(window_class))
        _class_registered = True
    # A message-only window: never shown, never in the taskbar, there to own the clipboard.
    hwnd = _user32.CreateWindowExW(
        0, _CLASS_NAME, _CLASS_NAME, 0, 0, 0, 0, 0, _wt.HWND(_HWND_MESSAGE), None, instance, None,
    )
    if not hwnd:
        raise ClipboardWriteError("CreateWindowExW failed for the paste window.")
    return hwnd


def _pump(transaction: _Transaction, published: "queue.SimpleQueue[Exception | None]") -> None:
    """The paste's whole life, on its own thread."""
    try:
        hwnd = _create_message_window()
    except Exception as exc:  # noqa: BLE001 - reported to the caller, who pastes the usual way
        published.put(exc)
        transaction.finished.set()
        return
    _transactions[hwnd] = transaction
    try:
        _publish_then_wait_for_the_read(transaction, hwnd, published)
    finally:
        # A promise nobody read is handed over inside this call (WM_RENDERALLFORMATS), so the
        # paste has to stay findable until the window is gone.
        _user32.DestroyWindow(hwnd)
        del _transactions[hwnd]
        transaction.finished.set()


def _publish_then_wait_for_the_read(
    transaction: _Transaction, hwnd: int, published: "queue.SimpleQueue[Exception | None]",
) -> None:
    try:
        transaction.publish(hwnd)
    except Exception as exc:  # noqa: BLE001 - reported to the caller, who pastes the usual way
        published.put(exc)
        return
    _user32.SetTimer(hwnd, 1, _TICK_MILLISECONDS, None)
    published.put(None)
    message = _wt.MSG()
    while _user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
        _user32.DispatchMessageW(ctypes.byref(message))
    _user32.KillTimer(hwnd, 1)


def _run_on_its_own_thread(transaction: _Transaction) -> None:
    """Starts the paste's thread and waits until its promise is on the clipboard."""
    published: queue.SimpleQueue[Exception | None] = queue.SimpleQueue()
    threading.Thread(
        target=_pump, args=(transaction, published), name="skryb-paste", daemon=True,
    ).start()
    if not transaction.wait_until(lambda: not published.empty(), _PUBLISH_WAIT_SECONDS):
        # Should it publish after all, it gives the clipboard straight back.
        transaction.receipts.cancelled = True
        raise ClipboardWriteError("The paste thread did not publish in time.")
    error = published.get()
    if error is not None:
        raise ClipboardWriteError(str(error)) from error


class Win32DelayedClipboard:
    """Promises each paste's text on the clipboard, after settling the paste before it."""

    def __init__(
        self,
        sleeper: Sleeper,
        run: Callable[[_Transaction], None] = _run_on_its_own_thread,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # Used on the paste's thread and on the caller's, which is the GUI thread, so it has to
        # keep the GUI going on that one and be a plain sleep on any other.
        self._sleeper = sleeper
        self._run = run
        self._clock = clock
        self._pending: _Transaction | None = None

    def publish(self, text: str) -> PasteReceipts:
        if self._pending is not None:
            # Otherwise the save below would take the previous dictation for the user's clipboard.
            self._pending.settle_now()
            self._pending = None
        transaction = _Transaction(
            text, Win32ClipboardPreserver(self._sleeper), self._sleeper, self._clock,
        )
        self._run(transaction)
        self._pending = transaction
        return transaction.receipts
