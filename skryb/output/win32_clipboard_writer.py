import ctypes
import ctypes.wintypes as _wt
import functools
import logging
import struct
from collections.abc import Callable

from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.sleeper import Sleeper, run_on_its_own_thread
from skryb.output.win32_clipboard_open import open_clipboard_with_retry


_logger = logging.getLogger(__name__)

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32
_memmove = ctypes.memmove

_GMEM_MOVEABLE = 0x0002
_CF_UNICODETEXT = 13

# Clipboard formats that Windows and clipboard managers read as "do not keep this": no Win+V
# history, no cloud clipboard sync, no monitor processing. The same three, with the same values,
# that Handy's reliable paste sets (https://github.com/cjpais/Handy, MIT; see NOTICE).
_HISTORY_OPT_OUT = (
    ("ExcludeClipboardContentFromMonitorProcessing", 1),
    ("CanIncludeInClipboardHistory", 0),
    ("CanUploadToCloudClipboard", 0),
)

_user32.OpenClipboard.argtypes = [_wt.HWND]
_user32.OpenClipboard.restype = _wt.BOOL

_user32.CloseClipboard.argtypes = []
_user32.CloseClipboard.restype = _wt.BOOL

_user32.EmptyClipboard.argtypes = []
_user32.EmptyClipboard.restype = _wt.BOOL

_user32.SetClipboardData.argtypes = [_wt.UINT, _wt.HANDLE]
_user32.SetClipboardData.restype = _wt.HANDLE

_user32.RegisterClipboardFormatW.argtypes = [_wt.LPCWSTR]
_user32.RegisterClipboardFormatW.restype = _wt.UINT

_kernel32.GlobalAlloc.argtypes = [_wt.UINT, ctypes.c_size_t]
_kernel32.GlobalAlloc.restype = _wt.HGLOBAL

_kernel32.GlobalLock.argtypes = [_wt.HGLOBAL]
_kernel32.GlobalLock.restype = ctypes.c_void_p

_kernel32.GlobalUnlock.argtypes = [_wt.HGLOBAL]
_kernel32.GlobalUnlock.restype = _wt.BOOL


def _never() -> bool:
    return False


class Win32ClipboardWriter:

    def __init__(self, sleeper: Sleeper, keep_out_of_history: Callable[[], bool] = _never) -> None:
        self._sleeper = sleeper
        # Asked at every write, so the setting takes effect without a rebuild.
        self._keep_out_of_history = keep_out_of_history

    def set_text(self, text: str) -> None:
        try:
            self._write_on_its_own_thread(text)
        except TimeoutError as exc:
            raise ClipboardWriteError(
                "The app you copied from last isn't responding, so Skryb couldn't use the clipboard. "
                "Give it a moment or close it, then try again.",
            ) from exc

    def _write_on_its_own_thread(self, text: str) -> None:
        # Emptying the clipboard waits five seconds for the app that copied last when that is frozen.
        run_on_its_own_thread(
            functools.partial(_write_text_to_clipboard, text, self._sleeper, self._keep_out_of_history()),
            self._sleeper,
        )


def _write_text_to_clipboard(text: str, sleeper: Sleeper, keep_out_of_history: bool) -> None:
    if not open_clipboard_with_retry(_user32, sleeper):
        raise ClipboardWriteError(
            "Another app is using the clipboard, so Skryb couldn't put your text there. Try again in a moment.",
        )
    try:
        _user32.EmptyClipboard()
        if keep_out_of_history:
            put_history_opt_out()
        put_text(text)
    finally:
        _user32.CloseClipboard()


def put_text(text: str) -> None:
    """Puts *text* on the clipboard, which the caller has open."""
    _put(_CF_UNICODETEXT, (text + "\0").encode("utf-16-le"))


def put_history_opt_out() -> None:
    """Marks what is on the open clipboard as not for Win+V history, cloud sync or clipboard monitors.

    A marker that cannot be set is skipped: the text matters more than the marker.
    """
    for name, value in _HISTORY_OPT_OUT:
        try:
            _put_marker(name, value)
        except ClipboardWriteError as exc:
            _logger.warning("Could not mark the clipboard with %s (%s).", name, exc)


def _put_marker(name: str, value: int) -> None:
    fmt = _user32.RegisterClipboardFormatW(name)
    if not fmt:
        raise ClipboardWriteError("RegisterClipboardFormatW returned 0.")
    _put(fmt, struct.pack("<I", value))


def _put(fmt: int, encoded: bytes) -> None:
    handle = _kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(encoded))
    if not handle:
        raise ClipboardWriteError("GlobalAlloc returned NULL")
    ptr = _kernel32.GlobalLock(handle)
    if not ptr:
        raise ClipboardWriteError(
            "GlobalLock returned NULL; cannot write to clipboard"
        )
    try:
        _memmove(ptr, encoded, len(encoded))
    finally:
        _kernel32.GlobalUnlock(handle)
    if not _user32.SetClipboardData(fmt, handle):
        raise ClipboardWriteError("SetClipboardData returned NULL")
