from typing import Protocol

from skryb.output.sleeper import Sleeper


# OpenClipboard fails while another program has the clipboard open. Most let go
# within a millisecond or two, but a clipboard manager, a remote desktop or a
# virtual machine can hold it for a few hundred, and a dictation that can't get
# onto the clipboard can't be pasted. So this waits for it, about half a second
# in all, on a sleeper that keeps the windows of the calling thread alive.
_OPEN_ATTEMPTS = 100
_RETRY_SECONDS = 0.005


class _User32(Protocol):
    def OpenClipboard(self, hwnd: object) -> int: ...  # noqa: N802 (Win32 name)


def open_clipboard_with_retry(user32: _User32, sleeper: Sleeper, hwnd: int | None = None) -> bool:
    """Open the clipboard, waiting for a program that has it open to let go.

    *hwnd* is the window that will own the clipboard if the caller empties it; without one
    nobody owns it.

    Returns ``True`` once ``OpenClipboard`` succeeds, or ``False`` if every
    attempt failed. Callers decide how to react (the preserver logs and
    degrades; the writer raises).
    """
    for attempt in range(_OPEN_ATTEMPTS):
        if user32.OpenClipboard(hwnd):
            return True
        if attempt + 1 < _OPEN_ATTEMPTS:
            sleeper.sleep(_RETRY_SECONDS)
    return False
