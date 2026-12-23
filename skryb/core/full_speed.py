"""Keep Windows from slowing Skryb down while another app has the focus."""

import ctypes
import sys
from ctypes import wintypes

_PROCESS_POWER_THROTTLING = 4
_EXECUTION_SPEED = 1


class _Throttling(ctypes.Structure):
    _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]


def stay_at_full_speed() -> bool:
    """Dictation always lands in another app, so Windows counts Skryb as background work: on battery that means the
    efficiency cores at a low clock. Claiming control of the throttling and leaving it off keeps full speed."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    wanted = _Throttling(1, _EXECUTION_SPEED, 0)
    return bool(kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING, ctypes.byref(wanted), ctypes.sizeof(wanted)))
