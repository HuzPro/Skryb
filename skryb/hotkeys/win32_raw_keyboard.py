import ctypes
import ctypes.wintypes as _wt
import logging

from skryb.hotkeys.keys import VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_RCONTROL, VK_RMENU, VK_RSHIFT
from skryb.output.win32_key_sender import SKRYB_INPUT_TAG

_logger = logging.getLogger(__name__)

_user32 = ctypes.WinDLL("user32", use_last_error=True)

WM_INPUT = 0x00FF
_QS_RAWINPUT = 0x0400
_HWND_MESSAGE = -3
_KEYBOARDS = 1, 6  # what a device is for, as USB numbers it
_RIDEV_INPUTSINK = 0x0100  # also while another program is in front
_RID_INPUT = 0x10000003
_KEY_UP, _RIGHT = 0x01, 0x02
_RIGHT_SHIFT_PLACE = 0x36
_LEFT_AND_RIGHT = {0x10: (VK_LSHIFT, VK_RSHIFT), 0x11: (VK_LCONTROL, VK_RCONTROL), 0x12: (VK_LMENU, VK_RMENU)}

# A key, whether it goes down, and when by Windows' clock.
Stroke = tuple[int, bool, int]


class _RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", _wt.USHORT), ("usUsage", _wt.USHORT), ("dwFlags", _wt.DWORD), ("hwndTarget", _wt.HWND)]


class _RAWINPUT(ctypes.Structure):
    """Of a keyboard."""

    _fields_ = [
        ("dwType", _wt.DWORD), ("dwSize", _wt.DWORD), ("hDevice", _wt.HANDLE), ("wParam", _wt.WPARAM),
        ("MakeCode", _wt.USHORT), ("Flags", _wt.USHORT), ("Reserved", _wt.USHORT), ("VKey", _wt.USHORT),
        ("Message", _wt.UINT), ("ExtraInformation", _wt.ULONG),
    ]


_user32.CreateWindowExW.argtypes = [
    _wt.DWORD, _wt.LPCWSTR, _wt.LPCWSTR, _wt.DWORD, *[ctypes.c_int] * 4, _wt.HWND, _wt.HMENU, _wt.HINSTANCE, _wt.LPVOID,
]
_user32.CreateWindowExW.restype = _wt.HWND
_user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(_RAWINPUTDEVICE), _wt.UINT, _wt.UINT]
_user32.GetQueueStatus.argtypes = [_wt.UINT]
_user32.GetQueueStatus.restype = _wt.DWORD
_user32.GetRawInputData.argtypes = [_wt.LPARAM, _wt.UINT, _wt.LPVOID, ctypes.POINTER(_wt.UINT), _wt.UINT]


class Win32RawKeyboard:
    """Every key that Windows handed on, in order and with the time it told the keyboard hook.

    Windows waits 0.3 s for a hook's answer, or 1 s before Windows 11, and then goes on without it. The hook hears of
    that key too late or never, while raw input waits in the queue. A key that a hook kept to itself never gets here.
    """

    def listen(self) -> None:
        """On the thread that reads. In the whole process only the last one to call this gets any keys."""
        window = _user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, _HWND_MESSAGE, None, None, None)
        wanted = _RAWINPUTDEVICE(*_KEYBOARDS, _RIDEV_INPUTSINK, window)
        if not _user32.RegisterRawInputDevices(ctypes.byref(wanted), 1, ctypes.sizeof(wanted)):
            _logger.warning("No raw input, so a key can be missed while Skryb is held up: error %d", ctypes.get_last_error())

    def has_more(self) -> bool:
        return bool(_user32.GetQueueStatus(_QS_RAWINPUT) >> 16)

    def read(self, message: _wt.MSG) -> Stroke | None:
        """None for a key that Skryb pressed itself."""
        raw, size, header = _RAWINPUT(), _wt.UINT(ctypes.sizeof(_RAWINPUT)), _RAWINPUT.MakeCode.offset
        _user32.GetRawInputData(message.lParam, _RID_INPUT, ctypes.byref(raw), ctypes.byref(size), header)
        if raw.ExtraInformation == SKRYB_INPUT_TAG:
            return None
        is_right = bool(raw.Flags & _RIGHT) or raw.MakeCode == _RIGHT_SHIFT_PLACE
        vk = _LEFT_AND_RIGHT[raw.VKey][is_right] if raw.VKey in _LEFT_AND_RIGHT else raw.VKey
        return vk, not raw.Flags & _KEY_UP, message.time
