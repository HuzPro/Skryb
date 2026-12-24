import ctypes
import ctypes.wintypes as _wt
import logging

from skryb.hotkeys.keys import VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_RCONTROL, VK_RMENU, VK_RSHIFT
from skryb.output.win32_key_sender import SKRYB_INPUT_TAG

_logger = logging.getLogger(__name__)

_user32 = ctypes.WinDLL("user32", use_last_error=True)

WM_INPUT = 0x00FF
_PM_NOREMOVE, _PM_REMOVE = 0, 1
_HWND_MESSAGE = -3
_KEYBOARDS = 1, 6  # what a device is for, as USB numbers it
_RIDEV_INPUTSINK = 0x0100  # also while another program is in front
_RID_INPUT = 0x10000003
_KEY_UP, _RIGHT = 0x01, 0x02
_SHIFT, _CTRL, _ALT = 0x10, 0x11, 0x12
# Raw input leaves out which of the two it is, but tells its place on the keyboard and whether that is on the right.
_LEFT_OR_RIGHT = {
    (_SHIFT, 0x2A, False): VK_LSHIFT, (_SHIFT, 0x36, False): VK_RSHIFT,
    (_CTRL, 0x1D, False): VK_LCONTROL, (_CTRL, 0x1D, True): VK_RCONTROL,
    (_ALT, 0x38, False): VK_LMENU, (_ALT, 0x38, True): VK_RMENU,
    # AltGr is a left Ctrl and a right Alt in one, both at the place of the right Alt.
    (_CTRL, 0x38, True): VK_LCONTROL,
}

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
_user32.PeekMessageW.argtypes = [ctypes.POINTER(_wt.MSG), _wt.HWND, _wt.UINT, _wt.UINT, _wt.UINT]
_user32.GetRawInputData.argtypes = [_wt.LPARAM, _wt.UINT, _wt.LPVOID, ctypes.POINTER(_wt.UINT), _wt.UINT]


class Win32RawKeyboard:
    """Every key that Windows handed on, in order and with the time it told the keyboard hook.

    Windows waits 0.3 s for a hook's answer, or 1 s before Windows 11, and then goes on without it. The hook hears of
    that key too late or never, while raw input waits in the queue. A key that a hook kept to itself never gets here, nor
    does one that Windows itself did something with.
    """

    def listen(self) -> None:
        """On the thread that reads. In the whole process only the last one to call this gets any keys."""
        window = _user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, _HWND_MESSAGE, None, None, None)
        wanted = _RAWINPUTDEVICE(*_KEYBOARDS, _RIDEV_INPUTSINK, window)
        if not _user32.RegisterRawInputDevices(ctypes.byref(wanted), 1, ctypes.sizeof(wanted)):
            _logger.warning("No raw input, so a key can be missed while Skryb is held up: error %d", ctypes.get_last_error())

    def next_until(self, time: int) -> _wt.MSG | None:
        """The first that waits to be read, if it came no later than that. While this looks, the thread's hook can be asked again."""
        message = _wt.MSG()
        raw_input = ctypes.byref(message), None, WM_INPUT, WM_INPUT
        if _user32.PeekMessageW(*raw_input, _PM_NOREMOVE) and (time - message.time) % (1 << 32) < 1 << 31:
            return message if _user32.PeekMessageW(*raw_input, _PM_REMOVE) else None
        return None

    def read(self, message: _wt.MSG) -> Stroke | None:
        """By the hook's name for the key. None for one that Skryb pressed itself, and for one that could be either of two.

        A program can press a Shift, Ctrl or Alt without its place. And around a key of the number pad Windows lets go of
        Shift and presses it again, which raw input has the other way round.
        """
        raw, size, header = _RAWINPUT(), _wt.UINT(ctypes.sizeof(_RAWINPUT)), _RAWINPUT.MakeCode.offset
        _user32.GetRawInputData(message.lParam, _RID_INPUT, ctypes.byref(raw), ctypes.byref(size), header)
        vk = raw.VKey
        if vk in (_SHIFT, _CTRL, _ALT):
            vk = _LEFT_OR_RIGHT.get((vk, raw.MakeCode, bool(raw.Flags & _RIGHT)))
        if vk is None or raw.ExtraInformation == SKRYB_INPUT_TAG:
            return None
        return vk, not raw.Flags & _KEY_UP, message.time
