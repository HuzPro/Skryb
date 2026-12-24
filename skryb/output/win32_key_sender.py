import ctypes
import ctypes.wintypes as _wt

from skryb.core.exceptions import OutputError
from skryb.hotkeys.keys import MODIFIER_VKS, VK_LWIN, VK_RCONTROL, VK_RMENU, VK_RWIN
from skryb.output.paste_method import TYPE_CHUNK_UNITS, PasteMethod, utf16_chunks


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_last_error = ctypes.get_last_error

_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = _wt.HWND
_user32.RegisterWindowMessageW.argtypes = [_wt.LPCWSTR]
_user32.RegisterWindowMessageW.restype = _wt.UINT
_user32.PostMessageW.argtypes = [_wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM]
_user32.PostMessageW.restype = _wt.BOOL

_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_VK_BACK = 0x08
_VK_TAB = 0x09
_VK_RETURN = 0x0D
_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_INSERT = 0x2D
_VK_V = 0x56
# Reserved to mean "no key": apps ignore it, yet it still counts as a key
# pressed between a Win or Alt press and its release.
_VK_NONE = 0xFF

# Insert sits on the navigation block; without the extended flag an app
# reading the scan code sees numpad 0. A right-hand Ctrl or Alt sent without
# it is taken for the left one.
_EXTENDED_KEYS = frozenset({_VK_INSERT, VK_RCONTROL, VK_RMENU, VK_LWIN, VK_RWIN})

# The high bit of the key state: down right now.
_KEY_DOWN_FLAG = 0x8000

_ERROR_ACCESS_DENIED = 5

# Sent as characters these are not the keys: a terminal gets no new line and a form stays on its field.
# With Shift, because Enter alone sends the message in a chat.
_TYPED_WITH_KEYS = {ord("\n"): (_VK_SHIFT, _VK_RETURN), ord("\t"): (_VK_TAB,)}

_COMBINATIONS = {
    PasteMethod.CTRL_V: (_VK_CONTROL, _VK_V),
    PasteMethod.CTRL_SHIFT_V: (_VK_CONTROL, _VK_SHIFT, _VK_V),
    PasteMethod.SHIFT_INSERT: (_VK_SHIFT, _VK_INSERT),
}

# ``dwExtraInfo`` is an ULONG_PTR - it MUST be pointer-sized or SendInput
# silently injects nothing on 64-bit Windows. ``c_size_t`` matches a
# pointer's width on both 32- and 64-bit builds.
_ULONG_PTR = ctypes.c_size_t

# A low-level keyboard hook receives ``dwExtraInfo`` verbatim, so stamping
# it identifies our own injected keys exactly. The ``LLKHF_INJECTED`` flag
# would not: it is set for AutoHotkey, PowerToys and the on-screen keyboard
# too. Stays inside 32 bits so it is a valid ULONG_PTR on either build.
SKRYB_INPUT_TAG = 0x56325458


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", _wt.LONG),
        ("dy", _wt.LONG),
        ("mouseData", _wt.DWORD),
        ("dwFlags", _wt.DWORD),
        ("time", _wt.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KeybdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", _wt.WORD),
        ("wScan", _wt.WORD),
        ("dwFlags", _wt.DWORD),
        ("time", _wt.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", _wt.DWORD),
        ("wParamL", _wt.WORD),
        ("wParamH", _wt.WORD),
    ]


# The union must carry every member so ``sizeof(_Input)`` matches the real
# Win32 ``INPUT`` (sized to the largest, MOUSEINPUT). SendInput rejects the
# batch when the caller-supplied struct size is wrong.
class _InputUnion(ctypes.Union):
    _fields_ = [
        ("mi", _MouseInput),
        ("ki", _KeybdInput),
        ("hi", _HardwareInput),
    ]


class _Input(ctypes.Structure):
    _fields_ = [
        ("type", _wt.DWORD),
        ("union", _InputUnion),
    ]


_user32.SendInput.argtypes = [_wt.UINT, ctypes.POINTER(_Input), ctypes.c_int]
_user32.SendInput.restype = _wt.UINT


class Win32KeySender:

    def send_paste(self, method: PasteMethod, text: str) -> None:
        if method is PasteMethod.TYPE:
            _type_text(text)
        else:
            _send_combination(_COMBINATIONS[method])

    def send_backspaces(self, count: int) -> None:
        if count > 0:
            _send_backspaces(count)


def window_in_front_refuses_keys() -> bool:
    """Whether Windows drops every key Skryb sends to the window in front.

    It does when that program runs above Skryb, as one started with "Run as
    administrator" does, and ``SendInput`` reports success all the same. The
    same rule covers messages, and for those Windows does say so. The message
    used to ask is registered under Skryb's own name, so no program acts on it.
    """
    window = _user32.GetForegroundWindow()
    if not window:
        return False
    question = _user32.RegisterWindowMessageW("SkrybAsksIfKeysArrive")
    return not _user32.PostMessageW(window, question, 0, 0) and _last_error() == _ERROR_ACCESS_DENIED


def windows_tells_of_keys() -> bool:
    """Not at the lock screen, in Windows' own prompts or over a program that runs above Skryb. Skryb's hook hears of none there either."""
    ctypes.set_last_error(0)
    _user32.GetAsyncKeyState(_VK_NONE)
    return _last_error() != _ERROR_ACCESS_DENIED


def send_menu_mask() -> None:
    """Tap a key that does nothing, so releasing a held Win or Alt is not a
    lone tap that opens the Start menu or the focused app's menu bar."""
    _send(_menu_mask(), "menu mask")


def _menu_mask() -> list[_Input]:
    return [_key_event(_VK_NONE, key_up=False), _key_event(_VK_NONE, key_up=True)]


def _held_modifiers() -> list[int]:
    return [vk for vk in sorted(MODIFIER_VKS) if _user32.GetAsyncKeyState(vk) & _KEY_DOWN_FLAG]


def _send_bare(inputs: list[_Input], what: str) -> None:
    """Send *inputs* with every modifier up, whatever is still held down.

    A shortcut held too long, or a key Windows wrongly believes is down,
    would turn Ctrl+V into Ctrl+Alt+V, which most apps ignore. Everything
    goes out as one batch, so a held key repeating can't get in between.
    """
    held = _held_modifiers()
    let_go = [*_menu_mask(), *(_key_event(vk, key_up=True) for vk in held)] if held else []
    _send([*let_go, *inputs], what)


def _key_event(virtual_key: int, *, key_up: bool) -> _Input:
    flags = _KEYEVENTF_KEYUP if key_up else 0
    if virtual_key in _EXTENDED_KEYS:
        flags |= _KEYEVENTF_EXTENDEDKEY
    event = _Input()
    event.type = _INPUT_KEYBOARD
    event.union.ki = _KeybdInput(
        wVk=virtual_key,
        wScan=0,
        dwFlags=flags,
        time=0,
        dwExtraInfo=SKRYB_INPUT_TAG,
    )
    return event


def _typed(code_unit: int) -> list[_Input]:
    keys = _TYPED_WITH_KEYS.get(code_unit)
    if keys is not None:
        return _pressed_together(keys)
    return [_unicode_event(code_unit, key_up=False), _unicode_event(code_unit, key_up=True)]


def _unicode_event(code_unit: int, *, key_up: bool) -> _Input:
    event = _Input()
    event.type = _INPUT_KEYBOARD
    event.union.ki = _KeybdInput(
        wVk=0,
        wScan=code_unit,
        dwFlags=_KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if key_up else 0),
        time=0,
        dwExtraInfo=SKRYB_INPUT_TAG,
    )
    return event


def _pressed_together(virtual_keys: tuple[int, ...]) -> list[_Input]:
    presses = [_key_event(vk, key_up=False) for vk in virtual_keys]
    releases = [_key_event(vk, key_up=True) for vk in reversed(virtual_keys)]
    return [*presses, *releases]


def _send_combination(virtual_keys: tuple[int, ...]) -> None:
    _send_bare(_pressed_together(virtual_keys), "paste")


def _type_text(text: str) -> None:
    for chunk in utf16_chunks(text.replace("\r\n", "\n")):
        _send_bare([event for unit in chunk for event in _typed(unit)], "typed")


def _send_backspaces(count: int) -> None:
    remaining = count
    while remaining > 0:
        batch = min(remaining, TYPE_CHUNK_UNITS)
        _send_bare(
            [
                event
                for _ in range(batch)
                for event in (
                    _key_event(_VK_BACK, key_up=False),
                    _key_event(_VK_BACK, key_up=True),
                )
            ],
            "backspace",
        )
        remaining -= batch


def _send(inputs: list[_Input], what: str) -> None:
    """Send all of *inputs*, going on from where Windows stopped if it takes only some.

    Giving up half-way would leave Ctrl down and turn whatever is typed next into shortcuts.
    """
    sent = 0
    while sent < len(inputs):
        events = (_Input * (len(inputs) - sent))(*inputs[sent:])
        accepted = _user32.SendInput(len(events), events, ctypes.sizeof(_Input))
        if not accepted:
            raise OutputError(
                f"SendInput injected {sent} of {len(inputs)} {what} key events"
            )
        sent += accepted
