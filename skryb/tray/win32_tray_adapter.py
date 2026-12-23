from __future__ import annotations

import ctypes
import ctypes.wintypes as _wt
import functools
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from skryb.core.events import SessionChange
from skryb.core.state_machine import AppState
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.tray.duration_format import format_duration
from skryb.tray.win32_icons import FRAME_MS, create_bgra_frames, create_icon_frames

if TYPE_CHECKING:
    import tkinter

_logger = logging.getLogger(__name__)

_user32 = ctypes.windll.user32
_dwmapi = ctypes.windll.dwmapi
_gdi32 = ctypes.windll.gdi32
_shell32 = ctypes.windll.shell32
_kernel32 = ctypes.windll.kernel32
_wtsapi32 = ctypes.windll.wtsapi32

_TITLE_PREFIX = "Skryb - "
_ELAPSED_REFRESH_INTERVAL_MS = 1000
_ICON_SIZE = 32

# Shell_NotifyIcon messages / flags.
_NIM_ADD = 0x0
_NIM_MODIFY = 0x1
_NIM_DELETE = 0x2
_NIF_MESSAGE = 0x1
_NIF_ICON = 0x2
_NIF_TIP = 0x4
_NIF_INFO = 0x10
_NIIF_INFO = 0x1

# Window / menu plumbing.
_WM_APP_TRAY = 0x0400 + 1  # WM_APP + 1: our tray callback message
_WM_RBUTTONUP = 0x0205
_WM_CONTEXTMENU = 0x007B
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_LBUTTONDBLCLK = 0x0203
_WM_DEVICECHANGE = 0x0219
_DBT_DEVNODES_CHANGED = 0x0007
_WM_POWERBROADCAST = 0x0218
_WM_WTSSESSION_CHANGE = 0x02B1
_SESSION_CHANGES = {
    (_WM_WTSSESSION_CHANGE, 0x7): SessionChange.LOCKED,
    (_WM_WTSSESSION_CHANGE, 0x8): SessionChange.UNLOCKED,
    (_WM_POWERBROADCAST, 0x4): SessionChange.ASLEEP,
    # At every wake, before Windows knows whether somebody is there.
    (_WM_POWERBROADCAST, 0x12): SessionChange.AWAKE,
}
_NOTIFY_FOR_THIS_SESSION = 0
_DEVICE_NOTIFY_WINDOW_HANDLE = 0
_WS_EX_TOOLWINDOW = 0x80
_MF_STRING = 0x0
_MF_SEPARATOR = 0x800
_MF_GRAYED = 0x1
_MF_CHECKED = 0x8
_MF_POPUP = 0x10
_TPM_RIGHTBUTTON = 0x2
_TPM_RETURNCMD = 0x100

_ID_STATE = 1
_ID_SETTINGS = 2
_ID_QUIT = 3
_ID_HISTORY = 4
_ID_PASTE_LAST = 5
_ID_COPY_LAST = 6
_ID_UPDATE = 7
_ID_MEETING = 8
_ID_MEETINGS = 9
_MEETING_NOTE = "  ·  Recording a meeting"

# The tray menu takes the focus; paste-last hands it back first.
_FOCUS_RESTORE_SECONDS = 0.3
_FOCUS_POLL_SECONDS = 0.01
_GW_HWNDNEXT = 2
_GW_OWNER = 4
_GWL_EXSTYLE = -20
_DWMWA_CLOAKED = 14
_CLASS_NAME_CHARS = 256
_MAX_WINDOWS_TO_SCAN = 1000
# A click in the notification area activates the taskbar itself, so the
# app the user was in is the first real window below it.
_TASKBAR_CLASSES = frozenset({
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "NotifyIconOverflowWindow",
    "TopLevelWindowForOverflowXamlIsland",
})
# The microphones, languages and models on offer take one id each from here up.
_ID_FIRST_CHOICE = 100
_SYSTEM_DEFAULT_LABEL = "Windows default"

# Returns the microphones to offer as (name, label) and the chosen name
# ("" = the Windows default).
MicrophoneLister = Callable[[], tuple[Sequence[tuple[str, str]], str]]


@dataclass(frozen=True)
class ChoiceMenu:
    """A submenu to pick one of several things in, with a tick at the one in use.

    ``offered`` gives them as (value, label), and the value in use. It is asked each time the
    menu opens, and with fewer than two there is nothing to pick, so the submenu stays out.
    """

    title: str
    offered: Callable[[], tuple[Sequence[tuple[str, str]], str]]
    choose: Callable[[str], None]


_LRESULT = ctypes.c_ssize_t
_WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, _wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM)

_user32.RegisterWindowMessageW.argtypes = [_wt.LPCWSTR]
_user32.RegisterWindowMessageW.restype = _wt.UINT
# Broadcast by the shell after Explorer restarts, once per surviving app.
_WM_TASKBAR_CREATED = _user32.RegisterWindowMessageW("TaskbarCreated")


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", _wt.DWORD),
        ("biWidth", _wt.LONG),
        ("biHeight", _wt.LONG),
        ("biPlanes", _wt.WORD),
        ("biBitCount", _wt.WORD),
        ("biCompression", _wt.DWORD),
        ("biSizeImage", _wt.DWORD),
        ("biXPelsPerMeter", _wt.LONG),
        ("biYPelsPerMeter", _wt.LONG),
        ("biClrUsed", _wt.DWORD),
        ("biClrImportant", _wt.DWORD),
    ]


class _ICONINFO(ctypes.Structure):
    _fields_ = [
        ("fIcon", _wt.BOOL),
        ("xHotspot", _wt.DWORD),
        ("yHotspot", _wt.DWORD),
        ("hbmMask", _wt.HBITMAP),
        ("hbmColor", _wt.HBITMAP),
    ]


class _NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", _wt.DWORD),
        ("hWnd", _wt.HWND),
        ("uID", _wt.UINT),
        ("uFlags", _wt.UINT),
        ("uCallbackMessage", _wt.UINT),
        ("hIcon", _wt.HICON),
        ("szTip", _wt.WCHAR * 128),
        ("dwState", _wt.DWORD),
        ("dwStateMask", _wt.DWORD),
        ("szInfo", _wt.WCHAR * 256),
        ("uVersion", _wt.UINT),
        ("szInfoTitle", _wt.WCHAR * 64),
        ("dwInfoFlags", _wt.DWORD),
        ("guidItem", _wt.BYTE * 16),
        ("hBalloonIcon", _wt.HICON),
    ]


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


_user32.CreateIconIndirect.argtypes = [ctypes.POINTER(_ICONINFO)]
_user32.CreateIconIndirect.restype = _wt.HICON
_user32.DestroyIcon.argtypes = [_wt.HICON]
_user32.DestroyIcon.restype = _wt.BOOL
_user32.GetDC.argtypes = [_wt.HWND]
_user32.GetDC.restype = _wt.HDC
_user32.ReleaseDC.argtypes = [_wt.HWND, _wt.HDC]
_user32.ReleaseDC.restype = ctypes.c_int
_gdi32.CreateDIBSection.argtypes = [
    _wt.HDC, ctypes.c_void_p, _wt.UINT,
    ctypes.POINTER(ctypes.c_void_p), _wt.HANDLE, _wt.DWORD,
]
_gdi32.CreateDIBSection.restype = _wt.HBITMAP
_gdi32.CreateBitmap.argtypes = [
    ctypes.c_int, ctypes.c_int, _wt.UINT, _wt.UINT, ctypes.c_void_p,
]
_gdi32.CreateBitmap.restype = _wt.HBITMAP
_gdi32.DeleteObject.argtypes = [_wt.HGDIOBJ]
_gdi32.DeleteObject.restype = _wt.BOOL

# Pointer-returning / pointer-taking calls MUST declare argtypes/restype or
# ctypes defaults to 32-bit ints and truncates handles on 64-bit Windows.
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
_user32.CreatePopupMenu.argtypes = []
_user32.CreatePopupMenu.restype = _wt.HMENU
_user32.AppendMenuW.argtypes = [_wt.HMENU, _wt.UINT, ctypes.c_size_t, _wt.LPCWSTR]
_user32.AppendMenuW.restype = _wt.BOOL
_user32.DestroyMenu.argtypes = [_wt.HMENU]
_user32.DestroyMenu.restype = _wt.BOOL
_user32.TrackPopupMenu.argtypes = [
    _wt.HMENU, _wt.UINT, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, _wt.HWND, ctypes.c_void_p,
]
_user32.TrackPopupMenu.restype = _wt.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(_wt.POINT)]
_user32.GetCursorPos.restype = _wt.BOOL
_user32.SetForegroundWindow.argtypes = [_wt.HWND]
_user32.SetForegroundWindow.restype = _wt.BOOL
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = _wt.HWND
_user32.GetClassNameW.argtypes = [_wt.HWND, _wt.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.GetTopWindow.argtypes = [_wt.HWND]
_user32.GetTopWindow.restype = _wt.HWND
_user32.GetWindow.argtypes = [_wt.HWND, _wt.UINT]
_user32.GetWindow.restype = _wt.HWND
_user32.IsWindowVisible.argtypes = [_wt.HWND]
_user32.IsWindowVisible.restype = _wt.BOOL
_user32.IsIconic.argtypes = [_wt.HWND]
_user32.IsIconic.restype = _wt.BOOL
_user32.GetWindowLongW.argtypes = [_wt.HWND, ctypes.c_int]
_user32.GetWindowLongW.restype = _wt.LONG
_dwmapi.DwmGetWindowAttribute.argtypes = [
    _wt.HWND, _wt.DWORD, ctypes.c_void_p, _wt.DWORD,
]
_dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
_shell32.Shell_NotifyIconW.argtypes = [
    _wt.DWORD, ctypes.POINTER(_NOTIFYICONDATAW),
]
_shell32.Shell_NotifyIconW.restype = _wt.BOOL
_wtsapi32.WTSRegisterSessionNotification.argtypes = [_wt.HWND, _wt.DWORD]
_wtsapi32.WTSRegisterSessionNotification.restype = _wt.BOOL
_user32.RegisterSuspendResumeNotification.argtypes = [_wt.HANDLE, _wt.DWORD]
_user32.RegisterSuspendResumeNotification.restype = _wt.HANDLE


def _run_in_background(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="paste-last-focus", daemon=True).start()


def _class_name(hwnd: int) -> str:
    buffer = ctypes.create_unicode_buffer(_CLASS_NAME_CHARS)
    _user32.GetClassNameW(hwnd, buffer, _CLASS_NAME_CHARS)
    return buffer.value


def _is_cloaked(hwnd: int) -> bool:
    """Hidden by the compositor: a suspended store app, another desktop."""
    cloaked = _wt.DWORD(0)
    result = _dwmapi.DwmGetWindowAttribute(
        hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked),
    )
    return result == 0 and bool(cloaked.value)


def _is_app_window(hwnd: int) -> bool:
    """A window Alt+Tab would offer: shown, not minimised, unowned, no tool window."""
    if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
        return False
    if _user32.GetWindow(hwnd, _GW_OWNER):
        return False
    if _user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW:
        return False
    return _class_name(hwnd) not in _TASKBAR_CLASSES and not _is_cloaked(hwnd)


def _window_to_return_to(previous: int) -> int:
    """The window the user was in before the tray menu opened, or 0."""
    if previous and _class_name(previous) not in _TASKBAR_CLASSES:
        return previous
    hwnd = _user32.GetTopWindow(None)
    for _ in range(_MAX_WINDOWS_TO_SCAN):
        if not hwnd:
            return 0
        if _is_app_window(hwnd):
            return int(hwnd)
        hwnd = _user32.GetWindow(hwnd, _GW_HWNDNEXT)
    return 0


def _wait_for_foreground(hwnd: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while int(_user32.GetForegroundWindow() or 0) != hwnd:
        if time.monotonic() >= deadline:
            return False
        time.sleep(_FOCUS_POLL_SECONDS)
    return True


def _paste_when_in_front(target: int, paste: Callable[[], None]) -> None:
    if not target or not _wait_for_foreground(target, _FOCUS_RESTORE_SECONDS):
        _logger.info("Could not hand the focus back before paste-last.")
    paste()


def create_hicons(state: AppState, size: int = _ICON_SIZE, meeting: bool = False) -> list[int]:
    """Render the state's tray frames and convert each to a Win32 ``HICON``.

    The caller owns the returned handles and must ``DestroyIcon`` them.
    """
    return [bgra_to_hicon(size, size, frame) for frame in create_bgra_frames(state, size, meeting)]


def image_to_hicon(image: object) -> int:
    width, height = image.size
    return bgra_to_hicon(width, height, image.tobytes("raw", "BGRA"))


def bgra_to_hicon(width: int, height: int, bgra: bytes) -> int:
    header = _BITMAPINFOHEADER()
    header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    header.biWidth = width
    header.biHeight = -height  # negative: top-down rows, matching PIL
    header.biPlanes = 1
    header.biBitCount = 32
    header.biCompression = 0  # BI_RGB

    bits = ctypes.c_void_p()
    hdc = _user32.GetDC(None)
    try:
        hbm_color = _gdi32.CreateDIBSection(
            hdc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0,
        )
    finally:
        _user32.ReleaseDC(None, hdc)
    if not hbm_color:
        raise OSError("CreateDIBSection failed building the tray icon.")
    ctypes.memmove(bits, bgra, len(bgra))

    hbm_mask = _gdi32.CreateBitmap(width, height, 1, 1, None)
    info = _ICONINFO()
    info.fIcon = True
    info.hbmMask = hbm_mask
    info.hbmColor = hbm_color
    hicon = _user32.CreateIconIndirect(ctypes.byref(info))

    _gdi32.DeleteObject(hbm_color)
    _gdi32.DeleteObject(hbm_mask)
    if not hicon:
        raise OSError("CreateIconIndirect failed building the tray icon.")
    return hicon


class TrayBackend(Protocol):
    """Native operations the adapter drives; mocked in tests."""

    def set_icon(self, hicon: int) -> None: ...
    def set_tooltip(self, text: str) -> None: ...
    def notify(self, title: str, message: str) -> None: ...
    def show(self) -> None: ...
    def hide(self) -> None: ...
    def destroy(self) -> None: ...


class Win32TrayBackend:
    """Native ``Shell_NotifyIconW`` tray icon on a hidden top-level window.

    Created on the main thread so Tk's ``mainloop`` pumps its window
    messages. The window is deliberately unowned rather than message-only:
    ``HWND_MESSAGE`` windows are excluded from broadcasts, and the
    ``TaskbarCreated`` broadcast is the only notice we get that Explorer
    restarted and dropped our icon. NOT unit-tested end-to-end (it needs a
    live shell); the :class:`Win32TrayAdapter` orchestration is tested with
    a fake backend.

    The window procedure runs inside Tk's event loop, where any Tk call
    leaves ``_tkinter`` without the thread state its next Python callback
    needs, and that callback aborts the process. So every app callback is
    handed to the GUI dispatcher and runs on its next drain. The menu
    itself stays here: its modal loop runs Tcl timers, which need the state
    the event loop left in place.
    """

    _failure_logged = False
    _second_click = False
    _on_session_change: Callable[[SessionChange], None] | None = None
    # No update item until the release updater offers one.
    _update_offer: Callable[[], str] | None = None
    _on_update_clicked: Callable[[], None] | None = None
    # No meeting items unless the app records meetings.
    _meeting_recording: Callable[[], bool] | None = None
    _on_meeting_clicked: Callable[[], None] | None = None
    _on_meetings_clicked: Callable[[], None] | None = None
    _choice_menus: Sequence[ChoiceMenu] = ()

    def __init__(
        self,
        get_state_label: Callable[[], str],
        on_settings_clicked: Callable[[], None] | None,
        on_quit_clicked: Callable[[], None],
        on_history_clicked: Callable[[], None] | None = None,
        list_microphones: MicrophoneLister | None = None,
        on_microphone_chosen: Callable[[str], None] | None = None,
        on_devices_changed: Callable[[], None] | None = None,
        on_paste_last_clicked: Callable[[], None] | None = None,
        on_copy_last_clicked: Callable[[], None] | None = None,
        *,
        dispatcher: GuiThreadDispatcher,
        on_session_change: Callable[[SessionChange], None] | None = None,
        update_offer: Callable[[], str] | None = None,
        on_update_clicked: Callable[[], None] | None = None,
        meeting_recording: Callable[[], bool] | None = None,
        on_meeting_clicked: Callable[[], None] | None = None,
        on_meetings_clicked: Callable[[], None] | None = None,
        choice_menus: Sequence[ChoiceMenu] = (),
    ) -> None:
        self._dispatcher = dispatcher
        self._on_session_change = on_session_change
        self._update_offer = update_offer
        self._on_update_clicked = on_update_clicked
        self._meeting_recording = meeting_recording
        self._on_meeting_clicked = on_meeting_clicked
        self._on_meetings_clicked = on_meetings_clicked
        self._choice_menus = choice_menus
        self._get_state_label = get_state_label
        self._on_settings_clicked = on_settings_clicked
        self._on_quit_clicked = on_quit_clicked
        self._on_history_clicked = on_history_clicked
        self._on_paste_last_clicked = on_paste_last_clicked
        self._on_copy_last_clicked = on_copy_last_clicked
        self._list_microphones = list_microphones
        self._on_microphone_chosen = on_microphone_chosen
        self._on_devices_changed = on_devices_changed
        self._choices: list[Callable[[], None]] = []
        self._added = False
        self._wndproc = _WNDPROC(self._window_proc)  # pinned: GC would crash us
        self._hwnd = self._create_tray_window()
        self._ask_for_session_changes()
        self._nid = self._build_nid()

    def _create_tray_window(self) -> int:
        wndclass = _WNDCLASSW()
        wndclass.lpfnWndProc = self._wndproc
        wndclass.hInstance = _kernel32.GetModuleHandleW(None)
        wndclass.lpszClassName = "SkrybTray"
        self._class_atom = _user32.RegisterClassW(ctypes.byref(wndclass))
        hwnd = _user32.CreateWindowExW(
            _WS_EX_TOOLWINDOW, wndclass.lpszClassName, "Skryb", 0,
            0, 0, 0, 0, None, None, wndclass.hInstance, None,
        )
        if not hwnd:
            raise OSError("CreateWindowExW failed for the tray window.")
        return hwnd

    def _ask_for_session_changes(self) -> None:
        if not _wtsapi32.WTSRegisterSessionNotification(self._hwnd, _NOTIFY_FOR_THIS_SESSION):
            _logger.warning("Windows won't tell Skryb when the PC is locked.")
        # Every window hears of an ordinary sleep; a PC with Modern Standby only tells those that ask.
        if not _user32.RegisterSuspendResumeNotification(self._hwnd, _DEVICE_NOTIFY_WINDOW_HANDLE):
            _logger.warning("Windows won't tell Skryb when the PC sleeps.")

    def _build_nid(self) -> _NOTIFYICONDATAW:
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = self._hwnd
        nid.uID = 1
        nid.uCallbackMessage = _WM_APP_TRAY
        return nid

    def set_icon(self, hicon: int) -> None:
        self._nid.hIcon = hicon
        if self._added:
            self._modify(_NIF_ICON)

    def set_tooltip(self, text: str) -> None:
        self._nid.szTip = text[:127]
        if self._added:
            self._modify(_NIF_TIP)

    def notify(self, title: str, message: str) -> None:
        if not self._added:
            return
        self._nid.szInfoTitle = title[:63]
        self._nid.szInfo = message[:255]
        self._nid.dwInfoFlags = _NIIF_INFO
        self._modify(_NIF_INFO)

    def show(self) -> None:
        if self._added:
            return
        self._nid.uFlags = _NIF_MESSAGE | _NIF_ICON | _NIF_TIP
        _shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(self._nid))
        self._added = True

    def hide(self) -> None:
        if not self._added:
            return
        _shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(self._nid))
        self._added = False

    def destroy(self) -> None:
        self.hide()
        if self._hwnd:
            _user32.DestroyWindow(self._hwnd)
            self._hwnd = 0

    def _modify(self, flags: int) -> None:
        self._nid.uFlags = flags
        _shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(self._nid))

    def _window_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        try:
            if self._handled(msg, wparam, lparam):
                return 0
        except Exception:
            self._log_first_failure()
        return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _handled(self, msg: int, wparam: int, lparam: int) -> bool:
        if msg == _WM_APP_TRAY:
            self._handle_tray_event(lparam & 0xFFFF)
            return True
        if msg == _WM_TASKBAR_CREATED:
            self._readd_after_explorer_restart()
            return True
        # Windows sends this to every top-level window when any device is
        # plugged in or out; this window is top-level for broadcasts anyway.
        if (
            msg == _WM_DEVICECHANGE
            and wparam == _DBT_DEVNODES_CHANGED
            and self._on_devices_changed is not None
        ):
            self._dispatcher.dispatch(self._on_devices_changed)
        change = _SESSION_CHANGES.get((msg, wparam))
        if change is not None and self._on_session_change is not None:
            _logger.info("The PC is %s.", change.value)
            self._dispatcher.dispatch(functools.partial(self._on_session_change, change))
        return False

    def _log_first_failure(self) -> None:
        if self._failure_logged:
            return
        self._failure_logged = True
        _logger.exception("The tray window failed on a message; passing messages on.")

    def _readd_after_explorer_restart(self) -> None:
        if not self._added:
            return
        self._added = False
        self.show()

    def _handle_tray_event(self, mouse_message: int) -> None:
        if mouse_message in (_WM_RBUTTONUP, _WM_CONTEXTMENU):
            self._show_context_menu()
        elif mouse_message in (_WM_LBUTTONDOWN, _WM_LBUTTONDBLCLK):
            self._second_click = mouse_message == _WM_LBUTTONDBLCLK
        elif mouse_message == _WM_LBUTTONUP:
            self._handle_click()

    def _handle_click(self) -> None:
        """Open Skryb, at once; a double click lets go twice, and its second time does nothing."""
        second, self._second_click = self._second_click, False
        if self._on_settings_clicked is not None and not second:
            self._dispatcher.dispatch(self._on_settings_clicked)

    def _show_context_menu(self) -> None:
        menu = _user32.CreatePopupMenu()
        _user32.AppendMenuW(
            menu, _MF_STRING | _MF_GRAYED, _ID_STATE, self._get_state_label(),
        )
        _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
        update = self._update_offer() if self._update_offer is not None else ""
        if update and self._on_update_clicked is not None:
            _user32.AppendMenuW(menu, _MF_STRING, _ID_UPDATE, f"Restart and update to {update}")
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
        self._append_meeting_items(menu)
        if self._on_paste_last_clicked is not None:
            _user32.AppendMenuW(
                menu, _MF_STRING, _ID_PASTE_LAST, "Paste the last dictation again",
            )
        if self._on_copy_last_clicked is not None:
            _user32.AppendMenuW(
                menu, _MF_STRING, _ID_COPY_LAST, "Copy the last dictation",
            )
        if self._on_history_clicked is not None:
            _user32.AppendMenuW(menu, _MF_STRING, _ID_HISTORY, "History")
        self._choices = []
        self._append_microphone_menu(menu)
        self._append_choice_menus(menu)
        if self._on_settings_clicked is not None:
            _user32.AppendMenuW(menu, _MF_STRING, _ID_SETTINGS, "Settings")
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
        _user32.AppendMenuW(menu, _MF_STRING, _ID_QUIT, "Quit")

        point = _wt.POINT()
        _user32.GetCursorPos(ctypes.byref(point))
        previous = int(_user32.GetForegroundWindow() or 0)
        _user32.SetForegroundWindow(self._hwnd)
        command = _user32.TrackPopupMenu(
            menu, _TPM_RIGHTBUTTON | _TPM_RETURNCMD,
            point.x, point.y, 0, self._hwnd, None,
        )
        _user32.DestroyMenu(menu)
        self._dispatch_menu_command(command, previous)

    def _append_meeting_items(self, menu: int) -> None:
        if self._on_meeting_clicked is None:
            return
        recording = self._meeting_recording is not None and self._meeting_recording()
        _user32.AppendMenuW(
            menu, _MF_STRING, _ID_MEETING,
            "Stop recording the meeting" if recording else "Start meeting",
        )
        if self._on_meetings_clicked is not None:
            _user32.AppendMenuW(menu, _MF_STRING, _ID_MEETINGS, "Meetings")
        _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)

    def _append_microphone_menu(self, menu: int) -> None:
        if self._list_microphones is None or self._on_microphone_chosen is None:
            return
        try:
            connected, chosen = self._list_microphones()
        except Exception:  # a broken device list must not lose the menu
            _logger.exception("Listing microphones failed.")
            return
        entries = [("", _SYSTEM_DEFAULT_LABEL), *connected]
        # A chosen microphone that is unplugged stays listed, so the menu
        # still shows what the user picked.
        if chosen and chosen not in dict(connected):
            entries.append((chosen, f"{chosen} (not connected)"))
        self._append_choices(menu, "Microphone", entries, chosen, self._on_microphone_chosen)

    def _append_choice_menus(self, menu: int) -> None:
        for choice in self._choice_menus:
            try:
                entries, chosen = choice.offered()
            except Exception:  # one broken list must not lose the menu
                _logger.exception("Listing the choices for %s failed.", choice.title)
                continue
            if len(entries) > 1:
                self._append_choices(menu, choice.title, entries, chosen, choice.choose)

    def _append_choices(
        self, menu: int, title: str, entries: Sequence[tuple[str, str]], chosen: str, choose: Callable[[str], None],
    ) -> None:
        submenu = _user32.CreatePopupMenu()
        for value, label in entries:
            flags = _MF_STRING | (_MF_CHECKED if value == chosen else 0)
            _user32.AppendMenuW(submenu, flags, _ID_FIRST_CHOICE + len(self._choices), label)
            self._choices.append(functools.partial(choose, value))
        _user32.AppendMenuW(menu, _MF_POPUP, submenu, title)

    def _dispatch_menu_command(self, command: int, previous: int = 0) -> None:
        if command == _ID_PASTE_LAST and self._on_paste_last_clicked is not None:
            self._paste_last_into(previous, self._on_paste_last_clicked)
            return
        action = self._menu_action(command)
        if action is not None:
            self._dispatcher.dispatch(action)

    def _menu_action(self, command: int) -> Callable[[], None] | None:
        offset = command - _ID_FIRST_CHOICE
        if 0 <= offset < len(self._choices):
            return self._choices[offset]
        return {
            _ID_SETTINGS: self._on_settings_clicked,
            _ID_HISTORY: self._on_history_clicked,
            _ID_COPY_LAST: self._on_copy_last_clicked,
            _ID_UPDATE: self._on_update_clicked,
            _ID_MEETING: self._on_meeting_clicked,
            _ID_MEETINGS: self._on_meetings_clicked,
            _ID_QUIT: self._on_quit_clicked,
        }.get(command)

    @staticmethod
    def _paste_last_into(previous: int, paste: Callable[[], None]) -> None:
        """Give the focus back to the app the user was in, then paste there.

        The wait for the switch runs off the GUI thread. When the focus does
        not come back in time, paste-last runs anyway; with no text field in
        front it leaves the text on the clipboard and shows the notice.
        """
        target = _window_to_return_to(previous)
        if target:
            _user32.SetForegroundWindow(target)
        _run_in_background(lambda: _paste_when_in_front(target, paste))


class Win32TrayAdapter:
    """``Shell_NotifyIcon``-backed :class:`skryb.tray.app.TrayIcon`.

    Public mutators are called from worker threads (state transitions are
    published synchronously by the transcription worker), but every Win32
    call must run on the GUI thread. Each mutator marshals through the
    injected :class:`GuiThreadDispatcher` before touching the native
    backend, mirroring what Qt's queued signals did invisibly.
    """

    def __init__(
        self,
        *,
        initial_state: AppState,
        initial_label: str,
        get_state_label: Callable[[], str],
        on_settings_clicked: Callable[[], None] | None,
        on_quit_clicked: Callable[[], None],
        root: tkinter.Misc,
        dispatcher: GuiThreadDispatcher,
        backend: TrayBackend | None = None,
        on_history_clicked: Callable[[], None] | None = None,
        list_microphones: MicrophoneLister | None = None,
        on_microphone_chosen: Callable[[str], None] | None = None,
        on_devices_changed: Callable[[], None] | None = None,
        on_session_change: Callable[[SessionChange], None] | None = None,
        on_paste_last_clicked: Callable[[], None] | None = None,
        on_copy_last_clicked: Callable[[], None] | None = None,
        update_offer: Callable[[], str] | None = None,
        on_update_clicked: Callable[[], None] | None = None,
        meeting_recording: Callable[[], bool] | None = None,
        on_meeting_clicked: Callable[[], None] | None = None,
        on_meetings_clicked: Callable[[], None] | None = None,
        choice_menus: Sequence[ChoiceMenu] = (),
    ) -> None:
        self._root = root
        self._dispatcher = dispatcher
        self._get_state_label = get_state_label
        self._visible = False
        self._state = initial_state
        self._meeting = False
        self._title = _TITLE_PREFIX + initial_label
        self._hicons: list[int] = []
        self._frame = 0
        self._frame_after_id: str | None = None
        self._elapsed_provider: Callable[[], float] | None = None
        self._elapsed_after_id: str | None = None
        self._backend: TrayBackend = backend or Win32TrayBackend(
            get_state_label, on_settings_clicked, on_quit_clicked,
            on_history_clicked, list_microphones, on_microphone_chosen,
            on_devices_changed,
            on_paste_last_clicked, on_copy_last_clicked,
            dispatcher=dispatcher,
            on_session_change=on_session_change,
            update_offer=update_offer,
            on_update_clicked=on_update_clicked,
            meeting_recording=meeting_recording,
            on_meeting_clicked=on_meeting_clicked,
            on_meetings_clicked=on_meetings_clicked,
            choice_menus=choice_menus,
        )
        self._apply_icon(initial_state)
        self._backend.set_tooltip(self._title)

    # ------------------------------------------------------------------
    # TrayIcon Protocol
    # ------------------------------------------------------------------

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = value
        if value:
            self._backend.show()
        else:
            self._backend.hide()

    def update_state(self, state: AppState, label: str) -> None:
        self._dispatcher.dispatch(lambda: self._apply_state_update(state, label))

    def set_elapsed_provider(
        self, provider: Callable[[], float] | None,
    ) -> None:
        self._dispatcher.dispatch(lambda: self._apply_elapsed_provider(provider))

    def notify(self, title: str, message: str) -> None:
        self._dispatcher.dispatch(lambda: self._backend.notify(title, message))

    def set_meeting_recording(self, recording: bool) -> None:
        self._dispatcher.dispatch(lambda: self._apply_meeting(recording))

    def run(self, setup: Callable[["Win32TrayAdapter"], None]) -> None:
        setup(self)
        self._root.mainloop()

    def stop(self) -> None:
        self._stop_animation()
        self._backend.destroy()
        self._destroy_icons()
        self._root.quit()

    def current_title(self) -> str:
        return self._title

    # ------------------------------------------------------------------
    # GUI-thread appliers
    # ------------------------------------------------------------------

    def _apply_state_update(self, state: AppState, label: str) -> None:
        self._apply_icon(state)
        self._title = _TITLE_PREFIX + label
        self._backend.set_tooltip(self._shown_title())

    def _apply_meeting(self, recording: bool) -> None:
        self._meeting = recording
        self._apply_icon(self._state)
        if self._elapsed_provider is None:
            self._backend.set_tooltip(self._shown_title())

    def _shown_title(self) -> str:
        return self._title + _MEETING_NOTE if self._meeting else self._title

    def _apply_icon(self, state: AppState) -> None:
        self._stop_animation()
        self._state = state
        new_hicons = create_hicons(state, meeting=self._meeting)
        self._backend.set_icon(new_hicons[0])
        self._destroy_icons()
        self._hicons = new_hicons
        self._frame = 0
        if len(new_hicons) > 1:
            self._frame_after_id = self._root.after(FRAME_MS, self._next_frame)

    def _next_frame(self) -> None:
        self._frame = (self._frame + 1) % len(self._hicons)
        self._backend.set_icon(self._hicons[self._frame])
        self._frame_after_id = self._root.after(FRAME_MS, self._next_frame)

    def _stop_animation(self) -> None:
        if self._frame_after_id is not None:
            self._root.after_cancel(self._frame_after_id)
            self._frame_after_id = None

    def _destroy_icons(self) -> None:
        for hicon in self._hicons:
            _user32.DestroyIcon(hicon)
        self._hicons = []

    def _apply_elapsed_provider(
        self, provider: Callable[[], float] | None,
    ) -> None:
        self._stop_elapsed_timer()
        self._elapsed_provider = provider
        if provider is None:
            self._backend.set_tooltip(self._shown_title())
            return
        self._refresh_elapsed_tooltip()
        self._elapsed_after_id = self._root.after(
            _ELAPSED_REFRESH_INTERVAL_MS, self._tick_elapsed,
        )

    def _tick_elapsed(self) -> None:
        self._refresh_elapsed_tooltip()
        if self._elapsed_provider is not None:
            self._elapsed_after_id = self._root.after(
                _ELAPSED_REFRESH_INTERVAL_MS, self._tick_elapsed,
            )

    def _stop_elapsed_timer(self) -> None:
        if self._elapsed_after_id is not None:
            self._root.after_cancel(self._elapsed_after_id)
            self._elapsed_after_id = None

    def _refresh_elapsed_tooltip(self) -> None:
        if self._elapsed_provider is None:
            return
        elapsed = self._elapsed_provider()
        self._backend.set_tooltip(
            f"{_TITLE_PREFIX}Recording {format_duration(elapsed)}"
        )


def build_win32_tray_adapter(
    *,
    initial_state: AppState,
    get_state_label: Callable[[], str],
    on_settings_clicked: Callable[[], None] | None,
    on_quit_clicked: Callable[[], None],
    root: tkinter.Misc,
    dispatcher: GuiThreadDispatcher,
    on_history_clicked: Callable[[], None] | None = None,
    list_microphones: MicrophoneLister | None = None,
    on_microphone_chosen: Callable[[str], None] | None = None,
    on_devices_changed: Callable[[], None] | None = None,
    on_session_change: Callable[[SessionChange], None] | None = None,
    on_paste_last_clicked: Callable[[], None] | None = None,
    on_copy_last_clicked: Callable[[], None] | None = None,
    update_offer: Callable[[], str] | None = None,
    on_update_clicked: Callable[[], None] | None = None,
    meeting_recording: Callable[[], bool] | None = None,
    on_meeting_clicked: Callable[[], None] | None = None,
    on_meetings_clicked: Callable[[], None] | None = None,
    choice_menus: Sequence[ChoiceMenu] = (),
) -> Win32TrayAdapter:
    """Factory matching :data:`skryb.tray.app.TrayIconFactory`.

    ``root`` and ``dispatcher`` are bound in bootstrap via
    ``functools.partial`` so the call site matches the factory signature
    the app expects.
    """
    return Win32TrayAdapter(
        initial_state=initial_state,
        initial_label=get_state_label(),
        get_state_label=get_state_label,
        on_settings_clicked=on_settings_clicked,
        on_quit_clicked=on_quit_clicked,
        root=root,
        dispatcher=dispatcher,
        on_history_clicked=on_history_clicked,
        list_microphones=list_microphones,
        on_microphone_chosen=on_microphone_chosen,
        on_devices_changed=on_devices_changed,
        on_session_change=on_session_change,
        on_paste_last_clicked=on_paste_last_clicked,
        on_copy_last_clicked=on_copy_last_clicked,
        update_offer=update_offer,
        on_update_clicked=on_update_clicked,
        meeting_recording=meeting_recording,
        on_meeting_clicked=on_meeting_clicked,
        on_meetings_clicked=on_meetings_clicked,
        choice_menus=choice_menus,
    )
