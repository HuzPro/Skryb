from __future__ import annotations

import contextlib
import ctypes
import ctypes.wintypes as wintypes
import functools
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import tkinter
    import numpy
    from PIL import Image

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DomainEvent,
    MicrophoneAudioResumedEvent,
    MicrophoneSilentEvent,
    RecordingCapWarningEvent,
    RecordingPausedEvent,
    RecordingResumedEvent,
    RecordingStoppingEvent,
    StateChangedEvent,
    TextPastedEvent,
)
from skryb.core.screen_scaling import monitor_scale, scaled_size
from skryb.core.state_machine import AppState
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.recording.input_devices import short_microphone_name
from skryb.recording.pill import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    DEFAULT_PILL_POSITION,
    DEFAULT_SKIN,
    LOADING_LABEL,
    TRANSCRIBING_LABEL,
    Button,
    Frame,
    Mode,
    PillPosition,
    PillSkin,
    Spring,
    VoiceHistory,
    collapsed_size,
    countdown_text,
    frost_pill,
    glaze_pill,
    hit_test,
    is_settled_label,
    is_settled_recording,
    pill_origin,
    pill_position,
    recording_bars,
    render,
    settled_label_frame,
    shimmer_position,
    shimmered,
    still_pill,
    target_size,
    without_glass,
)

_logger = logging.getLogger(__name__)

# Each frame waits for the display's next refresh itself, so the timer
# only has to come back soon; a millisecond keeps up with 240 Hz.
_FRAME_POLL_MS = 1
# Without a refresh to wait on (no desktop compositor) a plain timer paces
# the frames instead, so the loop never spins.
_UNSYNCED_FRAME_MS = 8
_LONGEST_FRAME_SECONDS = 0.05
# While the pill is up, hand the GIL between threads more often, so a
# transcription busy in Python cannot hold the frame loop off for the
# default 5 ms, longer than a whole frame at 240 Hz. Measured against a
# thread that never leaves Python: frames every 1.2 ms (p95 1.3 ms) at
# 0.2 ms, against bursts of up to 27 ms at the default. That worst-case
# thread ran 13% slower meanwhile; a transcription spends most of its
# time in native code that lets the GIL go, so it pays far less.
_ANIMATING_SWITCH_INTERVAL = 0.0002
# Every call into Windows lets go of the GIL and has to win it back, which
# under a busy transcription can take a switch interval each time. The
# stray-click check costs three such calls, so it runs a few times a
# second rather than every frame.
_CLICK_CHECK_SECONDS = 0.05

# Two slices beyond the bars on show: one sliding in on the right, one
# fading out on the left.
_HISTORY_SLICES = 13
# Windows' own defaults for telling a drag from a wobbly click and a double
# click from two single ones.
_DRAG_THRESHOLD = 4
_DOUBLE_CLICK_SECONDS = 0.5
_DOUBLE_CLICK_SLACK = 4

_WINDOW_CLASS_NAME = "SkrybRecordingOverlay"
_ERROR_CLASS_ALREADY_EXISTS = 1410
_WS_POPUP = 0x80000000
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_TOPMOST = 0x00000008
_SW_HIDE = 0
_SW_SHOWNOACTIVATE = 4
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_MONITOR_DEFAULTTONEAREST = 2
_BI_RGB = 0
_DIB_RGB_COLORS = 0
_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_ULW_ALPHA = 0x00000002
_WM_SETCURSOR = 0x0020
_WM_MOUSEACTIVATE = 0x0021
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_DISPLAYCHANGE = 0x007E
_WM_DPICHANGED = 0x02E0
_MA_NOACTIVATE = 3
_IDC_HAND = 32649
_VK_LBUTTON = 0x01
_VK_RBUTTON = 0x02
_SM_SWAPBUTTON = 23
_WDA_NONE = 0x00
_WDA_EXCLUDEFROMCAPTURE = 0x11
_SRCCOPY = 0x00CC0020
# How often a glass window copies what is behind it while it sits still;
# moving it copies at once.
_BACKDROP_SECONDS = 0.25

_LRESULT = ctypes.c_ssize_t
# CFUNCTYPE stands in off Windows, so the pure drawing code imports on CI.
_WNDPROC = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
    _LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
)


class MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class WindowClass(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


class BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BitmapInfo(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BitmapInfoHeader),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class BlendFunction(ctypes.Structure):
    _fields_ = [
        ("BlendOp", wintypes.BYTE),
        ("BlendFlags", wintypes.BYTE),
        ("SourceConstantAlpha", wintypes.BYTE),
        ("AlphaFormat", wintypes.BYTE),
    ]


def premultiplied_array(image: Image.Image) -> numpy.ndarray:
    import numpy

    rgba = numpy.asarray(image, dtype=numpy.uint8)
    alpha = rgba[:, :, 3]
    scaled = (rgba[:, :, :3].astype(numpy.uint16) * alpha[:, :, None]) // 255
    bgra = numpy.dstack((scaled[:, :, ::-1].astype(numpy.uint8), alpha))
    return numpy.ascontiguousarray(bgra)


@functools.lru_cache(maxsize=16)
def _still_pixels(*key: Any) -> numpy.ndarray:
    return premultiplied_array(still_pill(*key).image)


def recording_pixels(frame: Frame, screen_scale: float, skin: PillSkin) -> numpy.ndarray:
    """``render`` for the recording pill at rest, redrawing only its bars."""
    key = (frame.hovered, frame.paused, frame.countdown, screen_scale, skin)
    part, (x0, y0, x1, y1) = recording_bars(frame, still_pill(*key), skin)
    pixels = _still_pixels(*key).copy()
    pixels[y0:y1, x0:x1] = premultiplied_array(part)
    return pixels


def warm_pill_cache(skin: PillSkin = DEFAULT_SKIN, screen_scale: float = 1.0) -> None:
    """Pre-warm PIL, font and static pill surfaces off the GUI thread so the first show has no cold render stall."""
    _still_pixels(None, False, "", screen_scale, skin)
    premultiplied_array(render(settled_label_frame(TRANSCRIBING_LABEL), screen_scale, skin))


def premultiplied_bgra(image: Image.Image) -> bytes:
    return premultiplied_array(image).tobytes()


# Receives ``(is_button_down, x, y)`` in window pixels.
MouseHandler = Callable[[bool, int, int], None]
# Turns a copy of the screen behind a window (BGRA) into what its glass shows (RGB).
Frost = Callable[["numpy.ndarray"], "numpy.ndarray"]


class OverlayWindowApi(Protocol):
    @property
    def scale(self) -> float: ...
    def work_area_for_foreground(self) -> tuple[int, int, int, int]: ...
    def show_at(self, x: int, y: int) -> None: ...
    def push_frame(self, pixels: bytes) -> None: ...
    def hide(self) -> None: ...
    def dispose(self) -> None: ...
    def set_mouse_handler(self, handler: MouseHandler) -> None: ...
    def set_screens_handler(self, handler: Callable[[], None]) -> None: ...
    def cursor_position(self) -> tuple[int, int] | None: ...
    def set_hand_cursor(self, hand: bool) -> None: ...
    def wait_for_frame(self) -> bool: ...
    def move_to(self, x: int, y: int) -> None: ...
    def left_button_down(self) -> bool: ...
    def follow_backdrop(self, frost: Frost | None) -> bool: ...
    def backdrop(self) -> numpy.ndarray | None: ...


# Every overlay window shares one window class, and a class has one window
# procedure, so that procedure finds its window by handle.
_WINDOWS: dict[int, "Win32LayeredOverlayWindow"] = {}


def _window_proc(hwnd: int, message: int, w_param: int, l_param: int) -> int:
    window = _WINDOWS.get(int(hwnd or 0))
    handled = None
    if window is not None:
        try:
            handled = window.handle_message(message, l_param)
        except Exception:  # never raise into a Win32 callback
            _logger.exception("Overlay message %#x failed.", message)
    if handled is not None:
        return handled
    return _default_window_proc()(hwnd, message, w_param, l_param)


@cache
def _default_window_proc() -> Callable[[int, int, int, int], int]:
    user32 = ctypes.WinDLL("user32")
    user32.DefWindowProcW.argtypes = [
        wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
    ]
    user32.DefWindowProcW.restype = _LRESULT
    return user32.DefWindowProcW


# Pinned at module level: a ``WINFUNCTYPE`` the GC collects while Windows
# still holds its address would crash the interpreter.
_WINDOW_PROC = _WNDPROC(_window_proc)


def _client_point(l_param: int) -> tuple[int, int]:
    # Signed 16-bit halves: on a monitor left of the primary a coordinate
    # can be negative.
    x = ctypes.c_short(l_param & 0xFFFF).value
    y = ctypes.c_short((l_param >> 16) & 0xFFFF).value
    return x, y


class Win32LayeredOverlayWindow:
    """A ``WS_EX_LAYERED`` popup painted straight from a premultiplied DIB.

    ``UpdateLayeredWindow`` is the only alpha source here on purpose:
    calling ``SetLayeredWindowAttributes`` on the same window switches it
    to the colour-key/constant-alpha path and the per-pixel alpha stops
    reaching the screen.

    It takes clicks but never the focus: ``WS_EX_NOACTIVATE`` and
    ``MA_NOACTIVATE`` keep the caret in the app the dictation will paste
    into. Fully transparent pixels still pass clicks to the window
    beneath, so only the drawn pill is clickable.

    Callers work in the design's pixels; only this class sees the screen's,
    ``scale`` of them to each, so the frames it is given are drawn at that
    scale. It is the scaling of the screen the window comes up on, read by
    ``work_area_for_foreground`` before each time it is shown.

    Glass needs what is behind the window, blurred, inside a shape that
    animates. Windows' own materials can't give that here: the documented
    system backdrop (``DWMSBT_TRANSIENTWINDOW``) and the undocumented
    acrylic and blur accents both fill the whole window rectangle, ignoring
    the per-pixel alpha, and a window region doesn't clip a layered window.
    So while it follows its backdrop, the window keeps itself out of screen
    captures and a worker thread copies the screen under it a few times a
    second, or at once when it moves, and frosts the copy for the GUI thread
    to draw under the next frame. That also keeps it out of screen
    recordings and shares meanwhile. Windows before 10 2004 can't leave a
    window out of captures, and get no backdrop.
    """

    # The pill's canvas unless resized; the notice above it uses one too.
    _size: tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT)

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32")
        self._gdi32 = ctypes.WinDLL("gdi32")
        self._kernel32 = ctypes.WinDLL("kernel32")
        self._declare_signatures()
        self._mouse_handler: MouseHandler | None = None
        self._screens_handler: Callable[[], None] | None = None
        self._refused = False
        self._hand_cursor = False
        self._origin = (0, 0)
        self._scale = 1.0
        self._register_class()
        self._hwnd = self._create_window()
        _WINDOWS[self._hwnd] = self
        self._screen_dc: int = 0
        self._memory_dc: int = 0
        self._bitmap: int = 0
        self._previous_bitmap: int = 0
        self._bits = ctypes.c_void_p()
        self._pixels: numpy.ndarray | None = None
        self._frost: Frost | None = None
        self._behind: numpy.ndarray | None = None
        self._following: threading.Event | None = None
        self._moved = threading.Event()

    def _declare_signatures(self) -> None:
        # Without these, ctypes narrows handles to C int and 64-bit HWNDs
        # arrive at the API truncated.
        self._kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        self._kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        self._user32.MonitorFromWindow.restype = wintypes.HANDLE
        self._user32.GetMonitorInfoW.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(MonitorInfo),
        ]
        self._user32.GetMonitorInfoW.restype = wintypes.BOOL
        self._user32.RegisterClassW.argtypes = [ctypes.POINTER(WindowClass)]
        self._user32.RegisterClassW.restype = wintypes.ATOM
        self._user32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            wintypes.LPVOID,
        ]
        self._user32.CreateWindowExW.restype = wintypes.HWND
        self._user32.DestroyWindow.argtypes = [wintypes.HWND]
        self._user32.DestroyWindow.restype = wintypes.BOOL
        self._user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        self._user32.ShowWindow.restype = wintypes.BOOL
        self._user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        self._user32.SetWindowPos.restype = wintypes.BOOL
        self._user32.GetDC.argtypes = [wintypes.HWND]
        self._user32.GetDC.restype = wintypes.HDC
        self._user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        self._user32.ReleaseDC.restype = ctypes.c_int
        self._user32.UpdateLayeredWindow.argtypes = [
            wintypes.HWND,
            wintypes.HDC,
            ctypes.POINTER(wintypes.POINT),
            ctypes.POINTER(wintypes.SIZE),
            wintypes.HDC,
            ctypes.POINTER(wintypes.POINT),
            wintypes.COLORREF,
            ctypes.POINTER(BlendFunction),
            wintypes.DWORD,
        ]
        self._user32.UpdateLayeredWindow.restype = wintypes.BOOL
        self._user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        self._user32.GetCursorPos.restype = wintypes.BOOL
        self._user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, wintypes.LPVOID]
        self._user32.LoadCursorW.restype = wintypes.HANDLE
        self._user32.SetCursor.argtypes = [wintypes.HANDLE]
        self._user32.SetCursor.restype = wintypes.HANDLE
        self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._user32.GetAsyncKeyState.restype = ctypes.c_short
        self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        self._user32.GetSystemMetrics.restype = ctypes.c_int
        self._dwmapi = ctypes.WinDLL("dwmapi")
        self._dwmapi.DwmFlush.argtypes = []
        self._dwmapi.DwmFlush.restype = ctypes.c_long
        self._winmm = ctypes.WinDLL("winmm")
        self._winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
        self._winmm.timeEndPeriod.argtypes = [wintypes.UINT]
        self._gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        self._gdi32.CreateCompatibleDC.restype = wintypes.HDC
        self._gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(BitmapInfo),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        self._gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        self._gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        self._gdi32.SelectObject.restype = wintypes.HGDIOBJ
        self._gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        self._gdi32.DeleteObject.restype = wintypes.BOOL
        self._gdi32.DeleteDC.argtypes = [wintypes.HDC]
        self._gdi32.DeleteDC.restype = wintypes.BOOL
        self._gdi32.BitBlt.argtypes = [
            wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
        ]
        self._gdi32.BitBlt.restype = wintypes.BOOL
        self._user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        self._user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

    def _register_class(self) -> None:
        window_class = WindowClass()
        window_class.lpfnWndProc = _WINDOW_PROC
        window_class.hInstance = self._kernel32.GetModuleHandleW(None)
        window_class.lpszClassName = _WINDOW_CLASS_NAME
        if self._user32.RegisterClassW(ctypes.byref(window_class)):
            return
        error = self._kernel32.GetLastError()
        if error != _ERROR_CLASS_ALREADY_EXISTS:
            raise OSError(f"RegisterClassW failed ({error})")

    def _create_window(self) -> int:
        hwnd = self._user32.CreateWindowExW(
            _WS_EX_LAYERED
            | _WS_EX_NOACTIVATE
            | _WS_EX_TOOLWINDOW
            | _WS_EX_TOPMOST,
            _WINDOW_CLASS_NAME,
            None,
            _WS_POPUP,
            0,
            0,
            *self._screen_size(),
            None,
            None,
            self._kernel32.GetModuleHandleW(None),
            None,
        )
        if not hwnd:
            raise OSError("CreateWindowExW failed")
        return int(hwnd)

    @property
    def scale(self) -> float:
        return self._scale

    def work_area_for_foreground(self) -> tuple[int, int, int, int]:
        foreground = self._user32.GetForegroundWindow()
        monitor = self._user32.MonitorFromWindow(
            foreground, _MONITOR_DEFAULTTONEAREST,
        )
        info = MonitorInfo()
        info.cbSize = ctypes.sizeof(info)
        if not self._user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            raise OSError("GetMonitorInfoW failed")
        scale = monitor_scale(monitor)
        if scale != self._scale:
            self.hide()  # what it still shows was drawn for the last screen's scaling
            self._scale = scale
        work = info.rcWork
        left, top = self._in_design(work.left, work.top)
        right, bottom = self._in_design(work.right, work.bottom)
        return left, top, right, bottom

    def show_at(self, x: int, y: int) -> None:
        if not self._bitmap:
            # Windows timers tick every 15.6 ms by default, which would
            # round the frame timer up to a quarter of the frames 240 Hz
            # needs. Asked for only while the pill is on screen.
            self._winmm.timeBeginPeriod(1)
        self._acquire_surface()
        self._origin = self._on_screen(x, y)
        self._user32.SetWindowPos(
            self._hwnd, _HWND_TOPMOST, *self._origin, *self._screen_size(),
            _SWP_NOACTIVATE,
        )
        self._user32.ShowWindow(self._hwnd, _SW_SHOWNOACTIVATE)
        if self._frost is not None:
            self._start_following()

    def push_frame(self, pixels: bytes) -> None:
        if self._pixels is None:
            return
        import numpy

        # A numpy copy into the DIB stays inside Python, where memmove
        # would give the GIL away and have to wait to win it back.
        self._pixels[:] = numpy.frombuffer(pixels, dtype=numpy.uint8)
        size = wintypes.SIZE(*self._screen_size())
        source = wintypes.POINT(0, 0)
        blend = BlendFunction(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
        if self._user32.UpdateLayeredWindow(
            self._hwnd,
            self._screen_dc,
            None,
            ctypes.byref(size),
            self._memory_dc,
            ctypes.byref(source),
            0,
            ctypes.byref(blend),
            _ULW_ALPHA,
        ):
            self._refused = False
            return
        if not self._refused:
            self._refused = True
            _logger.warning("UpdateLayeredWindow failed (%s).", self._kernel32.GetLastError())
        raise OSError("UpdateLayeredWindow failed")

    def resize(self, width: int, height: int) -> None:
        """Takes effect from the next ``show_at``; a window showing is hidden first."""
        if (width, height) != self._size:
            self.hide()
            self._size = (width, height)

    def hide(self) -> None:
        self._user32.ShowWindow(self._hwnd, _SW_HIDE)
        self._stop_following()
        if self._bitmap:
            self._winmm.timeEndPeriod(1)
        self._release_surface()

    def follow_backdrop(self, frost: Frost | None) -> bool:
        """Keep ``frost`` of what is behind the window while it shows; False when off, or Windows can't."""
        affinity = _WDA_NONE if frost is None else _WDA_EXCLUDEFROMCAPTURE
        if not self._user32.SetWindowDisplayAffinity(self._hwnd, affinity) or frost is None:
            self._frost = None
            self._stop_following()
            return False
        self._frost = frost
        if self._bitmap:
            self._start_following()
        return True

    def backdrop(self) -> numpy.ndarray | None:
        """The latest frosted copy of what is behind the window, or None before the first."""
        return self._behind

    def wait_for_frame(self) -> bool:
        """Block until the compositor's next refresh; False if it has none.

        ctypes lets go of the GIL for the wait, so the transcription keeps
        running while the frame loop sleeps.
        """
        return self._dwmapi.DwmFlush() == 0

    def dispose(self) -> None:
        self.hide()
        if self._hwnd:
            _WINDOWS.pop(self._hwnd, None)
            self._user32.DestroyWindow(self._hwnd)
            self._hwnd = 0

    def set_mouse_handler(self, handler: MouseHandler) -> None:
        self._mouse_handler = handler

    def set_screens_handler(self, handler: Callable[[], None]) -> None:
        self._screens_handler = handler

    def cursor_position(self) -> tuple[int, int] | None:
        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            return None
        return self._in_design(point.x - self._origin[0], point.y - self._origin[1])

    def set_hand_cursor(self, hand: bool) -> None:
        self._hand_cursor = hand

    def move_to(self, x: int, y: int) -> None:
        origin, self._origin = self._origin, self._on_screen(x, y)
        self._user32.SetWindowPos(
            self._hwnd, None, *self._origin, 0, 0,
            _SWP_NOACTIVATE | _SWP_NOSIZE | _SWP_NOZORDER,
        )
        if origin != self._origin:
            self._moved.set()

    def left_button_down(self) -> bool:
        """Whether the primary button is held, wherever the cursor is.

        A release off the pill goes to the window under it, so a drag also
        watches the button itself. ``GetAsyncKeyState`` reads the physical
        buttons, and with them swapped the primary one is on the right.
        """
        swapped = self._user32.GetSystemMetrics(_SM_SWAPBUTTON)
        button = _VK_RBUTTON if swapped else _VK_LBUTTON
        return bool(self._user32.GetAsyncKeyState(button) & 0x8000)

    def handle_message(self, message: int, l_param: int) -> int | None:
        """The window procedure's answer, or None for the default one."""
        if message == _WM_MOUSEACTIVATE:
            return _MA_NOACTIVATE
        if message == _WM_DPICHANGED:
            return 0  # already placed and drawn for the screen it is moving to
        if message == _WM_DISPLAYCHANGE and self._screens_handler is not None:
            self._screens_handler()
        if message == _WM_SETCURSOR and self._hand_cursor:
            self._user32.SetCursor(self._user32.LoadCursorW(None, _IDC_HAND))
            return 1
        if message in (_WM_LBUTTONDOWN, _WM_LBUTTONUP):
            if self._mouse_handler is not None:
                x, y = self._in_design(*_client_point(l_param))
                self._mouse_handler(message == _WM_LBUTTONDOWN, x, y)
            return 0
        return None

    def _screen_size(self) -> tuple[int, int]:
        return scaled_size(*self._size, self._scale)

    def _on_screen(self, x: int, y: int) -> tuple[int, int]:
        return round(x * self._scale), round(y * self._scale)

    def _in_design(self, x: int, y: int) -> tuple[int, int]:
        return round(x / self._scale), round(y / self._scale)

    def _acquire_surface(self) -> None:
        if self._bitmap:
            return
        self._screen_dc = self._user32.GetDC(None)
        self._memory_dc = self._gdi32.CreateCompatibleDC(self._screen_dc)
        width, height = self._screen_size()
        self._bitmap = self._create_dib(self._screen_dc, width, height, self._bits)
        import numpy

        self._pixels = numpy.ctypeslib.as_array(
            ctypes.cast(self._bits, ctypes.POINTER(ctypes.c_uint8)),
            shape=(width * height * 4,),
        )
        self._previous_bitmap = self._gdi32.SelectObject(
            self._memory_dc, self._bitmap,
        )

    def _create_dib(self, screen_dc: int, width: int, height: int, bits: ctypes.c_void_p) -> int:
        info = BitmapInfo()
        info.bmiHeader.biSize = ctypes.sizeof(BitmapInfoHeader)
        info.bmiHeader.biWidth = width
        # Negative height selects a top-down DIB, matching PIL's row order.
        info.bmiHeader.biHeight = -height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = _BI_RGB
        bitmap = self._gdi32.CreateDIBSection(
            screen_dc, ctypes.byref(info), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0,
        )
        if not bitmap:
            raise OSError("CreateDIBSection failed")
        return int(bitmap)

    def _start_following(self) -> None:
        if self._following is not None:
            return
        self._behind = None
        stop = threading.Event()
        self._following = stop
        threading.Thread(target=self._follow, args=(stop,), name="glass-backdrop", daemon=True).start()

    def _stop_following(self) -> None:
        stop, self._following = self._following, None
        if stop is not None:
            stop.set()
            self._moved.set()
        self._behind = None

    def _follow(self, stop: threading.Event) -> None:
        """The worker: frost what is behind until told to stop; a copy takes about one refresh."""
        while not stop.is_set():
            self._moved.clear()
            try:
                self._frost_what_is_behind(stop)
            except Exception:  # the glass goes on without a backdrop rather than taking Skryb down
                _logger.exception("Copying what is behind the glass failed.")
                return
            self._moved.wait(_BACKDROP_SECONDS)

    def _frost_what_is_behind(self, stop: threading.Event) -> None:
        frost = self._frost
        pixels = self._copy_screen_behind()
        if frost is None or pixels is None:
            return
        behind = frost(pixels)
        if not stop.is_set():
            self._behind = behind

    def _copy_screen_behind(self) -> numpy.ndarray | None:
        width, height = self._screen_size()
        x, y = self._origin
        screen = self._user32.GetDC(None)
        memory = self._gdi32.CreateCompatibleDC(screen)
        bits = ctypes.c_void_p()
        bitmap = self._create_dib(screen, width, height, bits)
        previous = self._gdi32.SelectObject(memory, bitmap)
        copied = self._gdi32.BitBlt(memory, 0, 0, width, height, screen, x, y, _SRCCOPY)
        import numpy

        pixels = numpy.ctypeslib.as_array(
            ctypes.cast(bits, ctypes.POINTER(ctypes.c_uint8)), shape=(height, width, 4),
        ).copy() if copied else None
        self._gdi32.SelectObject(memory, previous)
        self._gdi32.DeleteObject(bitmap)
        self._gdi32.DeleteDC(memory)
        self._user32.ReleaseDC(None, screen)
        return pixels

    def _release_surface(self) -> None:
        if not self._bitmap:
            return
        self._gdi32.SelectObject(self._memory_dc, self._previous_bitmap)
        self._gdi32.DeleteObject(self._bitmap)
        self._gdi32.DeleteDC(self._memory_dc)
        self._user32.ReleaseDC(None, self._screen_dc)
        self._bitmap = 0
        self._memory_dc = 0
        self._screen_dc = 0
        self._bits = ctypes.c_void_p()
        self._pixels = None


def _ignore() -> None:
    return None


def _nothing_loads() -> bool:
    return False


def _always() -> bool:
    return True


def _default_position() -> PillPosition:
    return DEFAULT_PILL_POSITION


def _forget_position(_position: PillPosition) -> None:
    return None


def _default_skin() -> PillSkin:
    return DEFAULT_SKIN


class RecordingOverlay:
    """The pill: grows in on record, shimmers while transcribing, leaves as the text is pasted.

    Everything here runs on the Tk thread. Events arrive on worker threads
    and are handed over through the dispatcher; clicks arrive on the Tk
    thread already, through the window procedure.

    Dragging the pill by anything but its buttons moves it, and it comes
    back there next time; a double click puts it back at the bottom centre.
    Each recording reads ``skin`` and ``wanted`` afresh, so a new theme, or the
    switch that hides the pill, counts from the next one. When a screen comes
    or goes while it is up, it moves to the screen of the app in front.
    """

    def __init__(
        self,
        root: tkinter.Misc,
        event_bus: EventBus,
        dispatcher: GuiThreadDispatcher,
        level_provider: Callable[[], float],
        window_api: OverlayWindowApi | None = None,
        on_cancel: Callable[[], None] = _ignore,
        on_pause_toggle: Callable[[], None] = _ignore,
        on_finish: Callable[[], None] = _ignore,
        on_press: Callable[[], None] = _ignore,
        on_tick: Callable[[], None] = _ignore,
        clock: Callable[[], float] = time.monotonic,
        load_position: Callable[[], PillPosition] = _default_position,
        save_position: Callable[[PillPosition], None] = _forget_position,
        skin: Callable[[], PillSkin] = _default_skin,
        model_loading: Callable[[], bool] = _nothing_loads,
        wanted: Callable[[], bool] = _always,
        more_to_come: Callable[[], bool] = lambda: False,
        on_shown: Callable[[float, float, bool], None] | None = None,
    ) -> None:
        self._root = root
        self._wanted = wanted
        self._more_to_come = more_to_come
        self._on_shown = on_shown
        self._shown_scales: set[float] = set()
        self._event_bus = event_bus
        self._dispatcher = dispatcher
        self._level_provider = level_provider
        self._window_api = window_api or Win32LayeredOverlayWindow()
        self._actions = {
            Button.CANCEL: on_cancel,
            Button.PAUSE: on_pause_toggle,
            Button.FINISH: on_finish,
        }
        self._on_press = on_press
        self._on_tick = on_tick
        self._clock = clock
        self._load_position = load_position
        self._save_position = save_position
        width, height = collapsed_size()
        self._width = Spring(width)
        self._height = Spring(height)
        # Fades never overshoot: a bounce in opacity reads as a flicker.
        self._opacity = Spring(0.0, damping=40.0)
        self._controls = Spring(0.0, damping=40.0)
        self._label = Spring(0.0, damping=40.0)
        self._mode = Mode.CLOSED
        self._visible = False
        self._paused = False
        # Kept across recordings: it has learnt how loud this speaker is.
        self._voice = VoiceHistory(_HISTORY_SLICES)
        self._transcribing_since = 0.0
        self._skin_source = skin
        self._skin = skin()
        self._scale = self._window_api.scale
        self._model_loading = model_loading
        self._settled_labels: dict[str, numpy.ndarray] = {}  # by what they say
        self._switch_interval: float | None = None
        self._pressed: Button | None = None
        self._work_area = (0, 0, 0, 0)
        self._origin = (0, 0)
        # Where on the pill a press that may become a drag landed.
        self._grab: tuple[int, int] | None = None
        self._dragging = False
        self._last_click: tuple[float, int, int] | None = None
        self._silent_microphone = ""
        self._countdown: float | None = None
        self._frame = self._current_frame(None)
        self._last_tick = 0.0
        self._last_click_check = float("-inf")
        self._after_id: str | None = None
        self._window_api.set_mouse_handler(self._on_mouse)
        self._window_api.set_screens_handler(self._on_screens_changed)
        self._subscriptions: tuple[
            tuple[type[DomainEvent], Callable[[DomainEvent], None]], ...
        ] = (
            (StateChangedEvent, self._on_state_changed),
            (RecordingStoppingEvent, self._on_stopping),
            (RecordingPausedEvent, self._on_paused),
            (RecordingResumedEvent, self._on_resumed),
            (TextPastedEvent, self._on_pasted),
            (MicrophoneSilentEvent, self._on_microphone_silent),
            (MicrophoneAudioResumedEvent, self._on_microphone_back),
            (RecordingCapWarningEvent, self._on_cap_warning),
        )
        for event_type, handler in self._subscriptions:
            self._event_bus.subscribe(event_type, handler)

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def frame(self) -> Frame:
        return self._frame

    def show(self) -> None:
        """Grow the pill in for a new recording, or back out of the last one's fading away."""
        started = time.perf_counter() if self._on_shown is not None else 0.0
        was_closed = self._mode is Mode.CLOSED
        if was_closed:
            if not self._wanted():
                return
            self._put_on_screen()
        if not self._visible:
            self._visible = True
            self._switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(_ANIMATING_SWITCH_INTERVAL)
            self._opacity.value = 0.0
            self._width.value, self._height.value = collapsed_size()
        self._mode = Mode.RECORDING
        self._paused = False
        self._voice.clear()
        self._silent_microphone = ""
        self._countdown = None
        self._retarget()
        self._start_loop()
        if was_closed and self._on_shown is not None:
            cold = self._scale not in self._shown_scales
            self._shown_scales.add(self._scale)
            self._on_shown(self._scale, (time.perf_counter() - started) * 1000.0, cold)

    def hide(self) -> None:
        """Shrink the pill away; the window hides once it has faded out."""
        if not self._visible:
            return
        self._mode = Mode.CLOSED
        self._pressed = None
        if self._grab is not None:
            self._release_grab()
        self._retarget()
        self._start_loop()

    def dispose(self) -> None:
        for event_type, handler in self._subscriptions:
            self._event_bus.unsubscribe(event_type, handler)
        self._stop_loop()
        self._restore_switch_interval()
        self._visible = False
        self._window_api.dispose()

    def _put_on_screen(self) -> None:
        """Onto the screen of the app in front, drawn for that screen."""
        self._work_area = self._window_api.work_area_for_foreground()
        self._take_skin_and_scale()
        self._origin = pill_origin(self._load_position(), self._work_area)
        self._window_api.show_at(*self._origin)

    def _on_screens_changed(self) -> None:
        if self._visible:
            self._window_api.hide()  # with all it drew for the screens as they were
            self._put_on_screen()

    def _take_skin_and_scale(self) -> None:
        drawn = self._skin, self._scale
        self._scale = self._window_api.scale
        self._skin = self._backed(self._skin_source())
        if drawn != (self._skin, self._scale):
            self._settled_labels.clear()

    def _backed(self, skin: PillSkin) -> PillSkin:
        """``skin``, with its window copying what is behind it for glass; solid if it can't."""
        frost = functools.partial(frost_pill, screen_scale=self._scale, skin=skin) if skin.glass else None
        if self._window_api.follow_backdrop(frost) or not skin.glass:
            return skin
        return without_glass(skin)

    def _settled_label_pixels(self, text: str) -> numpy.ndarray:
        if text not in self._settled_labels:
            self._settled_labels[text] = premultiplied_array(render(settled_label_frame(text), self._scale, self._skin))
        return self._settled_labels[text]

    def _start_transcribing(self) -> None:
        if not self._visible or self._mode is Mode.TRANSCRIBING:
            return
        self._mode = Mode.TRANSCRIBING
        self._pressed = None
        self._transcribing_since = self._clock()
        self._retarget()
        self._start_loop()

    def _finish_on_paste(self) -> None:
        if self._mode is Mode.TRANSCRIBING and not self._more_to_come():
            self.hide()

    def _set_paused(self, paused: bool) -> None:
        self._paused = paused

    def _set_silent_microphone(self, name: str) -> None:
        self._silent_microphone = name

    def _set_countdown(self, seconds: float) -> None:
        self._countdown = seconds

    def _retarget(self) -> None:
        width, height = target_size(self._mode)
        self._width.target = width
        self._height.target = height
        self._opacity.target = 0.0 if self._mode is Mode.CLOSED else 1.0
        self._controls.target = 1.0 if self._mode is Mode.RECORDING else 0.0
        self._label.target = 1.0 if self._mode is Mode.TRANSCRIBING else 0.0

    def _on_state_changed(self, event: DomainEvent) -> None:
        if not isinstance(event, StateChangedEvent):
            return
        old, new = event.old_state, event.new_state
        if new == AppState.RECORDING.value:
            self._dispatcher.dispatch(self.show)
        elif old == AppState.RECORDING.value and new == AppState.TRANSCRIBING.value:
            self._dispatcher.dispatch(self._start_transcribing)
        elif old == AppState.TRANSCRIBING.value:
            # Usually the paste has closed it already; this covers an empty
            # result, a clipboard-only mode and a failure.
            self._dispatcher.dispatch(self.hide)
        elif old == AppState.RECORDING.value:
            self._dispatcher.dispatch(self.hide)

    def _on_stopping(self, _event: DomainEvent) -> None:
        self._dispatcher.dispatch(self._start_transcribing)

    def _on_paused(self, _event: DomainEvent) -> None:
        self._dispatcher.dispatch(lambda: self._set_paused(True))

    def _on_resumed(self, _event: DomainEvent) -> None:
        self._dispatcher.dispatch(lambda: self._set_paused(False))

    def _on_pasted(self, _event: DomainEvent) -> None:
        # Published on the GUI thread in the middle of the paste, which still
        # has the clipboard restore to wait out: queued, the pill would only
        # start leaving after it. Run now, so it leaves as the text lands.
        if threading.current_thread() is threading.main_thread():
            self._finish_on_paste()
        else:
            self._dispatcher.dispatch(self._finish_on_paste)

    def _on_microphone_silent(self, event: DomainEvent) -> None:
        if isinstance(event, MicrophoneSilentEvent):
            name = short_microphone_name(event.device_name)
            self._dispatcher.dispatch(lambda: self._set_silent_microphone(name))

    def _on_microphone_back(self, _event: DomainEvent) -> None:
        self._dispatcher.dispatch(lambda: self._set_silent_microphone(""))

    def _on_cap_warning(self, event: DomainEvent) -> None:
        if isinstance(event, RecordingCapWarningEvent):
            remaining = event.remaining_seconds
            self._dispatcher.dispatch(lambda: self._set_countdown(remaining))

    def _on_mouse(self, is_down: bool, x: int, y: int) -> None:
        button = hit_test(self._frame, x, y)
        if is_down:
            self._on_press()
            self._pressed = button
            if button is None:
                self._grab = (x, y)
                self._dragging = False
            return
        pressed, self._pressed = self._pressed, None
        if self._grab is not None:
            self._release_grab()
        elif button is not None and button is pressed:
            self._actions[button]()

    def _follow_drag(self) -> None:
        if self._grab is None:
            return
        if not self._window_api.left_button_down():
            self._release_grab()
            return
        cursor = self._window_api.cursor_position()
        if cursor is None:
            return
        dx, dy = cursor[0] - self._grab[0], cursor[1] - self._grab[1]
        if not self._dragging and math.hypot(dx, dy) < _DRAG_THRESHOLD:
            return
        self._dragging = True
        wanted = (self._origin[0] + dx, self._origin[1] + dy)
        self._move_to(pill_origin(pill_position(wanted, self._work_area), self._work_area))

    def _release_grab(self) -> None:
        grab, self._grab = self._grab, None
        if self._dragging:
            self._dragging = False
            self._last_click = None
            self._save_position(pill_position(self._origin, self._work_area))
            return
        if grab is None:
            return
        now = self._clock()
        last, self._last_click = self._last_click, (now, *grab)
        if (
            last is not None
            and now - last[0] <= _DOUBLE_CLICK_SECONDS
            and math.hypot(grab[0] - last[1], grab[1] - last[2]) <= _DOUBLE_CLICK_SLACK
        ):
            self._last_click = None
            self._move_to(pill_origin(DEFAULT_PILL_POSITION, self._work_area))
            self._save_position(DEFAULT_PILL_POSITION)

    def _move_to(self, origin: tuple[int, int]) -> None:
        if origin != self._origin:
            self._origin = origin
            self._window_api.move_to(*origin)

    def _start_loop(self) -> None:
        if self._after_id is None:
            self._last_tick = self._clock()
            self._tick()

    def _stop_loop(self) -> None:
        if self._after_id is not None:
            self._root.after_cancel(self._after_id)
            self._after_id = None

    def _tick(self) -> None:
        self._after_id = None
        synced = self._window_api.wait_for_frame()
        now = self._clock()
        elapsed = max(now - self._last_tick, 0.0)
        seconds = min(elapsed, _LONGEST_FRAME_SECONDS)
        self._last_tick = now
        for spring in self._springs():
            spring.step(seconds, self._skin.still)
        self._advance_level(seconds)
        self._advance_countdown(elapsed)
        self._follow_drag()
        if now - self._last_click_check >= _CLICK_CHECK_SECONDS:
            self._last_click_check = now
            self._on_tick()
        hovered = self._hovered()
        self._window_api.set_hand_cursor(hovered is not None)
        self._frame = self._current_frame(hovered)
        if is_settled_label(self._frame):
            base = self._settled_label_pixels(self._frame.label_text)
        elif is_settled_recording(self._frame):
            base = recording_pixels(self._frame, self._scale, self._skin)
        else:
            base = premultiplied_array(render(self._frame, self._scale, self._skin))
        behind = self._window_api.backdrop() if self._skin.glass else None
        if behind is not None:
            base = glaze_pill(base, behind, self._frame, self._scale, self._skin)
        # Windows can refuse one while a screen or the desktop changes, and the next is due in a moment.
        with contextlib.suppress(OSError):
            self._window_api.push_frame(shimmered(base, self._frame, self._skin).tobytes())
        if self._mode is Mode.CLOSED and self._opacity.value < 0.01:
            self._visible = False
            self._window_api.hide()
            self._restore_switch_interval()
            return
        self._after_id = self._root.after(
            _FRAME_POLL_MS if synced else _UNSYNCED_FRAME_MS, self._tick,
        )

    def _restore_switch_interval(self) -> None:
        if self._switch_interval is not None:
            sys.setswitchinterval(self._switch_interval)
            self._switch_interval = None

    def _springs(self) -> tuple[Spring, ...]:
        return self._width, self._height, self._opacity, self._controls, self._label

    def _advance_level(self, seconds: float) -> None:
        # Paused, the row holds still rather than scrolling silence past.
        if self._mode is Mode.RECORDING and not self._paused:
            self._voice.update(self._level_provider(), seconds)

    def _advance_countdown(self, elapsed: float) -> None:
        # Paused time does not count towards the limit, so the clock stops too.
        if self._countdown is not None and self._mode is Mode.RECORDING and not self._paused:
            self._countdown = max(self._countdown - elapsed, 0.0)

    def _hovered(self) -> Button | None:
        if self._controls.value < 0.9:
            return None
        position = self._window_api.cursor_position()
        if position is None:
            return None
        return hit_test(self._frame, *position)

    def _current_frame(self, hovered: Button | None) -> Frame:
        return Frame(
            width=max(self._width.value, 0.0),
            height=max(self._height.value, 0.0),
            opacity=_unit(self._opacity.value),
            controls=_unit(self._controls.value),
            label=_unit(self._label.value),
            levels=self._voice.levels(),
            scroll=self._voice.scroll(),
            paused=self._paused,
            shimmer=(
                shimmer_position(self._clock() - self._transcribing_since)
                if self._mode is Mode.TRANSCRIBING and not self._skin.still else -1.0
            ),
            hovered=hovered,
            silent_microphone=self._silent_microphone,
            countdown=(
                countdown_text(self._countdown) if self._countdown is not None else ""
            ),
            label_text=LOADING_LABEL if self._model_loading() else TRANSCRIBING_LABEL,
        )


def _unit(value: float) -> float:
    return min(max(value, 0.0), 1.0)
