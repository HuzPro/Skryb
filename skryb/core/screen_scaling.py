"""Drawing at each screen's own resolution where Windows scales it, 150% on most laptops."""

import ctypes
import ctypes.wintypes as wintypes
import logging
import sys

_logger = logging.getLogger(__name__)

# DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: Windows also draws the tray menu for the screen it opens on.
_PER_MONITOR_AWARE_V2 = -4
_EFFECTIVE_DPI = 0
_BASE_DPI = 96
_MONITOR_DEFAULTTOPRIMARY = 1


def become_dpi_aware() -> None:
    """Tell Windows Skryb scales its own windows on every screen; call before the first window exists.

    Otherwise Windows draws the tray menu, the pill and the notice at 100% and stretches them, which blurs
    them. Skryb.exe has said so before this Python starts, and Windows takes it only once per program.
    """
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(_PER_MONITOR_AWARE_V2))
    except (AttributeError, OSError) as exc:
        _logger.info("Windows stretches Skryb's windows itself: %s", exc)


def monitor_scale(monitor: int) -> float:
    """Screen pixels per pixel of the pill's design on ``monitor``: 1.5 at 150%, 1.0 while Windows stretches it instead."""
    across, down = ctypes.c_uint(), ctypes.c_uint()
    try:
        ctypes.windll.shcore.GetDpiForMonitor(
            ctypes.c_void_p(monitor), _EFFECTIVE_DPI, ctypes.byref(across), ctypes.byref(down),
        )
    except (AttributeError, OSError):
        return 1.0
    return across.value / _BASE_DPI or 1.0


def primary_monitor_scale() -> float:
    """Scaling of the primary monitor (1.5 on a 150% laptop), or 1.0 off Windows."""
    if sys.platform != "win32":
        return 1.0
    try:
        monitor_from_point = ctypes.windll.user32.MonitorFromPoint
        if hasattr(monitor_from_point, "argtypes"):
            monitor_from_point.argtypes = [wintypes.POINT, wintypes.DWORD]
            monitor_from_point.restype = wintypes.HANDLE
        monitor = monitor_from_point(wintypes.POINT(0, 0), _MONITOR_DEFAULTTOPRIMARY)
        return monitor_scale(int(monitor)) if monitor else 1.0
    except (AttributeError, OSError, TypeError):
        return 1.0


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return round(width * scale), round(height * scale)
