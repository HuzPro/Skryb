"""Drawing at each screen's own resolution where Windows scales it, 150% on most laptops."""

import ctypes
import logging
import sys

_logger = logging.getLogger(__name__)

# DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: Windows also draws the tray menu for the screen it opens on.
_PER_MONITOR_AWARE_V2 = -4
_EFFECTIVE_DPI = 0
_BASE_DPI = 96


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


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return round(width * scale), round(height * scale)
