"""Bridge to Skryb.exe's native C fast-path exports (``native/host/skryb_host.c``).

When launched through the installed ``Skryb.exe``, the C host may already have:
- Recorded ``QueryPerformanceCounter`` at ``wWinMain`` entry,
- Acquired the ``Local\\Skryb`` single-instance mutex and written ``running.pid``,
- Added an early Win32 tray icon and installed an early keyboard hook,
- Started loading ``qasr.dll`` + ``qwen3-asr.bin`` on a native background thread.

When running from ``python.exe`` / ``pythonw.exe`` / pytest / Linux, the host
exports do not exist and every function here returns a harmless fallback.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_MOST_KEYS_IN_A_SHORTCUT = 6  # MAX_KEYS_PER_BINDING in skryb_host.c


@dataclass(frozen=True)
class EarlyHotkeyHandoff:
    had_early_ui: bool
    dictate_activations: int
    dictate_deactivations: int
    open_settings_requested: bool


@dataclass(frozen=True)
class PreloadedQasr:
    dll_handle: int
    engine_handle: int
    load_ms: float


@lru_cache(maxsize=1)
def _host_module() -> ctypes.CDLL | None:
    if sys.platform != "win32":
        return None
    try:
        return _load_current_exe_exports()
    except (OSError, AttributeError):
        return None


def _load_current_exe_exports() -> ctypes.CDLL | None:
    kernel32 = ctypes.windll.kernel32
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    handle = kernel32.GetModuleHandleW(None)
    if not handle:
        return None
    exe = ctypes.CDLL("", handle=int(handle))
    # Probe one required symbol to distinguish Skryb.exe from python.exe/pythonw.exe.
    _ = exe.skryb_host_start_qpc
    exe.skryb_host_start_qpc.argtypes = []
    exe.skryb_host_start_qpc.restype = ctypes.c_int64
    exe.skryb_host_qpc_freq.argtypes = []
    exe.skryb_host_qpc_freq.restype = ctypes.c_int64
    exe.skryb_host_early_tray_qpc.argtypes = []
    exe.skryb_host_early_tray_qpc.restype = ctypes.c_int64
    exe.skryb_host_owns_mutex.argtypes = []
    exe.skryb_host_owns_mutex.restype = ctypes.c_int
    exe.skryb_host_release_mutex.argtypes = []
    exe.skryb_host_release_mutex.restype = None
    exe.skryb_host_handoff_tray.argtypes = []
    exe.skryb_host_handoff_tray.restype = None
    exe.skryb_host_held_shortcut.argtypes = [ctypes.POINTER(ctypes.c_int)]
    exe.skryb_host_held_shortcut.restype = ctypes.c_int
    exe.skryb_host_key_is_down.argtypes = [ctypes.c_int]
    exe.skryb_host_key_is_down.restype = ctypes.c_int
    exe.skryb_host_handoff_hotkey.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    exe.skryb_host_handoff_hotkey.restype = ctypes.c_int
    exe.skryb_host_take_preloaded_qasr.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_double),
    ]
    exe.skryb_host_take_preloaded_qasr.restype = ctypes.c_int
    return exe


def host_start_elapsed_seconds() -> float | None:
    """Seconds elapsed since ``Skryb.exe`` entered ``wWinMain``, or None if not under Skryb.exe."""
    exe = _host_module()
    if exe is None:
        return None
    freq = int(exe.skryb_host_qpc_freq())
    start = int(exe.skryb_host_start_qpc())
    if freq <= 0 or start <= 0:
        return None
    now = ctypes.c_int64(0)
    ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(now))
    return max(0.0, (now.value - start) / freq)


def early_tray_ms() -> float | None:
    """Milliseconds from ``wWinMain`` to the native early tray icon appearing, or None."""
    exe = _host_module()
    if exe is None:
        return None
    freq = int(exe.skryb_host_qpc_freq())
    start = int(exe.skryb_host_start_qpc())
    tray = int(exe.skryb_host_early_tray_qpc())
    if freq <= 0 or start <= 0 or tray <= 0:
        return None
    return max(0.0, (tray - start) * 1000.0 / freq)


def host_owns_mutex() -> bool:
    exe = _host_module()
    return bool(exe is not None and exe.skryb_host_owns_mutex())


def release_host_mutex() -> None:
    exe = _host_module()
    if exe is not None:
        exe.skryb_host_release_mutex()


def handoff_early_tray() -> None:
    """Remove the C host's placeholder tray icon right as Python's tray takes over."""
    exe = _host_module()
    if exe is not None:
        exe.skryb_host_handoff_tray()


def early_held_shortcut() -> tuple[int, ...]:
    """The keys of a dictation shortcut that is down while only the C host listens; it swallowed the last one."""
    exe = _host_module()
    if exe is None:
        return ()
    vks = (ctypes.c_int * _MOST_KEYS_IN_A_SHORTCUT)()
    return tuple(vks[:exe.skryb_host_held_shortcut(vks)])


def early_key_is_down(vk: int) -> bool:
    """Whether *vk* was down when the C host heard its last key."""
    exe = _host_module()
    return bool(exe is not None and exe.skryb_host_key_is_down(vk))


def handoff_early_hotkey() -> EarlyHotkeyHandoff:
    """Unhook the C host's early keyboard hook and return any presses queued during boot."""
    exe = _host_module()
    if exe is None:
        return EarlyHotkeyHandoff(False, 0, 0, False)
    activations = ctypes.c_int(0)
    deactivations = ctypes.c_int(0)
    open_settings = ctypes.c_int(0)
    had_ui = bool(
        exe.skryb_host_handoff_hotkey(
            ctypes.byref(activations),
            ctypes.byref(deactivations),
            ctypes.byref(open_settings),
        )
    )
    return EarlyHotkeyHandoff(
        had_early_ui=had_ui,
        dictate_activations=activations.value,
        dictate_deactivations=deactivations.value,
        open_settings_requested=bool(open_settings.value),
    )


def take_preloaded_qasr(packed_path: Path) -> PreloadedQasr | None:
    """Claim an in-flight or finished native ``qasr.dll`` load for *packed_path*, if any."""
    exe = _host_module()
    if exe is None:
        return None
    normalized = os.path.normpath(str(packed_path)).encode("utf-8")
    dll = ctypes.c_void_p(0)
    engine = ctypes.c_void_p(0)
    load_ms = ctypes.c_double(0.0)
    ok = exe.skryb_host_take_preloaded_qasr(
        normalized, ctypes.byref(dll), ctypes.byref(engine), ctypes.byref(load_ms),
    )
    if not ok or not dll.value or not engine.value:
        return None
    return PreloadedQasr(
        dll_handle=int(dll.value),
        engine_handle=int(engine.value),
        load_ms=float(load_ms.value),
    )
