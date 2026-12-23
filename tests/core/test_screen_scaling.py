import ctypes
import subprocess
import sys
from types import SimpleNamespace

import pytest

from skryb.core.screen_scaling import monitor_scale

_SHOW_AWARENESS = """
import ctypes
from ctypes import wintypes
from skryb.core.screen_scaling import become_dpi_aware

user32 = ctypes.windll.user32
user32.GetThreadDpiAwarenessContext.restype = wintypes.HANDLE
user32.AreDpiAwarenessContextsEqual.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
become_dpi_aware()
become_dpi_aware()
print(user32.AreDpiAwarenessContextsEqual(user32.GetThreadDpiAwarenessContext(), wintypes.HANDLE(-4)))
"""


def _windows_with_screens(monkeypatch: pytest.MonkeyPatch, dpi_of: dict[int, int]) -> None:
    def get_dpi_for_monitor(monitor, _kind, across, down) -> int:
        dpi = dpi_of.get(monitor.value)
        if dpi is None:
            return -2147024809  # E_INVALIDARG
        across._obj.value = down._obj.value = dpi
        return 0

    shcore = SimpleNamespace(GetDpiForMonitor=get_dpi_for_monitor)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(shcore=shcore), raising=False)


def test_each_screen_has_its_own_scaling(monkeypatch) -> None:
    _windows_with_screens(monkeypatch, {65537: 96, 65539: 144, 65541: 216})

    assert [monitor_scale(monitor) for monitor in (65537, 65539, 65541)] == [1.0, 1.5, 2.25]


def test_a_screen_that_was_just_unplugged_counts_as_100_percent(monkeypatch) -> None:
    _windows_with_screens(monkeypatch, {65537: 144})

    assert monitor_scale(65539) == 1.0


def test_a_windows_that_cannot_say_counts_as_100_percent(monkeypatch) -> None:
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(), raising=False)

    assert monitor_scale(65537) == 1.0


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_windows_leaves_scaling_to_skryb_on_every_screen_even_when_it_is_told_twice() -> None:
    shown = subprocess.run([sys.executable, "-c", _SHOW_AWARENESS], capture_output=True, text=True, timeout=60)

    assert shown.stdout.strip() == "1", shown.stderr
