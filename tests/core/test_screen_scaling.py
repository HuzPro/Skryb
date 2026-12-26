import ctypes
from types import SimpleNamespace

import pytest

from skryb.core.screen_scaling import primary_monitor_scale


def _windows_with_primary_screen(monkeypatch: pytest.MonkeyPatch, dpi_of: dict[int, int], primary: int) -> None:
    def get_dpi_for_monitor(monitor, _kind, across, down) -> int:
        dpi = dpi_of.get(monitor.value)
        if dpi is None:
            return -2147024809  # E_INVALIDARG
        across._obj.value = down._obj.value = dpi
        return 0

    shcore = SimpleNamespace(GetDpiForMonitor=get_dpi_for_monitor)
    user32 = SimpleNamespace(MonitorFromPoint=lambda _pt, _flags: primary)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(shcore=shcore, user32=user32), raising=False)


def test_primary_monitor_scale_reads_the_primary_screens_dpi(monkeypatch: pytest.MonkeyPatch) -> None:
    _windows_with_primary_screen(monkeypatch, {65539: 144}, primary=65539)

    assert primary_monitor_scale() == 1.5


def test_primary_monitor_scale_falls_back_to_one_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(), raising=False)

    assert primary_monitor_scale() == 1.0
