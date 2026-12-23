import ctypes
import sys

import pytest

from skryb.core import full_speed


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows setting")
def test_windows_records_that_skryb_must_not_be_slowed_down_behind_other_apps() -> None:
    assert full_speed.stay_at_full_speed()

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    recorded = full_speed._Throttling(version=1)
    if not kernel32.GetProcessInformation(
        kernel32.GetCurrentProcess(), full_speed._PROCESS_POWER_THROTTLING, ctypes.byref(recorded), ctypes.sizeof(recorded),
    ):
        pytest.skip("Windows Server 2022, which GitHub runs, takes the setting but doesn't say what it recorded")
    assert (recorded.control, recorded.state) == (full_speed._EXECUTION_SPEED, 0)


def test_other_systems_are_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    assert full_speed.stay_at_full_speed() is False
