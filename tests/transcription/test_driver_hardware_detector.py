"""The graphics driver's own answer, read through stand-ins for NVIDIA's and AMD's driver libraries, and what is made
of a card that crashes or hangs when it is tried."""

import ctypes
import json
import os
import sys
from dataclasses import asdict

import pytest

from skryb.transcription import driver_hardware_detector
from skryb.transcription.driver_hardware_detector import (
    _run,
    amd_card,
    checked_card,
    hide_cards,
    native_card,
    nvidia_card,
    try_card,
)
from skryb.transcription.engine_types import HardwareProfile

_RX_6800 = HardwareProfile("amd_rocm", "AMD Radeon RX 6800 XT", "gfx1030")


class _NvidiaDriver:
    def __init__(self, name: bytes = b"NVIDIA GeForce RTX 4060", capability: tuple[int, int] = (8, 9), fails: str = "") -> None:
        self._name, self._capability, self._fails = name, capability, fails

    def cuInit(self, _flags: int) -> int:
        return 100 if self._fails == "cuInit" else 0  # CUDA_ERROR_NO_DEVICE

    def cuDeviceGet(self, device: object, _ordinal: int) -> int:
        return 101 if self._fails == "cuDeviceGet" else 0

    def cuDeviceGetName(self, name: ctypes.Array, _size: int, _device: object) -> int:
        name.value = self._name
        return 0

    def cuDeviceGetAttribute(self, value: object, attribute: int, _device: object) -> int:
        value._obj.value = self._capability[{75: 0, 76: 1}[attribute]]
        return 0


class _AmdDriver:
    def __init__(self, name: bytes = b"AMD Radeon RX 9070 XT", chip: bytes = b"gfx1201", error: int = 0) -> None:
        self._properties = name.ljust(1160, b"\0") + chip
        self._error = error

    def hipGetDevicePropertiesR0600(self, properties: ctypes.Array, _device: int) -> int:
        properties[:len(self._properties)] = self._properties
        return self._error


@pytest.fixture
def drivers(monkeypatch):
    installed: dict[str, object] = {}
    monkeypatch.setattr(driver_hardware_detector, "_library", lambda path: installed.get(path.name))
    monkeypatch.setattr(driver_hardware_detector, "add_rocm_runtime", lambda: None)
    return installed


def test_an_nvidia_card_is_named_by_its_compute_capability(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver()

    assert nvidia_card() == HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89")
    assert native_card() == nvidia_card()


def test_an_amd_card_is_named_by_its_chip(drivers):
    drivers["amdhip64_7.dll"] = _AmdDriver()

    assert amd_card() == HardwareProfile("amd_rocm", "AMD Radeon RX 9070 XT", "gfx1201")
    assert native_card() == amd_card()


def test_a_card_the_native_engines_have_no_code_for_is_left_to_pytorch(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver(b"NVIDIA GeForce GTX 980", (5, 2))
    drivers["amdhip64_7.dll"] = _AmdDriver(b"AMD Radeon(TM) Graphics", b"gfx1036")

    assert native_card() is None


def test_an_amd_card_is_still_found_beside_an_nvidia_card_that_is_too_old(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver(b"NVIDIA GeForce GTX 980", (5, 2))
    drivers["amdhip64_7.dll"] = _AmdDriver(b"AMD Radeon RX 9060 XT", b"gfx1200")

    assert native_card().gfx_arch == "gfx1200"


@pytest.mark.parametrize("installed", [
    {},
    {"nvcuda.dll": _NvidiaDriver(fails="cuInit")},
    {"nvcuda.dll": _NvidiaDriver(fails="cuDeviceGet")},
    {"amdhip64_7.dll": _AmdDriver(error=100)},
])
def test_a_driver_that_is_missing_or_answers_with_an_error_names_no_card(drivers, installed):
    drivers.update(installed)

    assert native_card() is None


@pytest.fixture
def trial(monkeypatch):
    """Sets what the child process printed and how it ended."""
    monkeypatch.setattr(sys, "platform", "win32")

    def ends(*said: str, code: int | None = 0) -> None:
        monkeypatch.setattr(driver_hardware_detector, "_run", lambda _command: (list(said), code))
        checked_card.cache_clear()

    return ends


def test_a_card_that_gets_through_its_trial_is_used(trial):
    trial("started", json.dumps(asdict(_RX_6800)), "passed")

    assert checked_card() == _RX_6800


@pytest.mark.parametrize(("pytorch_is_for_cards", "found"), [(True, None), (False, HardwareProfile("cpu", "CPU", None))])
def test_a_pc_with_no_card_for_the_native_engines_leaves_the_question_only_to_a_pytorch_that_could_find_one(
    trial, monkeypatch, pytorch_is_for_cards, found,
):
    monkeypatch.setattr(driver_hardware_detector, "gpu_pytorch_installed", lambda: pytorch_is_for_cards)
    trial("started", "passed")

    assert checked_card() == found


@pytest.mark.parametrize(("code", "what"), [
    (0xC0000005, "crashed"),
    (-1073740791, "crashed"),
    (None, "stopped responding"),
])
def test_a_card_that_crashes_or_hangs_is_not_used_and_the_reason_names_it(trial, code, what):
    trial("started", json.dumps(asdict(_RX_6800)), "HIP: page fault", code=code)

    assert checked_card() == HardwareProfile(
        "cpu", "CPU", None,
        problem=f"Skryb isn't using your AMD Radeon RX 6800 XT, because its driver {what} when Skryb tried it. "
        "Update the driver, and Skryb will try again.",
    )


def test_a_driver_that_crashes_before_it_names_a_card_is_not_used_either(trial):
    trial("started", code=0xC0000005)

    assert checked_card().kind == "cpu"
    assert checked_card().problem.startswith("Skryb isn't using your graphics card, because")


def test_a_driver_that_only_crashes_once_the_trial_is_over_counts_as_passed(trial):
    trial("started", json.dumps(asdict(_RX_6800)), "passed", code=0xC0000005)

    assert checked_card() == _RX_6800


def test_where_no_child_process_can_run_the_driver_is_asked_in_this_one(trial, drivers):
    drivers["amdhip64_7.dll"] = _AmdDriver()
    trial("[WinError 5] Access is denied", code=None)

    assert checked_card() == amd_card()


def test_the_child_names_the_card_before_it_runs_anything_on_it(drivers, monkeypatch, capsys):
    drivers["amdhip64_7.dll"] = _AmdDriver(b"AMD Radeon RX 6800 XT", b"gfx1030")

    def crash(cuda: bool) -> None:
        raise OSError("exception: access violation reading 0x0000000000000010")

    monkeypatch.setattr(driver_hardware_detector, "_run_self_checks", crash)
    with pytest.raises(OSError, match="access violation"):
        try_card()

    assert capsys.readouterr().out.splitlines() == ["started", json.dumps(asdict(_RX_6800))]


def test_a_child_that_never_ends_is_stopped_and_what_it_said_is_kept(monkeypatch):
    monkeypatch.setattr(driver_hardware_detector, "_CHILD_SECONDS", 3.0)

    said, code = _run([sys.executable, "-c", "import time; print('started', flush=True); time.sleep(60)"])

    assert (said, code) == (["started"], None)


def test_a_child_that_dies_is_reported_with_its_exit_code_and_a_missing_program_with_the_reason(tmp_path):
    said, code = _run([sys.executable, "-c", "import os; print('started', flush=True); os._exit(7)"])
    assert (said, code) == (["started"], 7)

    said, code = _run([str(tmp_path / "no python here.exe")])
    assert len(said) == 1
    assert code is None


def test_a_failed_card_is_hidden_from_pytorch_until_one_passes_and_a_users_own_choice_stays(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    hide_cards(False)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"

    hide_cards(True)
    assert (os.environ["CUDA_VISIBLE_DEVICES"], os.environ["HIP_VISIBLE_DEVICES"]) == ("-1,skryb", "-1,skryb")

    hide_cards(False)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "HIP_VISIBLE_DEVICES" not in os.environ
