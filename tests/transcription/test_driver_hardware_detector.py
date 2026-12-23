"""The graphics driver's own answer, read through stand-ins for NVIDIA's and AMD's driver libraries."""

import ctypes

import pytest

from skryb.transcription import driver_hardware_detector
from skryb.transcription.driver_hardware_detector import amd_card, native_card, nvidia_card
from skryb.transcription.engine_types import HardwareProfile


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
    native_card.cache_clear()
    yield installed
    native_card.cache_clear()


def test_an_nvidia_card_is_named_by_its_compute_capability(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver()

    assert nvidia_card() == HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89")
    assert native_card() == nvidia_card()


def test_an_amd_card_is_named_by_its_chip(drivers):
    drivers["amdhip64_7.dll"] = _AmdDriver()

    assert amd_card() == HardwareProfile("amd_rocm", "AMD Radeon RX 9070 XT", "gfx1201")
    assert native_card() == amd_card()


def test_a_card_the_native_engines_have_no_code_for_is_left_to_pytorch(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver(b"NVIDIA GeForce GTX 1060", (6, 1))
    drivers["amdhip64_7.dll"] = _AmdDriver(b"AMD Radeon(TM) Graphics", b"gfx1036")

    assert native_card() is None


def test_an_amd_card_is_still_found_beside_an_nvidia_card_that_is_too_old(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver(b"NVIDIA GeForce GTX 1060", (6, 1))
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
