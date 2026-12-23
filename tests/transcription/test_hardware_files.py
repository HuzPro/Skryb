"""What a Radeon or an NPU needs besides Skryb comes by itself, and is used without a restart."""

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from skryb.downloads.archives import InstallError
from skryb.downloads.chunked_file_downloader import STILL_IN_USE
from skryb.transcription import amd_runtime, cached_hardware_detector, hardware_files
from skryb.transcription.cached_hardware_detector import CachedHardwareDetector
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.hardware_files import bring_what_the_hardware_needs, delete_unneeded_amds_runtime
from tests.fakes.amd_package import RUNTIME, AmdsServer
from tests.fakes.config import FakeConfig
from tests.fakes.hardware import FakeHardwareDetector

_RX_6600 = HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032", hip_runtime="installed", hip_device="0")
_WAITS_FOR_AMDS = HardwareProfile("cpu", "CPU", None, problem="Skryb needs another 44 MB to use your AMD Radeon RX 6600.")
_NO_CARD = HardwareProfile("cpu", "CPU", None)
_CORE_ULTRA = HardwareProfile("cpu", "CPU", None, npu="FD3E", has_npu=True)


class PC:
    """One with *found* in its last trial, and what happened to it since."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._monkeypatch = monkeypatch
        self.runtime = tmp_path / "amd-runtime" / "bin"
        self.waited: list[float] = []
        self.used: list[HardwareProfile | None] = []
        self.registry = MagicMock()
        self.told = 0
        self.comes_from(AmdsServer())
        self.has("AMD Radeon RX 6600", _WAITS_FOR_AMDS)
        monkeypatch.setattr(hardware_files, "time", SimpleNamespace(sleep=self.waited.append))
        monkeypatch.setattr(hardware_files, "card_with_amds_runtime", lambda: _RX_6600 if self.runtime.exists() else _NO_CARD)
        monkeypatch.setattr(hardware_files, "use_card", self.used.append)

    def comes_from(self, server: AmdsServer) -> AmdsServer:
        server.stands_in_for_amds(self._monkeypatch, amd_runtime, self.runtime)
        self._monkeypatch.setattr(hardware_files, "_http_client", lambda: server)
        return server

    def has(self, radeon: str | None, found: HardwareProfile, runtimes: tuple[str, ...] = ()) -> None:
        self._monkeypatch.setattr(hardware_files, "radeon_here", lambda: radeon)
        self._monkeypatch.setattr(cached_hardware_detector, "hip_runtimes", lambda: dict.fromkeys(runtimes))
        self.detector = CachedHardwareDetector(
            FakeHardwareDetector(_NO_CARD, probed=False), FakeConfig(), lambda: "AMD Radeon RX 6600 32.0.21045.2", lambda: found.npu,
            lambda: found, lambda: found.has_npu,
        )
        self.detector.detect()

    def goes_on(self, tmp_path: Path) -> None:
        """Until nothing more happens in the background."""
        def then() -> None:
            self.told += 1

        bring_what_the_hardware_needs(tmp_path, self.detector, self.registry, then)
        for thread in threading.enumerate():
            if thread.name == "hardware-files":
                thread.join(30)


@pytest.fixture
def pc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PC:
    return PC(monkeypatch, tmp_path)


def test_a_radeon_gets_what_its_driver_lacks_and_is_used_without_a_restart(pc: PC, tmp_path: Path) -> None:
    assert pc.detector.peek() == _WAITS_FOR_AMDS

    pc.goes_on(tmp_path)

    assert sorted(path.name for path in pc.runtime.iterdir()) == sorted(RUNTIME)
    assert pc.detector.peek() == _RX_6600
    assert (pc.used, pc.told, pc.waited) == ([_RX_6600], 1, [])


def test_without_internet_it_looks_once_a_minute_and_goes_on_by_itself(pc: PC, tmp_path: Path) -> None:
    pc.comes_from(AmdsServer(offline=300))

    pc.goes_on(tmp_path)

    assert pc.waited == [60.0] * 300
    assert (pc.detector.peek(), pc.told) == (_RX_6600, 1)


def test_one_that_came_just_before_skryb_was_closed_is_tried_at_the_next_start(pc: PC, tmp_path: Path) -> None:
    pc.runtime.mkdir(parents=True)
    (pc.runtime / "amdhip64_7.dll").touch()
    pc.comes_from(AmdsServer(offline=300))

    pc.goes_on(tmp_path)

    assert (pc.detector.peek(), pc.told, pc.waited) == (_RX_6600, 1, [])


def test_a_package_that_amd_has_changed_is_fetched_once_and_not_again_before_the_next_start(pc: PC, tmp_path: Path) -> None:
    server = pc.comes_from(AmdsServer())
    server.has_another_build()

    pc.goes_on(tmp_path)

    assert (pc.told, pc.waited, pc.runtime.exists()) == (0, [], False)
    assert pc.detector.peek() == _WAITS_FOR_AMDS


@pytest.mark.parametrize("failure", [OSError(28, "No space left on device"), InstallError(STILL_IN_USE)])
def test_after_any_other_trouble_it_tries_again_and_less_and_less_often(
    pc: PC, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: Exception,
) -> None:
    trouble: list[Exception] = [failure] * 8
    real = hardware_files.amd_runtime_job

    def job(http: AmdsServer) -> SimpleNamespace:
        whole = real(http)

        def run(*arguments: object) -> None:
            if trouble:
                raise trouble.pop()
            whole.run(*arguments)  # type: ignore[arg-type]

        return SimpleNamespace(job_id=whole.job_id, archives=whole.archives, done=False, run=run)

    monkeypatch.setattr(hardware_files, "amd_runtime_job", job)

    pc.goes_on(tmp_path)

    assert pc.waited == [60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3600.0, 3600.0]
    assert (pc.detector.peek(), pc.told) == (_RX_6600, 1)


@pytest.mark.parametrize(("radeon", "found", "runtimes"), [
    ("AMD Radeon RX 9070 XT", HardwareProfile("amd_rocm", "AMD Radeon RX 9070 XT", "gfx1201", hip_runtime="driver", hip_device="0"), ("driver",)),
    (None, HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89"), ()),
    (None, _NO_CARD, ()),
    ("AMD Radeon RX 6600", HardwareProfile("cpu", "CPU", None, problem="Its driver was too old."), ("installed",)),
])
def test_a_pc_that_needs_nothing_or_has_tried_it_fetches_nothing(
    pc: PC, tmp_path: Path, radeon: str | None, found: HardwareProfile, runtimes: tuple[str, ...],
) -> None:
    pc.has(radeon, found, runtimes)
    server = pc.comes_from(AmdsServer())

    pc.goes_on(tmp_path)

    assert (server.asked_for, pc.told, pc.used) == ([], 0, [])


@pytest.mark.parametrize("is_here", [True, False])
def test_a_pc_with_an_npu_gets_openvino_unless_it_has_it(pc: PC, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, is_here: bool) -> None:
    pc.has(None, _CORE_ULTRA)
    ran: list[Path] = []
    monkeypatch.setattr(hardware_files, "openvino_job", lambda models_dir, _downloader: SimpleNamespace(
        job_id="openvino", archives=[SimpleNamespace(url="https://example.org/openvino.whl")], done=is_here, run=lambda *_: ran.append(models_dir),
    ))

    pc.goes_on(tmp_path)

    assert ran == ([] if is_here else [tmp_path])
    assert pc.registry.update.call_count == pc.told == len(ran)


@pytest.mark.parametrize(("hardware", "stays"), [
    (_RX_6600, True),
    (HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032", hip_runtime="driver", hip_device="0"), False),
    (HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 5070", "sm_120"), False),
    (_WAITS_FOR_AMDS, True),  # a driver that has no use for it today can have one tomorrow
    (None, True),
])
def test_it_is_deleted_once_the_card_in_this_pc_does_without(tmp_path: Path, hardware: HardwareProfile | None, stays: bool) -> None:
    runtime = tmp_path / "amd-runtime" / "bin" / "amdhip64_7.dll"
    runtime.parent.mkdir(parents=True)
    runtime.touch()

    delete_unneeded_amds_runtime(tmp_path, hardware)

    assert (tmp_path / "amd-runtime").exists() is stays
