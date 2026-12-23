"""What a Radeon or an NPU needs besides Skryb comes by itself, and is used without a restart."""

import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from skryb.downloads.archives import InstallError
from skryb.downloads.chunked_file_downloader import STILL_IN_USE
from skryb.transcription import amd_runtime, cached_hardware_detector, engine_factory, hardware_files
from skryb.transcription.cached_hardware_detector import CachedHardwareDetector
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.hardware_files import HardwareFiles, delete_unneeded_amds_runtime
from tests.fakes.amd_package import RUNTIME, AmdsServer
from tests.fakes.config import FakeConfig
from tests.fakes.hardware import FakeHardwareDetector

_RX_6600 = HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032", hip_runtime="installed", hip_device="0")
_WAITS_FOR_AMDS = HardwareProfile("cpu", "CPU", None, problem="Skryb needs another 44 MB to use your AMD Radeon RX 6600.")
_NO_CARD = HardwareProfile("cpu", "CPU", None)
_CORE_SERIES_3 = HardwareProfile("cpu", "CPU", None, npu="FD3E", has_npu=True)
_CORE_ULTRA = HardwareProfile("cpu", "CPU", None, has_npu=True)


class PC:
    """One with *found* in its last trial, and what happened to it since."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._monkeypatch = monkeypatch
        self.runtime = tmp_path / "amd-runtime" / "bin"
        self.waited: list[float] = []
        self.used: list[HardwareProfile | None] = []
        self.registry = MagicMock()
        self.settings = FakeConfig()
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

    def comes_from_intel(self, tmp_path: Path) -> list[Path]:
        """OpenVINO can be downloaded, and is found once it has been; where it was put."""
        brought: list[Path] = []
        find_spec = importlib.util.find_spec
        self._monkeypatch.setattr(
            importlib.util, "find_spec", lambda name, *rest: (MagicMock() if brought else None) if name == "openvino" else find_spec(name, *rest),
        )
        self._monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda engine: Path(f"{engine}_cpu_avx2.dll"))
        self._monkeypatch.setattr(hardware_files, "openvino_job", lambda models_dir, _downloader: SimpleNamespace(
            job_id="openvino", archives=[SimpleNamespace(url="https://example.org/openvino.whl")], done=bool(brought),
            run=lambda *_: brought.append(models_dir),
        ))
        return brought

    def files(self, tmp_path: Path) -> HardwareFiles:
        def then() -> None:
            self.told += 1

        return HardwareFiles(tmp_path, self.settings, self.detector, self.registry, then)

    def goes_on(self, tmp_path: Path) -> None:
        self.files(tmp_path).bring()
        self.is_through()

    def is_through(self) -> None:
        """Until nothing more happens in the background."""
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


@pytest.mark.parametrize(("npu", "model", "engine", "comes"), [
    (_CORE_SERIES_3, "phonon-2.5-english", "auto", True),
    (_CORE_ULTRA, "phonon-2.5-english", "auto", False),  # the processor is faster there
    (_CORE_ULTRA, "parakeet-ultra", "auto", True),
    (_CORE_ULTRA, "qwen3-asr-1.7b", "auto", True),
    (_CORE_ULTRA, "phonon-2.5-english", "openvino_parakeet", True),
    (_CORE_SERIES_3, "parakeet-ultra", "cpu_parakeet", False),
])
def test_a_pc_with_an_npu_gets_openvino_once_when_its_model_runs_best_there(
    pc: PC, tmp_path: Path, npu: HardwareProfile, model: str, engine: str, comes: bool,
) -> None:
    pc.has(None, npu)
    pc.settings = FakeConfig({"transcription.model_size": model, "transcription.engine": engine})
    brought = pc.comes_from_intel(tmp_path)

    pc.goes_on(tmp_path)
    pc.goes_on(tmp_path)

    assert brought == [tmp_path] * comes
    assert pc.registry.update.call_count == pc.told == comes


def test_a_model_chosen_later_that_runs_best_on_the_npu_has_openvino_brought_then(pc: PC, tmp_path: Path) -> None:
    pc.has(None, _CORE_ULTRA)
    pc.settings = FakeConfig({"transcription.model_size": "phonon-2.5-english"})
    brought, files = pc.comes_from_intel(tmp_path), pc.files(tmp_path)
    files.model_loads()
    files.model_has_loaded()
    pc.is_through()
    assert brought == []

    pc.settings.set("transcription.model_size", "qwen3-asr-1.7b")
    files.model_loads()
    files.model_has_loaded()
    pc.is_through()

    assert (brought, pc.told) == ([tmp_path], 1)


@pytest.mark.parametrize("what", ["AMD's runtime", "OpenVINO"])
def test_what_the_first_setup_had_begun_to_fetch_and_came_while_the_model_loaded_is_used_right_after(pc: PC, tmp_path: Path, what: str) -> None:
    if what == "OpenVINO":
        pc.has(None, _CORE_SERIES_3)
        pc.comes_from_intel(tmp_path)
    files = pc.files(tmp_path)
    files.model_loads()
    pc.goes_on(tmp_path)  # setup's
    assert pc.told == 1

    files.model_has_loaded()
    assert pc.told == 2

    files.model_loads()
    files.model_has_loaded()
    pc.is_through()
    assert pc.told == 2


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
