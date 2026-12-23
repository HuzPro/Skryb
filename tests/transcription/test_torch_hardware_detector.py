import importlib.metadata
import sys
import types

import pytest

from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.torch_hardware_detector import TorchHardwareDetector, gpu_pytorch_installed, pytorch_runs_on


def _fake_torch(
    *,
    hip_version: str | None = None,
    cuda_available: bool = True,
    device_name: str = "GPU",
    gfx_arch: str = "",
    compute_capability: tuple[int, int] = (8, 9),
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        version=types.SimpleNamespace(hip=hip_version),
        cuda=types.SimpleNamespace(
            get_arch_list=lambda: ["sm_80", "sm_120", "gfx1200"],
            is_available=lambda: cuda_available,
            get_device_name=lambda idx: device_name,
            get_device_properties=lambda idx: types.SimpleNamespace(
                name=device_name, gcnArchName=gfx_arch,
                major=compute_capability[0], minor=compute_capability[1],
            ),
        ),
    )


class TestTorchHardwareDetector:
    def test_should_implement_hardware_detector_interface(self):
        detector = TorchHardwareDetector(torch_loader=lambda: None)

        assert isinstance(detector, HardwareDetector)

    def test_should_return_cpu_profile_when_torch_unavailable(self):
        detector = TorchHardwareDetector(torch_loader=lambda: None)

        profile = detector.detect()

        assert profile.kind == "cpu"
        assert profile.device_name == "CPU"
        assert profile.gfx_arch is None

    def test_should_return_cpu_profile_when_torch_loader_raises(self):
        def raising_loader() -> object | None:
            raise RuntimeError("torch import blew up")

        detector = TorchHardwareDetector(torch_loader=raising_loader)

        profile = detector.detect()

        assert profile.kind == "cpu"

    def test_should_return_cpu_when_cuda_not_available(self):
        fake = _fake_torch(cuda_available=False)
        detector = TorchHardwareDetector(torch_loader=lambda: fake)

        profile = detector.detect()

        assert profile.kind == "cpu"

    def test_should_detect_nvidia_cuda(self):
        fake = _fake_torch(
            hip_version=None,
            device_name="NVIDIA GeForce RTX 4090",
        )
        detector = TorchHardwareDetector(torch_loader=lambda: fake)

        profile = detector.detect()

        assert profile.kind == "nvidia_cuda"
        assert profile.device_name == "NVIDIA GeForce RTX 4090"
        assert profile.gfx_arch == "sm_89"

    def test_should_name_an_rtx_50_card_by_its_compute_capability(self):
        fake = _fake_torch(device_name="NVIDIA GeForce RTX 5060", compute_capability=(12, 0))
        detector = TorchHardwareDetector(torch_loader=lambda: fake)

        assert detector.detect().gfx_arch == "sm_120"

    @pytest.mark.parametrize("named", ["gfx1200", "gfx1200:sramecc-:xnack-"])
    def test_should_detect_amd_rocm_with_gfx_arch(self, named):
        fake = _fake_torch(
            hip_version="6.2.0",
            device_name="AMD Radeon RX 9060 XT",
            gfx_arch=named,
        )
        detector = TorchHardwareDetector(torch_loader=lambda: fake)

        profile = detector.detect()

        assert profile.kind == "amd_rocm"
        assert profile.device_name == "AMD Radeon RX 9060 XT"
        assert profile.gfx_arch == "gfx1200"

    @pytest.mark.parametrize("card", ["gfx1103", "gfx1032", "gfx1010:xnack-"])
    def test_an_amd_card_this_pytorch_has_no_code_for_counts_as_no_card(self, card):
        fake = _fake_torch(hip_version="7.2.1", device_name="AMD Radeon 780M Graphics", gfx_arch=card)

        assert TorchHardwareDetector(torch_loader=lambda: fake).detect().kind == "cpu"

    @pytest.mark.parametrize(("capability", "kind"), [
        ((6, 1), "cpu"),            # GTX 10: dropped from today's CUDA builds
        ((7, 5), "cpu"),            # RTX 20 with a build that starts at 8.0
        ((8, 0), "nvidia_cuda"),
        ((8, 9), "nvidia_cuda"),    # 8.0 code runs on every later 8.x
        ((12, 1), "nvidia_cuda"),
        ((13, 0), "cpu"),
    ])
    def test_an_nvidia_card_counts_only_when_this_pytorch_has_code_for_it(self, capability, kind):
        fake = _fake_torch(device_name="NVIDIA GeForce", compute_capability=capability)

        assert TorchHardwareDetector(torch_loader=lambda: fake).detect().kind == kind


def _install_pytorch(monkeypatch: pytest.MonkeyPatch, version: str | None, platform: str) -> None:
    def installed(_name: str) -> str:
        if version is None:
            raise importlib.metadata.PackageNotFoundError
        return version

    monkeypatch.setattr(importlib.metadata, "version", installed)
    monkeypatch.setattr(sys, "platform", platform)


@pytest.mark.parametrize(("version", "platform", "for_a_card"), [
    ("2.14.1+cu130", "win32", True),
    ("2.9.1+rocm7.2.1", "win32", True),
    ("2.15.0", "win32", False),      # what pip takes from PyPI on Windows
    ("2.14.1+cpu", "win32", False),
    ("2.15.0", "linux", True),
    ("2.15.0+cpu", "linux", False),
    (None, "win32", False),
])
def test_a_pytorch_for_graphics_cards_is_told_from_its_version(monkeypatch, version, platform, for_a_card):
    _install_pytorch(monkeypatch, version, platform)

    assert gpu_pytorch_installed() is for_a_card


@pytest.mark.parametrize(("version", "platform", "card", "runs"), [
    ("2.14.1+cu130", "win32", "sm_89", True),
    ("2.14.1+cu130", "win32", "sm_61", False),           # a GTX 1080, which Skryb's own engines do run on
    ("2.7.1+cu126", "win32", "sm_61", True),             # the older build INSTALL.md names for it
    ("2.9.1+rocm7.2.1", "win32", "gfx1200", True),
    ("2.9.1+rocm7.2.1", "win32", "gfx1032", False),      # an RX 6600
    ("2.9.1+rocm7.2.1", "win32", "sm_89", False),        # the card was swapped, the install wasn't
    ("2.14.1+cu130", "win32", "gfx1200", False),
    ("2.15.0", "win32", "sm_89", False),                 # what pip takes from PyPI on Windows
    ("2.14.1+cpu", "win32", "sm_89", False),
    ("2.15.0", "linux", "sm_89", True),
    ("2.15.0+cpu", "linux", "sm_89", False),
    ("2.12.0+rocm7.2", "linux", "gfx1030", True),
    ("2.9.1+rocm7.2.1", "win32", None, False),           # no card
    (None, "win32", "gfx1200", False),
])
def test_whether_pytorch_runs_on_a_card_is_told_from_its_version(monkeypatch, version, platform, card, runs):
    _install_pytorch(monkeypatch, version, platform)

    kind = "cpu" if card is None else "nvidia_cuda" if card.startswith("sm_") else "amd_rocm"
    assert pytorch_runs_on(HardwareProfile(kind=kind, device_name="card", gfx_arch=card)) is runs
