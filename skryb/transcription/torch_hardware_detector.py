import importlib.metadata
import logging
import sys
from collections.abc import Callable

from skryb.core.rocm_env import prepare_rocm_environment
from skryb.transcription.engine_types import HardwareKind, HardwareProfile
from skryb.transcription.hardware_detector import HardwareDetector


_logger = logging.getLogger(__name__)

TorchLoader = Callable[[], object | None]

# The build of PyTorch in requirements-amd.txt and requirements-nvidia.txt, and the cards it has code for: the RX 7000
# series and newer with the graphics in Ryzen AI processors, and the GTX 16 series and newer.
_BUILDS: dict[HardwareKind, tuple[str, tuple[str, ...]]] = {
    "amd_rocm": ("rocm7.2.1", ("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201")),
    "nvidia_cuda": ("cu130", ("sm_75", "sm_86", "sm_87", "sm_89", "sm_120", "sm_121")),
}


_CPU_PROFILE = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None)


def _import_torch() -> object | None:
    prepare_rocm_environment()
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


class TorchHardwareDetector(HardwareDetector):
    """Probes the GPU through torch, on the first call and only then.

    Importing torch costs over a second, so callers hold the detector and
    ask it when they need an answer rather than probing at startup. The
    first probe's result is kept: the app used to pass one profile
    around, and every consumer still expects the same answer for the
    life of the process.
    """

    def __init__(self, torch_loader: TorchLoader = _import_torch) -> None:
        self._torch_loader = torch_loader
        self._detected: HardwareProfile | None = None

    def detect(self) -> HardwareProfile:
        if self._detected is None:
            self._detected = self._detect_once()
            _logger.info(
                "Detected hardware: %s (%s, gfx=%s)",
                self._detected.kind,
                self._detected.device_name,
                self._detected.gfx_arch,
            )
        return self._detected

    def peek(self) -> HardwareProfile | None:
        return self._detected

    def _detect_once(self) -> HardwareProfile:
        try:
            return self._probe()
        except Exception:
            return _CPU_PROFILE

    def _probe(self) -> HardwareProfile:
        torch = self._torch_loader()
        if torch is None or not torch.cuda.is_available():
            return _CPU_PROFILE
        profile = self._rocm_profile(torch) if torch.version.hip is not None else self._cuda_profile(torch)
        return profile if _has_kernels(torch, profile.gfx_arch or "") else _CPU_PROFILE

    @staticmethod
    def _rocm_profile(torch: object) -> HardwareProfile:
        props = torch.cuda.get_device_properties(0)
        return HardwareProfile(
            kind="amd_rocm",
            device_name=str(props.name),
            gfx_arch=str(props.gcnArchName).split(":")[0] or None,
        )

    @staticmethod
    def _cuda_profile(torch: object) -> HardwareProfile:
        props = torch.cuda.get_device_properties(0)
        return HardwareProfile(
            kind="nvidia_cuda",
            device_name=str(torch.cuda.get_device_name(0)),
            # The compute capability as nvcc names it: an RTX 5060 is "sm_120".
            gfx_arch=f"sm_{props.major}{props.minor}",
        )


def gpu_pytorch_installed() -> bool:
    """Whether the installed PyTorch was built for a graphics card, told from its version without importing it."""
    return _installed_build()[0] is not None


def pytorch_runs_on(hardware: HardwareProfile) -> bool:
    """Whether the installed PyTorch can use this card, told from its version too.

    Of a build Skryb doesn't install itself, such as the older one a GTX 10 needs, only the card's maker is checked.
    """
    maker, build = _installed_build()
    return maker is not None and maker == hardware.kind and (build != _BUILDS[maker][0] or skrybs_pytorch_runs_on(hardware))


def _installed_build() -> tuple[HardwareKind | None, str]:
    """Whose cards the installed PyTorch was built for, and the build's name."""
    try:
        build = importlib.metadata.version("torch").partition("+")[2]
    except importlib.metadata.PackageNotFoundError:
        return None, ""
    # PyPI's Windows wheels have no suffix and are processor-only; on Linux those are the CUDA build.
    if build.startswith("cu") or (not build and sys.platform != "win32"):
        return "nvidia_cuda", build
    return ("amd_rocm" if build.startswith("rocm") else None), build


def skrybs_pytorch_runs_on(hardware: HardwareProfile) -> bool:
    """Whether the PyTorch that Skryb installs has code for this card."""
    return hardware.kind in _BUILDS and (hardware.gfx_arch or "").split(":")[0] in _BUILDS[hardware.kind][1]


def _has_kernels(torch: object, arch: str) -> bool:
    """Whether this PyTorch can run anything on the card: it also lists cards it was not built for."""
    built = torch.cuda.get_arch_list()
    if arch.startswith("sm_"):  # code for 8.6 runs on 8.6 and every later 8.x
        return any(code[:-1] == arch[:-1] and code <= arch for code in built)
    return arch in built
