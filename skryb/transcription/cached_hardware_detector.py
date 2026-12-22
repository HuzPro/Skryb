import importlib.metadata
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import cast

from skryb.core.config import ConfigurationStore
from skryb.transcription.engine_types import (
    ALL_HARDWARE_KINDS,
    HardwareKind,
    HardwareProfile,
)
from skryb.transcription.hardware_detector import HardwareDetector

_logger = logging.getLogger(__name__)

_KIND_KEY = "hardware.probe.kind"
_DEVICE_NAME_KEY = "hardware.probe.device_name"
_GFX_ARCH_KEY = "hardware.probe.gfx_arch"
_FINGERPRINT_KEY = "hardware.probe.fingerprint"
_PYTORCH_KEY = "hardware.probe.pytorch"


class CachedHardwareDetector(HardwareDetector):
    """Remembers the GPU probe in config until the display adapters change.

    A cold probe imports torch, which takes up to ~19 s on a ROCm install,
    yet the answer only changes when the GPU does. The display-adapter
    fingerprint stands in for "same GPU as last time"; an empty one means
    that cannot be told, so nothing is remembered or reused. The NPU is
    read fresh every time: a registry lookup, cheaper than remembering it.
    """

    def __init__(
        self,
        inner: HardwareDetector,
        config: ConfigurationStore,
        fingerprint: Callable[[], str],
        npu: Callable[[], str | None],
        driver: Callable[[], HardwareProfile | None] = lambda: None,
    ) -> None:
        self._inner = inner
        self._config = config
        self._fingerprint = fingerprint
        self._npu = npu
        self._driver = driver  # the graphics driver's own answer: 20 ms, so it is asked first and never outdated

    def detect(self) -> HardwareProfile:
        fingerprint = self._fingerprint()
        remembered = self._remembered(fingerprint)
        profile = self._driver() or remembered or self._inner.detect()
        if fingerprint and profile != remembered:
            self._remember(profile, fingerprint)
        return self._with_npu(profile)

    def peek(self) -> HardwareProfile | None:
        profile = self._driver() or self._inner.peek() or self._remembered(self._fingerprint())
        return None if profile is None else self._with_npu(profile)

    def _with_npu(self, profile: HardwareProfile) -> HardwareProfile:
        return replace(profile, npu=self._npu())

    def _remembered(self, fingerprint: str) -> HardwareProfile | None:
        if not fingerprint or self._config.get(_FINGERPRINT_KEY) != fingerprint:
            return None
        kind = self._config.get(_KIND_KEY)
        if kind not in ALL_HARDWARE_KINDS:
            return None
        if kind == "cpu" and self._config.get(_PYTORCH_KEY) != _pytorch_version():
            return None  # "no card" may only have been that PyTorch's answer
        gfx_arch = self._config.get(_GFX_ARCH_KEY)
        if kind == "nvidia_cuda" and gfx_arch is None:
            return None  # remembered before NVIDIA probes recorded the compute capability
        return HardwareProfile(
            kind=cast(HardwareKind, kind),
            device_name=str(self._config.get(_DEVICE_NAME_KEY, "")),
            gfx_arch=None if gfx_arch is None else str(gfx_arch),
        )

    def _remember(self, profile: HardwareProfile, fingerprint: str) -> None:
        self._config.set(_KIND_KEY, profile.kind)
        self._config.set(_DEVICE_NAME_KEY, profile.device_name)
        self._config.set(_GFX_ARCH_KEY, profile.gfx_arch)
        self._config.set(_FINGERPRINT_KEY, fingerprint)
        self._config.set(_PYTORCH_KEY, _pytorch_version())
        try:
            self._config.save()
        except OSError:
            _logger.warning("Could not save the hardware probe", exc_info=True)


def _pytorch_version() -> str | None:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
