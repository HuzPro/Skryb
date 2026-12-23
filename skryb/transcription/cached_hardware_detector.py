import importlib.metadata
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import cast

from skryb.core.build_info import app_version
from skryb.core.config import ConfigurationStore
from skryb.transcription.driver_hardware_detector import failed_card
from skryb.transcription.engine_types import (
    ALL_HARDWARE_KINDS,
    HardwareKind,
    HardwareProfile,
)
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.native_engine_dll import hip_runtimes

_logger = logging.getLogger(__name__)

_KIND_KEY = "hardware.probe.kind"
_DEVICE_NAME_KEY = "hardware.probe.device_name"
_GFX_ARCH_KEY = "hardware.probe.gfx_arch"
_FINGERPRINT_KEY = "hardware.probe.fingerprint"
_PYTORCH_KEY = "hardware.probe.pytorch"
_PROBLEM_KEY = "hardware.probe.problem"
_HIP_RUNTIME_KEY = "hardware.probe.hip_runtime"
_HIP_DEVICE_KEY = "hardware.probe.hip_device"
_HIP_RUNTIMES_KEY = "hardware.probe.hip_runtimes"  # the copies there were to try the card with
# The Skryb that last tried the card, None once an engine failed on it. Skryb.exe loads early only where this is its own version.
_CHECKED_BY_KEY = "hardware.probe.checked_by"


class CachedHardwareDetector(HardwareDetector):
    """Remembers the GPU probe in config until a display adapter, its driver or Skryb itself changes.

    Trying a card takes a second and asking PyTorch up to ~19 s on a ROCm
    install, yet the answer only changes with those. The display-adapter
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
        driver: Callable[..., HardwareProfile | None] = lambda: None,
        has_npu: Callable[[], bool] = lambda: False,
    ) -> None:
        self._inner = inner
        self._config = config
        self._fingerprint = fingerprint
        self._npu = npu
        self._driver = driver  # the card the native engines run on, tried in a process of its own
        self._has_npu = has_npu
        self._forgotten = False

    def detect(self) -> HardwareProfile:
        known = self.detect_without_pytorch()
        if known is not None:
            return known
        profile = self._inner.detect()
        self._remember(profile, self._fingerprint())
        return self._with_npu(profile)

    def detect_without_pytorch(self) -> HardwareProfile | None:
        """The remembered card or, once per Skryb version, what trying it says; None when only PyTorch can tell."""
        fingerprint = self._fingerprint()
        profile = self._remembered(fingerprint)
        if not self._tried(fingerprint):
            profile = self._driver() or profile
            self._remember(profile, fingerprint)
        return None if profile is None else self._with_npu(profile)

    def forget_trial(self) -> None:
        """For the next start. This one goes on with the card, which the engine that takes over asks for in a moment."""
        self._forgotten = True
        self._config.set(_CHECKED_BY_KEY, None)
        self._save()

    def tried_amds_runtime(self) -> bool:
        return "installed" in (self._config.get(_HIP_RUNTIMES_KEY) or ())

    def remember(self, profile: HardwareProfile | None) -> None:
        self._remember(profile, self._fingerprint())

    def leave_card(self) -> None:
        """A card that passed its trial keeps taking Skryb down once a model loads on it. It counts as failed, unless it
        also passes with AMD's other runtime."""
        fingerprint = self._fingerprint()
        card = self._remembered(fingerprint)
        crashed_an_older_skryb = self._config.get(_CHECKED_BY_KEY) not in (None, app_version())
        if card is not None and card.kind != "cpu" and not crashed_an_older_skryb:
            _logger.warning("Loading a model on %s ended Skryb twice in a row (AMD's runtime: %s)", card.device_name, card.hip_runtime)
            again = self._driver(card.hip_runtime) if card.hip_runtime else None
            passed = again is not None and again.kind != "cpu"
            self._remember(again if passed else failed_card(card.device_name, "crashed"), fingerprint)

    def peek(self) -> HardwareProfile | None:
        profile = self._remembered(self._fingerprint()) or self._inner.peek()
        return None if profile is None else self._with_npu(profile)

    def _with_npu(self, profile: HardwareProfile) -> HardwareProfile:
        return replace(profile, npu=self._npu(), has_npu=self._has_npu())

    def _tried(self, fingerprint: str) -> bool:
        same_card = fingerprint != "" and self._config.get(_FINGERPRINT_KEY) == fingerprint
        return same_card and (self._forgotten or self._config.get(_CHECKED_BY_KEY) == app_version())

    def _remembered(self, fingerprint: str) -> HardwareProfile | None:
        if not fingerprint or self._config.get(_FINGERPRINT_KEY) != fingerprint:
            return None
        kind = self._config.get(_KIND_KEY)
        if kind not in ALL_HARDWARE_KINDS:
            return None
        if kind == "cpu" and _pytorch_version() not in (None, self._config.get(_PYTORCH_KEY)):
            return None  # "no card" may only have been the answer of the PyTorch before this one
        gfx_arch = self._config.get(_GFX_ARCH_KEY)
        if kind == "nvidia_cuda" and gfx_arch is None:
            return None  # remembered before NVIDIA probes recorded the compute capability
        return HardwareProfile(
            kind=cast(HardwareKind, kind),
            device_name=str(self._config.get(_DEVICE_NAME_KEY, "")),
            gfx_arch=None if gfx_arch is None else str(gfx_arch),
            problem=self._config.get(_PROBLEM_KEY),
            hip_runtime=self._config.get(_HIP_RUNTIME_KEY),
            hip_device=self._config.get(_HIP_DEVICE_KEY),
        )

    def _remember(self, profile: HardwareProfile | None, fingerprint: str) -> None:
        """Save *profile* or, when it is None, only that this Skryb tried and left the question to PyTorch."""
        if not fingerprint:
            return
        self._config.set(_KIND_KEY, profile and profile.kind)
        self._config.set(_DEVICE_NAME_KEY, profile and profile.device_name)
        self._config.set(_GFX_ARCH_KEY, profile and profile.gfx_arch)
        self._config.set(_PROBLEM_KEY, profile and profile.problem)
        self._config.set(_HIP_RUNTIME_KEY, profile and profile.hip_runtime)
        self._config.set(_HIP_DEVICE_KEY, profile and profile.hip_device)
        self._config.set(_HIP_RUNTIMES_KEY, list(hip_runtimes()))
        self._config.set(_FINGERPRINT_KEY, fingerprint)
        self._config.set(_PYTORCH_KEY, _pytorch_version())
        self._config.set(_CHECKED_BY_KEY, app_version())
        self._save()

    def _save(self) -> None:
        try:
            self._config.save()
        except OSError:
            _logger.warning("Could not save the hardware probe", exc_info=True)


def _pytorch_version() -> str | None:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
