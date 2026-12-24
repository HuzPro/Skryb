from dataclasses import dataclass
from typing import Literal, get_args

EngineId = Literal[
    "nano_parakeet", "nemotron_streaming", "native_qwen3_asr", "openvino_parakeet", "native_parakeet", "qwen3_asr",
    "openvino_qwen3_asr", "native_jais_asr", "openvino_jais_asr", "cpu_parakeet", "cpu_qwen3_asr", "native_cohere",
    "cpu_cohere", "openvino_cohere",
]
HardwareKind = Literal["nvidia_cuda", "amd_rocm", "cpu"]
ALL_HARDWARE_KINDS: frozenset[HardwareKind] = frozenset(get_args(HardwareKind))
# Whose copy of AMD's runtime: the one that came with the graphics driver, or the one installed with Skryb.
HipRuntime = Literal["driver", "installed"]


@dataclass(frozen=True)
class HardwareProfile:
    kind: HardwareKind
    device_name: str
    gfx_arch: str | None
    # PCI device ID of an Intel NPU the NPU engine was tuned on, such as "FD3E".
    npu: str | None = None
    # Whether there is an Intel NPU at all, that one or another.
    has_npu: bool = False
    # Why this PC's graphics card isn't used, in a sentence, when trying it crashed or hung its driver.
    problem: str | None = None
    # The copy of AMD's runtime an AMD card passed its trial with, and the card's number there: driver_hardware_detector.use_card.
    hip_runtime: HipRuntime | None = None
    hip_device: str | None = None


@dataclass(frozen=True)
class EngineDescriptor:
    engine_id: EngineId
    display_name: str
    supported_hardware: tuple[HardwareKind, ...]
    base_priority: int
    supports_streaming: bool = False
    # True for engines that ONLY do live streaming (no batch transcription),
    # so the batch model picker can hide their models.
    streaming_only: bool = False
    # Declared, never probed: startup reads this to decide whether to import
    # torch at all, and importing torch to find out would defeat the point.
    # Defaults to True so an engine that skips the import must say so.
    requires_torch: bool = True
    # GPU architectures the engine's own kernels were compiled for, such as
    # "gfx1200"; empty means any GPU of a supported kind.
    supported_gfx: tuple[str, ...] = ()
    # Only for the Intel NPUs in ``intel_npu.TUNED_NPU_DEVICE_IDS``.
    needs_npu: bool = False
    # False when the engine's native library isn't on this machine.
    available: bool = True
    # That library comes along with the first model that nothing else here runs.
    comes_along: bool = False
    # It takes far more memory here than the model's ``needs`` says. A model with nothing better is only for whoever has it.
    last_resort: bool = False


@dataclass(frozen=True)
class EngineCandidate:
    engine_id: EngineId
    display_name: str
    score: int
    is_recommended: bool
    reason: str
    last_resort: bool = False
