from collections.abc import Sequence
from dataclasses import replace

from skryb.transcription.engine_types import (
    EngineCandidate,
    EngineDescriptor,
    HardwareKind,
    HardwareProfile,
)
from skryb.transcription.model_info import ModelInfo


def rank_engines(
    model: ModelInfo,
    hardware: HardwareProfile,
    descriptors: Sequence[EngineDescriptor],
) -> tuple[EngineCandidate, ...]:
    """Strategy: rank the engines that can drive *model* on *hardware*.

    A descriptor survives only when both:
      * its ``engine_id`` is listed in ``model.compatible_engines``, and
      * ``hardware.kind`` is in its ``supported_hardware``.

    Surviving descriptors are scored via the model's per-engine
    priority override (falling back to the descriptor's base priority),
    sorted descending, and the top entry is flagged ``is_recommended``
    with a human-readable reason templated from the hardware kind.
    """
    surviving = _filter_compatible(model, hardware, descriptors)
    if not surviving and hardware.kind != "cpu":
        # Nothing here runs it on this card, which leaves the processor.
        return rank_engines(model, replace(hardware, kind="cpu", gfx_arch=None), descriptors)
    if not surviving:
        return ()
    scored = _score(model, hardware, surviving)
    ordered = sorted(scored, key=lambda pair: pair[1], reverse=True)
    return _to_candidates(ordered, hardware)


def model_supports_streaming(
    model: ModelInfo,
    descriptors: Sequence[EngineDescriptor],
) -> bool:
    """Whether any engine that can drive *model* supports streaming.

    The descriptor's ``supports_streaming`` flag is the single source of
    truth, so adding a second streaming model later is one descriptor
    flip - no edits here.
    """
    return any(
        d.supports_streaming and d.available and d.engine_id in model.compatible_engines
        for d in descriptors
    )


def model_supports_batch(
    model: ModelInfo,
    descriptors: Sequence[EngineDescriptor],
) -> bool:
    """Whether any engine that can drive *model* does batch transcription.

    A model is batch-capable unless every compatible engine is
    ``streaming_only`` (e.g. the cache-aware streaming engine), which lets the
    batch model picker hide streaming-only models.
    """
    compatible = [d for d in descriptors if d.engine_id in model.compatible_engines]
    if not compatible:
        return True  # unknown engine (e.g. tests) - don't hide it
    return any(not d.streaming_only for d in compatible)


def _filter_compatible(
    model: ModelInfo,
    hardware: HardwareProfile,
    descriptors: Sequence[EngineDescriptor],
) -> list[EngineDescriptor]:
    """Those that are here, or those that come along with *model* when none of them is."""
    fitting = [
        d for d in descriptors
        if d.engine_id in model.compatible_engines
        and hardware.kind in d.supported_hardware
        and (not d.supported_gfx or _base_arch(hardware.gfx_arch) in d.supported_gfx)
        and (not d.needs_npu or hardware.npu is not None)
    ]
    return [d for d in fitting if d.available] or [d for d in fitting if d.comes_along]


def _base_arch(gfx_arch: str | None) -> str:
    # HIP reports feature flags after the name: "gfx90a:sramecc+:xnack-".
    return (gfx_arch or "").split(":", 1)[0].strip().lower()


def _score(
    model: ModelInfo,
    hardware: HardwareProfile,
    descriptors: Sequence[EngineDescriptor],
) -> list[tuple[EngineDescriptor, int]]:
    on_npu = model.npu_engine_priorities if hardware.npu else model.other_npu_engine_priorities if hardware.has_npu else {}
    priorities = {**model.engine_priorities, **on_npu}
    return [(d, priorities.get(d.engine_id, d.base_priority)) for d in descriptors]


def _to_candidates(
    ordered: Sequence[tuple[EngineDescriptor, int]],
    hardware: HardwareProfile,
) -> tuple[EngineCandidate, ...]:
    return tuple(
        EngineCandidate(
            engine_id=d.engine_id,
            display_name=d.display_name,
            score=score,
            is_recommended=(idx == 0),
            reason=_reason_for(hardware, d.engine_id) if idx == 0 else "",
            last_resort=d.last_resort,
        )
        for idx, (d, score) in enumerate(ordered)
    )


def _reason_for(hardware: HardwareProfile, engine_id: str) -> str:
    if (hardware.npu or hardware.has_npu) and engine_id.startswith("openvino"):
        return "Best for your Intel NPU."
    return f"Best for your {_HARDWARE_LABELS[hardware.kind]}."


_HARDWARE_LABELS: dict[HardwareKind, str] = {
    "nvidia_cuda": "NVIDIA graphics card",
    "amd_rocm": "AMD graphics card",
    "cpu": "processor",
}
