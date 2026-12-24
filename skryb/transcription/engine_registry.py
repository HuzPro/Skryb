from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_types import (
    EngineDescriptor,
    EngineId,
    HardwareKind,
)


@dataclass(frozen=True)
class EngineSpec:
    """Inputs every engine needs to build itself.

    Threaded through :class:`EngineBuilder` so the registry can stay
    ignorant of any engine-specific config: dtype overrides,
    compute-type heuristics, and similar live inside the adapters and
    pull from :class:`ConfigurationStore` directly. ``repo_id`` and
    ``revision`` come from ``ModelInfo`` so each adapter receives the HF
    repo it knows how to load, at the same commit the downloader fetched.
    An empty ``revision`` tracks the repo's ``main`` branch.
    """
    model_name: str
    repo_id: str
    device: str
    language: str
    beam_size: int
    model_dir: Path
    revision: str = ""
    # A full stop the engine nearly made a question mark becomes one (engines that can tell).
    question_marks: bool = True
    # The probed GPU's kind, for the native engines: it picks their AMD or NVIDIA build.
    hardware_kind: HardwareKind | None = None


class EngineBuilder(Protocol):
    def __call__(self, spec: EngineSpec) -> TranscriptionEngine: ...


class EngineRegistry:
    """Registry + Factory Method for transcription engines.

    Engines register a descriptor (metadata for the selection layer)
    and a builder (callable that turns an :class:`EngineSpec` into a
    :class:`TranscriptionEngine`). The registry has no global state -
    instances are wired in :func:`skryb.bootstrap.build_app` and
    handed down explicitly.
    """

    def __init__(
        self,
        descriptors: Sequence[EngineDescriptor],
        builders: Mapping[EngineId, EngineBuilder],
    ) -> None:
        self._descriptors: dict[EngineId, EngineDescriptor] = {
            d.engine_id: d for d in descriptors
        }
        self._builders: dict[EngineId, EngineBuilder] = dict(builders)

    def descriptor(self, engine_id: EngineId) -> EngineDescriptor:
        return self._descriptors[engine_id]

    def all_descriptors(self) -> tuple[EngineDescriptor, ...]:
        return tuple(self._descriptors.values())

    def update(self, descriptors: Sequence[EngineDescriptor]) -> None:
        """A download has brought what an engine runs on, or it has been deleted."""
        self._descriptors = {d.engine_id: d for d in descriptors}

    def requires_torch(self, engine_ids: Iterable[EngineId]) -> bool:
        """Whether running any of *engine_ids* would import torch.

        Answered from the descriptors alone - importing an engine's
        backend to find out is exactly the cost startup is trying to
        avoid. An id with no descriptor answers True, so an engine that
        forgot to register cannot talk startup out of the import it needs,
        and so does an empty list, which means selection failed rather
        than that nothing needs torch.
        """
        candidates = tuple(engine_ids)
        if not candidates:
            return True
        return any(
            self._descriptors[engine_id].requires_torch
            if engine_id in self._descriptors
            else True
            for engine_id in candidates
        )

    def build(
        self, engine_id: EngineId, spec: EngineSpec,
    ) -> TranscriptionEngine:
        engine = self._builders[engine_id](spec)
        engine.model_name = spec.model_name
        return engine
