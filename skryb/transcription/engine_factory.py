import functools
import importlib.util
import threading
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.config import ConfigurationStore
from skryb.core.exceptions import ConfigurationError
from skryb.core.paths import AppPaths
from skryb.downloads.archives import ArchivesJob, FileDownloader
from skryb.downloads.download_manager import DownloadManager
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_registry import (
    EngineRegistry,
    EngineSpec,
)
from skryb.transcription.engine_selector import rank_engines
from skryb.transcription.engine_types import (
    ALL_HARDWARE_KINDS,
    EngineCandidate,
    EngineDescriptor,
    EngineId,
    HardwareProfile,
)
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.hf_model_manager import repo_has_loadable_snapshot
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription.model_info import (
    CPU_DEFAULT_MODEL,
    DEFAULT_MODEL,
    NEMOTRON_STREAMING_MODELS,
    PARAKEET_MODELS,
    PHONON2_MODELS,
    COHERE_MODELS,
    JAIS_ASR_MODELS,
    QWEN3_ASR_MODELS,
    ModelInfo,
    get_model_info,
)
from skryb.transcription.model_manager import ModelManager
from skryb.transcription.native_engine_dll import (
    NATIVE_GPU_ARCHS,
    native_cpu_dll,
    native_engine_dll,
    native_parakeet_dll,
)
from skryb.transcription.pytorch_files import FOR_THIS_PYTHON, can_run_pytorch, pytorch_job
from skryb.transcription.second_reader import SecondReader

if TYPE_CHECKING:
    from skryb.transcription.native_qwen3_asr_adapter import NativeQwen3AsrAdapter

_NANO_PARAKEET_DESCRIPTOR = EngineDescriptor(
    engine_id="nano_parakeet",
    display_name="PyTorch (slower)",
    supported_hardware=("nvidia_cuda", "amd_rocm", "cpu"),
    base_priority=90,
    supports_streaming=True,
)

_NEMOTRON_STREAMING_DESCRIPTOR = EngineDescriptor(
    engine_id="nemotron_streaming",
    display_name="Graphics card",
    supported_hardware=("nvidia_cuda", "amd_rocm"),
    base_priority=85,
    supports_streaming=True,
    streaming_only=True,
)

_PHONON2_CPU_DESCRIPTOR = EngineDescriptor(
    engine_id="phonon2_cpu",
    display_name="Processor (slower)",
    supported_hardware=("nvidia_cuda", "amd_rocm", "cpu"),
    base_priority=80,
    processor_only=True,
)

# Hand-written kernels behind a DLL, no torch import: tuned and checked on the
# RX 9060 XT (gfx1200). Every other card checks them itself as they load.
_NATIVE_QWEN3_ASR_DESCRIPTOR = EngineDescriptor(
    engine_id="native_qwen3_asr",
    display_name="Graphics card",
    supported_hardware=("amd_rocm", "nvidia_cuda"),
    base_priority=95,
    requires_torch=False,
    supported_gfx=NATIVE_GPU_ARCHS,
)


# Parakeet TDT on the same kind of hand-written kernels: loads in about a
# second where nano-parakeet takes ten, and no torch import.
_NATIVE_PARAKEET_DESCRIPTOR = EngineDescriptor(
    engine_id="native_parakeet",
    display_name="Graphics card",
    supported_hardware=("amd_rocm", "nvidia_cuda"),
    base_priority=95,
    requires_torch=False,
    supported_gfx=NATIVE_GPU_ARCHS,
)


# Parakeet on hand-written kernels for processors with AVX2 (native/cpu): no torch, no OpenVINO.
_CPU_PARAKEET_DESCRIPTOR = EngineDescriptor(
    engine_id="cpu_parakeet",
    display_name="Processor",
    supported_hardware=("cpu",),
    base_priority=95,
    requires_torch=False,
)


# Qwen3-ASR on the same kind of kernels, int8 throughout.
_CPU_QWEN3_ASR_DESCRIPTOR = EngineDescriptor(
    engine_id="cpu_qwen3_asr",
    display_name="Processor",
    supported_hardware=("cpu",),
    base_priority=95,
    requires_torch=False,
)


# Qwen3-ASR through transformers, for every machine the native engine can't serve.
_QWEN3_ASR_DESCRIPTOR = EngineDescriptor(
    engine_id="qwen3_asr",
    display_name="PyTorch (slower)",
    supported_hardware=("nvidia_cuda", "amd_rocm", "cpu"),
    base_priority=50,
)


# The encoder on an Intel NPU through OpenVINO, the rest of Parakeet in
# NumPy on the CPU, with no torch. Only offered on machines without a GPU;
# available once OpenVINO is there (openvino_files, or pip install
# skryb[npu]). With no NPU it runs the encoder on Intel graphics
# (experimental), else on OpenVINO's CPU device.
_OPENVINO_PARAKEET_DESCRIPTOR = EngineDescriptor(
    engine_id="openvino_parakeet",
    display_name="NPU or processor",
    supported_hardware=("cpu",),
    base_priority=95,
    requires_torch=False,
)


# Qwen3-ASR on an Intel NPU through OpenVINO, int8 decoder, no torch: built from the
# safetensors in seconds. Without an NPU it runs on Intel graphics (experimental), else
# on OpenVINO's CPU device, still about 3x faster than transformers there.
_OPENVINO_QWEN3_ASR_DESCRIPTOR = EngineDescriptor(
    engine_id="openvino_qwen3_asr",
    display_name="NPU or processor",
    supported_hardware=("cpu",),
    base_priority=90,
    requires_torch=False,
)


# Jais-ASR on the same DLL as Qwen3-ASR, from a pack with its decoder in 4 bits.
_NATIVE_JAIS_ASR_DESCRIPTOR = EngineDescriptor(
    engine_id="native_jais_asr",
    display_name="Graphics card",
    supported_hardware=("amd_rocm", "nvidia_cuda"),
    base_priority=95,
    requires_torch=False,
    supported_gfx=NATIVE_GPU_ARCHS,
)


# Jais-ASR on an Intel NPU through OpenVINO, int8 decoder, the same graphs as Qwen3-ASR's; on Intel graphics
# (experimental) or OpenVINO's CPU device without one.
_OPENVINO_JAIS_ASR_DESCRIPTOR = EngineDescriptor(
    engine_id="openvino_jais_asr",
    display_name="NPU or processor",
    supported_hardware=("cpu",),
    base_priority=90,
    requires_torch=False,
)


# Cohere Transcribe 2.0, either size: on a card in Qwen3-ASR's DLL, on a processor in its own.
_NATIVE_COHERE_DESCRIPTOR = EngineDescriptor(
    engine_id="native_cohere",
    display_name="Graphics card",
    supported_hardware=("amd_rocm", "nvidia_cuda"),
    base_priority=95,
    requires_torch=False,
    supported_gfx=NATIVE_GPU_ARCHS,
)
_CPU_COHERE_DESCRIPTOR = EngineDescriptor(
    engine_id="cpu_cohere",
    display_name="Processor",
    supported_hardware=("cpu",),
    base_priority=95,
    requires_torch=False,
)
# The same with the hearing on an Intel NPU. It has only run on a stand-in for one, so it has to be picked by hand until
# ``scripts/check_npu.py --cohere`` has passed on a laptop. Then it goes into the models' ``npu_engine_priorities``.
_OPENVINO_COHERE_DESCRIPTOR = EngineDescriptor(
    engine_id="openvino_cohere",
    display_name="NPU (not tried yet)",
    supported_hardware=("cpu",),
    base_priority=50,
    requires_torch=False,
    needs_npu=True,
)


_DEFAULT_BEAM_SIZE_BY_ENGINE: dict[EngineId, int] = {
    "nano_parakeet": 1,
    "nemotron_streaming": 1,
    "phonon2_cpu": 1,
    "native_qwen3_asr": 1,
    "openvino_parakeet": 1,
    "native_parakeet": 1,
    "qwen3_asr": 1,
    "openvino_qwen3_asr": 1,
    "native_jais_asr": 1,
    "openvino_jais_asr": 1,
    "cpu_parakeet": 1,
    "cpu_qwen3_asr": 1,
    "native_cohere": 1,
    "cpu_cohere": 1,
    "openvino_cohere": 1,
}
_FALLBACK_BEAM_SIZE = 1

# What a dictation Cohere is unsure of waits for Qwen3-ASR's text. A card has it within half a second, or 1.2 s where it has to load
# Qwen first, and on a busy PC within 1.5 s. A processor took 0.4 s to load and 0.8 to 1.8 s to read up to 8 s of sound, on two cores.
# From a cold disk it takes longer, and then the next one gets it.
_SECOND_TEXT_ON_A_CARD, _SECOND_TEXT_ON_THE_PROCESSOR = 2.0, 3.0
# Qwen3-ASR's file for the processor, which stays in memory while it reads, and 0.4 GB to work with.
_QWEN_IN_MEMORY = 2_500_000_000


def descriptors_here() -> list[EngineDescriptor]:
    """Every engine, and whether this PC has what it runs on or gets it along with a model that runs on nothing else."""
    pytorch = importlib.util.find_spec("torch") is not None
    openvino = importlib.util.find_spec("openvino") is not None
    parakeet_on_processor, qwen_on_processor = native_cpu_dll("npk") is not None, native_cpu_dll("qasr") is not None
    cohere_on_processor = native_cpu_dll("ct") is not None
    nothing_else = FOR_THIS_PYTHON and not pytorch
    return [
        replace(_NANO_PARAKEET_DESCRIPTOR, available=pytorch),
        _NEMOTRON_STREAMING_DESCRIPTOR,  # its download brings PyTorch along
        replace(_PHONON2_CPU_DESCRIPTOR, available=pytorch),
        replace(_NATIVE_QWEN3_ASR_DESCRIPTOR, available=_either_build(native_engine_dll)),
        replace(_NATIVE_PARAKEET_DESCRIPTOR, available=_either_build(native_parakeet_dll)),
        replace(_QWEN3_ASR_DESCRIPTOR, available=pytorch),
        replace(_OPENVINO_PARAKEET_DESCRIPTOR, available=openvino or (nothing_else and not parakeet_on_processor)),
        replace(_OPENVINO_QWEN3_ASR_DESCRIPTOR, available=openvino or (nothing_else and not qwen_on_processor)),
        replace(_NATIVE_JAIS_ASR_DESCRIPTOR, available=_either_build(native_engine_dll)),
        replace(_OPENVINO_JAIS_ASR_DESCRIPTOR, available=openvino or FOR_THIS_PYTHON),
        replace(_CPU_PARAKEET_DESCRIPTOR, available=parakeet_on_processor),
        replace(_CPU_QWEN3_ASR_DESCRIPTOR, available=qwen_on_processor),
        replace(_NATIVE_COHERE_DESCRIPTOR, available=_either_build(native_engine_dll)),
        replace(_CPU_COHERE_DESCRIPTOR, available=cohere_on_processor),
        replace(_OPENVINO_COHERE_DESCRIPTOR, available=openvino and cohere_on_processor),
    ]


def build_engine_registry() -> EngineRegistry:
    """Wire the engine adapters this build ships with."""
    return EngineRegistry(
        descriptors=descriptors_here(),
        builders={
            "nano_parakeet": _build_nano_parakeet_engine,
            "nemotron_streaming": _build_nemotron_streaming_engine,
            "phonon2_cpu": _build_phonon2_cpu_engine,
            "native_qwen3_asr": _build_native_qwen3_asr_engine,
            "openvino_parakeet": _build_openvino_parakeet_engine,
            "native_parakeet": _build_native_parakeet_engine,
            "qwen3_asr": _build_qwen3_asr_engine,
            "openvino_qwen3_asr": _build_openvino_qwen3_asr_engine,
            "native_jais_asr": _build_native_jais_asr_engine,
            "openvino_jais_asr": _build_openvino_jais_asr_engine,
            "cpu_parakeet": _build_cpu_parakeet_engine,
            "cpu_qwen3_asr": _build_cpu_qwen3_asr_engine,
            "native_cohere": _build_native_cohere_engine,
            "cpu_cohere": _build_cpu_cohere_engine,
            "openvino_cohere": _build_openvino_cohere_engine,
        },
    )


def forget_missing_engine(config: ConfigurationStore, registry: EngineRegistry) -> None:
    """Go back to automatic when the engine picked under "Runs on" isn't installed any more."""
    picked = config.get("transcription.engine")
    if any(d.engine_id == picked and not d.available for d in registry.all_descriptors()):
        config.set("transcription.engine", "auto")
        config.save()


def _either_build(find: Callable[..., Path | None]) -> bool:
    """Whether the AMD or the NVIDIA build of a native engine is installed."""
    return find() is not None or find(cuda=True) is not None


def _on_nvidia(spec: EngineSpec) -> bool:
    """Whether a native engine runs its NVIDIA build here."""
    return spec.hardware_kind == "nvidia_cuda"


def _build_nemotron_streaming_engine(spec: EngineSpec) -> TranscriptionEngine:
    # Streaming-only: it has no batch TranscriptionEngine. The live streaming
    # engine is built directly in bootstrap (_load_streaming_engine); the batch
    # registry should never reach this model (the picker hides it in batch).
    raise ConfigurationError(
        "nemotron-speech-streaming is streaming-only; it has no batch engine."
    )


def _build_nano_parakeet_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.nano_parakeet_adapter import (
        NanoParakeetAdapter,
    )

    return NanoParakeetAdapter(
        repo_id=spec.repo_id,
        device=spec.device,
        model_dir=spec.model_dir,
    )


def _build_openvino_parakeet_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.openvino_parakeet_adapter import (
        OpenVinoParakeetAdapter,
    )

    return OpenVinoParakeetAdapter(model_dir=spec.model_dir, repo_id=spec.repo_id)


def _build_native_parakeet_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.native_parakeet_adapter import NativeParakeetAdapter

    return NativeParakeetAdapter(model_dir=spec.model_dir, repo_id=spec.repo_id, cuda=_on_nvidia(spec))


def _build_cpu_parakeet_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.cpu_parakeet_adapter import CpuParakeetAdapter
    from skryb.transcription.hf_model_manager import loadable_snapshot_dir

    return CpuParakeetAdapter(loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision))


def _build_cpu_qwen3_asr_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.cpu_qwen3_asr_adapter import CpuQwen3AsrAdapter

    return CpuQwen3AsrAdapter(
        spec.model_dir, spec.repo_id, spec.revision, language=spec.language, draft_engine=_cpu_drafter(spec),
    )


def _cpu_drafter(spec: EngineSpec) -> TranscriptionEngine | None:
    """Phonon, to write English drafts in a tenth of Qwen's time, when it is downloaded: a PC without a GPU starts with it."""
    phonon = get_model_info(CPU_DEFAULT_MODEL)
    if native_cpu_dll("npk") is None or not engines_with_model_on_disk(phonon, spec.model_dir):
        return None
    return _build_cpu_parakeet_engine(replace(spec, repo_id=phonon.repo_id, revision=phonon.revision))


def _build_phonon2_cpu_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.hf_model_manager import (
        loadable_snapshot_dir,
    )
    from skryb.transcription.phonon2_cpu_adapter import Phonon2CpuAdapter

    return Phonon2CpuAdapter(
        loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision),
    )


def _build_native_qwen3_asr_engine(spec: EngineSpec) -> "NativeQwen3AsrAdapter":
    from skryb.transcription.hf_model_manager import (
        loadable_snapshot_dir,
    )
    from skryb.transcription.native_qwen3_asr_adapter import (
        QUESTION_THRESHOLD,
        NativeQwen3AsrAdapter,
    )

    return NativeQwen3AsrAdapter(
        loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision),
        question_threshold=QUESTION_THRESHOLD if spec.question_marks else None,
        cuda=_on_nvidia(spec),
    )


def _build_native_cohere_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.hf_model_manager import loadable_snapshot_dir
    from skryb.transcription.native_cohere_adapter import NativeCohereAdapter

    engine = NativeCohereAdapter(
        loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision), spec.language, cuda=_on_nvidia(spec),
    )
    engine.second_reader = _qwen_as_second_reader(spec, _build_qwen_beside_another, _SECOND_TEXT_ON_A_CARD)
    return engine


def _build_cpu_cohere_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.cpu_cohere_adapter import CpuCohereAdapter
    from skryb.transcription.hf_model_manager import loadable_snapshot_dir

    engine = CpuCohereAdapter(loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision), spec.language)
    engine.second_reader = _qwen_as_second_reader(spec, _build_qwen_without_drafts, _SECOND_TEXT_ON_THE_PROCESSOR)
    return engine


def _build_openvino_cohere_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.hf_model_manager import loadable_snapshot_dir
    from skryb.transcription.openvino_cohere_adapter import OpenVinoCohereAdapter

    engine = OpenVinoCohereAdapter(loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision), spec.language)
    # On the processor, too: there it is loaded within half a second, and it is seldom asked.
    engine.second_reader = _qwen_as_second_reader(spec, _build_qwen_without_drafts, _SECOND_TEXT_ON_THE_PROCESSOR)
    return engine


def _qwen_as_second_reader(
    spec: EngineSpec, build: Callable[[EngineSpec], TranscriptionEngine | None], patience: float,
) -> SecondReader:
    """Qwen3-ASR for what Cohere is unsure of, mostly a language it doesn't know, from the moment it is downloaded."""
    qwen = get_model_info("qwen3-asr-1.7b")
    return SecondReader(
        lambda: build(replace(spec, model_name=qwen.name, repo_id=qwen.repo_id, revision=qwen.revision)),
        is_there=lambda: bool(engines_with_model_on_disk(qwen, spec.model_dir)),
        patience=patience,
    )


def _build_qwen_beside_another(spec: EngineSpec) -> TranscriptionEngine | None:
    """For a card that holds a model already. None when there is no room for both."""
    engine = _build_native_qwen3_asr_engine(spec)
    if not engine.has_room():
        return None
    engine.warm_after_ready()  # so its tokenizer is read while the model loads
    return engine


def _build_qwen_without_drafts(spec: EngineSpec) -> TranscriptionEngine | None:
    """Phonon's drafts are English, and what Cohere is unsure of mostly isn't. None where other programs need the memory: to make
    room Windows would write theirs to the disk, for a text that comes too late."""
    import psutil

    from skryb.transcription.cpu_qwen3_asr_adapter import CpuQwen3AsrAdapter

    if psutil.virtual_memory().available < _QWEN_IN_MEMORY:
        return None
    return CpuQwen3AsrAdapter(spec.model_dir, spec.repo_id, spec.revision, language=spec.language)


def _build_native_jais_asr_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.hf_model_manager import loadable_snapshot_dir
    from skryb.transcription.native_jais_asr_adapter import NativeJaisAsrAdapter

    return NativeJaisAsrAdapter(loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision), cuda=_on_nvidia(spec))


def prepare_jais_asr(hardware: Callable[[], HardwareProfile | None], snapshot: Path) -> None:
    """Pack Jais-ASR for the native engine, or build its OpenVINO graphs, as its download finishes: about 3
    minutes that would otherwise land on its first use."""
    here = hardware()
    ranked = () if here is None else rank_engines(JAIS_ASR_MODELS["jais-asr"], here, descriptors_here())
    runs_on = ranked[0].engine_id if ranked else None
    if runs_on == "native_jais_asr":
        from skryb.transcription.native_jais_asr_adapter import NativeJaisAsrAdapter

        packed = NativeJaisAsrAdapter(snapshot)._packed_path()
        if not packed.exists():
            NativeJaisAsrAdapter(snapshot)._pack_snapshot(packed)
    elif runs_on == "openvino_jais_asr" and importlib.util.find_spec("openvino") is not None:
        from skryb.transcription.openvino_parakeet_adapter import import_openvino
        from skryb.transcription.openvino_qwen3_asr_adapter import EXPORT_DIRECTORY_NAME
        from skryb.transcription.openvino_qwen3_asr_graph import build

        build(import_openvino(), snapshot, snapshot / EXPORT_DIRECTORY_NAME)


def prepare_cohere(snapshot: Path) -> None:
    """Pack a Cohere model as its download finishes, for a card and the processor alike: 10 to 35 seconds its first use would wait for."""
    from skryb.transcription.cohere_pack import pack
    from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, packed_once

    packed_once(snapshot / PACK_DIRECTORY_NAME / "cohere.bin", functools.partial(pack, snapshot))


def _build_openvino_jais_asr_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.openvino_jais_asr_adapter import OpenVinoJaisAsrAdapter

    return OpenVinoJaisAsrAdapter(spec.model_dir, spec.repo_id, spec.revision)


def _build_qwen3_asr_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.hf_model_manager import (
        loadable_snapshot_dir,
    )
    from skryb.transcription.qwen3_asr_adapter import Qwen3AsrAdapter

    return Qwen3AsrAdapter(
        loadable_snapshot_dir(spec.model_dir, spec.repo_id, spec.revision),
        device=spec.device,
        language=spec.language,
    )


def _build_openvino_qwen3_asr_engine(spec: EngineSpec) -> TranscriptionEngine:
    from skryb.transcription.openvino_qwen3_asr_adapter import OpenVinoQwen3AsrAdapter

    return OpenVinoQwen3AsrAdapter(
        spec.model_dir, spec.repo_id, spec.revision, language=spec.language, draft_engine=_phonon_drafter(spec.model_dir),
    )


def _phonon_drafter(model_dir: Path) -> TranscriptionEngine | None:
    """Phonon to guess a larger model's text on the NPU, at one length to keep it at 0.45 GB; None when it isn't downloaded."""
    from skryb.transcription.openvino_parakeet_adapter import FIRST_BUCKET_FRAMES, OpenVinoParakeetAdapter

    phonon = PHONON2_MODELS["phonon-2.5-english"]
    if not repo_has_loadable_snapshot(model_dir / f"models--{phonon.repo_id.replace('/', '--')}", phonon.revision):
        return None
    return OpenVinoParakeetAdapter(model_dir, phonon.repo_id, lengths=(FIRST_BUCKET_FRAMES,))


def selectable_engine_ids(
    config: ConfigurationStore,
    registry: EngineRegistry,
    models_dir: Path | None = None,
    hardware: HardwareProfile | None = None,
) -> tuple[EngineId, ...]:
    """Engine ids this config could end up running, read from config alone.

    An explicit ``transcription.engine`` names exactly one. ``"auto"``
    narrows to the configured model's ``compatible_engines``. Neither
    path touches hardware or an engine backend, which is what lets
    startup decide about torch before importing anything.

    A model name the catalogue no longer knows (a config that predates a
    migration) widens to every registered engine, so the answer stays on
    the safe side of "might need torch". *hardware* is a probe already
    remembered, which settles a ranking that depends on the GPU.
    """
    explicit = config.get("transcription.engine", "auto")
    if isinstance(explicit, str) and explicit != "auto":
        return (explicit,)  # type: ignore[return-value]
    try:
        model_info = get_model_info(
            str(config.get("transcription.model_size", DEFAULT_MODEL))
        )
    except ConfigurationError:
        return tuple(d.engine_id for d in registry.all_descriptors())
    if models_dir is None:
        return model_info.compatible_engines
    return _auto_selection(model_info, registry, models_dir, hardware)


def _auto_selection(
    model_info: ModelInfo,
    registry: EngineRegistry,
    models_dir: Path,
    hardware: HardwareProfile | None = None,
) -> tuple[EngineId, ...]:
    """The single engine ``auto`` will load, when that is knowable here.

    ``resolve_engine_id`` makes the same choice from the same ranking and
    the same installed set, so the torch question is answered about the
    engine that actually loads rather than about every candidate - which
    would report "needs torch" whenever any alternative did.

    Falls back to every candidate when the ranking needs a hardware
    probe that is not remembered, because probing is the import this is
    trying to avoid.
    """
    ranked = _ranking_that_ignores_hardware(model_info, registry)
    if not ranked and hardware is not None:
        ranked = tuple(
            candidate.engine_id
            for candidate in rank_engines(model_info, hardware, registry.all_descriptors())
        )
    if not ranked:
        return model_info.compatible_engines
    installed = engines_with_model_on_disk(model_info, models_dir)
    for engine_id in ranked:
        if engine_id in installed:
            return (engine_id,)
    return (ranked[0],)


def startup_requires_torch(
    config: ConfigurationStore,
    registry: EngineRegistry,
    models_dir: Path | None = None,
    hardware: HardwareProfile | None = None,
) -> bool:
    """Whether this launch will load an engine built on torch."""
    return registry.requires_torch(
        selectable_engine_ids(config, registry, models_dir, hardware),
    )


UNPROBED_HARDWARE_KIND = "unprobed"


def probed_hardware_kind(
    config: ConfigurationStore,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    models_dir: Path,
) -> str:
    """The hardware kind for diagnostics, or ``unprobed`` if none was taken.

    Probing costs a torch import. A launch that runs a torch-free engine
    has no reason to pay it, and a diagnostics field is not reason
    enough - so it records that no probe happened rather than forcing one.
    """
    if not startup_requires_torch(config, registry, models_dir):
        return UNPROBED_HARDWARE_KIND
    return hardware_detector.detect().kind


def resolve_device(
    config: ConfigurationStore,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    engine_ids: Iterable[EngineId],
) -> str:
    """The device string to hand an engine drawn from *engine_ids*.

    A torch-free engine gets the configured value unchanged - ``"auto"``
    included - and picks its own device from its own runtime. Asking
    torch on its behalf would import torch to answer a question about a
    GPU torch is not going to drive.
    """
    configured = config.get("transcription.device", "auto")
    if isinstance(configured, str) and configured != "auto":
        return configured
    if not registry.requires_torch(engine_ids):
        return "auto"
    return "cpu" if hardware_detector.detect().kind == "cpu" else "cuda"


def resolve_engine_id(
    config: ConfigurationStore,
    model_info: ModelInfo,
    hardware_detector: HardwareDetector,
    registry: EngineRegistry,
    *,
    installed_engines: frozenset[EngineId] = frozenset(),
) -> EngineId:
    explicit = config.get("transcription.engine", "auto")
    if explicit and explicit != "auto":
        return explicit  # type: ignore[return-value]
    ranked = _ranking_that_ignores_hardware(model_info, registry)
    if not ranked:
        ranked = _ranking_for_detected_hardware(
            model_info, registry, hardware_detector,
        )
    installed = [
        engine_id for engine_id in ranked if engine_id in installed_engines
    ]
    return installed[0] if installed else ranked[0]


# Any profile ranks the same once every candidate runs on every hardware
# kind, so this one stands in for the probe that is being skipped.
_UNPROBED_HARDWARE = HardwareProfile(
    kind="cpu", device_name="unprobed", gfx_arch=None,
)


def _ranking_that_ignores_hardware(
    model_info: ModelInfo,
    registry: EngineRegistry,
) -> tuple[EngineId, ...]:
    return tuple(
        candidate.engine_id
        for candidate in engine_candidates_ignoring_hardware(
            model_info, registry,
        )
    )


def engine_candidates_ignoring_hardware(
    model_info: ModelInfo,
    registry: EngineRegistry,
) -> tuple[EngineCandidate, ...]:
    """Ranked engine candidates when hardware cannot change the order.

    ``rank_engines`` consults hardware only to drop engines that do not
    support it. When every engine compatible with *model_info* runs on
    every hardware kind, nothing is ever dropped and the order is the
    priority order alone - so the GPU never has to be probed. Returns
    empty when hardware could matter, which sends the caller to the
    probe. The recommendation carries no reason: no hardware was probed
    to give one.
    """
    # An engine that isn't installed can't be picked, so it can't make hardware matter either.
    compatible = [
        descriptor for descriptor in registry.all_descriptors()
        if descriptor.engine_id in model_info.compatible_engines and descriptor.available
    ]
    runs_anywhere = all(
        ALL_HARDWARE_KINDS <= set(descriptor.supported_hardware)
        for descriptor in compatible
    )
    if not compatible or not runs_anywhere:
        return ()
    return tuple(
        replace(candidate, reason="")
        for candidate in rank_engines(
            model_info, _UNPROBED_HARDWARE, registry.all_descriptors(),
        )
    )


def _ranking_for_detected_hardware(
    model_info: ModelInfo,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
) -> tuple[EngineId, ...]:
    hardware = hardware_detector.detect()
    candidates = rank_engines(
        model_info, hardware, registry.all_descriptors(),
    )
    if not candidates:
        raise ConfigurationError(
            f"{model_info.label} can't run on this PC. Pick another model on the Model page."
        )
    return tuple(candidate.engine_id for candidate in candidates)


def engines_with_model_on_disk(
    model_info: ModelInfo,
    models_dir: Path,
) -> frozenset[EngineId]:
    """Engines whose on-disk cache for *model_info* is actually loadable.

    Uses the same ``refs/main`` + complete-snapshot predicate as
    ``is_installed`` (see
    :func:`~skryb.transcription.hf_model_manager.repo_has_loadable_snapshot`),
    so a partial or cancelled download never biases engine selection toward
    an engine whose weights cannot actually be opened.
    """
    installed: set[EngineId] = set()
    for engine_id, repo_id in _engine_repo_ids(model_info):
        repo_dir = models_dir / f"models--{repo_id.replace('/', '--')}"
        if not repo_has_loadable_snapshot(repo_dir, model_info.revision):
            continue
        installed.add(engine_id)
    return frozenset(installed)


def _engine_repo_ids(model_info: ModelInfo) -> list[tuple[EngineId, str]]:
    if not model_info.repo_id:
        return []
    return [
        (engine_id, model_info.repo_id)
        for engine_id in model_info.compatible_engines
    ]


def create_engine_for_active_model(
    config: ConfigurationStore,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    *,
    license_policy: LicensePolicy,
    device_override: str | None = None,
    model_name: str | None = None,
) -> TranscriptionEngine:
    """The engine for the configured model, or for *model_name* before it is saved as the choice."""
    model_name = model_name or config.get(
        "transcription.model_size", DEFAULT_MODEL,
    )
    model_info = get_model_info(model_name)
    license_policy.assert_accepted(model_info)
    installed = engines_with_model_on_disk(model_info, paths.models_dir)
    engine_id = resolve_engine_id(
        config, model_info, hardware_detector, registry,
        installed_engines=installed,
    )
    if device_override == "cpu" and registry.descriptor(engine_id).supported_hardware == ("cpu",):
        # It has just failed there, so the retry gets the next one that runs there.
        processor = replace(hardware_detector.detect(), kind="cpu", gfx_arch=None)
        engine_id = _cpu_engine_for(model_info, registry, installed, processor, engine_id) or engine_id
    if device_override == "cpu" and "cpu" not in registry.descriptor(engine_id).supported_hardware:
        engine_id = _cpu_engine_for(model_info, registry, installed) or engine_id
    elif device_override == "cuda" and registry.descriptor(engine_id).supported_gfx:
        # A card with no chip named has no native engine, which leaves PyTorch's.
        card = replace(hardware_detector.detect(), gfx_arch=None)
        on_pytorch = [candidate.engine_id for candidate in rank_engines(model_info, card, registry.all_descriptors())]
        engine_id = next((e for e in on_pytorch if e in installed), engine_id)
    spec = EngineSpec(
        model_name=model_name,
        repo_id=model_info.repo_id,
        device=device_override or resolve_device(
            config, registry, hardware_detector, (engine_id,),
        ),
        language=config.get("transcription.language", "en"),
        beam_size=_resolve_beam_size(config, engine_id),
        model_dir=paths.models_dir,
        revision=model_info.revision,
        question_marks=config.get("transcription.question_marks", True) is not False,
        hardware_kind=(
            hardware_detector.detect().kind if registry.descriptor(engine_id).supported_gfx else None
        ),
    )
    return registry.build(engine_id, spec)


def _cpu_engine_for(
    model_info: ModelInfo,
    registry: EngineRegistry,
    installed: frozenset[EngineId],
    hardware: HardwareProfile = _UNPROBED_HARDWARE,
    failed: EngineId | None = None,
) -> EngineId | None:
    """The engine the CPU fallback runs after a GPU-only engine, or *failed*, did not load, if the model has one."""
    ranked = [
        candidate.engine_id
        for candidate in rank_engines(model_info, hardware, registry.all_descriptors())
        if candidate.engine_id != failed
    ]
    return next((e for e in ranked if e in installed), ranked[0] if ranked else None)


def _resolve_beam_size(
    config: ConfigurationStore, engine_id: EngineId,
) -> int:
    explicit = config.get("transcription.beam_size", None)
    if explicit is None:
        return _DEFAULT_BEAM_SIZE_BY_ENGINE.get(engine_id, _FALLBACK_BEAM_SIZE)
    return explicit  # type: ignore[return-value]


def create_model_manager(
    models_dir: Path,
    download_manager: DownloadManager,
    license_policy: LicensePolicy,
    hardware: Callable[[], HardwareProfile | None],
) -> ModelManager:
    return build_composite_model_manager(
        models_dir,
        download_manager,
        active_engine_provider=lambda: "nano_parakeet",
        license_policy=license_policy,
        hardware=hardware,
    )


def build_composite_model_manager(
    models_dir: Path,
    download_manager: DownloadManager,
    active_engine_provider: Callable[[], EngineId],
    license_policy: LicensePolicy,
    hardware: Callable[[], HardwareProfile | None],
) -> ModelManager:
    """Build a Composite ModelManager covering every engine cache.

    Each engine has its own HF repo namespace and therefore its own
    ``models--*`` directory under the shared models root. Listing aggregates
    across them; download/delete routes to the active engine.
    """
    from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader
    from skryb.downloads.hf_repo_resolver import HfRepoResolver
    from skryb.downloads.requests_http_client import RequestsHttpClient
    from skryb.transcription.composite_model_manager import (
        CompositeModelManager,
    )
    from skryb.transcription.hf_model_manager import HuggingFaceModelManager

    # Both clients are built on first download. Importing requests and
    # huggingface_hub here put about a hundred modules on every launch's
    # path to the tray, for downloads most launches never make.
    http = RequestsHttpClient(session=_BuiltOnFirstUse(_requests_session))
    file_downloader = ChunkedFileDownloader(http=http)
    resolver = HfRepoResolver(api=_BuiltOnFirstUse(_hf_api))
    comes_along = _what_comes_along(models_dir, hardware, file_downloader)

    parakeet_models = {
        name: info for name, info in PARAKEET_MODELS.items() if info.repo_id
    }
    nemotron_streaming_models = {
        name: info for name, info in NEMOTRON_STREAMING_MODELS.items() if info.repo_id
    }
    phonon2_models = {
        name: info for name, info in PHONON2_MODELS.items() if info.repo_id
    }
    qwen3_asr_models = {
        name: info for name, info in QWEN3_ASR_MODELS.items() if info.repo_id
    }
    jais_asr_manager = HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=resolver,
        file_downloader=file_downloader,
        models=dict(JAIS_ASR_MODELS),
        license_policy=license_policy,
        post_install={"jais-asr": functools.partial(prepare_jais_asr, hardware)},
        comes_along=comes_along,
    )

    nano_parakeet_manager = HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=resolver,
        file_downloader=file_downloader,
        models=parakeet_models,
        license_policy=license_policy,
        comes_along=comes_along,
    )
    nemotron_streaming_manager = HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=resolver,
        file_downloader=file_downloader,
        models=nemotron_streaming_models,
        license_policy=license_policy,
        comes_along=comes_along,
    )
    phonon2_manager = HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=resolver,
        file_downloader=file_downloader,
        models=phonon2_models,
        license_policy=license_policy,
        comes_along=comes_along,
    )
    qwen3_asr_manager = HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=resolver,
        file_downloader=file_downloader,
        models=qwen3_asr_models,
        license_policy=license_policy,
        comes_along=comes_along,
    )

    cohere_manager = HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=resolver,
        file_downloader=file_downloader,
        models=dict(COHERE_MODELS),
        license_policy=license_policy,
        post_install=dict.fromkeys(COHERE_MODELS, prepare_cohere),
        comes_along=comes_along,
    )

    return CompositeModelManager(
        by_engine={
            "nano_parakeet": nano_parakeet_manager,
            "openvino_parakeet": nano_parakeet_manager,
            "native_parakeet": nano_parakeet_manager,
            "cpu_parakeet": nano_parakeet_manager,
            "nemotron_streaming": nemotron_streaming_manager,
            "phonon2_cpu": phonon2_manager,
            "native_qwen3_asr": qwen3_asr_manager,
            "cpu_qwen3_asr": qwen3_asr_manager,
            "qwen3_asr": qwen3_asr_manager,
            "openvino_qwen3_asr": qwen3_asr_manager,
            "native_jais_asr": jais_asr_manager,
            "openvino_jais_asr": jais_asr_manager,
            "native_cohere": cohere_manager,
            "cpu_cohere": cohere_manager,
            "openvino_cohere": cohere_manager,
        },
        active_engine_provider=active_engine_provider,
    )


def build_hf_model_manager(
    models_dir: Path,
    download_manager: DownloadManager,
    license_policy: LicensePolicy,
    models: dict[str, ModelInfo],
    hardware: Callable[[], HardwareProfile | None],
) -> ModelManager:
    """A HuggingFace-cache manager for models outside the dictation catalogue."""
    from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader
    from skryb.downloads.hf_repo_resolver import HfRepoResolver
    from skryb.downloads.requests_http_client import RequestsHttpClient
    from skryb.transcription.hf_model_manager import HuggingFaceModelManager

    file_downloader = ChunkedFileDownloader(
        http=RequestsHttpClient(session=_BuiltOnFirstUse(_requests_session)),
    )
    return HuggingFaceModelManager(
        models_dir=models_dir,
        download_manager=download_manager,
        resolver=HfRepoResolver(api=_BuiltOnFirstUse(_hf_api)),
        file_downloader=file_downloader,
        models=models,
        license_policy=license_policy,
        comes_along=_what_comes_along(models_dir, hardware, file_downloader),
    )


def _what_comes_along(
    models_dir: Path, hardware: Callable[[], HardwareProfile | None], downloader: FileDownloader,
) -> Callable[[ModelInfo], ArchivesJob | None]:
    """What a model needs on this PC besides its own files: PyTorch for the card, or OpenVINO where nothing else runs it."""
    from skryb.transcription.openvino_files import openvino_job, runs_only_on_openvino

    def comes_along(info: ModelInfo) -> ArchivesJob | None:
        here = hardware()
        if info.needs_pytorch and can_run_pytorch(here):
            return pytorch_job(models_dir, here, downloader)
        return openvino_job(models_dir, downloader) if here is not None and runs_only_on_openvino(info, here) else None

    return comes_along


class _BuiltOnFirstUse:
    """Stands in for an object that is only built when first used."""

    def __init__(self, build: Callable[[], object]) -> None:
        self._build = build
        self._built: object | None = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> object:
        # Download chunks run on several threads, so only one may build it.
        with self._lock:
            if self._built is None:
                self._built = self._build()
        return getattr(self._built, name)


def _requests_session() -> object:
    import requests

    return requests.Session()


def _hf_api() -> object:
    from huggingface_hub import HfApi

    return HfApi()
