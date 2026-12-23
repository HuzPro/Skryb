import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from skryb.core.config import ConfigurationStore
from skryb.core.exceptions import ConfigurationError
from skryb.transcription.engine_types import EngineId, HardwareKind

_logger = logging.getLogger(__name__)


_EMPTY_PRIORITIES: Mapping[EngineId, int] = MappingProxyType({})
DEFAULT_MODEL = "parakeet-ultra"


@dataclass(frozen=True)
class ModelInfo:
    """Catalog entry for one downloadable model.

    ``revision`` is the single source of truth for the commit both the
    downloader fetches and the loader opens. An empty ``revision`` tracks
    the repo's ``main`` branch, which is what every unpinned entry wants.

    ``license_id`` names the licence a user must accept before this
    model may be downloaded, built, or loaded; an empty ``license_id``
    means ungated. It also names the shipped text
    (``skryb/licenses/<license_id>.md``) the acceptance is keyed
    to, so entries sharing one ``license_id`` share one acceptance.
    ``license_url`` points at the upstream copy of that text at the
    pinned revision, never at a moving branch.
    """
    name: str
    size_mb: int
    description: str
    repo_id: str = ""
    revision: str = ""
    license_id: str = ""
    license_url: str = ""
    compatible_engines: tuple[EngineId, ...] = ()
    engine_priorities: Mapping[EngineId, int] = field(default_factory=lambda: _EMPTY_PRIORITIES)
    # Overrides for a computer with an Intel NPU the NPU engine was tuned on (``intel_npu``).
    npu_engine_priorities: Mapping[EngineId, int] = field(default_factory=lambda: _EMPTY_PRIORITIES)
    # The same with any other Intel NPU, which OpenVINO tries too.
    other_npu_engine_priorities: Mapping[EngineId, int] = field(default_factory=lambda: _EMPTY_PRIORITIES)
    # Where it sits in the dictation lineup (Small, Medium, Large) and roughly what it needs to run well.
    tier: str = ""
    needs: str = ""
    # The name people read; ``name`` is the one config.json and the API use.
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", self.name)

    @property
    def display_size(self) -> str:
        return format_size_mb(self.size_mb)


def format_size_mb(size_mb: int) -> str:
    if size_mb >= 1000:
        return f"{size_mb / 1000:.1f} GB"
    return f"{size_mb} MB"


# Transformers-layout checkpoints can also run on the native gfx1200 engine
# or put the encoder on an Intel NPU; nano-parakeet is the default elsewhere.
_NPU_PARAKEET_ENGINES: tuple[EngineId, ...] = ("native_parakeet", "cpu_parakeet", "openvino_parakeet", "nano_parakeet")
_NPU_PARAKEET_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_parakeet": 120, "cpu_parakeet": 115, "openvino_parakeet": 110, "nano_parakeet": 100},
)
_NPU_PARAKEET_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_parakeet": 130},
)


PARAKEET_MODELS: dict[str, ModelInfo] = {
    # Moondream's post-trained v3: the same network saved in transformers'
    # layout. Pinned because the loader's key renames are written against
    # this exact file.
    "parakeet-ultra": ModelInfo(
        name="parakeet-ultra",
        label="Parakeet Ultra",
        size_mb=1260,
        description="Fast and accurate, in 25 languages.",
        repo_id="moondream/parakeet-ultra",
        revision="73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b",
        compatible_engines=_NPU_PARAKEET_ENGINES,
        engine_priorities=_NPU_PARAKEET_ENGINE_PRIORITIES,
        npu_engine_priorities=_NPU_PARAKEET_NPU_ENGINE_PRIORITIES,
        other_npu_engine_priorities=MappingProxyType({"cpu_parakeet": 105}),
        tier="Medium",
        needs="a graphics card with 2 GB free, an Intel NPU, or only the processor and 1 GB of free memory",
    ),
}


# Phonon is Parakeet v3's network, so the native Parakeet engine runs it on an
# RX 9060 XT, packed once from Fermion's dense expansion, and the native CPU
# engine on a processor with AVX2, in half the time of Fermion's own. The NPU
# engine runs it too. On the Intel NPUs it was measured on it leads; elsewhere
# it ranks below both, and Settings can still pick it.
_PHONON2_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_parakeet": 120, "cpu_parakeet": 105, "phonon2_cpu": 100, "openvino_parakeet": 90},
)
_PHONON2_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_parakeet": 110},
)


# Fermion Research's 164 MB compression of parakeet-tdt-0.6b-v3, the
# English-only Phonon-2.5. Pinned because the CPU engine release
# (``fermion-research``) is pinned against this archive.
PHONON2_MODELS: dict[str, ModelInfo] = {
    "phonon-2.5-english": ModelInfo(
        name="phonon-2.5-english",
        label="Phonon 2.5 English",
        size_mb=164,
        description="Fast on any PC. English only.",
        repo_id="FermionResearch/Phonon-2.5-English",
        revision="da200358d638886bc96c758c672ad5568828b119",
        compatible_engines=("phonon2_cpu", "native_parakeet", "openvino_parakeet", "cpu_parakeet"),
        engine_priorities=_PHONON2_ENGINE_PRIORITIES,
        npu_engine_priorities=_PHONON2_NPU_ENGINE_PRIORITIES,
        other_npu_engine_priorities=MappingProxyType({"openvino_parakeet": 102}),
        tier="Small",
        needs="under 1 GB of memory, and no graphics card",
    ),
}

CPU_DEFAULT_MODEL = "phonon-2.5-english"


def default_model_for(hardware: HardwareKind) -> str:
    """The model a fresh install starts on: Phonon-2.5 English when there is no GPU."""
    return CPU_DEFAULT_MODEL if hardware == "cpu" else DEFAULT_MODEL


_QWEN3_ASR_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_qwen3_asr": 100, "cpu_qwen3_asr": 95, "openvino_qwen3_asr": 90, "qwen3_asr": 50},
)
_QWEN3_ASR_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_qwen3_asr": 110},
)

# The most accurate open model on the Open ASR Leaderboard as of Oct 2026,
# run by this repo's own HIP engine (native/engine) on the RX 9060 XT, by its
# own processor engine (native/cpu) on machines without a GPU, by OpenVINO on an
# Intel NPU and by transformers everywhere else. Pinned because the packer's tensor
# layout is written against this exact checkpoint.
QWEN3_ASR_MODELS: dict[str, ModelInfo] = {
    "qwen3-asr-1.7b": ModelInfo(
        name="qwen3-asr-1.7b",
        label="Qwen3-ASR 1.7B",
        size_mb=4080,
        description="Makes the fewest mistakes, in English and Arabic.",
        repo_id="Qwen/Qwen3-ASR-1.7B-hf",
        revision="bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        compatible_engines=("native_qwen3_asr", "cpu_qwen3_asr", "openvino_qwen3_asr", "qwen3_asr"),
        engine_priorities=_QWEN3_ASR_ENGINE_PRIORITIES,
        npu_engine_priorities=_QWEN3_ASR_NPU_ENGINE_PRIORITIES,
        other_npu_engine_priorities=MappingProxyType({"cpu_qwen3_asr": 85}),
        tier="Large",
        needs="a graphics card with 4 GB free. An Intel NPU, or only the processor and 3 GB of free memory, works too but is slower",
    ),
}


_JAIS_ASR_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_jais_asr": 100, "openvino_jais_asr": 90},
)
_JAIS_ASR_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_jais_asr": 110},
)

# Jais-ASR (IFM / MBZUAI, Oct 2026): the most accurate open model on Gulf Arabic, and on Arabic overall, on
# the Open Universal Arabic ASR and QCRI AURA leaderboards. English words inside Arabic stay in English. The
# native engine runs it packed in 4 bits, OpenVINO in 8. Pinned: the packer is written against this checkpoint.
JAIS_ASR_MODELS: dict[str, ModelInfo] = {
    "jais-asr": ModelInfo(
        name="jais-asr",
        label="Jais-ASR",
        size_mb=11460,
        description="Arabic in every dialect, and best at Gulf Arabic. English words stay in English.",
        repo_id="IFM/Jais-ASR",
        revision="1323995fa189c479369a3929be0e95039eba5cba",
        compatible_engines=("native_jais_asr", "openvino_jais_asr"),
        engine_priorities=_JAIS_ASR_ENGINE_PRIORITIES,
        npu_engine_priorities=_JAIS_ASR_NPU_ENGINE_PRIORITIES,
        needs="a graphics card with 6 GB free, or an Intel NPU",
    ),
}
# The models that hear Arabic, best first.
ARABIC_MODELS = ("jais-asr", "qwen3-asr-1.7b")


_NEMOTRON_STREAMING_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"nemotron_streaming": 100},
)


NEMOTRON_STREAMING_MODELS: dict[str, ModelInfo] = {
    "nemotron-speech-streaming-en-0.6b": ModelInfo(
        name="nemotron-speech-streaming-en-0.6b",
        label="Nemotron Streaming",
        size_mb=2470,
        description="Writes while you talk. English only.",
        repo_id="nvidia/nemotron-speech-streaming-en-0.6b",
        compatible_engines=("nemotron_streaming",),
        engine_priorities=_NEMOTRON_STREAMING_ENGINE_PRIORITIES,
    ),
}


ALL_MODELS: dict[str, ModelInfo] = {
    **PARAKEET_MODELS, **PHONON2_MODELS, **NEMOTRON_STREAMING_MODELS, **QWEN3_ASR_MODELS, **JAIS_ASR_MODELS,
}


def is_catalog_model(name: str) -> bool:
    """Whether *name* should appear in the user-facing model catalog."""
    return name in ALL_MODELS


def model_label(name: str) -> str:
    """The name people read for the model *name*."""
    info = ALL_MODELS.get(name)
    return info.label if info else name


def get_model_info(name: str) -> ModelInfo:
    info = ALL_MODELS.get(name)
    if info is None:
        raise ConfigurationError(
            f"Unknown model '{name}'. "
            f"Available: {', '.join(sorted(ALL_MODELS))}"
        )
    return info


_REMOVED_MODEL_REPLACEMENTS: dict[str, str] = {
    "tiny": DEFAULT_MODEL,
    "base": DEFAULT_MODEL,
    "small": DEFAULT_MODEL,
    "medium": DEFAULT_MODEL,
    "large-v3": DEFAULT_MODEL,
    "large-v3-turbo": DEFAULT_MODEL,
    "granite-speech-4.1-2b": DEFAULT_MODEL,
    "granite-speech-5.0-470m-turboctc": DEFAULT_MODEL,
    "ark-asr-3b": DEFAULT_MODEL,
    "parakeet-tdt-0.6b-v2": DEFAULT_MODEL,
    # Parakeet Ultra is NVIDIA's v3 retrained by Moondream: smaller and more accurate.
    "parakeet-tdt-0.6b-v3": DEFAULT_MODEL,
    "nemotron-streaming-compare": "nemotron-speech-streaming-en-0.6b",
    "underdog-bark-3.0": CPU_DEFAULT_MODEL,
    "underdog-bark-3.0-plus": CPU_DEFAULT_MODEL,
    "underdog-bark-3.0-clean": CPU_DEFAULT_MODEL,
    "underdog-bark-3.0-pro": CPU_DEFAULT_MODEL,
    # Same size and engine, fewer errors on real dictation.
    "phonon-2": "phonon-2.5-english",
}
# Live mode needs a model that streams; Phonon only transcribes whole clips.
_REMOVED_MODEL_STREAMING_REPLACEMENTS: dict[str, str] = {
    "underdog-bark-3.0": DEFAULT_MODEL,
    "underdog-bark-3.0-plus": DEFAULT_MODEL,
    "underdog-bark-3.0-clean": DEFAULT_MODEL,
    "underdog-bark-3.0-pro": DEFAULT_MODEL,
}


_CRISPERWHISPER = ("crisperwhisper-2.0-turbo", "crisperwhisper-2.0-large")


def best_model_left(hardware_kind: object, native_gpu: bool, installed: Callable[[str], bool]) -> str:
    """The largest model this computer runs well, preferring one already downloaded.

    Qwen3-ASR on a GPU the native engine knows, Parakeet Ultra on any other
    GPU, Phonon-2.5 English without one.
    """
    if hardware_kind in (None, "cpu"):
        ladder = [CPU_DEFAULT_MODEL]
    elif native_gpu:
        ladder = ["qwen3-asr-1.7b", DEFAULT_MODEL, CPU_DEFAULT_MODEL]
    else:
        ladder = [DEFAULT_MODEL, CPU_DEFAULT_MODEL]
    return next((name for name in ladder if installed(name)), ladder[0])


def migrate_removed_models(
    config: ConfigurationStore, crisperwhisper_replacement: Callable[[], str] = lambda: DEFAULT_MODEL,
) -> None:
    current = config.get("transcription.model_size")
    replacement = crisperwhisper_replacement() if current in _CRISPERWHISPER else _REMOVED_MODEL_REPLACEMENTS.get(current)
    if replacement is None:
        return
    if config.get("transcription.mode", "batch") == "streaming":
        replacement = _REMOVED_MODEL_STREAMING_REPLACEMENTS.get(current, replacement)
    _logger.warning(
        "Model '%s' has been removed; switching to '%s'.", current, replacement
    )
    config.set("transcription.model_size", replacement)
    # An engine pinned for the removed model may not run its replacement.
    config.set("transcription.engine", "auto")
    config.save()



_REMOVED_ENGINES: frozenset[str] = frozenset({
    "ark_asr",
    "crisperwhisper",
    "crisperwhisper_ct2",
    "native_crisperwhisper",
    "openvino_crisperwhisper",
    "faster_whisper",
    "granite_speech",
    "granite_turboctc",
    "transformers",
})


def migrate_engine_field(config: ConfigurationStore) -> None:
    """Normalize ``transcription.engine`` for configs from older builds.

    Legacy configs that pre-date #9 have no ``transcription.engine`` key;
    they get ``"auto"`` so the selector picks the recommended engine for
    the user's hardware. Configs that pinned a now-removed engine are
    reset to ``"auto"`` so startup does not fail building a nonexistent
    engine. Any other explicit value is left alone.
    """
    current = config.get("transcription.engine")
    if current is None:
        _logger.info("Adding 'transcription.engine'='auto' to legacy config.")
        _save_engine(config, "auto")
        return
    if current in _REMOVED_ENGINES:
        _logger.warning(
            "Engine '%s' has been removed; switching to 'auto'.", current,
        )
        _save_engine(config, "auto")


def _save_engine(config: ConfigurationStore, value: str) -> None:
    config.set("transcription.engine", value)
    config.save()

