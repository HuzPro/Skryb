import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import get_args

from skryb.core.config import ConfigurationStore
from skryb.core.exceptions import ConfigurationError
from skryb.transcription.engine_types import EngineCandidate, EngineId, HardwareKind

_logger = logging.getLogger(__name__)


_EMPTY_PRIORITIES: Mapping[EngineId, int] = MappingProxyType({})
DEFAULT_MODEL = "parakeet-ultra"
COHERE, COHERE_NANO = "cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"

# What dictation can be set to, by the names people read. Hindi isn't offered: Qwen3-ASR takes it from a settings file that names it.
LANGUAGES = {
    "en": "English", "ar": "Arabic", "zh": "Chinese", "nl": "Dutch", "fr": "French", "de": "German", "el": "Greek", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "pl": "Polish", "pt": "Portuguese", "es": "Spanish", "vi": "Vietnamese", "hi": "Hindi",
}
OFFERED_LANGUAGES = tuple(language for language in LANGUAGES if language != "hi")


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
    # What dictation can be set to with it, first what it is set to when it takes over from one with other languages.
    languages: tuple[str, ...] = ("en",)
    # Not offered for dictation any more, except to whoever has it.
    only_if_here: bool = False
    # The name people read; ``name`` is the one config.json and the API use.
    label: str = ""
    # On a graphics card it runs on PyTorch, which its download brings along where it isn't installed.
    needs_pytorch: bool = False
    # The one file with weights to fetch, from a repo that has them in more than one form.
    weights: str = ""
    # What is made of it once and kept beside it, which takes room on the disk too: in millions of bytes, as ``size_mb``.
    packed_mb: int = 0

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


# Of Parakeet Ultra's 25 languages the ones that no other model here knows.
ONLY_ULTRA_KNOWS = frozenset({"bg", "hr", "cs", "da", "et", "fi", "hu", "lv", "lt", "mt", "ro", "ru", "sk", "sl", "sv", "uk"})

PARAKEET_MODELS: dict[str, ModelInfo] = {
    # Moondream's post-trained v3: the same network saved in transformers'
    # layout. Pinned because the loader's key renames are written against
    # this exact file.
    "parakeet-ultra": ModelInfo(
        name="parakeet-ultra",
        label="Parakeet Ultra",
        size_mb=1260,
        description="Fast, in 25 languages.",
        repo_id="moondream/parakeet-ultra",
        revision="73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b",
        compatible_engines=_NPU_PARAKEET_ENGINES,
        engine_priorities=_NPU_PARAKEET_ENGINE_PRIORITIES,
        npu_engine_priorities=_NPU_PARAKEET_NPU_ENGINE_PRIORITIES,
        other_npu_engine_priorities=MappingProxyType({"cpu_parakeet": 105}),
        needs="a graphics card with 2 GB free, an Intel NPU, or only the processor and 1 GB of free memory",
        # It finds out by itself which of its languages is spoken. These are the ones another model can be set to.
        languages=("en", "nl", "fr", "de", "el", "it", "pl", "pt", "es"),
    ),
}


# Phonon is Parakeet v3's network, so the same engines run it: the native ones on
# a graphics card and on the processor, and the NPU's. On the Intel NPUs it was
# measured on that one leads; elsewhere it ranks below both, and Settings can still
# pick it.
_PHONON2_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_parakeet": 120, "cpu_parakeet": 105, "openvino_parakeet": 90},
)
_PHONON2_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_parakeet": 110},
)


# Fermion Research's 164 MB compression of parakeet-tdt-0.6b-v3, the
# English-only Phonon-2.5. Pinned because ``phonon_weights`` reads what is
# in this archive.
PHONON2_MODELS: dict[str, ModelInfo] = {
    "phonon-2.5-english": ModelInfo(
        name="phonon-2.5-english",
        label="Phonon 2.5 English",
        size_mb=164,
        description="Fast on any PC. English only.",
        repo_id="FermionResearch/Phonon-2.5-English",
        revision="da200358d638886bc96c758c672ad5568828b119",
        compatible_engines=("native_parakeet", "openvino_parakeet", "cpu_parakeet"),
        engine_priorities=_PHONON2_ENGINE_PRIORITIES,
        npu_engine_priorities=_PHONON2_NPU_ENGINE_PRIORITIES,
        other_npu_engine_priorities=MappingProxyType({"openvino_parakeet": 102}),
        tier="Small",
        needs="under 1 GB of memory, and no graphics card",
    ),
}

CPU_DEFAULT_MODEL = "phonon-2.5-english"


_COHERE_ENGINES: tuple[EngineId, ...] = ("native_cohere", "cpu_cohere", "openvino_cohere")
_COHERE_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType({"native_cohere": 100, "cpu_cohere": 95, "openvino_cohere": 50})
_COHERE_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType({"openvino_cohere": 110})

# Cohere Transcribe 2.0 in its two sizes, on this repo's own engines for graphics cards (native/engine/cohere.hip) and processors
# (native/cpu/ct_cpu.c), and with the encoder on an Intel NPU through OpenVINO (openvino_cohere_adapter). Pinned because the
# packer's tensor layout is written against these checkpoints, and Skryb.exe opens the packed files by these names before Python
# is up (native/host/skryb_host.c).
COHERE_MODELS: dict[str, ModelInfo] = {
    COHERE: ModelInfo(
        name=COHERE,
        label="Cohere Transcribe 2.0",
        size_mb=4299,
        packed_mb=2243,
        description="The fewest mistakes in our English tests. Knows 14 languages.",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        revision="e7a14c47621a0b2f905fe22e42f601ac0e218201",
        compatible_engines=_COHERE_ENGINES,
        engine_priorities=_COHERE_ENGINE_PRIORITIES,
        npu_engine_priorities=_COHERE_NPU_ENGINE_PRIORITIES,
        tier="Large",
        needs="a graphics card with 3 GB free, an Intel NPU, or only the processor and 3 GB of free memory",
        languages=OFFERED_LANGUAGES,
    ),
    COHERE_NANO: ModelInfo(
        name=COHERE_NANO,
        label="Cohere Transcribe 2.0 Nano",
        size_mb=916,
        packed_mb=497,
        description="Fast on any PC, in 14 languages.",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        revision="d99838e261282b5198596c33d7a106ca66230ff0",
        compatible_engines=_COHERE_ENGINES,
        engine_priorities=_COHERE_ENGINE_PRIORITIES,
        npu_engine_priorities=_COHERE_NPU_ENGINE_PRIORITIES,
        tier="Medium",
        needs="a graphics card with 1 GB free, an Intel NPU, or only the processor and 1 GB of free memory",
        languages=OFFERED_LANGUAGES,
    ),
}


# What a new install starts with. A PC that isn't in here gets Cohere's small model.
_STARTS_WITH: Mapping[HardwareKind, str] = MappingProxyType({
    "nvidia_cuda": DEFAULT_MODEL,  # no NVIDIA card has run a Cohere model yet, so meetings don't ask for one there, either
    "cpu": CPU_DEFAULT_MODEL,
})


def default_model_for(
    hardware: HardwareKind, speaks: Iterable[str], engines_for: Callable[[str], Iterable[EngineCandidate]],
) -> str:
    """The model a fresh install starts with, and the one setup recommends, on a Windows that *speaks* these languages."""
    wanted = _STARTS_WITH.get(hardware, COHERE_NANO)
    if wanted != COHERE_NANO:
        return wanted
    if not ONLY_ULTRA_KNOWS.isdisjoint(speaks):
        return DEFAULT_MODEL
    # Beside a card, Nano on the processor doesn't count: Parakeet Ultra can use that card.
    if any(hardware == "cpu" or engine.engine_id == "native_cohere" for engine in engines_for(wanted)):
        return wanted
    return CPU_DEFAULT_MODEL if hardware == "cpu" else DEFAULT_MODEL


def offered_for_meetings(
    language: str, hardware: HardwareKind | None, engines_for: Callable[[str], Iterable[EngineCandidate]],
) -> str:
    """What meetings in *language* ask for on a PC with no model that can write them: Cohere's small one, or Qwen3-ASR where that one
    can't run. Where none has been tried yet it is the best of the others."""
    if hardware is not None and _STARTS_WITH.get(hardware) == DEFAULT_MODEL:
        return "jais-asr" if language == "ar" else "qwen3-asr-1.7b"
    return COHERE_NANO if any(engines_for(COHERE_NANO)) else "qwen3-asr-1.7b"


_QWEN3_ASR_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_qwen3_asr": 100, "cpu_qwen3_asr": 95, "openvino_qwen3_asr": 90, "qwen3_asr": 50},
)
_QWEN3_ASR_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_qwen3_asr": 110},
)

# What writes meetings down for whoever doesn't dictate with a Cohere model, and reads again what
# one is unsure of. Run by this repo's own HIP engine (native/engine) on the RX 9060 XT, by its
# own processor engine (native/cpu) on machines without a GPU, by OpenVINO on an
# Intel NPU and by transformers everywhere else. Pinned because the packer's tensor
# layout is written against this exact checkpoint.
QWEN3_ASR_MODELS: dict[str, ModelInfo] = {
    "qwen3-asr-1.7b": ModelInfo(
        name="qwen3-asr-1.7b",
        label="Qwen3-ASR 1.7B",
        size_mb=4080,
        description="English and Arabic, and Urdu and Hindi in Latin letters.",
        repo_id="Qwen/Qwen3-ASR-1.7B-hf",
        revision="bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        compatible_engines=("native_qwen3_asr", "cpu_qwen3_asr", "openvino_qwen3_asr", "qwen3_asr"),
        engine_priorities=_QWEN3_ASR_ENGINE_PRIORITIES,
        npu_engine_priorities=_QWEN3_ASR_NPU_ENGINE_PRIORITIES,
        other_npu_engine_priorities=MappingProxyType({"cpu_qwen3_asr": 85}),
        needs="a graphics card with 4 GB free. An Intel NPU, or only the processor and 3 GB of free memory, works too but is slower",
        languages=("en", "ar", "hi"),
    ),
}


_JAIS_ASR_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"native_jais_asr": 100, "openvino_jais_asr": 90},
)
_JAIS_ASR_NPU_ENGINE_PRIORITIES: Mapping[EngineId, int] = MappingProxyType(
    {"openvino_jais_asr": 110},
)

# Jais-ASR (IFM / MBZUAI, Oct 2026), for Arabic. English words inside Arabic stay in English. Both Cohere models
# make fewer mistakes with a fraction of its download, in dictation and in meetings, so only Arabic meetings on an NVIDIA
# card still offer it. The native engine runs it packed in 4 bits, OpenVINO in 8. Pinned: the packer is written against
# this checkpoint.
JAIS_ASR_MODELS: dict[str, ModelInfo] = {
    "jais-asr": ModelInfo(
        name="jais-asr",
        label="Jais-ASR",
        size_mb=11460,
        description="Arabic in every dialect. English words stay in English.",
        repo_id="IFM/Jais-ASR",
        revision="1323995fa189c479369a3929be0e95039eba5cba",
        compatible_engines=("native_jais_asr", "openvino_jais_asr"),
        engine_priorities=_JAIS_ASR_ENGINE_PRIORITIES,
        npu_engine_priorities=_JAIS_ASR_NPU_ENGINE_PRIORITIES,
        needs="a graphics card with 6 GB free, or an Intel NPU",
        languages=("ar",),
        only_if_here=True,
    ),
}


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
        weights="nemotron-speech-streaming-en-0.6b.nemo",
        compatible_engines=("nemotron_streaming",),
        engine_priorities=_NEMOTRON_STREAMING_ENGINE_PRIORITIES,
        needs_pytorch=True,
    ),
}


# By how many mistakes they make in a language they share, the best one last: that is the one Skryb takes for a language.
ALL_MODELS: dict[str, ModelInfo] = {
    **NEMOTRON_STREAMING_MODELS, **PHONON2_MODELS, **PARAKEET_MODELS, **QWEN3_ASR_MODELS, **JAIS_ASR_MODELS,
    COHERE_NANO: COHERE_MODELS[COHERE_NANO], COHERE: COHERE_MODELS[COHERE],
}


def models_for_other_languages(runs_here: Callable[[str], bool]) -> str:
    """Which models know what Cohere Transcribe doesn't, of those this PC can run, as a sentence; empty when none of them does."""
    others = f"{len(ONLY_ULTRA_KNOWS)} other languages"
    qwen, ultra = runs_here("qwen3-asr-1.7b"), runs_here(DEFAULT_MODEL)
    if qwen and ultra:
        return f"Qwen3-ASR knows Urdu and Hindi, and Parakeet Ultra {others}."
    return "Qwen3-ASR knows Urdu and Hindi." if qwen else f"Parakeet Ultra knows {others}." if ultra else ""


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

    Cohere Transcribe on a GPU the native engines know, Parakeet Ultra on any
    other GPU, Phonon-2.5 English without one, unless Cohere's small one is here.
    """
    if hardware_kind in (None, "cpu"):
        return COHERE_NANO if installed(COHERE_NANO) else CPU_DEFAULT_MODEL
    if native_gpu:
        ladder = [COHERE, COHERE_NANO, "qwen3-asr-1.7b", DEFAULT_MODEL, CPU_DEFAULT_MODEL]
    else:
        ladder = [DEFAULT_MODEL, CPU_DEFAULT_MODEL]
    # Where setup doesn't suggest a Cohere model yet, nobody is sent to download one either.
    to_download = [name for name in ladder if name not in COHERE_MODELS or hardware_kind not in _STARTS_WITH]
    return next((name for name in ladder if installed(name)), to_download[0])


def migrate_removed_models(
    config: ConfigurationStore, crisperwhisper_replacement: Callable[[], str] = lambda: DEFAULT_MODEL,
) -> None:
    current = config.get("transcription.model_size")
    if not isinstance(current, str):
        return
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


def migrate_engine_field(config: ConfigurationStore) -> None:
    """Put ``transcription.engine`` on ``"auto"`` unless it names an engine Skryb has.

    The first configs had no such key, and later ones can name an engine that has been
    removed since. No engine could be built for either.
    """
    current = config.get("transcription.engine")
    if current in ("auto", *get_args(EngineId)):
        return
    _logger.info("Switching from engine %r, which Skryb doesn't have, to 'auto'.", current)
    config.set("transcription.engine", "auto")
    config.save()

