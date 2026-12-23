"""Everything a meeting loads when it starts and lets go of when it stops.

Speech-to-text is Qwen3-ASR. When dictation already has it loaded, the
meeting borrows that instance between dictations; otherwise it loads its
own, on the engine Skryb picks for this computer, with dictation's engine
drafting its text when it can use a draft (the NPU one). Urdu and Auto
meetings hear each line with Whisper Hindi2Hinglish Apex first, since
Qwen3-ASR has no Urdu, and keep Qwen3-ASR for the lines that come out English.
Arabic meetings run Jais-ASR when it is downloaded, else ask Qwen3-ASR for Arabic.
"""

import ctypes
import importlib.util
import logging
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np

from skryb.core.exceptions import ConfigurationError, TranscriptionError
from skryb.core.paths import AppPaths
from skryb.meetings.capture import RATE
from skryb.meetings.cpu_diarizer import CpuDiarizer
from skryb.meetings.diarization import NativeDiarizer
from skryb.meetings.openvino_diarizer import OpenVinoDiarizer
from skryb.meetings.models import (
    DIARIZER, JAIS_ASR, QWEN3_ASR, ROMAN_URDU, URDU_LANGUAGES,
    Diarizer, KeptUrduModel, Labeller, NpuRomanUrduAsr, RomanUrduAsr, Vad, gpu_available, release_gpu,
)
from skryb.people.hints import expect_with_hint, transcribe_with_hint
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_registry import EngineRegistry, EngineSpec
from skryb.transcription.engine_selector import rank_engines
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.hf_model_manager import loadable_snapshot_dir, repo_has_loadable_snapshot
from skryb.transcription.intel_npu import has_intel_npu
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription.model_info import get_model_info
from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS, native_diarizer_dll
from skryb.transcription.qwen3_asr_prompt import LinesTranscriber, PromptedTranscriber
from skryb.transcription.roman_urdu import romanize, urdu_spelling
from skryb.transcription.work_ahead import TextSoFar

# Confirmed Urdu turns in an English-mode meeting before switching the rest of the call to Apex-first routing.
_URDU_PROMOTE_TURNS = 2
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
# Roman Urdu words English doesn't use; "to", "na" and "ho" are English words too, so they don't count.
_URDU_WORDS = re.compile(
    r"\b(hai|hain|nahin|nahi|kya|ke|ki|ka|aur|main|mein|tha|thi|hum|ham|aap|aapka|yah|vah|yeh|woh|kar|raha|rahi|rahe"
    r"|bhi|se|ko|par)\b", re.IGNORECASE)
_LOOP = re.compile(r"\b(\w+)( \1\b){5,}")
ONE_SPEAKER_WARNING = "Skryb can't tell people apart on this PC, so everyone on the call is Speaker 1."

_logger = logging.getLogger(__name__)


def build_meeting_asr(
    paths: AppPaths, registry: EngineRegistry, hardware_detector: HardwareDetector, license_policy: LicensePolicy,
    model: str = QWEN3_ASR,
) -> TranscriptionEngine:
    """*model* on the best engine for this computer: the native one on most graphics cards."""
    info = get_model_info(model)
    license_policy.assert_accepted(info)
    hardware = hardware_detector.detect()
    engine_id = rank_engines(info, hardware, registry.all_descriptors())[0].engine_id
    return registry.build(engine_id, EngineSpec(
        model_name=info.name, repo_id=info.repo_id, device="cpu" if hardware.kind == "cpu" else "cuda",
        language="en", beam_size=1, model_dir=paths.models_dir, revision=info.revision, hardware_kind=hardware.kind,
    ))


def diarizer_snapshot(models_dir: Path) -> Path:
    return loadable_snapshot_dir(models_dir, DIARIZER.repo_id, DIARIZER.revision)


def roman_urdu_snapshot(models_dir: Path) -> Path:
    repo_dir = models_dir / f"models--{ROMAN_URDU.repo_id.replace('/', '--')}"
    if not repo_has_loadable_snapshot(repo_dir, ROMAN_URDU.revision):
        raise ConfigurationError("The Urdu model isn't downloaded yet. You can download it on the Model page.")
    return loadable_snapshot_dir(models_dir, ROMAN_URDU.repo_id, ROMAN_URDU.revision)


def reads_as_urdu(line: str) -> bool:
    """Whether a line from the Roman Urdu model is Urdu worth keeping.

    English lines go to Qwen3-ASR, which writes English far better. So do a
    line that repeats one word over and over and the "nan" the model writes
    for some short English clips.
    """
    return line.strip().lower() != "nan" and not _LOOP.search(line) and len(_URDU_WORDS.findall(line)) >= 2


def native_diarizer_for(hardware_detector: HardwareDetector) -> Path | None:
    """The native diarizer's DLL for this GPU, AMD's or NVIDIA's build. None when it has no code for the GPU or
    isn't installed."""
    hardware = hardware_detector.detect()
    if hardware.gfx_arch not in NATIVE_GPU_ARCHS:
        return None
    return native_diarizer_dll(cuda=hardware.kind == "nvidia_cuda")


class MeetingModels:
    """Loaded at meeting start by ``speaker_labeller``, released by ``release`` at stop."""

    def __init__(
        self,
        *,
        language: str,
        dictation_engine: Callable[[], TranscriptionEngine],
        turn: Callable[[], AbstractContextManager[ctypes.c_int]],
        build_asr: Callable[[], TranscriptionEngine],
        diarizer_snapshot: Callable[[], Path],
        roman_urdu_snapshot: Callable[[], Path],
        native_diarizer: Callable[[], Path | None] = lambda: None,
        asr_model: str = QWEN3_ASR,
        kept_urdu: KeptUrduModel | None = None,
    ) -> None:
        self._urdu = language in URDU_LANGUAGES
        self._lazy_urdu = language == "en"
        self._urdu_turns = 0
        self._apex_unavailable = False
        self._asr_language = "ar" if language == "ar" else "en"
        self._jais = asr_model == JAIS_ASR
        self._dictation_engine = dictation_engine
        self._turn = turn  # on dictation's engine, with how many dictations wait for its end
        self._build_asr = build_asr
        self._diarizer_snapshot = diarizer_snapshot
        self._roman_urdu_snapshot = roman_urdu_snapshot
        self._native_diarizer = native_diarizer
        self._kept_urdu = kept_urdu
        self._finished = False
        self._own: TranscriptionEngine | None = None
        self._expected: Sequence[np.ndarray] = ()
        self._several_at: LinesTranscriber | None = None  # the engine that has written several lines at once
        self._diarizer: Labeller | None = None
        self._roman_urdu: RomanUrduAsr | NpuRomanUrduAsr | None = None

    def voice_detector(self) -> Labeller:
        return Vad()

    def speaker_labeller(self, finished: bool = False) -> tuple[Labeller, str | None]:
        """Who is talking on the speakers, and a warning when that cannot be told. All but PyTorch go through a *finished*
        recording in bigger steps, about 8 times faster on a card; PyTorch labels it as if live."""
        self._finished = finished
        if self._kept_urdu is not None and not self._urdu and not (finished and self._lazy_urdu):
            self._kept_urdu.let_go()
        if not self._borrowed_engine_is_prompted():
            self._own_engine()
        if self._urdu:
            self._roman_urdu_engine()
        native_dll = self._native_diarizer()
        if native_dll is not None:
            try:
                self._diarizer = NativeDiarizer(self._diarizer_snapshot(), native_dll, finished)
                return self._diarizer, None
            except TranscriptionError as error:
                _logger.warning("The native diarizer didn't load, so the PyTorch one runs: %s", error)
        if gpu_available():
            self._diarizer = Diarizer(self._diarizer_snapshot())
        else:
            self._diarizer = self._npu_diarizer(finished) or self._processor_diarizer(finished)
        return (self._diarizer, None) if self._diarizer is not None else (Vad(), ONE_SPEAKER_WARNING)

    def _npu_diarizer(self, finished: bool) -> OpenVinoDiarizer | None:
        if not has_intel_npu() or importlib.util.find_spec("openvino") is None:
            return None
        try:
            diarizer = OpenVinoDiarizer(self._diarizer_snapshot(), finished)
        except Exception:
            _logger.warning("The NPU diarizer didn't load, so the processor's runs", exc_info=True)
            return None
        return diarizer if diarizer.device == "NPU" else None

    def _processor_diarizer(self, finished: bool) -> CpuDiarizer | None:
        try:
            return CpuDiarizer(self._diarizer_snapshot(), finished)
        except Exception:
            _logger.warning("The diarizer didn't load on the processor, so speakers are not told apart", exc_info=True)
            return None

    def lines_ahead(self) -> int:
        """How many lines of a file to know behind the one it is asked for: its engine then writes several at once."""
        if self._urdu:  # few of them reach that engine
            return 0
        return getattr(self._own or self._dictation_engine(), "lines_ahead", 0)

    def expect(self, lines: Sequence[np.ndarray]) -> None:
        """The lines that follow the next one ``transcribe`` is called for."""
        self._expected = lines

    def transcribe(self, audio: np.ndarray, context: str | None) -> str:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if self._urdu:
            line = self._roman_urdu_engine().transcribe(audio)
            if reads_as_urdu(line):
                return urdu_spelling(line)
        text = self._transcribe_primary(audio, context)
        if self._lazy_urdu and not self._urdu and _looks_like_urdu(text):
            rerouted = self._retry_as_roman_urdu(audio)
            if rerouted is not None:
                return rerouted
            return romanize(text)
        return text

    def _transcribe_primary(self, audio: np.ndarray, context: str | None) -> str:
        lines = [AudioSegment(np.ascontiguousarray(line, dtype=np.float32), RATE) for line in (audio, *self._expected)]
        so_far = TextSoFar()
        while True:
            with self._turn() as so_far.drop:
                engine = self._dictation_engine()
                if not self._can_borrow(engine):
                    break
                text = self._write_first(engine, lines, context, so_far)
            if text is not None:
                return text
        # If dictation switches to Qwen3-ASR mid-meeting, the meeting keeps its own copy until it ends.
        return self._write_first(self._own_engine(), lines, context, TextSoFar()) or ""

    def _write_first(
        self, engine: PromptedTranscriber, lines: list[AudioSegment], context: str | None, so_far: TextSoFar,
    ) -> str | None:
        """The text of the first of *lines*; None when the engine let a dictation go first and has to be asked again."""
        if getattr(engine, "lines_ahead", 0):
            expect_with_hint(engine, lines, context, self._asr_language)
            self._several_at = engine if len(lines) > 1 else self._several_at
        if not getattr(engine, "works_ahead", False):
            return transcribe_with_hint(engine, lines[0], context, self._asr_language).text
        text = transcribe_with_hint(engine, lines[0], context, self._asr_language, so_far).text
        return None if so_far.drop.value else text

    def _retry_as_roman_urdu(self, audio: np.ndarray) -> str | None:
        apex = self._lazy_roman_urdu_engine()
        if apex is None:
            return None
        line = apex.transcribe(audio)
        if not reads_as_urdu(line):
            return None
        self._urdu_turns += 1
        if self._urdu_turns >= _URDU_PROMOTE_TURNS:
            self._urdu = True
            _logger.info("Urdu heard on %d turns; switching this meeting to Roman Urdu routing.", self._urdu_turns)
        return urdu_spelling(line)

    def release(self) -> None:
        if isinstance(self._diarizer, (NativeDiarizer, OpenVinoDiarizer)):
            self._diarizer.dispose()
        self._diarizer = None
        if isinstance(self._roman_urdu, NpuRomanUrduAsr):
            self._roman_urdu.dispose()
        elif self._roman_urdu is not None and self._finished and self._kept_urdu is not None and gpu_available():
            self._kept_urdu.keep(self._roman_urdu)
        self._roman_urdu = None
        if self._several_at is not None and self._several_at is not self._own:
            with self._turn():
                self._several_at.expect(())  # it stays with dictation, without the memory that takes
        self._several_at = None
        if self._own is not None:
            self._own.dispose()
            self._own = None
        release_gpu()

    def _borrowed_engine_is_prompted(self) -> bool:
        return self._can_borrow(self._dictation_engine())

    def _can_borrow(self, engine: TranscriptionEngine) -> bool:
        """Whether dictation's engine is the model this meeting runs: Jais-ASR, or else Qwen3-ASR."""
        return isinstance(engine, PromptedTranscriber) and _is_jais(engine) == self._jais

    def _own_engine(self) -> PromptedTranscriber:
        if self._own is None:
            engine = self._build_asr()
            # The NPU engine checks a draft a pass at a time; dictation's engine writes one in a fraction of that. Set
            # before it loads, or it would load an engine of its own for the drafts.
            if hasattr(engine, "drafter"):
                engine.drafter = self._dictation_draft
            engine.load_model()
            self._own = engine
            _logger.info("Loaded %s for the meeting: dictation uses another model.", "Jais-ASR" if self._jais else "Qwen3-ASR")
        assert isinstance(self._own, PromptedTranscriber)
        return self._own

    def _dictation_draft(self, clip: AudioSegment) -> str:
        with self._turn():
            return self._dictation_engine().transcribe(clip).text

    def _roman_urdu_engine(self) -> RomanUrduAsr | NpuRomanUrduAsr:
        if self._roman_urdu is None:
            self._roman_urdu = self._kept_or_loaded_roman_urdu("for an Urdu meeting")
        return self._roman_urdu

    def _lazy_roman_urdu_engine(self) -> RomanUrduAsr | NpuRomanUrduAsr | None:
        if self._roman_urdu is not None:
            return self._roman_urdu
        if self._apex_unavailable:
            return None
        try:
            return self._load_lazy_roman_urdu()
        except ConfigurationError:
            self._apex_unavailable = True
            return None
        except Exception:
            self._apex_unavailable = True
            _logger.warning("Whisper Hindi2Hinglish Apex didn't load on demand; staying on Qwen3-ASR.", exc_info=True)
            return None

    def _load_lazy_roman_urdu(self) -> RomanUrduAsr | NpuRomanUrduAsr:
        self._roman_urdu = self._kept_or_loaded_roman_urdu("after hearing Urdu in an English meeting")
        return self._roman_urdu

    def _kept_or_loaded_roman_urdu(self, why: str) -> RomanUrduAsr | NpuRomanUrduAsr:
        kept = None if self._kept_urdu is None else self._kept_urdu.take()
        if kept is not None:
            return kept
        model = self._load_roman_urdu(self._roman_urdu_snapshot())
        _logger.info("Loaded Whisper Hindi2Hinglish Apex %s.", why)
        return model

    @staticmethod
    def _load_roman_urdu(snapshot: Path) -> RomanUrduAsr | NpuRomanUrduAsr:
        """On the GPU through PyTorch; without one, its encoder on the NPU, 4-6x faster than PyTorch on the CPU."""
        if gpu_available() or importlib.util.find_spec("openvino") is None:
            return RomanUrduAsr(snapshot)
        try:
            return NpuRomanUrduAsr(snapshot)
        except Exception:
            _logger.warning("Whisper Hindi2Hinglish Apex didn't load on the NPU; it runs on PyTorch", exc_info=True)
            return RomanUrduAsr(snapshot)


def _looks_like_urdu(text: str) -> bool:
    return bool(_DEVANAGARI.search(text)) or reads_as_urdu(text)


def _is_jais(engine: TranscriptionEngine) -> bool:
    from skryb.transcription.native_jais_asr_adapter import NativeJaisAsrAdapter
    from skryb.transcription.openvino_jais_asr_adapter import OpenVinoJaisAsrAdapter

    return isinstance(engine, (NativeJaisAsrAdapter, OpenVinoJaisAsrAdapter))
