"""Everything a meeting loads when it starts and lets go of when it stops.

``MeetingModelFiles.asr_model`` says which model writes the lines down. When
dictation already has that one loaded, a Cohere model or Qwen3-ASR, the meeting
borrows that instance between dictations; otherwise it loads its own, on the
engine Skryb picks for this computer, with dictation's engine drafting its text
when it can use a draft (the NPU one). None of them knows Urdu, so Urdu and Auto
meetings hear each line with Whisper Hindi2Hinglish Apex first, and only the
lines that come out English go to the other model. An English meeting begins to
do so when it hears Urdu.
"""

import ctypes
import functools
import importlib.util
import logging
import re
import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path

import numpy as np

from skryb.core.exceptions import ConfigurationError, GpuEngineError, ModelReloadError, TranscriptionError
from skryb.core.paths import AppPaths
from skryb.downloads.failure import graphics_driver_refused, in_words
from skryb.meetings.capture import RATE
from skryb.meetings.cpu_diarizer import CpuDiarizer
from skryb.meetings.diarization import NativeDiarizer
from skryb.meetings.openvino_diarizer import OpenVinoDiarizer
from skryb.meetings.models import (
    DIARIZER, JAIS_ASR, QWEN3_ASR, ROMAN_URDU, URDU_LANGUAGES,
    Diarizer, KeptUrduModel, Labeller, NpuRomanUrduAsr, RomanUrduAsr, Vad, gpu_available, release_gpu,
)
from skryb.output.text_pipeline import remove_fillers
from skryb.people.hints import expect_with_terms, may_be_urdu, read_again, transcribe_with_terms
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_registry import EngineRegistry, EngineSpec
from skryb.transcription.engine_selector import rank_engines
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.hf_model_manager import loadable_snapshot_dir, repo_has_loadable_snapshot
from skryb.transcription.intel_npu import has_intel_npu
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription.model_info import COHERE_MODELS, get_model_info, model_label
from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS, native_diarizer_dll
from skryb.transcription.qwen3_asr_prompt import LinesTranscriber
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.roman_urdu import romanize, urdu_spelling
from skryb.transcription.work_ahead import TextSoFar

# Confirmed Urdu turns in an English-mode meeting before switching the rest of the call to Apex-first routing.
_URDU_PROMOTE_TURNS = 2
# Of Urdu a Cohere model makes English that nobody said. Mostly it finds that less likely than this, as the average of the logs of so
# many pieces or more. The first of the two signs is for loading a model to ask, the other for asking the Urdu model once it is there.
_TO_LOAD_ONE, _TO_ASK = (-0.20, 16), (-0.15, 8)
# Qwen3-ASR's text shows whether it was Urdu. Where there is none, the second such line among so many loads the Urdu model, which takes
# 1.6 GB. In 10 of 39 public meetings in English that is for nothing, but it never took a line of them for Urdu.
_DOUBTED_LINES, _AMONG = 2, 20
# How long a line waits for Qwen3-ASR to load and read it, too. On a slow processor that took 45 s the first time ever, then 4 to 11.
_SECOND_TEXT_SECONDS = 60.0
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
    model: str, on_the_processor: bool = False,
) -> TranscriptionEngine:
    """*model* on the best engine for this computer: the native one on most graphics cards, or the best one *on_the_processor*."""
    info = get_model_info(model)
    license_policy.assert_accepted(info)
    hardware = hardware_detector.detect()
    if on_the_processor:
        hardware = replace(hardware, kind="cpu", gfx_arch=None)
    engines = rank_engines(info, hardware, registry.all_descriptors())
    if not engines:
        raise ConfigurationError(f"{info.label} can't run on this PC. Pick another model on the Model page.")
    return registry.build(engines[0].engine_id, EngineSpec(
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

    English lines go to the other model, which writes English far better. So do
    a line that repeats one word over and over and the "nan" the model writes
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
        asr_model: Callable[[str], str],
        build_asr: Callable[..., TranscriptionEngine],
        diarizer_snapshot: Callable[[], Path],
        roman_urdu_snapshot: Callable[[], Path],
        native_diarizer: Callable[[], Path | None] = lambda: None,
        kept_urdu: KeptUrduModel | None = None,
    ) -> None:
        self._urdu = language in URDU_LANGUAGES
        self._lazy_urdu = language == "en"
        self._urdu_turns = 0
        self._doubted: deque[bool] = deque(maxlen=_AMONG)  # whether each of the last lines was, and Qwen3-ASR didn't read it
        self._apex_unavailable = False
        self._asr_language = "ar" if language == "ar" else "en"
        self._dictation_engine = dictation_engine
        self._turn = turn  # on dictation's engine, with how many dictations wait for its end
        # By the model dictation has. A download or a deletion during the meeting changes nothing for it.
        self._asr_model = functools.cache(asr_model)
        self._build_asr = build_asr
        self._diarizer_snapshot = diarizer_snapshot
        self._roman_urdu_snapshot = roman_urdu_snapshot
        self._native_diarizer = native_diarizer
        self._kept_urdu = kept_urdu
        self._finished = False
        self._own: TranscriptionEngine | None = None
        self._dictation_failed = False  # its engine, at a line of this meeting
        self._cancelled = False
        self._news: str | None = None
        self._expected: Sequence[np.ndarray] = ()
        self._several_at: LinesTranscriber | None = None  # the engine that has written several lines at once
        self._diarizer: Labeller | None = None
        self._roman_urdu: RomanUrduAsr | NpuRomanUrduAsr | None = None

    def voice_detector(self) -> Labeller:
        return Vad()

    def speaker_labeller(self, finished: bool = False) -> tuple[Labeller, str | None]:
        """Who is talking on the speakers, and what to warn of: that this can't be told, or what ``take_news`` has. All but
        PyTorch go through a *finished* recording in bigger steps, about 8 times faster on a card; PyTorch labels it as if live."""
        self._finished = finished
        if self._kept_urdu is not None and not self._urdu and not (finished and self._lazy_urdu):
            self._kept_urdu.let_go()
        dictation = self._dictation_engine()
        if not self._can_borrow(dictation):
            self._own_engine(dictation.model_name)
        if self._urdu:
            self._roman_urdu_engine()
        labeller, warning = self._labeller_for_this_pc(finished)
        return labeller, " ".join(filter(None, (self.take_news(), warning))) or None

    def take_news(self) -> str | None:
        """What there is to say about the model that writes the lines, told once."""
        news, self._news = self._news, None
        return news

    def _labeller_for_this_pc(self, finished: bool) -> tuple[Labeller, str | None]:
        native_dll = self._native_diarizer()
        if native_dll is not None:
            try:
                self._diarizer = NativeDiarizer(self._diarizer_snapshot(), native_dll, finished)
                return self._diarizer, None
            except TranscriptionError as error:
                _logger.warning("The native diarizer didn't load, so another one runs: %s", error)
        self._diarizer = self._pytorch_diarizer() or self._npu_diarizer(finished) or self._processor_diarizer(finished)
        return (self._diarizer, None) if self._diarizer is not None else (Vad(), ONE_SPEAKER_WARNING)

    def _pytorch_diarizer(self) -> Diarizer | None:
        try:
            return Diarizer(self._diarizer_snapshot()) if gpu_available() else None
        except Exception:
            _logger.warning("PyTorch's diarizer didn't load on the graphics card, so another one runs", exc_info=True)
            return None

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

    def cancel(self) -> None:
        """Nobody waits for the rest of the text: a line that is in doubt stays as it is, and no other model hears it."""
        self._cancelled = True

    def transcribe(self, audio: np.ndarray, terms: Sequence[Term]) -> str:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if self._urdu:
            line = self._roman_urdu_engine().transcribe(audio)
            if reads_as_urdu(line):
                return urdu_spelling(line)
        engine, result = self._transcribe_primary(audio, terms)
        if self._lazy_urdu and not self._urdu:
            return self._in_english_or_urdu(audio, terms, engine, result)
        return result.text

    def _in_english_or_urdu(
        self, audio: np.ndarray, terms: Sequence[Term], engine: TranscriptionEngine, result: TranscriptionResult,
    ) -> str:
        """The text of a line in an English meeting, which may be Urdu all the same.

        Qwen3-ASR's text shows that. A Cohere model only finds its own unlikely, or takes it for Arabic. Then the Urdu model hears the
        line, too, if it is loaded, and until then Qwen3-ASR does.
        """
        heard, in_arabic = result, may_be_urdu(result, self._asr_language)
        if self._roman_urdu is not None:
            maybe_urdu = in_arabic or _is_doubted(result, *_TO_ASK)
        else:
            doubted = _is_doubted(result, *_TO_LOAD_ONE)
            if doubted or in_arabic:
                heard = self._read_between_dictations(engine, AudioSegment(audio, RATE), terms, result)
            self._doubted.append(doubted and heard is result)
            maybe_urdu = self._doubted[-1] and sum(self._doubted) >= _DOUBTED_LINES
        if maybe_urdu or _looks_like_urdu(heard.text):
            return self._retry_as_roman_urdu(audio) or romanize(heard.text)
        return heard.text

    def _read_between_dictations(
        self, engine: TranscriptionEngine, audio: AudioSegment, terms: Sequence[Term], result: TranscriptionResult,
    ) -> TranscriptionResult:
        """``read_again``, but a dictation in doubt goes first, and the line the second reader was at is begun anew after it."""
        reader, until = engine.second_reader, time.monotonic() + _SECOND_TEXT_SECONDS
        while reader is not None and not self._cancelled and (left := until - time.monotonic()) > 0:
            before = reader.dictations
            heard = read_again(engine, audio, terms, result, lambda: self._cancelled or reader.dictations > before, left)
            if heard is not result or reader.dictations == before:
                return heard
        return result

    def _transcribe_primary(self, audio: np.ndarray, terms: Sequence[Term]) -> tuple[TranscriptionEngine, TranscriptionResult]:
        """What the model that isn't the Urdu one makes of it, and the engine it ran on."""
        lines = [AudioSegment(np.ascontiguousarray(line, dtype=np.float32), RATE) for line in (audio, *self._expected)]
        try:
            return self._written(lines, terms)
        except (GpuEngineError, ModelReloadError) as refused:  # its turn is over, so no dictation waits until the processor has the model
            if isinstance(refused, ModelReloadError) and not graphics_driver_refused(refused):
                raise  # it rested and has no room for now, so the line waits
            dictation = self._dictation_engine()
            self._dictation_failed |= self._can_borrow(dictation)  # then it was that one
            self._own = self._on_the_processor(self._asr_model(dictation.model_name), refused)
            return self._written(lines, terms)

    def _written(self, lines: list[AudioSegment], terms: Sequence[Term]) -> tuple[TranscriptionEngine, TranscriptionResult]:
        """What the first of *lines* says, by dictation's engine where that has the meeting's model, or else by one of its own."""
        so_far: defaultdict[str, TextSoFar] = defaultdict(TextSoFar)  # by model: the tokens of one mean nothing to another
        while True:
            with self._turn() as waiting:
                engine = self._dictation_engine()
                if not self._can_borrow(engine):
                    break
                so_far[engine.model_name].drop = waiting
                result = self._write_first(engine, lines, terms, so_far[engine.model_name])
            if result is not None:
                self._drop_own()  # one copy is enough, and dictation's stays
                return engine, _without_ums(engine, result)
        engine = self._own_engine(engine.model_name)
        result = self._write_first(engine, lines, terms, TextSoFar())
        assert result is not None  # nobody dictates with this one
        return engine, _without_ums(engine, result)

    def _write_first(
        self, engine: TranscriptionEngine, lines: list[AudioSegment], terms: Sequence[Term], so_far: TextSoFar,
    ) -> TranscriptionResult | None:
        """What the first of *lines* says; None when the engine let a dictation go first and has to be asked again."""
        if getattr(engine, "lines_ahead", 0):
            expect_with_terms(engine, lines, terms, self._asr_language)
            self._several_at = engine if len(lines) > 1 else self._several_at
        if not getattr(engine, "works_ahead", False):
            return transcribe_with_terms(engine, lines[0], terms, self._asr_language)
        result = transcribe_with_terms(engine, lines[0], terms, self._asr_language, so_far)
        return None if so_far.drop.value else result

    def _retry_as_roman_urdu(self, audio: np.ndarray) -> str | None:
        apex = None if self._cancelled else self._lazy_roman_urdu_engine()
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
        """Let go of everything. What fails at that, as on a card that failed before, holds up neither the rest nor the meeting's end."""
        for let_go in (self._drop_diarizer, self._drop_roman_urdu, self._drop_lines, self._drop_own, release_gpu):
            try:
                let_go()
            except Exception:
                _logger.warning("A model of the meeting didn't end well", exc_info=True)

    def _drop_diarizer(self) -> None:
        diarizer, self._diarizer = self._diarizer, None
        if isinstance(diarizer, (NativeDiarizer, OpenVinoDiarizer)):
            diarizer.dispose()

    def _drop_roman_urdu(self) -> None:
        urdu, self._roman_urdu = self._roman_urdu, None
        if isinstance(urdu, NpuRomanUrduAsr):
            urdu.dispose()
        elif urdu is not None and self._finished and self._kept_urdu is not None and gpu_available():
            self._kept_urdu.keep(urdu)

    def _drop_lines(self) -> None:
        several_at, self._several_at = self._several_at, None
        if several_at is not None and several_at is not self._own:
            with self._turn():
                several_at.expect(())  # it stays with dictation, without the memory that takes

    def _drop_own(self) -> None:
        own, self._own = self._own, None
        if own is not None:
            own.dispose()

    def _can_borrow(self, engine: TranscriptionEngine) -> bool:
        """Whether dictation's engine has the model a meeting runs. Once it has failed at a line the meeting leaves it alone."""
        return not self._dictation_failed and engine.model_name == self._asr_model(engine.model_name)

    def _own_engine(self, dictation_model: str) -> TranscriptionEngine:
        if self._own is None:
            model = self._asr_model(dictation_model)
            try:
                self._own = self._loaded(model)
            except GpuEngineError as refused:
                self._own = self._on_the_processor(model, refused)
            _logger.info("Loaded %s for the meeting: dictation uses another model.", model_label(model))
        return self._own

    def _loaded(self, model: str, on_the_processor: bool = False) -> TranscriptionEngine:
        engine = self._build_asr(model=model, on_the_processor=on_the_processor)
        # The NPU engine checks a draft a pass at a time; dictation's engine writes one in a fraction of that. Set
        # before it loads, or it would load an engine of its own for the drafts.
        if hasattr(engine, "drafter") and not self._dictation_failed:
            engine.drafter = self._dictation_draft
        engine.load_model()
        return engine

    def _on_the_processor(self, model: str, refused: GpuEngineError | ModelReloadError) -> TranscriptionEngine:
        """The meeting's own engine once the graphics card has no room for it or can't run it. Jais-ASR would take hours there."""
        if model == JAIS_ASR:
            raise refused
        _logger.warning("The graphics card doesn't run %s for the meeting, so the processor does: %s", model_label(model), refused)
        if self._own is not None:
            self._own.dispose()
        engine = self._loaded(model, on_the_processor=True)
        self._news = f"Your graphics card couldn't run the model, so your processor took over. {in_words(refused)}"
        return engine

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
            _logger.warning("Whisper Hindi2Hinglish Apex didn't load on demand; staying on the other model.", exc_info=True)
            return None

    def _load_lazy_roman_urdu(self) -> RomanUrduAsr | NpuRomanUrduAsr:
        self._roman_urdu = self._kept_or_loaded_roman_urdu("after hearing Urdu in an English meeting")
        return self._roman_urdu

    def _kept_or_loaded_roman_urdu(self, why: str) -> RomanUrduAsr | NpuRomanUrduAsr:
        kept = None if self._kept_urdu is None else self._kept_urdu.take()
        if kept is not None:
            return kept
        snapshot = self._roman_urdu_snapshot()
        if (second_reader := (self._own or self._dictation_engine()).second_reader) is not None:
            second_reader.rest()  # a small card has no room for both, and from now on the meeting asks the Urdu model
        model = self._load_roman_urdu(snapshot)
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


def _is_doubted(result: TranscriptionResult, unlikely: float, pieces: int) -> bool:
    return result.pieces >= pieces and result.log_chance < unlikely


def _without_ums(engine: TranscriptionEngine, result: TranscriptionResult) -> TranscriptionResult:
    """Of 1,000 words said in a meeting a Cohere model writes 35 "um" and "uh", Qwen3-ASR 3. In German "um" is a word."""
    if engine.model_name not in COHERE_MODELS or result.language != "en":
        return result
    return replace(result, text=remove_fillers(result.text))
