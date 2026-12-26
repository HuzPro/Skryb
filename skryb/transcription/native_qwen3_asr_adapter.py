"""Qwen3-ASR-1.7B on the native HIP engine (``native/engine``), with no torch in the process.

The engine is a DLL of hand-written kernels for the RX 9060 XT (gfx1200).
It reads one packed file laid out exactly as it sits in VRAM. That file is
built once from the downloaded snapshot, inside the snapshot it came from
(``snapshots/<sha>/.qasr``).
"""

from __future__ import annotations

import ctypes
import itertools
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.exceptions import GpuEngineError, TranscriptionError
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cuts import mended
from skryb.transcription.native_engine_dll import SHIPPED_DLL, card_has_room, cuda_dll_name, native_engine_dll, open_native_engine
from skryb.transcription.native_gpu_engine import NativeGpuEngine
from skryb.transcription.qwen3_asr_prompt import prompt_text
from skryb.transcription.qwen3_asr_vocabulary import Vocabulary
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.roman_urdu import heard_language, romanize

if TYPE_CHECKING:
    import numpy as np

    from skryb.transcription.qwen3_asr_prompt import ExpectedLine
    from skryb.transcription.work_ahead import TextSoFar


_logger = logging.getLogger(__name__)

_PACK_DIRECTORY_NAME = ".qasr"
_PACK_FILENAME = "qwen3-asr.bin"
_SAMPLE_RATE = 16000
_TEXT_BUFFER_BYTES = 1 << 20
_ERROR_BUFFER_BYTES = 1024
_TOKEN_CACHE_LIMIT = 64
# What it computes with on the card, besides its file. The small copy of the decoder that drafts it leaves out where that doesn't fit.
_BESIDES_THE_FILE = 400 << 20
# More than the engine writes for the longest piece, 45 s at 16 tokens a second and 64 to spare.
_GUESS_TOKENS = 1024
# The engine's own odds of "?" over "." where it ended the transcript with a full stop. On 1,108 of
# Huz's dictations, 0.3 turned 6 full stops into question marks: 2 clearly right, none clearly
# wrong, 4 that read fine either way. Lower bars caught more but got about 3 in 10 wrong.
# Sentences that start with a question word/auxiliary or end with a question tag (", right.") use
# a lower bar so clear questions aren't flattened into statements.
QUESTION_THRESHOLD = 0.3
CUE_QUESTION_THRESHOLD = 0.12
COMMA_DEMOTION_THRESHOLD = 0.4
CONJUNCTION_COMMA_THRESHOLD = 0.3
# What qasr_line_begin and qasr_line_next answer besides a count.
_FAILED, _LINE_ALONE = -1, -2
_LONG_CLIP_SECONDS = 45
_LONG_CLIP_PIECE_SECONDS = 30
QUESTION_MARKS = {"ar": "؟"}
COMMA_MARKS = {"ar": "،"}
_QUESTION_STARTERS = frozenset({
    "what", "who", "where", "when", "why", "how", "which", "whose", "whom",
    "can", "could", "would", "should", "will", "do", "does", "did",
    "is", "are", "was", "were", "am", "have", "has", "had", "may", "might", "shall",
    "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
    "can't", "couldn't", "wouldn't", "shouldn't", "won't", "haven't", "hasn't", "hadn't",
})
_QUESTION_TAG = re.compile(
    r",\s*(?:right|yeah|no|huh|eh|okay|ok|isn't it|aren't they|don't you|doesn't it|didn't you"
    r"|can't we|wouldn't it|won't it|shouldn't it|is it|are they|do you|did you|would you)\s*$",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"[.?!؟\n]")
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc",
    "inc", "ltd", "corp", "approx", "dept", "est",
})
_CONTINUATION_CONJUNCTIONS = frozenset({
    "and", "but", "so", "or", "because", "which", "while", "although",
    "though", "whereas", "unless", "until", "since",
})
_NEXT_WORD = re.compile(r"[ \t]+(\w[\w'’]*)")
_MID_SENTENCE_CAPITAL = re.compile(r"(?<=[\w,;:] )([A-Z][\w'’]*)")


def apply_punctuation_marks(
    text: str,
    marks: Sequence[Mapping[str, object]],
    question_threshold: float = QUESTION_THRESHOLD,
    language: str | None = None,
    comma_threshold: float = COMMA_DEMOTION_THRESHOLD,
    cue_question_threshold: float = CUE_QUESTION_THRESHOLD,
) -> str:
    """Promote mid-dictation/final questions and demote comma-torn mid-sentence stops.

    Each item in *marks* carries ``offset`` (UTF-8 byte offset in *text*),
    ``p_dot``, ``p_question``, ``p_comma``, and ``is_final``.
    """
    if not text or not marks:
        return text
    resolved = _resolve_mark_positions(text, marks)
    if not resolved:
        return text
    mid_capitals = {match.group(1) for match in _MID_SENTENCE_CAPITAL.finditer(text)}
    question_mark = QUESTION_MARKS.get(language or "", "?")
    comma_mark = COMMA_MARKS.get(language or "", ",")
    parts: list[str] = []
    cursor = 0
    seen: set[int] = set()
    for pos, mark in resolved:
        if pos in seen or pos < cursor:
            continue
        seen.add(pos)
        if _is_protected_period(text, pos):
            continue
        p_dot = _as_probability(mark.get("p_dot"))
        p_question = _as_probability(mark.get("p_question"))
        p_comma = _as_probability(mark.get("p_comma"))
        is_final = bool(mark.get("is_final", False)) or not text[pos + 1:].strip()

        pq_denom = p_dot + p_question
        pq_ratio = (p_question / pq_denom) if pq_denom > 0.0 else 0.0
        effective_bar = (
            min(question_threshold, cue_question_threshold)
            if _has_question_cue(text, pos)
            else question_threshold
        )
        if pq_ratio >= effective_bar and (is_final or p_question >= p_comma):
            parts.append(text[cursor:pos])
            parts.append(question_mark)
            cursor = pos + 1
            _logger.info("Full stop heard as a question (p=%.2f, final=%s).", pq_ratio, is_final)
            continue

        if is_final:
            continue
        following = _NEXT_WORD.match(text, pos + 1)
        if following is None:
            continue
        next_word = following.group(1)
        conjunction_bar = max(0.0, comma_threshold - (COMMA_DEMOTION_THRESHOLD - CONJUNCTION_COMMA_THRESHOLD))
        bar = conjunction_bar if next_word.casefold() in _CONTINUATION_CONJUNCTIONS else comma_threshold
        pc_denom = p_dot + p_comma
        pc_ratio = (p_comma / pc_denom) if pc_denom > 0.0 else 0.0
        if pc_ratio < bar:
            continue
        parts.append(text[cursor:pos])
        parts.append(comma_mark)
        parts.append(text[pos + 1:following.start(1)])
        parts.append(_lowercase_continuation(next_word, mid_capitals))
        cursor = following.end(1)
        _logger.info("Mid-sentence pause stop demoted to comma (p=%.2f).", pc_ratio)
    if not parts:
        return text
    parts.append(text[cursor:])
    return "".join(parts)


def _resolve_mark_positions(
    text: str, marks: Sequence[Mapping[str, object]],
) -> list[tuple[int, Mapping[str, object]]]:
    raw = text.encode("utf-8")
    valid: list[tuple[int, Mapping[str, object]]] = []
    for mark in marks:
        offset = mark.get("offset")
        if not isinstance(offset, int) or isinstance(offset, bool):
            continue
        if 0 <= offset < len(raw) and raw[offset] == 0x2E:
            valid.append((offset, mark))
    if not valid:
        return []
    valid.sort(key=lambda item: item[0])
    if text.isascii():
        return [(offset, mark) for offset, mark in valid if offset < len(text) and text[offset] == "."]
    resolved: list[tuple[int, Mapping[str, object]]] = []
    prev_byte = 0
    prev_char = 0
    for offset, mark in valid:
        # 0x2E is ASCII, so raw[prev_byte:offset] always ends on a UTF-8 code-point boundary.
        prev_char += len(raw[prev_byte:offset].decode("utf-8"))
        prev_byte = offset
        if prev_char < len(text) and text[prev_char] == ".":
            resolved.append((prev_char, mark))
    return resolved


def _is_protected_period(text: str, pos: int) -> bool:
    if pos <= 0 or text[pos] != ".":
        return True
    if text[pos - 1] == "." or (pos + 1 < len(text) and text[pos + 1] == "."):
        return True
    if text[pos - 1].isspace():
        return True
    if pos + 1 < len(text) and not text[pos + 1].isspace() and text[pos + 1] not in "\"')]":
        return True
    if pos >= 2 and text[pos - 1].isalpha() and text[pos - 2] == ".":
        return True
    start = pos
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    word = text[start:pos]
    return bool(word) and (start == 0 or not text[start - 1].isalnum()) and word.casefold() in _ABBREVIATIONS


def _has_question_cue(text: str, pos: int) -> bool:
    """Whether the sentence ending at *pos* opens like a question or closes with a question tag."""
    start = 0
    for match in _SENTENCE_BREAK.finditer(text, 0, pos):
        start = match.end()
    sentence = text[start:pos].strip()
    if not sentence:
        return False
    if _QUESTION_TAG.search(sentence):
        return True
    first = sentence.split(None, 1)[0].lstrip("\"'([“‘").rstrip(",;:")
    return first.replace("’", "'").casefold() in _QUESTION_STARTERS


def _final_question_probability(text: str, marks: Sequence[Mapping[str, object]]) -> float | None:
    resolved = _resolve_mark_positions(text, marks)
    for pos, mark in reversed(resolved):
        is_final = bool(mark.get("is_final", False)) or not text[pos + 1:].strip()
        if not is_final:
            continue
        p_dot = _as_probability(mark.get("p_dot"))
        p_question = _as_probability(mark.get("p_question"))
        denom = p_dot + p_question
        return (p_question / denom) if denom > 0.0 else 0.0
    return None


def _split_long_audio(samples: np.ndarray) -> list[np.ndarray]:
    """Split dictations past 45 s near 30 s pauses so Qwen3-ASR keeps punctuation."""
    if samples.size <= _LONG_CLIP_SECONDS * _SAMPLE_RATE:
        return [samples]
    import numpy as np
    from skryb.transcription.openvino_parakeet_adapter import split_at_pauses

    pieces = split_at_pauses(samples, _LONG_CLIP_PIECE_SECONDS * _SAMPLE_RATE) or [samples]
    return [np.ascontiguousarray(piece, dtype=np.float32) for piece in pieces]


def _lowercase_continuation(word: str, mid_capitals: set[str]) -> str:
    if word in mid_capitals or word == "I" or word.startswith(("I'", "I’")):
        return word
    if any(character.isupper() for character in word[1:]):
        return word
    return word[0].lower() + word[1:]


def _as_probability(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value) if math.isfinite(value) and value > 0.0 else 0.0


def _decode_json_bytes(raw: bytes) -> object:
    return json.loads(raw.decode("utf-8"))


def _line_key(audio: AudioSegment, context: str | None, language: str | None) -> tuple[object, ...]:
    return id(audio.data), context, language


def packed_model_path(snapshot: Path) -> Path:
    """Where the packed engine file for *snapshot* lives."""
    return snapshot / _PACK_DIRECTORY_NAME / _PACK_FILENAME


@dataclass(eq=False)
class _Line:
    """A line of a finished recording that will be asked for soon."""

    audio: AudioSegment
    context: str | None
    language: str | None
    alone: bool = False  # the engine can't write it beside others
    result: TranscriptionResult | None = None


class NativeQwen3AsrAdapter(NativeGpuEngine):
    """Batch Qwen3-ASR through ``qasr.dll``. One call at a time, like every adapter here."""

    # Quick enough to read a recording again at every pause while it is being made.
    works_ahead = True
    # The engine writes eight lines at once. With twice as many known, another takes the place of a short one right away.
    lines_ahead = 15
    _expected_pack_magic: bytes | None = b"QASR0002"

    def __init__(
        self, snapshot: Path, dll_path: Path | None = None, question_threshold: float | None = QUESTION_THRESHOLD,
        cuda: bool = False,
    ) -> None:
        self._snapshot = snapshot
        self._dll_path = dll_path or native_engine_dll(cuda=cuda) or (cuda_dll_name(SHIPPED_DLL) if cuda else SHIPPED_DLL)
        self._cuda = cuda
        self._question_threshold = question_threshold
        self._lib: ctypes.CDLL | None = None
        self._text = ctypes.create_string_buffer(_TEXT_BUFFER_BYTES)
        self._tokenizer: Callable[[str], list[int]] | None = None
        self._tokenizer_lock = threading.Lock()
        self._token_cache: dict[str, tuple[int, ...]] = {}
        self._last_question_probability: float | None = None
        self._warned_unprompted = False
        self._expected: dict[tuple[object, ...], _Line] = {}
        self._under_way: dict[int, _Line] = {}  # in the engine, by the number it knows them by
        self._line_numbers = itertools.count()

    @property
    def uses_native_host_preload(self) -> bool:
        from skryb.core.host_bridge import host_owns_mutex

        return host_owns_mutex()

    def has_room(self) -> bool:
        """Whether it fits on the card beside what Skryb has there now. What other programs have there Windows doesn't count."""
        packed = self._packed_path()
        return not packed.exists() or card_has_room(self._dll_path, packed.stat().st_size + _BESIDES_THE_FILE)

    def load_model(self) -> None:
        packed = self._packed_path()
        if self._needs_pack(packed):
            self._pack_snapshot(packed)
        started_at = time.perf_counter()
        if self._cuda:
            _logger.warning("Running the experimental NVIDIA build of the native engine: %s", self._dll_path.name)
        if self._claim_host_preload(packed, started_at):
            return
        self._lib = _open_library(self._dll_path)
        error = ctypes.create_string_buffer(_ERROR_BUFFER_BYTES)
        handle = self._lib.qasr_load(str(packed).encode(), error, _ERROR_BUFFER_BYTES)
        if not handle:
            raise GpuEngineError(f"Qwen3-ASR didn't start on your graphics card. {error.value.decode(errors='replace')}")
        self._handle = handle
        self.load_seconds = time.perf_counter() - started_at
        _logger.info("[load_model native qwen3-asr] complete in %.2fs | %s", self.load_seconds, self._stats())

    def _needs_pack(self, packed: Path) -> bool:
        if not packed.exists():
            return True
        if self._expected_pack_magic is None or not self._has_checkpoint_safetensors():
            return False
        try:
            return self._read_pack_magic(packed) != self._expected_pack_magic
        except OSError:
            return True

    def _read_pack_magic(self, packed: Path) -> bytes:
        assert self._expected_pack_magic is not None
        with packed.open("rb") as handle:
            return handle.read(len(self._expected_pack_magic))

    def _has_checkpoint_safetensors(self) -> bool:
        return (self._snapshot / "model.safetensors").is_file() or (
            self._snapshot / "model.safetensors.index.json"
        ).is_file()

    def _claim_host_preload(self, packed: Path, started_at: float) -> bool:
        from skryb.core.host_bridge import take_preloaded_qasr

        preloaded = take_preloaded_qasr(packed)
        if preloaded is None:
            return False
        self._lib = _configure_library(ctypes.CDLL("", handle=preloaded.dll_handle))
        self._handle = preloaded.engine_handle
        # Skryb.exe loads early only where the last start's engine worked, and loading alone warms the card up.
        self.needs_startup_warmup = False
        self.load_seconds = preloaded.load_ms / 1000.0
        _logger.info(
            "[load_model native qwen3-asr] claimed host preload (%.2fs, wait %.2fs) | %s",
            self.load_seconds, time.perf_counter() - started_at, self._stats(),
        )
        return True

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        lib, handle, samples = self._ready(audio)
        return self._transcribe_pieces(
            samples,
            lambda piece: lib.qasr_transcribe(
                handle, piece.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), piece.size,
                self._text, _TEXT_BUFFER_BYTES,
            ),
            "en",
        )

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        """Transcribe with names to spell and a forced language, or detected when *language* is None.

        *so_far* comes with a recording that is still being made and read again and again: the same text, sooner.
        """
        lib, handle, samples = self._ready(audio)
        if not hasattr(lib, "qasr_transcribe_prompted"):
            self._warn_unprompted_once()
            return self.transcribe(audio)
        line = self._expected.get(_line_key(audio, context, language))
        if line is not None and not line.alone:
            self._write_beside_others(line, None if so_far is None else so_far.drop)
            if line.result is not None:
                return line.result
        prefix, suffix = self._prompt_ids(context, language)
        ints = ctypes.POINTER(ctypes.c_int)
        if so_far is not None and hasattr(lib, "qasr_transcribe_guess"):
            return self._read_pieces(
                samples, lambda piece, at: self._read_again(piece, at, prefix, suffix, language, so_far), language, so_far,
            )
        run_single = lambda piece: self._decoded(
            lambda: lib.qasr_transcribe_prompted(
                handle, piece.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), piece.size,
                prefix.ctypes.data_as(ints), prefix.size, suffix.ctypes.data_as(ints), suffix.size,
                self._text, _TEXT_BUFFER_BYTES,
            ),
            language,
        )
        if so_far is None and not self._expected and hasattr(lib, "qasr_line_begin") and samples.size > _LONG_CLIP_SECONDS * _SAMPLE_RATE:
            pieces = _split_long_audio(samples)
            if len(pieces) >= 2:
                return self._read_pieces_batched(pieces, context, language, run_single)
        return self._read_pieces(samples, lambda piece, _: run_single(piece), language)

    def _read_pieces_batched(
        self,
        pieces: list[np.ndarray],
        context: str | None,
        language: str | None,
        run_single: Callable[[np.ndarray], TranscriptionResult],
    ) -> TranscriptionResult:
        started_at = time.perf_counter()

        def run_batch(chunks: list[np.ndarray]) -> list[TranscriptionResult]:
            segs = [AudioSegment(piece, _SAMPLE_RATE) for piece in chunks]
            self.expect([(seg, context, language) for seg in segs])
            out: list[TranscriptionResult] = []
            for seg, piece in zip(segs, chunks, strict=True):
                line = self._expected.get(_line_key(seg, context, language))
                step: TranscriptionResult | None = None
                if line is not None and not line.alone:
                    self._write_beside_others(line, None)
                    step = line.result
                if step is None:
                    step = run_single(piece)
                out.append(step)
            return out

        texts: list[str] = []
        last_question_prob: float | None = None
        try:
            steps = run_batch(pieces)
            for step in steps:
                texts.append(step.text)
                if step.question_probability is not None:
                    last_question_prob = step.question_probability
            texts = mended(
                texts,
                pieces,
                lambda around, _: run_single(around).text,
                lambda cuts: [step.text for step in run_batch([around for around, _ in cuts])],
            )
        finally:
            self.expect(())
        return TranscriptionResult(
            text=" ".join(filter(None, texts)),
            language=language or "",
            language_probability=0.0,
            transcription_seconds=time.perf_counter() - started_at,
            question_probability=last_question_prob,
        )

    def expect(self, lines: Sequence[ExpectedLine]) -> None:
        """The lines ``transcribe_prompted`` is called for next, which are written beside the first of them.

        Lines of the last call that aren't among them are forgotten. With none, their graphics memory goes back.
        """
        known = self._expected
        self._expected = {_line_key(*line): known.get(_line_key(*line)) or _Line(*line) for line in lines}
        if not lines and self._handle is not None and hasattr(self._lib, "qasr_lines_free"):
            self._lib.qasr_lines_free(self._handle)
            self._under_way.clear()

    def _write_beside_others(self, line: _Line, drop: ctypes.c_int | None) -> None:
        """Go on with all lines under way until *line* is written, *drop* is set or *line* turns out to need the engine alone."""
        number = ctypes.c_int()
        while line.result is None:
            self._begin_lines(drop)
            if line not in self._under_way.values():
                return
            length = self._lib.qasr_line_next(
                self._handle, None if drop is None else ctypes.byref(drop), ctypes.byref(number), self._text, _TEXT_BUFFER_BYTES,
            )
            if number.value < 0 and length >= 0:
                return
            ended = self._under_way.pop(number.value, line)
            if length == _LINE_ALONE:
                ended.alone = True
            else:
                ended.result = self._decoded(lambda: length, ended.language)

    def _begin_lines(self, drop: ctypes.c_int | None) -> None:
        """Hand the engine as many of the expected lines as it takes."""
        if len(self._expected) < 2 or not hasattr(self._lib, "qasr_line_begin"):
            return
        for line in self._expected.values():
            if line.alone or line.result is not None or line in self._under_way.values():
                continue
            if (drop is not None and drop.value) or not self._begun(line):
                return

    def _begun(self, line: _Line) -> bool:
        """Whether the engine took *line* in or never will. It has no place for it while eight others are under way."""
        import numpy as np

        samples = np.ascontiguousarray(line.audio.data, dtype=np.float32)
        line.alone = samples.size > _LONG_CLIP_SECONDS * _SAMPLE_RATE
        if line.alone:
            return True
        prefix, suffix = self._prompt_ids(line.context, line.language)
        number, ints, error = next(self._line_numbers), ctypes.POINTER(ctypes.c_int), ctypes.create_string_buffer(_ERROR_BUFFER_BYTES)
        answer = self._lib.qasr_line_begin(
            self._handle, number, samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), samples.size,
            prefix.ctypes.data_as(ints), prefix.size, suffix.ctypes.data_as(ints), suffix.size, error, _ERROR_BUFFER_BYTES,
        )
        if answer == _FAILED:
            raise GpuEngineError(f"Qwen3-ASR stopped with an error. {error.value.decode(errors='replace')}")
        if answer > 0:
            self._under_way[number] = line
        line.alone = answer == _LINE_ALONE
        return answer != 0

    def _prompt_ids(self, context: str | None, language: str | None) -> list[np.ndarray]:
        import numpy as np

        return [np.array(self._token_ids(text), np.int32) for text in self._prompt(context, language)]

    def _read_again(
        self, piece: np.ndarray, at: int, prefix: np.ndarray, suffix: np.ndarray, language: str | None, so_far: TextSoFar,
    ) -> TranscriptionResult:
        """Piece number *at*: what it came out as before if it is still the same, else read with that as the guess."""
        # Between two runs a piece only gets longer or changes in loudness as a whole, so one sample in 100 shows it.
        known = (at, piece.size, hash(piece[::100].tobytes()), prefix.tobytes(), suffix.tobytes())
        if known in so_far.finished:
            return so_far.finished[known]
        guess = so_far.guesses.get(at, [])
        tokens, count = (ctypes.c_int * _GUESS_TOKENS)(*guess), ctypes.c_int(len(guess))
        ints = ctypes.POINTER(ctypes.c_int)
        result = self._decoded(
            lambda: self._lib.qasr_transcribe_guess(
                self._handle, piece.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), piece.size,
                prefix.ctypes.data_as(ints), prefix.size, suffix.ctypes.data_as(ints), suffix.size,
                tokens, ctypes.byref(count), _GUESS_TOKENS, ctypes.byref(so_far.drop), self._text, _TEXT_BUFFER_BYTES,
            ),
            language,
        )
        so_far.guesses[at] = tokens[:count.value]
        if not so_far.drop.value:
            so_far.finished[known] = result
        return result

    def _transcribe_pieces(
        self,
        samples: np.ndarray,
        run_piece: Callable[[np.ndarray], int],
        language: str | None,
    ) -> TranscriptionResult:
        return self._read_pieces(samples, lambda piece, _: self._decoded(lambda: run_piece(piece), language), language)

    def _read_pieces(
        self,
        samples: np.ndarray,
        read: Callable[[np.ndarray, int], TranscriptionResult],
        language: str | None,
        so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        pieces = _split_long_audio(samples)
        if len(pieces) == 1 and not (so_far is not None and so_far.drop.value):
            return read(pieces[0], 0)
        started_at = time.perf_counter()
        dropped = lambda: so_far is not None and bool(so_far.drop.value)
        texts: list[str] = []
        last_question_prob: float | None = None
        for at, piece in enumerate(pieces):
            if dropped():
                break
            step = read(piece, at)
            texts.append(step.text)
            if step.question_probability is not None:
                last_question_prob = step.question_probability
        texts = mended(texts, pieces, lambda around, at: "" if dropped() else read(around, at).text)
        return TranscriptionResult(
            text=" ".join(filter(None, texts)),
            language=language or "",
            language_probability=0.0,
            transcription_seconds=time.perf_counter() - started_at,
            question_probability=last_question_prob,
        )

    def _ready(self, audio: AudioSegment) -> tuple[ctypes.CDLL, int, np.ndarray]:
        self._come_back()
        if self._handle is None or self._lib is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        if audio.sample_rate != _SAMPLE_RATE:
            raise TranscriptionError(f"Native Qwen3-ASR needs {_SAMPLE_RATE} Hz audio, got {audio.sample_rate}")
        import numpy as np

        return self._lib, self._handle, np.ascontiguousarray(audio.data, dtype=np.float32)

    def _decoded(self, run: Callable[[], int], language: str | None) -> TranscriptionResult:
        started_at = time.perf_counter()
        length = run()
        if length < 0:
            raise GpuEngineError(f"Qwen3-ASR stopped with an error. {self._text.value.decode(errors='replace')}")
        _logger.debug("native qwen3-asr %s", self._stats())
        raw_text = _decode_utf8_clean(self._text.raw[:length])
        self._last_question_probability = None
        finished_text = self._finish(raw_text, language)
        return TranscriptionResult(
            text=finished_text,
            language=language or heard_language(raw_text),
            language_probability=0.0,
            transcription_seconds=time.perf_counter() - started_at,
            question_probability=self._last_question_probability,
        )

    def packed_file(self) -> Path:
        return self._packed_path()

    def _packed_path(self) -> Path:
        return packed_model_path(self._snapshot)

    def _prompt(self, context: str | None, language: str | None) -> tuple[str, str]:
        return prompt_text(context, language)

    def _finish(self, text: str, language: str | None) -> str:
        # Qwen3-ASR has no Urdu: it writes spoken Urdu in Hindi script.
        return romanize(self._adjust_punctuation(text, language))

    def _adjust_punctuation(self, text: str, language: str | None) -> str:
        adjusted, question_prob = self._adjust_punctuation_with_odds(text, language)
        self._last_question_probability = question_prob
        return adjusted

    def _adjust_punctuation_with_odds(self, text: str, language: str | None) -> tuple[str, float | None]:
        if self._question_threshold is None:
            return text, None
        if hasattr(self._lib, "qasr_punctuation_marks"):
            marks = self._read_punctuation_marks()
            if marks:
                prob = _final_question_probability(text, marks)
                return apply_punctuation_marks(text, marks, self._question_threshold, language), prob
            return text, None
        return self._with_heard_question_and_odds(text, language)

    def _read_punctuation_marks(self) -> list[dict[str, object]]:
        raw = self._lib.qasr_punctuation_marks(self._handle)
        if not raw:
            return []
        try:
            parsed = _decode_json_bytes(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            _logger.warning("Ignoring malformed punctuation marks payload from qasr.dll.")
            return []
        return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []

    def _with_heard_question(self, text: str, language: str | None) -> str:
        adjusted, _ = self._with_heard_question_and_odds(text, language)
        return adjusted

    def _with_heard_question_and_odds(self, text: str, language: str | None) -> tuple[str, float | None]:
        """The final full stop as a question mark when the engine nearly chose one."""
        # A qasr.dll built before the readout existed can't hear questions; it still transcribes.
        if self._question_threshold is None or not hasattr(self._lib, "qasr_question_probability"):
            return text, None
        core = text.rstrip()
        if not core.endswith(".") or core.endswith(".."):
            return text, None
        probability = float(self._lib.qasr_question_probability(self._handle))
        logged_prob = probability if math.isfinite(probability) and probability >= 0.0 else None
        effective_bar = (
            min(self._question_threshold, CUE_QUESTION_THRESHOLD)
            if _has_question_cue(core, len(core) - 1)
            else self._question_threshold
        )
        if probability < effective_bar:
            return text, logged_prob
        _logger.info("Final full stop heard as a question (p=%.2f).", probability)
        return core[:-1] + QUESTION_MARKS.get(language or "", "?") + text[len(core):], logged_prob

    def warm_after_ready(self) -> None:
        """Load the tokenizer on a daemon thread once IDLE so the first hinted dictation never stalls."""
        if self._tokenizer is not None:
            return
        threading.Thread(
            target=self._warm_tokenizer_quietly, daemon=True, name="qasr-tokenizer-warm",
        ).start()

    def _warm_tokenizer_quietly(self) -> None:
        try:
            self._ensure_tokenizer()
        except Exception:
            _logger.debug("Background Qwen3-ASR tokenizer warmup failed", exc_info=True)

    def _ensure_tokenizer(self) -> Callable[[str], list[int]]:
        with self._tokenizer_lock:
            if self._tokenizer is None:
                self._tokenizer = Vocabulary(self._snapshot).encode
            return self._tokenizer

    def _token_ids(self, text: str) -> list[int]:
        cached = self._token_cache.get(text)
        if cached is not None:
            return list(cached)
        encode = self._ensure_tokenizer()
        ids = encode(text)
        if len(self._token_cache) >= _TOKEN_CACHE_LIMIT:
            self._token_cache.clear()
        self._token_cache[text] = tuple(ids)
        return ids

    def _warn_unprompted_once(self) -> None:
        if self._warned_unprompted:
            return
        self._warned_unprompted = True
        _logger.warning(
            "This qasr.dll predates prompts: meeting names and the language setting are not passed on. "
            "Rebuild it with native/engine/build.sh.",
        )

    def _free(self, handle: int) -> None:
        self._under_way.clear()  # they are begun again when the model is back
        self._lib.qasr_free(handle)

    def _pack_snapshot(self, packed: Path) -> None:
        from skryb.transcription.qwen3_asr_pack import pack

        _logger.info("Packing Qwen3-ASR for the native engine (once per download): %s", packed)
        started_at = time.perf_counter()
        pack(self._snapshot, packed)
        _logger.info("Packed in %.1fs", time.perf_counter() - started_at)

    def _stats(self) -> dict:
        return json.loads(self._lib.qasr_stats(self._handle).decode())


def _open_library(dll_path: Path) -> ctypes.CDLL:
    if not dll_path.exists():
        raise GpuEngineError(
            f"Part of Skryb is missing ({dll_path}). "
            "Reinstall Skryb, or in a source checkout run native/engine/build.sh (native/cuda/build.py for NVIDIA)."
        )
    return _configure_library(open_native_engine(dll_path))


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.qasr_load.restype = ctypes.c_void_p
    lib.qasr_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.qasr_transcribe.restype = ctypes.c_int
    lib.qasr_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    if hasattr(lib, "qasr_transcribe_prompted"):
        lib.qasr_transcribe_prompted.restype = ctypes.c_int
        ints = ctypes.POINTER(ctypes.c_int)
        lib.qasr_transcribe_prompted.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ints, ctypes.c_int, ints, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ]
    if hasattr(lib, "qasr_transcribe_guess"):
        lib.qasr_transcribe_guess.restype = ctypes.c_int
        ints = ctypes.POINTER(ctypes.c_int)
        lib.qasr_transcribe_guess.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ints, ctypes.c_int, ints, ctypes.c_int,
            ints, ints, ctypes.c_int, ints, ctypes.c_char_p, ctypes.c_int,
        ]
    if hasattr(lib, "qasr_line_begin"):
        ints = ctypes.POINTER(ctypes.c_int)
        lib.qasr_line_begin.restype = ctypes.c_int
        lib.qasr_line_begin.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ints, ctypes.c_int, ints, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int,
        ]
        lib.qasr_line_next.restype = ctypes.c_int
        lib.qasr_line_next.argtypes = [ctypes.c_void_p, ints, ints, ctypes.c_char_p, ctypes.c_int]
        lib.qasr_lines_free.restype = None
        lib.qasr_lines_free.argtypes = [ctypes.c_void_p]
    lib.qasr_stats.restype = ctypes.c_char_p
    lib.qasr_stats.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "qasr_question_probability"):
        lib.qasr_question_probability.restype = ctypes.c_float
        lib.qasr_question_probability.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "qasr_punctuation_marks"):
        lib.qasr_punctuation_marks.restype = ctypes.c_char_p
        lib.qasr_punctuation_marks.argtypes = [ctypes.c_void_p]
    lib.qasr_free.restype = None
    lib.qasr_free.argtypes = [ctypes.c_void_p]
    return lib


def _trim_incomplete_utf8_tail(raw: bytes) -> bytes:
    """Drop an incomplete trailing UTF-8 sequence so decoding never appends U+FFFD."""
    end = len(raw)
    while end > 0:
        i = end - 1
        while i > 0 and (raw[i] & 0xC0) == 0x80:
            i -= 1
        lead = raw[i]
        if lead < 0x80:
            need = 1
        elif 0xC2 <= lead <= 0xDF:
            need = 2
        elif 0xE0 <= lead <= 0xEF:
            need = 3
        elif 0xF0 <= lead <= 0xF4:
            need = 4
        else:
            need = 0
        if need == 0 or end - i < need:
            end = i
        elif end - i > need:
            end = i + need
            break
        else:
            break
    return raw[:end]


def _decode_utf8_clean(raw: bytes) -> str:
    """Decode engine bytes without trailing U+FFFD from a truncated multi-byte character."""
    trimmed = _trim_incomplete_utf8_tail(raw)
    text = trimmed.decode("utf-8", errors="replace")
    if len(trimmed) < len(raw) or text.rstrip().endswith("\ufffd"):
        text = text.rstrip(" \t\r\n\ufffd")
    return text
