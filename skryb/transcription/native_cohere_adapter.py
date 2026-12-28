"""Cohere Transcribe 2.0 on the graphics card (``native/engine/cohere.hip``), AMD's or NVIDIA's.

It can write eight lines of a recording in little more time than one, when it knows them ahead. Each comes out as it does alone.
"""

import ctypes
import logging
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from skryb.core.exceptions import GpuEngineError
from skryb.core.host_bridge import take_preloaded_qasr
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cohere_adapter import _FLOATS, _INTS, LONGEST, CohereAdapter, CohereEngine
from skryb.transcription.cohere_writer import Asked, Listed, Written
from skryb.transcription.native_engine_dll import SHIPPED_DLL, cuda_dll_name, native_engine_dll
from skryb.transcription.native_gpu_engine import NativeGpuEngine
from skryb.transcription.native_qwen3_asr_adapter import _open_library
from skryb.transcription.qwen3_asr_prompt import ExpectedLine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar, audio_part_key

_ERROR_BUFFER_BYTES = 1024
# The processor's engine reads the one with 8 bits, too, so a PC that uses both has it once.
_FILES = {8: "cohere.bin", 16: "cohere-16.bin"}
_LINES_AT_ONCE, _TOKENS_AT_ONCE = 8, 64  # kPass and kMostScored in cohere.hip
_NO_ROOM = -2

_logger = logging.getLogger(__name__)


class _CardsEngine(CohereEngine):
    """It also takes in several lines, each at a place of its own."""

    def __init__(self, lib: ctypes.CDLL, handle: int, packed: Path) -> None:
        lib.ct_line_listen.argtypes = [ctypes.c_void_p, ctypes.c_int, _FLOATS, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.ct_lines_read.argtypes = [ctypes.c_void_p, _INTS, ctypes.c_int, _FLOATS]
        lib.ct_lines_free.argtypes = [ctypes.c_void_p]
        super().__init__(lib, handle, packed)

    def listen_at(self, place: int, samples: np.ndarray, drop: ctypes.c_int) -> int:
        """``listen`` for one of several lines. _NO_ROOM where the card has no memory for them."""
        samples = np.ascontiguousarray(samples, np.float32)
        heard = self._lib.ct_line_listen(self.handle, place, samples, samples.size, drop)
        return heard if heard == _NO_ROOM else self._done(heard)

    def read_lines(self, asked: Sequence[tuple[int, Asked]]) -> list[np.ndarray]:
        """``read`` for the lines at these places, all in as few passes as they fit in."""
        rows = np.array([(place, token, start + at) for place, (tokens, start, _) in asked for at, token in enumerate(tokens)], np.int32)
        scores = np.empty((len(rows), self._vocabulary), np.float32)
        for first in range(0, len(rows), _TOKENS_AT_ONCE):
            some = rows[first:first + _TOKENS_AT_ONCE]
            if self._done(self._lib.ct_lines_read(self.handle, some, len(some), scores[first:first + _TOKENS_AT_ONCE])) != len(some):
                raise RuntimeError(f"ct_lines_read took no {some.tolist()}")
        ends = np.cumsum([len(tokens) for _, (tokens, _, _) in asked])
        return [scores[end - wanted:end] for end, (_, (_, _, wanted)) in zip(ends, asked, strict=True)]

    def free_lines(self) -> None:
        self._done(self._lib.ct_lines_free(self.handle))


@dataclass(eq=False)
class _Line:
    """A line of a recording that will be asked for soon."""

    samples: np.ndarray
    language: str | None
    listed: Listed  # the names there were when it was first expected
    alone: bool = False  # the engine can't write it beside others
    steps: Generator[Asked | Written, np.ndarray, None] | None = None  # its text in the making
    asked: Asked | None = None  # what it wants to read next
    written: Written | None = None

    def go_on(self, scores: np.ndarray | None = None) -> None:
        step = self.steps.send(scores)
        if isinstance(step, Written):
            self.steps, self.written = None, step
        else:
            self.asked = step


class NativeCohereAdapter(NativeGpuEngine, CohereAdapter):
    # The engine writes eight lines at once. With twice as many known, another takes the place of a short one right away.
    lines_ahead = 15

    def __init__(self, snapshot: Path, language: str | None = None, cuda: bool = False, bits: int = 8, dll_path: Path | None = None) -> None:
        super().__init__(snapshot, language)
        self._dll_path = dll_path or native_engine_dll(cuda=cuda) or (cuda_dll_name(SHIPPED_DLL) if cuda else SHIPPED_DLL)
        self._cuda, self._bits = cuda, bits
        self._expected: dict[tuple[object, ...], _Line] = {}
        self._places: list[_Line | None] = [None] * _LINES_AT_ONCE  # the lines under way, where the engine has them

    def load_model(self) -> None:
        if self._cuda:
            _logger.warning("Running the experimental NVIDIA build of the native engine: %s", self._dll_path.name)
        self._open_packed(_FILES[self._bits], partial(self._open, _open_library(self._dll_path)), self._bits)
        self._handle = self._engine.handle
        _logger.info("[load_model native cohere] complete in %.2fs", self.load_seconds)

    def _open(self, lib: ctypes.CDLL, packed: Path) -> CohereEngine:
        """The model from *packed*. Skryb.exe may have begun to load it before Python was up."""
        started_at = time.perf_counter()
        early = take_preloaded_qasr(packed)
        if early is not None:
            lib = ctypes.CDLL("", handle=early.dll_handle)
        lib.ct_error.restype, lib.ct_error.argtypes = ctypes.c_char_p, [ctypes.c_void_p]
        engine = _CardsEngine(lib, _loaded(lib, packed) if early is None else early.engine_handle, packed)
        self.load_seconds = time.perf_counter() - started_at if early is None else early.load_ms / 1000
        return engine

    def transcribe(
        self, audio: AudioSegment, so_far: TextSoFar | None = None, clean: bool = False, *, alternatives: bool = False,
    ) -> TranscriptionResult:
        self._come_back()
        return super().transcribe(audio, so_far, clean, alternatives=alternatives)

    def alternatives_for(self, audio: AudioSegment, language: str = "en", clean: bool = False) -> tuple[str, ...]:
        self._come_back()
        return super().alternatives_for(audio, language, clean)

    def expect(self, lines: Sequence[ExpectedLine]) -> None:
        """The lines ``transcribe`` is called for next, which are written beside the first of them, with the names given last.

        Lines of the last call that aren't among them are forgotten. With none, their graphics memory goes back.
        """
        if self._writer is None:
            return
        known, new = self._expected, {self._key(sound.data, language): (sound.data, language) for sound, _, language in lines}
        self._expected = {key: known.get(key) or _Line(*line, self._writer.listed) for key, line in new.items()}
        self._places = [line if line in self._expected.values() else None for line in self._places]
        if not lines and self._engine is not None:
            self._engine.free_lines()

    def _key(self, samples: np.ndarray, language: str | None) -> tuple[object, ...]:
        return id(samples), language, self._writer.names

    def _read_on(
        self, parts: list[np.ndarray], language: str | None, clean: bool, so_far: TextSoFar, first: int = 0,
    ) -> Iterator[Written]:
        if len(parts) < 2 or clean or self._expected or not isinstance(self._engine, _CardsEngine):
            yield from super()._read_on(parts, language, clean, so_far, first)
            return
        start = 0
        if language is None:
            part0 = parts[0]
            if so_far.drop.value:
                return
            known0 = (*audio_part_key(first, part0), self._writer.names, clean)
            if known0 not in so_far.finished:
                so_far.cache_misses += 1
                written0 = self._written(part0, language, clean, so_far.guesses.get(first, []), so_far.drop)
                so_far.guesses[first] = list(written0.draft) or so_far.guesses.get(first, [])
                if so_far.drop.value:
                    yield written0
                    return
                so_far.finished[known0] = written0
            else:
                so_far.cache_hits += 1
            yield so_far.finished[known0]
            language = so_far.finished[known0].language or language
            start = 1
        remaining = parts[start:]
        if len(remaining) < 2:
            yield from super()._read_on(remaining, language, clean, so_far, first + start)
            return
        uncached = []
        for at, part in enumerate(remaining, first + start):
            known = (*audio_part_key(at, part), self._writer.names, clean)
            if known not in so_far.finished and 0 < part.size <= LONGEST and part.dtype == np.float32:
                uncached.append((AudioSegment(part, 16_000), None, language))
        if len(uncached) < 2:
            yield from super()._read_on(remaining, language, clean, so_far, first + start)
            return
        batch_language = language
        self.expect(uncached)
        try:
            for at, part in enumerate(remaining, first + start):
                if so_far.drop.value:
                    return
                known = (*audio_part_key(at, part), self._writer.names, clean)
                if known not in so_far.finished:
                    so_far.cache_misses += 1
                    written = self._written(part, language, clean, so_far.guesses.get(at, []), so_far.drop)
                    so_far.guesses[at] = list(written.draft) or so_far.guesses.get(at, [])
                    if so_far.drop.value:
                        yield written
                        return
                    so_far.finished[known] = written
                else:
                    so_far.cache_hits += 1
                yield so_far.finished[known]
                new_lang = so_far.finished[known].language or language
                if new_lang != batch_language and self._expected:
                    self.expect(())
                language = new_lang
        finally:
            self.expect(())

    def _read_cuts(
        self, written: list[Written], clean: bool, so_far: TextSoFar,
    ) -> Callable[[list[tuple[np.ndarray, int]]], list[str]] | None:
        if clean or self._expected or not isinstance(self._engine, _CardsEngine):
            return None

        def batch_cuts(cuts: list[tuple[np.ndarray, int]]) -> list[str]:
            uncached = []
            for around, at in cuts:
                lang = written[~at].language
                known = (*audio_part_key(at, around), self._writer.names, clean)
                if known not in so_far.finished and 0 < around.size <= LONGEST and around.dtype == np.float32:
                    uncached.append((AudioSegment(around, 16_000), None, lang))
            if len(uncached) >= 2:
                self.expect(uncached)
            try:
                return [
                    "".join(self._texts(super(NativeCohereAdapter, self)._read_on([around], written[~at].language, clean, so_far, at)))
                    for around, at in cuts
                ]
            finally:
                if len(uncached) >= 2:
                    self.expect(())

        return batch_cuts

    def _written(self, samples: np.ndarray, language: str | None, clean: bool, draft: list[int], drop: ctypes.c_int) -> Written:
        line = None if clean else self._expected.get(self._key(samples, language))
        if line is not None and not line.alone:
            self._write_beside_others(line, drop)
            if line.written is not None or drop.value:
                return line.written or Written([])
        return super()._written(samples, language, clean, draft, drop)

    def _write_beside_others(self, line: _Line, drop: ctypes.c_int) -> None:
        """Go on with all lines under way until *line* is written, *drop* is set or *line* turns out to need the engine alone."""
        while line.written is None:
            self._take_in(drop)
            if drop.value or line not in self._places:
                return
            under_way = {place: other for place, other in enumerate(self._places) if other is not None}
            scores = self._engine.read_lines([(place, other.asked) for place, other in under_way.items()])
            for (place, other), rows in zip(under_way.items(), scores, strict=True):
                other.go_on(rows)
                if other.written is not None:
                    self._places[place] = None

    def _take_in(self, drop: ctypes.c_int) -> None:
        """Give the free places to the next of the expected lines."""
        if len(self._expected) < 2:
            return
        for line in self._expected.values():
            if line.alone or line.written is not None or line in self._places:
                continue
            if drop.value or None not in self._places:
                return
            self._begin(line, self._places.index(None), drop)

    def _begin(self, line: _Line, place: int, drop: ctypes.c_int) -> None:
        line.alone = line.samples.size > LONGEST
        heard = 0 if line.alone else self._engine.listen_at(place, line.samples, drop)
        line.alone |= heard == _NO_ROOM
        if heard > 0:
            line.steps = self._writer.steps(*self._what_the_writer_is_told(line.samples, line.language, False), line.listed)
            line.go_on()
            self._places[place] = line
        elif not line.alone and not drop.value:
            line.written = Written([])  # too short for the model

    def dispose(self) -> None:
        super().dispose()
        CohereAdapter.dispose(self)

    def _free(self, handle: int) -> None:
        self._places = [None] * _LINES_AT_ONCE  # what the card had of them is gone, so they begin again
        self._close()


def _loaded(lib: ctypes.CDLL, packed: Path) -> int:
    lib.ct_open.restype = ctypes.c_void_p
    lib.ct_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    error = ctypes.create_string_buffer(_ERROR_BUFFER_BYTES)
    handle = lib.ct_open(str(packed).encode(), error, _ERROR_BUFFER_BYTES)
    if handle:
        return handle
    why = error.value.decode(errors="replace")
    if why.startswith("damaged"):
        raise ValueError(why)  # so it is packed again
    raise GpuEngineError(f"Cohere Transcribe didn't start on your graphics card. {why}")
