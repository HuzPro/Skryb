"""Cohere Transcribe 2.0 but for what its network runs on: from a recording to its text, over and over while it is being made.

``native/cpu/ct_cpu.c`` and ``native/engine/cohere.hip`` go from the sound to the score of every token, on weights packed once from
the download (``cohere_pack``), inside it. ``CohereWriter`` picks the tokens. No torch, no OpenVINO.
"""

import ctypes
import json
import time
from collections.abc import Callable, Sequence
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from skryb.core.exceptions import GpuEngineError, TranscriptionError
from skryb.meetings.silero import WINDOW, Silero
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cohere_pack import pack
from skryb.transcription.cohere_writer import MOST_WRITTEN, CohereWriter, Written
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, load_packed, read_pack
from skryb.transcription.cuts import mended
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.openvino_parakeet_adapter import split_at_pauses
from skryb.transcription.qwen3_asr_adapter import fold_loops, new_token_budget
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar, audio_part_key

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_INTS = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_SAMPLE_RATE = 16_000
LONGEST = 35 * _SAMPLE_RATE  # more is read in parts
_ALTERNATIVES_MAX_SAMPLES = 3 * _SAMPLE_RATE
_WITHOUT_SPACES = ("ja", "zh")
_LOUD = 0.5


class CohereEngine:
    """One open model: sound in, then every token's score for coming next."""

    def __init__(self, lib: ctypes.CDLL, handle: int, packed: Path) -> None:
        lib.ct_listen.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.ct_read.argtypes = [ctypes.c_void_p, _INTS, ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOATS]
        lib.ct_vocabulary.argtypes = [ctypes.c_void_p]
        lib.ct_close.argtypes = [ctypes.c_void_p]
        self._lib, self.handle, self._packed = lib, handle, packed
        self._vocabulary = lib.ct_vocabulary(handle)

    def pieces(self) -> list[str]:
        pieces = json.loads(read_pack(self._packed)["vocab"].tobytes())
        if len(pieces) != self._vocabulary:
            raise ValueError(f"{len(pieces)} word pieces for {self._vocabulary} tokens")
        return pieces

    def listen(self, samples: np.ndarray, drop: ctypes.c_int | None = None, out: np.ndarray | None = None) -> int:
        """Takes in up to 35 s. How many rows it made of them, none for less than 20 ms or once *drop* turns 1; *out* gets the rows."""
        samples = np.ascontiguousarray(samples, np.float32)
        return self._done(self._lib.ct_listen(self.handle, samples, samples.size, None if out is None else out.ctypes.data, drop))

    def read(self, tokens: list[int], start: int, wanted: int) -> np.ndarray:
        """Reads *tokens* from position *start* on; every token's score for coming next after each of the last *wanted*."""
        scores = np.empty((wanted, self._vocabulary), np.float32)
        read = self._done(self._lib.ct_read(self.handle, np.array(tokens, np.int32), len(tokens), start, wanted, scores))
        if read != wanted:
            raise RuntimeError(f"ct_read took no {len(tokens)} tokens at {start}")
        return scores

    def _done(self, result: int) -> int:
        if result < 0:  # only a graphics card gives that
            raise GpuEngineError(f"Cohere Transcribe stopped with an error. {self._lib.ct_error(self.handle).decode(errors='replace')}")
        return result

    def close(self) -> None:
        self._lib.ct_close(self.handle)


class CohereAdapter(TranscriptionEngine):
    """What the processor's engine and the graphics card's have in common."""

    works_ahead = True
    supports_alternatives = True

    def __init__(self, snapshot: Path, language: str | None = None) -> None:
        self._snapshot, self._language = snapshot, language
        self._engine: CohereEngine | None = None
        self._writer: CohereWriter | None = None
        self._last_listened: tuple[object, ...] | None = None

    def _open_packed(self, file_name: str, open_engine: Callable[[Path], CohereEngine], bits: int = 8) -> None:
        """Loads the model from *file_name* beside the download, which is packed first where it isn't there or damaged."""
        self._packed = self._snapshot / PACK_DIRECTORY_NAME / file_name
        self._engine = load_packed(self._packed, partial(pack, self._snapshot, bits=bits), partial(self._with_words, open_engine))

    def _with_words(self, open_engine: Callable[[Path], CohereEngine], packed: Path) -> CohereEngine:
        engine = open_engine(packed)
        try:
            # It stays while the model doesn't: names for the next recording come before the model is back.
            self._writer = self._writer or CohereWriter(engine.pieces())
        except Exception:
            engine.close()
            raise
        return engine

    def is_model_loaded(self) -> bool:
        return self._engine is not None

    def set_hotwords(self, words: Sequence[str]) -> None:
        """Names the decoder tries to spell where the audio is close."""
        if self._writer is not None and tuple(words) != self._writer.names:
            self._writer.listen_for(words)

    def set_language(self, language: str | None) -> None:
        """The one that is probably spoken next. It writes in another where it is sure to hear that."""
        self._language = language

    def transcribe(
        self, audio: AudioSegment, so_far: TextSoFar | None = None, clean: bool = False, *, alternatives: bool = False,
    ) -> TranscriptionResult:
        """*so_far* comes with a recording that is still being made and read again and again: the same text, sooner. *clean* leaves out
        ums and false starts. *alternatives* asks for ranked single-word options on a short single-word clip."""
        if self._engine is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        started_at = time.monotonic()
        so_far = so_far or TextSoFar()
        parts = split_at_pauses(audio.data, LONGEST)
        written = list(self._read_on(parts, self._language, clean, so_far))
        across = lambda around, at: "".join(self._texts(self._read_on([around], written[~at].language, clean, so_far, at)))
        texts = mended(self._texts(written), parts, across, self._read_cuts(written, clean, so_far))
        language = next((part.language for part in written if part.language), self._language or "en")
        between = "" if language in _WITHOUT_SPACES else " "
        whole = written[0] if len(written) == 1 else Written([])  # a doubt is about one part, and another model does no better with all
        final_text = fold_loops(between.join(filter(None, texts)))
        options = self._single_word_alternatives(parts, final_text, language, clean, so_far.drop) if alternatives else ()
        return TranscriptionResult(
            text=final_text, language=language, language_probability=whole.language_chance,
            transcription_seconds=time.monotonic() - started_at,
            unsure=whole.unsure, log_chance=whole.log_chance, pieces=whole.steps,
            alternatives=options,
        )

    def alternatives_for(self, audio: AudioSegment, language: str = "en", clean: bool = False) -> tuple[str, ...]:
        """Ranked single-word options for a short clip, reusing the last encoder pass when it matches."""
        if self._engine is None or self._writer is None:
            return ()
        parts = split_at_pauses(audio.data, LONGEST)
        if len(parts) != 1 or parts[0].size > _ALTERNATIVES_MAX_SAMPLES or language != "en":
            return ()
        samples = parts[0]
        key = audio_part_key(0, samples)
        if self._last_listened != key:
            if not self._engine.listen(samples, ctypes.c_int(0)):
                return ()
            self._last_listened = key
        prompt = self._writer.prompt(language, clean)
        return self._writer.single_word_alternatives(self._engine.read, prompt)

    def _single_word_alternatives(
        self, parts: list[np.ndarray], text: str, language: str, clean: bool, drop: ctypes.c_int,
    ) -> tuple[str, ...]:
        if (
            language != "en"
            or len(parts) != 1
            or parts[0].size > _ALTERNATIVES_MAX_SAMPLES
            or not _is_short_single_word(text)
            or drop.value
        ):
            return ()
        samples = parts[0]
        key = audio_part_key(0, samples)
        if self._last_listened != key:
            if not self._engine.listen(samples, drop):
                return ()
            self._last_listened = key
        prompt = self._writer.prompt(language, clean)
        return self._writer.single_word_alternatives(self._engine.read, prompt, dropped=lambda: bool(drop.value))

    def _texts(self, written: "Iterable[Written]") -> list[str]:
        return [self._writer.text(part.tokens) for part in written]

    def _read_cuts(
        self, written: list[Written], clean: bool, so_far: TextSoFar,
    ) -> Callable[[list[tuple[np.ndarray, int]]], list[str]] | None:
        return None

    def _read_on(
        self, parts: list[np.ndarray], language: str | None, clean: bool, so_far: TextSoFar, first: int = 0,
    ) -> "Iterator[Written]":
        """What each part holds. Only the last one still grows, and what it came out as is the draft of the next reading. The first is
        probably in *language*, and any other, which may be too short to tell, in that of the one before."""
        for at, part in enumerate(parts, first):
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
            language = so_far.finished[known].language or language

    def _written(self, samples: np.ndarray, language: str | None, clean: bool, draft: list[int], drop: ctypes.c_int) -> Written:
        self._last_listened = None
        if not self._engine.listen(samples, drop):
            return Written([])
        self._last_listened = audio_part_key(0, samples)
        prompt, budget, voice = self._what_the_writer_is_told(samples, language, clean)
        return self._writer.write(self._engine.read, prompt, budget, draft, lambda: bool(drop.value), voice)

    def _what_the_writer_is_told(
        self, samples: np.ndarray, language: str | None, clean: bool,
    ) -> tuple[list[int], int, Callable[[], np.ndarray]]:
        """The prompt, how many tokens there are at most, and the chance of a voice in each window, should it ask."""
        budget = min(new_token_budget(samples.size / _SAMPLE_RATE), MOST_WRITTEN)
        return self._writer.prompt(language, clean), budget, cache(partial(_chances_of_a_voice, samples))

    def dispose(self) -> None:
        if self.second_reader is not None:
            self.second_reader.dispose()
        self._close()

    def _close(self) -> None:
        self._last_listened = None
        engine, self._engine = self._engine, None
        if engine is not None:
            engine.close()


def _is_short_single_word(text: str) -> bool:
    stripped = text.strip(" \t\r\n.,;:!?\"'()[]{}-。\u2026")
    return bool(stripped) and len(stripped) <= 30 and len(stripped.split()) == 1 and stripped.isascii()


def _chances_of_a_voice(samples: np.ndarray) -> np.ndarray:
    """In each window of 32 ms, by the detector that meetings use. It overlooks quiet voices, so it hears every recording equally loud."""
    louder = samples * np.float32(_LOUD / max(float(np.abs(samples).max()), 1e-6))
    return Silero()(louder[:louder.size // WINDOW * WINDOW])
