"""Cohere Transcribe 2.0 on the processor, for PCs without a graphics card Skryb can use.

``native/cpu/ct_cpu.c`` goes from the sound to the score of every token, on int8 weights packed once from the download
(``cpu_cohere_pack``), inside it. ``CohereWriter`` picks the tokens. No torch, no OpenVINO.
"""

import ctypes
import json
import logging
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from skryb.core.exceptions import TranscriptionError
from skryb.meetings.silero import WINDOW, Silero
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cohere_writer import MOST_WRITTEN, CohereWriter
from skryb.transcription.cpu_cohere_pack import pack
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, fetch, load_packed, read_pack
from skryb.transcription.cpu_parakeet_adapter import engine_threads, processor_engine
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.openvino_parakeet_adapter import split_at_pauses
from skryb.transcription.qwen3_asr_adapter import fold_loops, new_token_budget
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar

if TYPE_CHECKING:
    from collections.abc import Iterator

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_INTS = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_SAMPLE_RATE = 16_000
_LONGEST_SECONDS = 35
_WITHOUT_SPACES = ("ja", "zh")
_SURELY_SPEECH, _FEWEST_WINDOWS = 0.8, 12

_logger = logging.getLogger(__name__)


class CpuCohereAdapter(TranscriptionEngine):
    works_ahead = True
    works_ahead_only_at_pauses = True
    encoder_device = "CPU"

    def __init__(self, snapshot: Path, language: str | None = None) -> None:
        self._snapshot, self._language = snapshot, language
        self._engine: _NativeCohere | None = None

    def load_model(self) -> None:
        started_at = time.monotonic()
        dll = processor_engine("ct")
        self._packed = self._snapshot / PACK_DIRECTORY_NAME / "cohere.bin"
        self._writer, self._engine = load_packed(self._packed, partial(pack, self._snapshot), partial(_open, dll))
        _logger.info("[load_model cohere cpu] %s in %.2fs", self._engine.build, time.monotonic() - started_at)

    def is_model_loaded(self) -> bool:
        return self._engine is not None

    def recording_begins(self) -> None:
        fetch(self._packed)

    def set_hotwords(self, words: Sequence[str]) -> None:
        """Names the decoder tries to spell where the audio is close."""
        if self._engine is not None and tuple(words) != self._writer.names:
            self._writer.listen_for(words)

    def transcribe(self, audio: AudioSegment, so_far: TextSoFar | None = None, clean: bool = False) -> TranscriptionResult:
        """*so_far* comes with a recording that is still being made and read again and again: the same text, sooner. *clean* leaves out
        ums and false starts."""
        if self._engine is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        started_at = time.monotonic()
        parts = split_at_pauses(audio.data, _LONGEST_SECONDS * _SAMPLE_RATE)
        texts = map(self._writer.text, self._read_on(parts, clean, so_far or TextSoFar()))
        between = "" if self._language in _WITHOUT_SPACES else " "
        return TranscriptionResult(
            text=fold_loops(between.join(filter(None, texts))), language=self._language or "en", language_probability=0.0,
            transcription_seconds=time.monotonic() - started_at,
        )

    def _read_on(self, parts: list[np.ndarray], clean: bool, so_far: TextSoFar) -> "Iterator[list[int]]":
        """Each part's tokens. Only the last part still grows, and what it came out as is the draft of the next reading."""
        for at, part in enumerate(parts):
            if so_far.drop.value:
                return
            # It can change in loudness as a whole, so one sample in 100 shows whether it is still the same.
            known = (part.size, hash(part[::100].tobytes()), self._writer.names, clean)
            if known not in so_far.finished:
                drop = so_far.drop if part is parts[-1] else ctypes.c_int(0)
                tokens = self._tokens(part, clean, so_far.guesses.get(at, []), drop)
                so_far.guesses[at] = tokens or so_far.guesses.get(at, [])
                if drop.value:
                    yield tokens
                    return
                so_far.finished[known] = tokens
            yield so_far.finished[known]

    def _tokens(self, samples: np.ndarray, clean: bool, draft: list[int], drop: ctypes.c_int) -> list[int]:
        if not self._engine.listen(samples, drop):
            return []
        budget, prompt = min(new_token_budget(samples.size / _SAMPLE_RATE), MOST_WRITTEN), self._writer.prompt(self._language, clean)
        return self._writer.write(self._engine.read, prompt, budget, draft, lambda: bool(drop.value), lambda: _holds_speech(samples))

    def dispose(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            engine.close()


def _holds_speech(samples: np.ndarray) -> bool:
    """Whether somebody surely speaks, for 0.4 s in all. In 741 public recordings of noise, music, breathing and coughs it's said of 2."""
    return int((Silero()(samples[:samples.size // WINDOW * WINDOW]) > _SURELY_SPEECH).sum()) >= _FEWEST_WINDOWS


def _open(dll: Path, packed: Path) -> "tuple[CohereWriter, _NativeCohere]":
    engine = _NativeCohere(dll, packed)
    try:
        return CohereWriter(engine.pieces()), engine
    except Exception:
        engine.close()
        raise


class _NativeCohere:
    def __init__(self, dll: Path, packed: Path) -> None:
        self.build, self._packed = dll.stem, packed
        self._lib = lib = ctypes.CDLL(str(dll))
        lib.ct_open.restype = ctypes.c_void_p
        lib.ct_open.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        lib.ct_listen.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.ct_read.argtypes = [ctypes.c_void_p, _INTS, ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOATS]
        lib.ct_vocabulary.argtypes = [ctypes.c_void_p]
        lib.ct_close.argtypes = [ctypes.c_void_p]
        self._handle = lib.ct_open(str(packed), engine_threads())
        if not self._handle:
            raise OSError(f"{dll.name} can't run {packed}")
        self._vocabulary = lib.ct_vocabulary(self._handle)

    def pieces(self) -> list[str]:
        pieces = json.loads(read_pack(self._packed)["vocab"].tobytes())
        if len(pieces) != self._vocabulary:
            raise ValueError(f"{len(pieces)} word pieces for {self._vocabulary} tokens")
        return pieces

    def listen(self, samples: np.ndarray, drop: ctypes.c_int | None = None, out: np.ndarray | None = None) -> int:
        """Takes in up to 35 s. How many rows it made of them, none for less than 20 ms or once *drop* turns 1; *out* gets the rows."""
        samples = np.ascontiguousarray(samples, np.float32)
        return self._lib.ct_listen(self._handle, samples, samples.size, None if out is None else out.ctypes.data, drop)

    def read(self, tokens: list[int], start: int, wanted: int) -> np.ndarray:
        """Reads *tokens* from position *start* on; every token's score for coming next after each of the last *wanted*."""
        scores = np.empty((wanted, self._vocabulary), np.float32)
        if self._lib.ct_read(self._handle, np.array(tokens, np.int32), len(tokens), start, wanted, scores) != wanted:
            raise RuntimeError(f"ct_read took no {len(tokens)} tokens at {start}")
        return scores

    def close(self) -> None:
        self._lib.ct_close(self._handle)
