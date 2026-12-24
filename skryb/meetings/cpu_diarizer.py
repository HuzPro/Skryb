"""Who is talking, on the processor, for PCs with neither a graphics card Skryb can use nor an Intel NPU.

``native/cpu/nd_cpu.c`` runs the model step on int8 weights, packed once from NVIDIA's own small file
(``cpu_diarizer_pack``). The features, the speaker cache and the labels are the ones of ``diarization``.
"""

import ctypes
import json
import logging
import time
from functools import partial
from pathlib import Path

import numpy as np

from skryb.core.exceptions import TranscriptionError
from skryb.meetings.cpu_diarizer_pack import pack
from skryb.meetings.diarization import OFFLINE, DiarizerStream, NativeDiarizer, SpeakerCache, speaker_cache_settings
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, load_packed, read_pack
from skryb.transcription.cpu_parakeet_adapter import engine_threads, processor_engine

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_WIDTH = 512
# A step hears the last 21 s and what it has kept of everybody's voice again, so it takes nearly as long however much new
# sound comes with it. A graphics card gets 0.7 s, a processor 1.4, or 2.9 where 1.4 would take more than this share of a
# live meeting. That gives no more lines to the wrong speaker.
_LIVE_SHARE = 0.1
_CHUNK, _LONG_CHUNK = 18, 36
_LOOKAHEAD = 4
_ROW_SECONDS = 0.08
_FULL_STEP_ROWS = 264 + 264 + _LONG_CHUNK + _LOOKAHEAD

_logger = logging.getLogger(__name__)


class CpuDiarizer(NativeDiarizer):
    def __init__(self, snapshot: Path, finished: bool = False) -> None:
        started_at = time.monotonic()
        dll = processor_engine("nd")
        config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        self._cache = SpeakerCache(speaker_cache_settings(config | OFFLINE, finished))
        self._embedder, self._silence, self._engine = _load(snapshot, dll)
        sizes = OFFLINE if finished else _live_sizes(self._engine)
        self._stream = DiarizerStream(snapshot, self._model_step, finished, sizes)
        _logger.info("[load diarizer cpu] %s in %.2fs, %d rows a step", dll.stem, time.monotonic() - started_at, sizes["chunk_length"])


def open_engine(snapshot: Path) -> "_Engine":
    """The model step alone, for a meeting whose graphics card fails in the middle."""
    return _load(snapshot, processor_engine("nd"))[-1]


def _load(snapshot: Path, dll: Path) -> "tuple[np.ndarray, np.ndarray, _Engine]":
    return load_packed(snapshot / PACK_DIRECTORY_NAME / "diarizer.bin", partial(pack, snapshot), partial(_open, dll))


def _open(dll: Path, packed: Path) -> "tuple[np.ndarray, np.ndarray, _Engine]":
    # Copies: a file that is still mapped can't be deleted.
    embedder, silence = (
        np.array(read_pack(packed)[name].view(np.float32).reshape(shape))
        for name, shape in (("embedder", (_WIDTH, -1)), ("silence", (1, _WIDTH)))
    )
    return embedder, silence, _Engine(dll, packed, engine_threads())


def _live_sizes(engine: "_Engine") -> dict[str, int]:
    step = np.random.default_rng(0).standard_normal((_FULL_STEP_ROWS, _WIDTH)).astype(np.float32)
    # The first try also waits for the weights to come from the disk, and another program may get in the way of the next.
    seconds = min(_seconds_for(engine, step) for _ in range(3))
    is_fast = seconds <= _LIVE_SHARE * _CHUNK * _ROW_SECONDS
    return {"chunk_length": _CHUNK if is_fast else _LONG_CHUNK, "chunk_right_context": _LOOKAHEAD}


def _seconds_for(engine: "_Engine", step: np.ndarray) -> float:
    started_at = time.perf_counter()
    engine.forward(step)
    return time.perf_counter() - started_at


class _Engine:
    def __init__(self, dll: Path, packed: Path, threads: int) -> None:
        self._lib = lib = ctypes.CDLL(str(dll))
        lib.nd_open.restype = ctypes.c_void_p
        lib.nd_open.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        lib.nd_forward.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, _FLOATS]
        lib.nd_close.argtypes = [ctypes.c_void_p]
        self._handle = lib.nd_open(str(packed), threads)
        if not self._handle:
            raise OSError(f"{dll.name} can't run {packed}")

    def forward(self, step_input: np.ndarray) -> np.ndarray:
        if self._handle is None:
            raise TranscriptionError("The speaker model was let go")
        logits = np.empty((len(step_input) * 8, 8), np.float32)
        self._lib.nd_forward(self._handle, np.ascontiguousarray(step_input, np.float32), len(step_input), logits)
        return logits

    def free(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            self._lib.nd_close(handle)
