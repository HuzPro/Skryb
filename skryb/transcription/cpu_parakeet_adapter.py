"""Parakeet (Phonon or Ultra) on the processor, for PCs without a graphics card Skryb can use.

``native/cpu/npk_cpu.c`` runs the encoder on 4 or 8 bit weights, ``native/tdt`` makes the features and picks the words:
no torch, no OpenVINO. The weights are packed once from the download (``cpu_parakeet_pack``), inside it.
"""

import ctypes
import logging
import time
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from skryb.core.exceptions import TranscriptionError
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, PackWriter, fetch, load_packed, read_pack
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.native_engine_dll import native_cpu_dll, native_tdt_dll
from skryb.transcription.native_tdt_decoder import NativeTdtDecoder
from skryb.transcription.openvino_graph import Safetensors
from skryb.transcription.openvino_parakeet_adapter import split_at_pauses
from skryb.transcription.parakeet_pack import decoding_half
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar, audio_part_key

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_SAMPLE_RATE = 16_000
_LONGEST_SECONDS = 30
# The features reflect 256 samples at each edge, so a clip needs more than that (16 ms).
_SHORTEST_SAMPLES = 256
_ENCODER_WIDTH = 1024
# More than eight threads wait for memory, and leave nothing for the app being dictated into.
_MOST_THREADS = 8

_logger = logging.getLogger(__name__)


class CpuParakeetAdapter(TranscriptionEngine):
    # Quick enough to read a recording at every pause while it is being made. In between would only cost: what it reads
    # there makes the next run no quicker.
    works_ahead = True
    works_ahead_only_at_pauses = True
    encoder_device = "CPU"

    def __init__(self, snapshot: Path) -> None:
        self._snapshot = snapshot
        self._encoder: _Encoder | None = None
        self._decoder: NativeTdtDecoder | None = None

    def load_model(self) -> None:
        started_at = time.monotonic()
        dll = processor_engine("npk")
        self._packed = self._snapshot / PACK_DIRECTORY_NAME / "parakeet.bin"
        self._decoder, self._pieces, self._encoder = load_packed(self._packed, self._pack, partial(_open, dll))
        _logger.info("[load_model parakeet cpu] %s in %.2fs", self._encoder.build, time.monotonic() - started_at)

    def _pack(self, out: PackWriter) -> None:
        from skryb.transcription.cpu_parakeet_pack import pack
        from skryb.transcription.phonon_weights import phonon_weights

        weights = self._snapshot / "model.safetensors"
        pack(Safetensors(weights) if weights.is_file() else phonon_weights(self._snapshot), out)

    def is_model_loaded(self) -> bool:
        return self._encoder is not None

    def recording_begins(self) -> None:
        fetch(self._packed)

    def set_hotwords(self, words: Sequence[str]) -> None:
        """Names the decoder tries to spell where the audio is close."""
        if self._encoder is not None and tuple(words) != self._decoder.names:
            self._decoder.set_names(words, self._pieces)

    def transcribe(self, audio: AudioSegment, so_far: "TextSoFar | None" = None) -> TranscriptionResult:
        """*so_far* comes with a recording that is still being made and read again and again: the same text, sooner."""
        if self._encoder is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        started_at = time.monotonic()
        parts = split_at_pauses(audio.data, _LONGEST_SECONDS * _SAMPLE_RATE)
        texts = map(self._transcribe_part, parts) if so_far is None else self._read_on(parts, so_far)
        return TranscriptionResult(
            text=" ".join(filter(None, texts)), language="en", language_probability=0.0,
            transcription_seconds=time.monotonic() - started_at,
        )

    def _read_on(self, parts: list[np.ndarray], so_far: "TextSoFar") -> Iterator[str]:
        """Only the last part still grows. Earlier ones stay cached across uniform gain changes, and any part drops promptly."""
        for at, part in enumerate(parts):
            if so_far.drop.value:
                return
            if part is parts[-1]:
                so_far.cache_misses += 1
                yield self._transcribe_part(part, so_far.drop)
                return
            known = (*audio_part_key(at, part), self._decoder.names)
            if known not in so_far.finished:
                so_far.cache_misses += 1
                text = self._transcribe_part(part, so_far.drop)
                if so_far.drop.value:
                    return
                so_far.finished[known] = text
            else:
                so_far.cache_hits += 1
            yield so_far.finished[known]

    def _transcribe_part(self, samples: np.ndarray, drop: ctypes.c_int | None = None) -> str:
        if samples.size <= _SHORTEST_SAMPLES:
            return ""
        tokens = self._decoder.decode(self._encoder(self._decoder.log_mel(samples)[0], drop))
        return "".join(self._pieces[token] for token in tokens).replace("\u2581", " ").strip()

    def dispose(self) -> None:
        encoder, self._encoder, self._decoder = self._encoder, None, None
        if encoder is not None:
            encoder.close()


def _open(dll: Path, packed: Path) -> "tuple[NativeTdtDecoder, list[str], _Encoder]":
    tensors, pieces = decoding_half(read_pack(packed))
    return NativeTdtDecoder(native_tdt_dll(), tensors), pieces, _Encoder(dll, packed)


class _Encoder:
    def __init__(self, dll: Path, packed: Path) -> None:
        self.build = dll.stem
        self._lib = lib = ctypes.CDLL(str(dll))
        lib.pk_open.restype = ctypes.c_void_p
        lib.pk_open.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        lib.pk_encode.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, _FLOATS, ctypes.POINTER(ctypes.c_int)]
        lib.pk_close.argtypes = [ctypes.c_void_p]
        self._handle = lib.pk_open(str(packed), engine_threads())
        if not self._handle:
            raise OSError(f"{dll.name} can't run {packed}")

    def __call__(self, mel: np.ndarray, drop: ctypes.c_int | None = None) -> np.ndarray:
        """Encoder frames for ``[128, T]`` features, none at all if *drop* turns 1 before it is done."""
        mel = np.ascontiguousarray(mel, np.float32)
        out = np.empty((mel.shape[1] // 8 + 2, _ENCODER_WIDTH), np.float32)
        return out[:self._lib.pk_encode(self._handle, mel, mel.shape[1], out, drop)]

    def close(self) -> None:
        self._lib.pk_close(self._handle)


def processor_engine(name: str) -> Path:
    """OSError when this PC has none: Skryb then starts the model's next engine."""
    dll = native_cpu_dll(name)
    if dll is None:
        raise OSError("Skryb's fast engine needs a newer processor, or part of Skryb is missing.")
    return dll


def engine_threads() -> int:
    """One per core: a core's second thread shares the multipliers its first one already fills."""
    import psutil

    return min(psutil.cpu_count(logical=False) or 4, _MOST_THREADS)
