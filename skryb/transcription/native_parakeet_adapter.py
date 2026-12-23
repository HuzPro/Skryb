"""Parakeet TDT 0.6B (Parakeet Ultra, Phonon) on the native HIP engine (``native/parakeet``), no torch.

The engine is a DLL of hand-written kernels for the RX 9060 XT (gfx1200). It reads one packed file laid
out as it sits in VRAM, built once from the downloaded snapshot inside it (``snapshots/<sha>/.npk``), the
way the native Qwen3-ASR engine packs ``.qasr``. Phonon is the same network: its ``model.fermion`` is
expanded to dense weights by Fermion's own reader and packed the same way.
"""

import ctypes
import importlib.util
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from skryb.core.exceptions import ConfigurationError, GpuEngineError, TranscriptionError
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.hf_model_manager import loadable_snapshot_dir
from skryb.transcription.native_engine_dll import native_parakeet_dll, native_tdt_dll
from skryb.transcription.openvino_parakeet_adapter import split_at_pauses
from skryb.transcription.parakeet_loader import transformers_layout_weights
from skryb.transcription.phonon2_cpu_adapter import read_artifact
from skryb.transcription.result import TranscriptionResult

_logger = logging.getLogger(__name__)

_PACK_DIRECTORY_NAME = ".npk"
_PACK_FILENAME = "parakeet.bin"
_SAMPLE_RATE = 16000
_TEXT_BUFFER_BYTES = 1 << 20
_ERROR_BUFFER_BYTES = 1024
# nano-parakeet transcribes in 60 s pieces; the same cut keeps the two engines' text the same.
_CHUNK_SECONDS = 60
_SAMPLES_PER_FRAME = 1280
_FRAME_WIDTH = 640


def packed_model_path(weights: Path) -> Path:
    """Where the packed engine file for the snapshot holding *weights* lives."""
    snapshot = weights.parent.parent if weights.parent.name == ".bark" else weights.parent
    return snapshot / _PACK_DIRECTORY_NAME / _PACK_FILENAME


class NativeParakeetAdapter(TranscriptionEngine):
    """Batch Parakeet TDT through ``npk.dll``. One call at a time, like every adapter here."""

    encoder_device = "GPU"

    def __init__(self, model_dir: Path, repo_id: str, dll_path: Path | None = None, cuda: bool = False) -> None:
        self._model_dir = model_dir
        self._repo_id = repo_id
        self._dll_path = dll_path or native_parakeet_dll(cuda=cuda) or Path("npk_cuda.dll" if cuda else "npk.dll")
        self._cuda = cuda
        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self._text = ctypes.create_string_buffer(_TEXT_BUFFER_BYTES)
        self._names_decoder: object | None = None
        self._pieces: list[str] = []

    def load_model(self) -> None:
        started_at = time.perf_counter()
        packed = self._packed_model()
        if self._cuda:
            _logger.warning("Running the experimental NVIDIA build of the native engine: %s", self._dll_path.name)
        self._lib = _open_library(self._dll_path)
        error = ctypes.create_string_buffer(_ERROR_BUFFER_BYTES)
        handle = self._lib.npk_load(str(packed).encode(), error, _ERROR_BUFFER_BYTES)
        if not handle:
            raise GpuEngineError(f"Parakeet didn't start on your graphics card. {error.value.decode(errors='replace')}")
        self._handle = handle
        _logger.info(
            "[load_model native parakeet] complete in %.2fs | %s", time.perf_counter() - started_at, self._stats(),
        )

    def _packed_model(self) -> Path:
        """The engine file for this download, packed from its weights first if that hasn't happened yet."""
        weights = transformers_layout_weights(self._model_dir, self._repo_id)
        if weights is not None:
            packed = packed_model_path(weights)
            if not packed.exists():
                _pack_snapshot(packed, lambda: _safetensors_state(weights))
            return packed
        snapshot = _phonon_snapshot(self._model_dir, self._repo_id)
        if snapshot is None:
            raise TranscriptionError("The model isn't completely downloaded. Download it again on the Model page.")
        packed = snapshot / _PACK_DIRECTORY_NAME / _PACK_FILENAME
        if not packed.exists():
            _pack_snapshot(packed, lambda: _phonon_state(snapshot))
        return packed

    def is_model_loaded(self) -> bool:
        return self._handle is not None

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        if self._handle is None or self._lib is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        if audio.sample_rate != _SAMPLE_RATE:
            raise TranscriptionError(f"Native Parakeet needs {_SAMPLE_RATE} Hz audio, got {audio.sample_rate}")
        started_at = time.perf_counter()
        # From a piece that begins in the middle of a word, Phonon may write a few sentences and leave out the rest.
        parts = [self._transcribe_piece(piece) for piece in split_at_pauses(audio.data, _CHUNK_SECONDS * _SAMPLE_RATE)]
        return TranscriptionResult(
            text=" ".join(part for part in parts if part),
            language="en",
            language_probability=0.0,
            transcription_seconds=time.perf_counter() - started_at,
        )

    def set_hotwords(self, words: Sequence[str]) -> None:
        """Names to listen for. While there are any, the CPU's decoder, which can, reads the graphics card's frames too."""
        library = native_tdt_dll()
        if library is None or not hasattr(self._lib, "npk_frames"):
            return
        if self._names_decoder is None and words:
            from skryb.transcription.native_tdt_decoder import NativeTdtDecoder
            from skryb.transcription.parakeet_pack import decoder_half

            tensors, self._pieces = decoder_half(self._packed_model())
            self._names_decoder = NativeTdtDecoder(library, tensors)
        if self._names_decoder is not None and tuple(words) != self._names_decoder.names:
            self._names_decoder.set_names(words, self._pieces)

    def dispose(self) -> None:
        if self._handle is None or self._lib is None:
            return
        self._lib.npk_free(self._handle)
        self._handle = self._names_decoder = None

    def _transcribe_piece(self, piece: np.ndarray) -> str:
        samples = np.ascontiguousarray(piece, dtype=np.float32)
        if samples.size < 2:
            return ""
        length = self._lib.npk_transcribe(
            self._handle, samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), samples.size,
            self._text, _TEXT_BUFFER_BYTES,
        )
        if length < 0:
            raise GpuEngineError(f"Parakeet stopped with an error. {self._text.value.decode(errors='replace')}")
        _logger.debug("native parakeet %s", self._stats())
        text = self._text.raw[:length].decode("utf-8", errors="replace").strip()
        return self._text_with_names(samples.size) or text

    def _text_with_names(self, samples: int) -> str:
        """The clip just transcribed once more, if a listed name was in it that the graphics card missed; else nothing."""
        if self._names_decoder is None or not self._names_decoder.names:
            return ""
        frames = np.empty((samples // _SAMPLES_PER_FRAME + 2, _FRAME_WIDTH), np.float32)
        count = self._lib.npk_frames(self._handle, frames.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(frames))
        tokens = self._names_decoder.decode_projected(frames[:max(count, 0)])
        if not self._names_decoder.names_heard:
            return ""
        return "".join(self._pieces[token] for token in tokens).replace("\u2581", " ").strip()

    def _stats(self) -> dict:
        return json.loads(self._lib.npk_stats(self._handle).decode())


def _phonon_snapshot(model_dir: Path, repo_id: str) -> Path | None:
    """The installed snapshot when *repo_id* is a Phonon download, else None."""
    try:
        snapshot = loadable_snapshot_dir(model_dir, repo_id)
        read_artifact(snapshot)
    except (ConfigurationError, TranscriptionError):
        return None
    return snapshot


def _safetensors_state(weights: Path) -> dict[str, np.ndarray]:
    from skryb.transcription.parakeet_hf_checkpoint import remap_hf_parakeet_state_dict
    from skryb.transcription.parakeet_pack import read_safetensors

    return remap_hf_parakeet_state_dict(read_safetensors(weights))


def _phonon_state(snapshot: Path) -> dict[str, np.ndarray]:
    from skryb.transcription.parakeet_hf_checkpoint import remap_hf_parakeet_state_dict
    from skryb.transcription.phonon2_cpu_adapter import dense_weights, phonon_container

    return remap_hf_parakeet_state_dict(dense_weights(phonon_container(snapshot)))


def _pack_snapshot(packed: Path, state: Callable[[], dict[str, np.ndarray]]) -> None:
    from skryb.transcription.parakeet_pack import pack_state

    _logger.info("Packing Parakeet for the native engine (once per download): %s", packed)
    started_at = time.perf_counter()
    pack_state(state(), packed)
    _logger.info("Packed in %.1fs", time.perf_counter() - started_at)


def _open_library(dll_path: Path) -> ctypes.CDLL:
    if not dll_path.exists():
        raise GpuEngineError(
            f"Part of Skryb is missing ({dll_path}). "
            "Reinstall Skryb, or in a source checkout run native/parakeet/build.sh (native/cuda/build.py for NVIDIA)."
        )
    hip_bin = _rocm_runtime_dir()
    if hip_bin is not None:
        os.add_dll_directory(str(hip_bin))
    lib = ctypes.CDLL(str(dll_path))
    lib.npk_load.restype = ctypes.c_void_p
    lib.npk_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.npk_transcribe.restype = ctypes.c_int
    lib.npk_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    if hasattr(lib, "npk_frames"):
        lib.npk_frames.restype = ctypes.c_int
        lib.npk_frames.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.npk_stats.restype = ctypes.c_char_p
    lib.npk_stats.argtypes = [ctypes.c_void_p]
    lib.npk_free.restype = None
    lib.npk_free.argtypes = [ctypes.c_void_p]
    return lib


def _rocm_runtime_dir() -> Path | None:
    """The HIP runtime the DLL links against, from the ROCm SDK wheel, found without importing it."""
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))) / "bin"
