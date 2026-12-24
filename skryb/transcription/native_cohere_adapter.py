"""Cohere Transcribe 2.0 on the graphics card (``native/engine/cohere.hip``), AMD's or NVIDIA's."""

import ctypes
import logging
import time
from functools import partial
from pathlib import Path

from skryb.core.exceptions import GpuEngineError
from skryb.core.host_bridge import take_preloaded_qasr
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cohere_adapter import CohereAdapter, CohereEngine
from skryb.transcription.native_engine_dll import SHIPPED_DLL, cuda_dll_name, native_engine_dll
from skryb.transcription.native_gpu_engine import NativeGpuEngine
from skryb.transcription.native_qwen3_asr_adapter import _open_library
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar

_ERROR_BUFFER_BYTES = 1024
# The processor's engine reads the one with 8 bits, too, so a PC that uses both has it once.
_FILES = {8: "cohere.bin", 16: "cohere-16.bin"}

_logger = logging.getLogger(__name__)


class NativeCohereAdapter(NativeGpuEngine, CohereAdapter):
    def __init__(self, snapshot: Path, language: str | None = None, cuda: bool = False, bits: int = 8, dll_path: Path | None = None) -> None:
        super().__init__(snapshot, language)
        self._dll_path = dll_path or native_engine_dll(cuda=cuda) or (cuda_dll_name(SHIPPED_DLL) if cuda else SHIPPED_DLL)
        self._cuda, self._bits = cuda, bits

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
        engine = CohereEngine(lib, _loaded(lib, packed) if early is None else early.engine_handle, packed)
        self.load_seconds = time.perf_counter() - started_at if early is None else early.load_ms / 1000
        return engine

    def transcribe(self, audio: AudioSegment, so_far: TextSoFar | None = None, clean: bool = False) -> TranscriptionResult:
        self._come_back()
        return super().transcribe(audio, so_far, clean)

    def dispose(self) -> None:
        super().dispose()
        CohereAdapter.dispose(self)

    def _free(self, handle: int) -> None:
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
