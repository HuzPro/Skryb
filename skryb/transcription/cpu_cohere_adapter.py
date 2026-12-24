"""Cohere Transcribe 2.0 on the processor (``native/cpu/ct_cpu.c``), for PCs without a graphics card Skryb can use."""

import ctypes
import logging
import time
from functools import partial
from pathlib import Path

from skryb.transcription.cohere_adapter import CohereAdapter, CohereEngine
from skryb.transcription.cpu_pack_file import fetch
from skryb.transcription.cpu_parakeet_adapter import engine_threads, processor_engine

_logger = logging.getLogger(__name__)


class CpuCohereAdapter(CohereAdapter):
    works_ahead_only_at_pauses = True
    encoder_device = "CPU"
    engine_class = CohereEngine

    def load_model(self) -> None:
        started_at = time.monotonic()
        dll = processor_engine("ct")
        self._open_packed("cohere.bin", partial(open_engine, dll, engine_class=self.engine_class))
        _logger.info("[load_model cohere cpu] %s in %.2fs", dll.stem, time.monotonic() - started_at)

    def recording_begins(self) -> None:
        fetch(self._packed)


def open_engine(dll: Path, packed: Path, engine_class: type[CohereEngine] = CohereEngine) -> CohereEngine:
    lib = ctypes.CDLL(str(dll))
    lib.ct_open.restype = ctypes.c_void_p
    lib.ct_open.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
    handle = lib.ct_open(str(packed), engine_threads())
    if not handle:
        raise OSError(f"{dll.name} can't run {packed}")
    return engine_class(lib, handle, packed)
