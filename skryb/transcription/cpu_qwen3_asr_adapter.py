"""Qwen3-ASR on the processor, for PCs without a graphics card Skryb can use.

``native/cpu/qasr_cpu.c`` runs both networks on int8 weights, packed once from the download (``cpu_qwen3_asr_pack``)
inside it: no torch, no OpenVINO. The prompt and the text handling are ``openvino_qwen3_asr_adapter``'s.
"""

import ctypes
import logging
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, packed_once
from skryb.transcription.cpu_parakeet_adapter import engine_threads
from skryb.transcription.cpu_qwen3_asr_pack import pack
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.hf_model_manager import loadable_snapshot_dir
from skryb.transcription.native_engine_dll import native_cpu_dll
from skryb.transcription.openvino_qwen3_asr_adapter import (
    _SAMPLE_RATE,
    _SHORTEST_SAMPLES,
    MAX_RESPONSE_TOKENS,
    PASS_WIDTH,
    OpenVinoQwen3AsrAdapter,
    _load_embedding,
    _tokenizer,
)
from skryb.transcription.qwen3_asr_adapter import new_token_budget
from skryb.transcription.speculative_draft import Draft
from skryb.transcription.whisper_features import log_mel_features

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_INTS = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_TOKENS_PER_SECOND = 13

_logger = logging.getLogger(__name__)


class CpuQwen3AsrAdapter(OpenVinoQwen3AsrAdapter):
    """*draft_engine*, when given, writes a quick first version of English clips, which Qwen checks in one pass."""

    def __init__(
        self, model_dir: Path, repo_id: str, revision: str = "", language: str = "en",
        draft_engine: TranscriptionEngine | None = None,
    ) -> None:
        super().__init__(model_dir, repo_id, revision, language)
        self.draft_engine = draft_engine

    def load_model(self) -> None:
        started_at = time.monotonic()
        snapshot = loadable_snapshot_dir(self._model_dir, self._repo_id, self._revision)
        packed = packed_once(snapshot / PACK_DIRECTORY_NAME / "qwen3-asr.bin", partial(pack, snapshot))
        self._embedding = _load_embedding(snapshot)
        self._tokenizer, self._eos = _tokenizer(snapshot)
        self._bring_up_drafter()
        self._decoder = _NativeQwen(native_cpu_dll("qasr"), packed)
        self._device = "CPU"
        _logger.info("[load_model %s cpu] %s in %.2fs", self.name, self._decoder.build, time.monotonic() - started_at)

    def _bring_up_drafter(self) -> None:
        if self.draft_engine is None:
            return
        try:
            self.draft_engine.load_model()
        except Exception:  # noqa: BLE001 - a draft only saves time
            _logger.warning("The drafting engine did not load", exc_info=True)
            return
        self.drafter = lambda clip: self.draft_engine.transcribe(clip).text

    def _transcribe_piece(self, samples: np.ndarray, context: str | None, language: str | None) -> str:
        # One after the other: each of them uses every core.
        draft = self._draft(samples, language)
        prefix, suffix = (self._ids(text) for text in self._prompt(context, language))
        prompt = np.concatenate([self._embeds(prefix), self._audio(samples), self._embeds(suffix)])
        budget = min(new_token_budget(samples.size / _SAMPLE_RATE), MAX_RESPONSE_TOKENS - PASS_WIDTH)
        tokens = self._decoder.decode(prompt, draft, self._embeds, budget, self._eos)
        return self._finish(self._tokenizer.decode(tokens, skip_special_tokens=False))

    def _audio(self, samples: np.ndarray) -> np.ndarray:
        mel = log_mel_features(np.pad(samples, (0, max(0, _SHORTEST_SAMPLES - samples.size))))
        return self._decoder.audio(np.ascontiguousarray(mel, np.float32), self._embedding.shape[1])

    def dispose(self) -> None:
        with self._lock:
            engine, self._decoder = self._decoder, None
            if engine is not None:
                engine.close()
        super().dispose()
        if self.draft_engine is not None:
            self.draft_engine.dispose()


class _NativeQwen:
    """Greedy decoding on ``qasr_cpu.c``. A whole draft is checked in the pass that reads the prompt: rows cost far less
    side by side than one pass each."""

    def __init__(self, dll: Path, packed: Path) -> None:
        self.build = dll.stem
        self._lib = lib = ctypes.CDLL(str(dll))
        lib.q_open.restype = ctypes.c_void_p
        lib.q_open.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        lib.q_audio.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, _FLOATS]
        lib.q_text.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, ctypes.c_int, ctypes.c_int, _INTS]
        lib.q_close.argtypes = [ctypes.c_void_p]
        self._handle = lib.q_open(str(packed), engine_threads())
        if not self._handle:
            raise OSError(f"{dll.name} can't run {packed}")
        self._cached_prompt: np.ndarray | None = None

    def audio(self, mel: np.ndarray, width: int) -> np.ndarray:
        out = np.empty(((mel.shape[1] // 100 + 1) * _TOKENS_PER_SECOND, width), np.float32)
        return out[:self._lib.q_audio(self._handle, mel, mel.shape[1], out)]

    def decode(
        self, prompt: np.ndarray, drafted: list[int], embeds: Callable[[list[int]], np.ndarray], budget: int,
        eos: tuple[int, ...],
    ) -> list[int]:
        draft = Draft([*drafted, eos[-1]] if drafted else [])
        proposal = draft.propose(len(drafted) + 1)
        choices = self._read_prompt(prompt, embeds(proposal) if proposal else prompt[:0])
        kept, tokens = len(prompt), []
        while True:
            accepted = 0
            while accepted < len(proposal) and choices[accepted] == proposal[accepted]:
                accepted += 1
            new = [*proposal[:accepted], int(choices[accepted])]
            ended = next((i for i, token in enumerate(new) if token in eos), None)
            if ended is not None:
                return tokens + new[:ended]
            tokens += new
            if len(tokens) >= budget:
                return tokens[:budget]
            draft.advance(new)
            kept += accepted
            proposal = draft.propose(PASS_WIDTH - 1)
            choices = self._run(embeds([new[-1], *proposal]), kept, 1 + len(proposal))
            kept += 1

    def _read_prompt(self, prompt: np.ndarray, drafted: np.ndarray) -> np.ndarray:
        """The next token after the prompt and after each drafted one. Rows the last prompt began with too, such as the
        names list, are still cached."""
        cached, self._cached_prompt = self._cached_prompt, None  # nothing is, should this pass fail
        known = _shared_rows(cached, prompt) if cached is not None else 0
        choices = self._run(np.concatenate([prompt[known:], drafted]), known, 1 + len(drafted))
        self._cached_prompt = prompt
        return choices

    def _run(self, rows: np.ndarray, start: int, wanted: int) -> np.ndarray:
        """Feeds *rows* at *start*, dropping what was cached from there on; the next token after each of the last *wanted*."""
        choices = np.empty(wanted, np.int32)
        self._lib.q_text(self._handle, np.ascontiguousarray(rows, np.float32), len(rows), start, wanted, choices)
        return choices

    def close(self) -> None:
        self._lib.q_close(self._handle)


def _shared_rows(cached: np.ndarray, prompt: np.ndarray) -> int:
    """How many leading rows are the same; never the last of *prompt*, whose next token is wanted."""
    most = min(len(cached), len(prompt) - 1)
    same = (cached[:most] == prompt[:most]).all(axis=1)
    return most if same.all() else int(same.argmin())
