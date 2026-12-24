"""Qwen3-ASR on the processor, for PCs without a graphics card Skryb can use.

``native/cpu/qasr_cpu.c`` runs both networks on int8 weights, packed once from the download (``cpu_qwen3_asr_pack``)
inside it: no torch, no OpenVINO. The prompt and the text handling are ``openvino_qwen3_asr_adapter``'s.
"""

import ctypes
import logging
import time
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, fetch, load_packed
from skryb.transcription.cpu_parakeet_adapter import engine_threads, processor_engine
from skryb.transcription.cpu_qwen3_asr_pack import pack
from skryb.transcription.hf_model_manager import loadable_snapshot_dir
from skryb.transcription.openvino_qwen3_asr_adapter import (
    _SAMPLE_RATE,
    _SHORTEST_SAMPLES,
    MAX_RESPONSE_TOKENS,
    PASS_WIDTH,
    OpenVinoQwen3AsrAdapter,
    _load_embedding,
    _tokenizer,
)
from skryb.transcription.openvino_qwen3_asr_graph import WINDOW_FRAMES
from skryb.transcription.qwen3_asr_adapter import is_looping, new_token_budget
from skryb.transcription.qwen3_asr_prompt import NOBODY, SURE_OF_NOBODY
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.speculative_draft import Draft
from skryb.transcription.whisper_features import log_mel_features
from skryb.transcription.work_ahead import TextSoFar

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_INTS = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_TOKENS_PER_SECOND = 13
# How much of a prompt is read in one go where it may be dropped: half a second's work for two slow cores. All of it in one go would
# save 3% of the whole reading.
_ROWS_AT_ONCE = 48

_logger = logging.getLogger(__name__)


class CpuQwen3AsrAdapter(OpenVinoQwen3AsrAdapter):
    _decoder: "_NativeQwen | None"

    def load_model(self) -> None:
        started_at = time.monotonic()
        dll = processor_engine("qasr")
        snapshot = loadable_snapshot_dir(self._model_dir, self._repo_id, self._revision)
        self._packed = self.packed_file()
        self._embedding = _load_embedding(snapshot)
        self._tokenizer, self._eos = _tokenizer(snapshot)
        self._decoder = load_packed(self._packed, partial(pack, snapshot), partial(_NativeQwen, dll))
        self._device = "CPU"
        _logger.info("[load_model %s cpu] %s in %.2fs", self.name, self._decoder.build, time.monotonic() - started_at)
        if self._language == "en":
            self._ask_for_drafter()

    def packed_file(self) -> Path:
        return loadable_snapshot_dir(self._model_dir, self._repo_id, self._revision) / PACK_DIRECTORY_NAME / "qwen3-asr.bin"

    def recording_begins(self) -> None:
        if self.drafter is not None and self._draft_engine is not None:
            self._draft_engine.recording_begins()
        fetch(self._packed)

    def _drafts_save_time(self) -> bool:
        return True  # a whole draft is checked in the pass that reads the prompt

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        """It is too slow to work ahead, so *so_far* only ends it early, once nobody waits for the text any more."""
        self._drop = None if so_far is None else so_far.drop
        return super().transcribe_prompted(audio, context, language)

    def _transcribe_piece(self, samples: np.ndarray, context: str | None, language: str | None) -> str:
        if _is_dropped(self._drop):
            return ""
        # One after the other: each of them uses every core.
        draft = self._draft(samples, language)
        prefix, suffix = (self._ids(text) for text in self._prompt(context, language))
        prompt = np.concatenate([self._embeds(prefix), self._audio(samples), self._embeds(suffix)])
        budget = min(new_token_budget(samples.size / _SAMPLE_RATE), MAX_RESPONSE_TOKENS - PASS_WIDTH)
        told = len(self._told(suffix))
        tokens = self._decoder.decode(prompt, draft, self._embeds, budget, self._eos, told, self._ids(NOBODY)[0], self._drop)
        return self._finish(self._tokenizer.decode(tokens))

    def _audio(self, samples: np.ndarray) -> np.ndarray:
        mel = log_mel_features(np.pad(samples, (0, max(0, _SHORTEST_SAMPLES - samples.size))))
        return self._decoder.audio(np.ascontiguousarray(mel, np.float32), self._embedding.shape[1], self._drop)

    def dispose(self) -> None:
        with self._lock:
            engine, self._decoder = self._decoder, None
            if engine is not None:
                engine.close()
        super().dispose()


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
        lib.q_likely.restype = ctypes.c_double
        lib.q_likely.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.q_close.argtypes = [ctypes.c_void_p]
        self._handle = lib.q_open(str(packed), engine_threads())
        if not self._handle:
            raise OSError(f"{dll.name} can't run {packed}")
        self._cached_prompt: np.ndarray | None = None

    def audio(self, mel: np.ndarray, width: int, drop: ctypes.c_int | None = None) -> np.ndarray:
        """The model hears every 8 s by themselves, so what may be dropped is heard one window after the other."""
        out, rows = np.empty(((mel.shape[1] // 100 + 1) * _TOKENS_PER_SECOND, width), np.float32), 0
        at_once = mel.shape[1] if drop is None else WINDOW_FRAMES
        for start in range(0, mel.shape[1], at_once):
            if _is_dropped(drop):
                break
            window = np.ascontiguousarray(mel[:, start:start + at_once])
            rows += self._lib.q_audio(self._handle, window, window.shape[1], out[rows:])
        return out[:rows]

    def decode(
        self, prompt: np.ndarray, drafted: list[int], embeds: Callable[[list[int]], np.ndarray], budget: int,
        eos: tuple[int, ...], told: int = 0, nobody: int = -1, drop: ctypes.c_int | None = None,
    ) -> list[int]:
        """The last *told* rows of *prompt* tell the model the language. Nothing is written where it would have named *nobody*, and
        no more once *drop* is 1."""
        draft = Draft([*drafted, eos[-1]] if drafted else [])
        proposal = draft.propose(len(drafted) + 1)
        choices = self._read_prompt(prompt, embeds(proposal) if proposal else prompt[:0], told, drop)
        if choices is None or told and choices[0] == nobody and self._likely(nobody) > SURE_OF_NOBODY:
            return []
        choices = choices[told:]
        kept, tokens = len(prompt), []
        while not _is_dropped(drop):
            accepted = 0
            while accepted < len(proposal) and choices[accepted] == proposal[accepted]:
                accepted += 1
            new = [*proposal[:accepted], int(choices[accepted])]
            for token in new:
                if token in eos:
                    return tokens
                tokens.append(token)
                if len(tokens) == budget or is_looping(tokens, budget):
                    return tokens
            draft.advance(new)
            kept += accepted
            proposal = draft.propose(PASS_WIDTH - 1)
            choices = self._run(embeds([new[-1], *proposal]), kept, 1 + len(proposal))
            kept += 1
        return tokens

    def _read_prompt(self, prompt: np.ndarray, drafted: np.ndarray, told: int, drop: ctypes.c_int | None) -> np.ndarray | None:
        """The next token before each of the last *told* rows of the prompt, after it and after each drafted one. None once *drop*
        is 1. Rows the last prompt began with too, such as the names list, are still cached."""
        cached, self._cached_prompt = self._cached_prompt, None  # nothing is, should this pass fail
        known = _shared_rows(cached, prompt[:len(prompt) - told]) if cached is not None else 0
        rows, wanted = np.concatenate([prompt[known:], drafted]), told + 1 + len(drafted)
        starts = range(0, max(1, len(rows) - wanted), len(rows) if drop is None else _ROWS_AT_ONCE)
        for start, end in pairwise([*starts, len(rows)]):
            if _is_dropped(drop):
                self._cached_prompt = prompt[:known + start]
                return None
            choices = self._run(rows[start:end], known + start, wanted if end == len(rows) else 1)
        self._cached_prompt = prompt
        return choices

    def _run(self, rows: np.ndarray, start: int, wanted: int) -> np.ndarray:
        """Feeds *rows* at *start*, dropping what was cached from there on; the next token after each of the last *wanted*."""
        choices = np.empty(wanted, np.int32)
        self._lib.q_text(self._handle, np.ascontiguousarray(rows, np.float32), len(rows), start, wanted, choices)
        return choices

    def _likely(self, token: int) -> float:
        """How sure the model is of *token* after the first of the rows that *_run* just wanted."""
        return self._lib.q_likely(self._handle, token)

    def close(self) -> None:
        self._lib.q_close(self._handle)


def _is_dropped(drop: ctypes.c_int | None) -> bool:
    """Whether nobody waits for the text any more. None is one that somebody always waits for."""
    return drop is not None and bool(drop.value)


def _shared_rows(cached: np.ndarray, prompt: np.ndarray) -> int:
    """How many leading rows are the same; never the last of *prompt*, whose next token is wanted."""
    most = min(len(cached), len(prompt) - 1)
    same = (cached[:most] == prompt[:most]).all(axis=1)
    return most if same.all() else int(same.argmin())
