"""The meeting-only models: speech detection (CPU), who is speaking (GPU) and Roman Urdu speech-to-text.

Torch is imported here only when a meeting starts, so a launch that never
records a meeting never pays for it.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from skryb.meetings.segmenter import SILENCE
from skryb.transcription.model_info import ModelInfo

if TYPE_CHECKING:
    import numpy as np

RATE = 16000

# NVIDIA's streaming diarizer: up to 8 speakers, numbered by first appearance.
DIARIZER = ModelInfo(
    name="nemotron-3-diarization",
    size_mb=397,
    description="Tells up to 8 people apart as they talk.",
    repo_id="nvidia/Nemotron-3-Diarization",
    revision="f667ed73aee57d40cc39428eb768b4fd87a0a29e",
)
# The same model in NVIDIA's own 8-bit file, for a PC whose processor tells people apart.
SMALL_DIARIZER = replace(
    DIARIZER, name="nemotron-3-diarization-small", size_mb=107, weights="Nemotron-3-Diarization.q8_0.gguf",
)
# Oriserve's whisper-large-v3-turbo fine-tune for Urdu and Hindi meetings: Latin letters, English words left in English.
ROMAN_URDU = ModelInfo(
    name="whisper-hindi2hinglish-apex",
    size_mb=1624,
    description="Writes spoken Urdu in Roman letters, and keeps English words in English.",
    repo_id="Oriserve/Whisper-Hindi2Hinglish-Apex",
    revision="f3214eed20b4e4d4144e739982d911f87b9cb223",
    needs_pytorch=True,
)
_SPEECH = 0.5
QWEN3_ASR = "qwen3-asr-1.7b"
JAIS_ASR = "jais-asr"
# The meeting languages that hear each line with the Roman Urdu model first.
URDU_LANGUAGES = ("ur", "auto")


class Labeller(Protocol):
    """One label per frame: a speaker index, or SILENCE."""

    frame_seconds: float

    def push(self, audio: np.ndarray, last: bool = False) -> list[int]: ...


def import_torch() -> Any:
    """Torch, with the ROCm settings this GPU family needs set before its first import."""
    # MIOpen's exhaustive kernel search has hung on RDNA 4 under Windows; pick kernels by heuristic.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    from skryb.core.rocm_env import prepare_rocm_environment

    prepare_rocm_environment()
    import torch

    return torch


def gpu_available() -> bool:
    from importlib.metadata import PackageNotFoundError, version

    # PyTorch's processor build finds no GPU, and its version says which build it is without loading it.
    try:
        build = version("torch").partition("+")[2]
    except PackageNotFoundError:
        return False
    return build.startswith(("cu", "rocm")) and bool(import_torch().cuda.is_available())


def release_gpu() -> None:
    """Hand PyTorch's spare graphics memory back. A meeting on the native engines never loaded it, so there is none."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class Vad:
    """Silero speech detection, one label per 32 ms window, on the CPU. Speech is speaker 0."""

    WINDOW = 512
    frame_seconds = WINDOW / RATE

    def __init__(self) -> None:
        import numpy as np

        from skryb.meetings.silero import Silero

        self._speech_in = Silero()
        self._rest = np.zeros(0, np.float32)

    def push(self, audio: np.ndarray, last: bool = False) -> list[int]:
        import numpy as np

        audio = np.concatenate([self._rest, audio])
        whole = len(audio) // self.WINDOW * self.WINDOW
        self._rest = audio[whole:]
        return [0 if chance > _SPEECH else SILENCE for chance in self._speech_in(audio[:whole])]


class Diarizer:
    """Nemotron 3 Diarization in streaming mode on PyTorch: who is talking, one label per 10 ms.

    Speakers stay numbered the same for the whole meeting through the model's
    speaker cache. fp32: bf16 hangs MIOpen's kernel search on RDNA 4. The chunks
    and features come from ``DiarizerStream``, so the app needs no librosa.
    """

    frame_seconds = 0.01

    def __init__(self, snapshot: Path) -> None:
        torch = import_torch()
        from transformers import AutoModelForAudioFrameClassification

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForAudioFrameClassification.from_pretrained(snapshot, dtype=torch.float32)
        self._model: Any = model.to(self._device).eval()
        self._cache: Any = None
        from skryb.meetings.diarization import DiarizerStream

        self._stream = DiarizerStream(snapshot, self._model_step)

    def push(self, audio: np.ndarray, last: bool = False) -> list[int]:
        return self._stream.push(audio, last)

    def _model_step(self, features: np.ndarray, lookahead: int) -> np.ndarray:
        torch = self._torch
        input_features = torch.from_numpy(features)[None].to(self._device)
        mask = torch.ones(input_features.shape[:2], dtype=torch.long, device=self._device)
        with torch.no_grad():
            out = self._model(input_features=input_features, attention_mask=mask, num_lookahead_frames=lookahead,
                              speaker_cache=self._cache)
        self._cache = out.speaker_cache
        logits: np.ndarray = out.logits[0].float().cpu().numpy()
        return logits


class RomanUrduAsr:
    """Whisper Hindi2Hinglish Apex on PyTorch: one utterance in, one line of Roman Urdu out.

    Asked for English, as its model card does: that is what keeps English words
    in English. fp16 on the GPU, fp32 on the CPU.
    """

    def __init__(self, snapshot: Path) -> None:
        torch = import_torch()
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._processor: Any = WhisperProcessor.from_pretrained(snapshot)
        model = WhisperForConditionalGeneration.from_pretrained(snapshot, dtype=self._dtype)
        self._model: Any = model.to(self._device).eval()

    def transcribe(self, audio: np.ndarray) -> str:
        features = self._processor(audio, sampling_rate=RATE, return_tensors="pt").input_features
        with self._torch.inference_mode():
            ids = self._model.generate(features.to(self._device, self._dtype), task="transcribe", language="en")
        return str(self._processor.batch_decode(ids, skip_special_tokens=True)[0]).strip()


class KeptUrduModel:
    """The Roman Urdu model, kept on the graphics card for five quiet minutes after a file.

    Voice notes come several at a time, and loading it for each took longer than most take to write down.
    """

    def __init__(self, seconds: float = 300.0) -> None:
        self._seconds = seconds
        self._lock = threading.Lock()
        self._model: RomanUrduAsr | None = None
        self._timer: threading.Timer | None = None

    def keep(self, model: RomanUrduAsr) -> None:
        with self._lock:
            self._model = model
            self._timer = threading.Timer(self._seconds, self.let_go)
            self._timer.daemon = True
            self._timer.start()

    def take(self) -> RomanUrduAsr | None:
        """The model, if it is still here. It isn't kept any more then, so nobody else can let it go."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            model, self._model, self._timer = self._model, None, None
        return model

    def let_go(self) -> None:
        """Give its graphics memory back now."""
        if self.take() is not None:
            with contextlib.suppress(RuntimeError):  # from a card in trouble, which the dictation waiting for it reports
                release_gpu()


class NpuRomanUrduAsr:
    """Whisper Hindi2Hinglish Apex with its encoder on an Intel NPU (``openvino_whisper``), no torch.

    Decodes as ``RomanUrduAsr`` asks transformers to: English, no timestamps, the model's suppressed tokens,
    and a blank or end-of-text first token ruled out.
    """

    def __init__(self, snapshot: Path) -> None:
        from tokenizers import Tokenizer

        from skryb.transcription.openvino_whisper import OpenVinoWhisper

        self._whisper = OpenVinoWhisper(snapshot)
        self._whisper.load()
        self.device = self._whisper.encoder_device
        self._tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        marks = ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")
        self._prompt = [self._tokenizer.token_to_id(mark) for mark in marks]
        self._begin_suppress = self._whisper.begin_suppress_tokens()

    def transcribe(self, audio: np.ndarray) -> str:
        ids = self._whisper.generate(audio, self._prompt, self._begin_suppress)
        return str(self._tokenizer.decode(ids, skip_special_tokens=True)).strip()

    def dispose(self) -> None:
        self._whisper.dispose()
