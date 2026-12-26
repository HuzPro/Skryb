"""A Whisper large-v3 turbo model with its encoder on an Intel NPU and its decoder on the CPU, through OpenVINO.

The encoder is nearly all of the work: a 30 s window is about 1.9 TFLOP, 0.85 s on a Core 5 320's NPU against
several seconds on its CPU. NPUW compiles one of its 32 identical layers and runs it 32 times, which brings the
first compile from about 12 minutes down to under 20 s for 16% slower passes. The decoder is four layers and
runs token by token on OpenVINO's CPU device with int8 weights, about 12 ms a token, against the
cross-attention keys and values the encoder graph already projected.

Both graphs are built from ``model.safetensors`` without torch (``openvino_whisper_graph``) the first time,
into ``snapshots/<sha>/.openvino``.
"""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.openvino_devices import CPU, NPU, NPU_CONFIG, saved_as, shown
from skryb.transcription.openvino_graph import Safetensors, opset, widen_bf16
from skryb.transcription.openvino_parakeet_adapter import (
    delete_cache_directory, import_openvino, set_numpy_blas_threads,
)
from skryb.transcription.openvino_whisper_graph import DECODER_FILENAME, EMBEDDING, ENCODER_FILENAME, build
from skryb.transcription.whisper_features import log_mel_spectrogram

_logger = logging.getLogger(__name__)

EXPORT_DIRECTORY_NAME = ".openvino"
CACHE_DIRECTORY_NAME = "compiled"
_STALE_CACHE_DIRECTORY_NAME = "compiled-npu"
_SAMPLE_RATE = 16_000
_NPU_ENCODER_CONFIG = {
    **NPU_CONFIG,
    "PERFORMANCE_HINT": "LATENCY",
    "NPU_USE_NPUW": "YES",
    "NPUW_FOLD": "YES",
    "NPUW_DQ": "YES",
}
# OpenVINO picks the 2 performance cores of a Core 5 320; all 6 with LATENCY cut a decoder step to ~17.5 ms.
_CPU_DECODER_CONFIG = {
    "PERFORMANCE_HINT": "LATENCY",
    "INFERENCE_NUM_THREADS": os.cpu_count() or 1,
    "SCHEDULING_CORE_TYPE": "ANY_CORE",
}


class OpenVinoWhisper:
    """Greedy decoding of one 30 s window from a prompt, the way transformers' ``generate`` does it."""

    def __init__(self, snapshot: Path) -> None:
        self._snapshot = snapshot
        self._tensor: type = object
        self._encoder: object = None
        self._encoder_request: object = None
        self._decoder: object = None
        self._request: object = None
        self._step_embed: object = None
        self._step_pos: object = None
        self._embedding: np.ndarray | None = None
        self._suppressed_ids: np.ndarray | None = None
        self._eos = 0
        self._positions = 0
        self._blas_threads_before: int | None = None
        self.encoder_device: str | None = None

    def load(self) -> None:
        started_at = time.monotonic()
        openvino = import_openvino()
        files = self._snapshot / EXPORT_DIRECTORY_NAME
        if not (files / ENCODER_FILENAME).is_file() or not (files / DECODER_FILENAME).is_file():
            _logger.info("Building Whisper's OpenVINO graphs (once per download) in %s", files)
            build(openvino, self._snapshot, files)
        self._tensor = openvino.Tensor
        core = openvino.Core()
        ops = opset(openvino)
        with ThreadPoolExecutor(2) as pool:
            enc_future = pool.submit(self._compile_encoder, core, files)
            dec_future = pool.submit(self._compile_decoder, core, ops, files / DECODER_FILENAME)
            self._encoder, self.encoder_device = enc_future.result()
            self._decoder = dec_future.result()
        self._encoder_request = self._encoder.create_infer_request()
        self._request = self._decoder.create_infer_request()
        weights = Safetensors(self._snapshot / "model.safetensors")
        self._embedding = weights.bf16_rows(EMBEDDING)
        config = json.loads((self._snapshot / "config.json").read_text(encoding="utf-8"))
        self._eos = int(config["eos_token_id"])
        self._positions = int(config["max_target_positions"])
        width = int(config["d_model"])
        self._step_embed = self._tensor(np.zeros((1, 1, width), np.float32))
        self._step_pos = self._tensor(np.zeros((1, 1), np.int64))
        self._suppressed_ids = self._suppressed_token_ids(config["vocab_size"])
        if self.encoder_device == NPU and self._blas_threads_before is None:
            self._blas_threads_before = set_numpy_blas_threads(1)
        delete_cache_directory(files / _STALE_CACHE_DIRECTORY_NAME)
        _logger.info("[load whisper openvino %s] encoder on %s in %.2fs", self._snapshot.parent.parent.name,
                     self.encoder_device, time.monotonic() - started_at)

    def _compile_encoder(self, core: object, files: Path) -> tuple[object, str]:
        enc_path = files / ENCODER_FILENAME
        try:
            compiled = self._compile_encoder_on_npu(core, files, enc_path)
        except RuntimeError:
            _logger.warning("The NPU refused Whisper's encoder; it runs on the CPU", exc_info=True)
            compiled = core.compile_model(str(enc_path), CPU)
        return compiled, _reported_device(compiled)

    def _compile_encoder_on_npu(self, core: object, files: Path, enc_path: Path) -> object:
        options, _ = saved_as(files / CACHE_DIRECTORY_NAME, enc_path, NPU, _NPU_ENCODER_CONFIG)
        return core.compile_model(str(enc_path), NPU, options)

    def _compile_decoder(self, core: object, ops: object, dec_path: Path) -> object:
        model = core.read_model(str(dec_path))
        score_last_row_only(ops, model)
        return core.compile_model(model, CPU, _CPU_DECODER_CONFIG)

    def _suppressed_token_ids(self, vocab: int) -> np.ndarray:
        generation = json.loads((self._snapshot / "generation_config.json").read_text(encoding="utf-8"))
        return np.array([int(t) for t in generation.get("suppress_tokens") or [] if 0 <= int(t) < vocab], dtype=np.intp)

    def begin_suppress_tokens(self) -> list[int]:
        generation = json.loads((self._snapshot / "generation_config.json").read_text(encoding="utf-8"))
        return [int(t) for t in generation.get("begin_suppress_tokens") or []]

    def generate(self, samples: np.ndarray, prompt: list[int], begin_suppress: list[int] = ()) -> list[int]:
        """Token ids after *prompt* for the first 30 s of *samples*, up to the end-of-text token."""
        mel = log_mel_spectrogram(AudioSegment(np.ascontiguousarray(samples, dtype=np.float32), _SAMPLE_RATE))
        enc_req = self._encoder_request
        enc_req.get_tensor("mel").data[0] = mel
        enc_req.infer()
        request = self._request
        request.reset_state()
        for output in self._encoder.outputs:
            name = output.get_any_name()
            request.set_tensor(name, self._tensor(np.ascontiguousarray(enc_req.get_tensor(name).data)))
        logits = self._step(prompt, 0)
        if begin_suppress:
            logits[list(begin_suppress)] = -np.inf
        tokens: list[int] = []
        limit = self._positions - len(prompt) - 1
        suppressed = self._suppressed_ids
        while True:
            if suppressed is not None and suppressed.size:
                logits[suppressed] = -np.inf
            token = int(np.argmax(logits))
            if token == self._eos or len(tokens) >= limit:
                return tokens
            tokens.append(token)
            logits = self._step_one(token, len(prompt) + len(tokens) - 1)

    def _step(self, ids: list[int], start: int) -> np.ndarray:
        embeds = widen_bf16(self._embedding[np.asarray(ids, np.int64)]).reshape(1, len(ids), -1)
        self._request.set_tensor("inputs_embeds", self._tensor(embeds))
        self._request.set_tensor("position_ids", self._tensor(np.arange(start, start + len(ids), dtype=np.int64)[None]))
        self._request.infer()
        return self._request.get_tensor("logits").data[0, -1].copy()

    def _step_one(self, token: int, position: int) -> np.ndarray:
        self._step_embed.data[0, 0] = widen_bf16(self._embedding[token])
        self._step_pos.data[0, 0] = position
        self._request.set_tensor("inputs_embeds", self._step_embed)
        self._request.set_tensor("position_ids", self._step_pos)
        self._request.infer()
        return self._request.get_tensor("logits").data[0, -1]

    def dispose(self) -> None:
        self._encoder = self._encoder_request = self._decoder = self._request = None
        self._step_embed = self._step_pos = None
        self._embedding = None
        if self._blas_threads_before is not None:
            set_numpy_blas_threads(self._blas_threads_before)
            self._blas_threads_before = None


def score_last_row_only(ops: object, decoder: object) -> None:
    """Project only the final token row through the vocabulary head, avoiding redundant work on multi-token prompts."""
    head = decoder.output("logits").get_node().input_value(0).get_node()
    row = lambda at: ops.constant(np.array([at], np.int64))
    kept = ops.slice(head.input_value(0), row(-1), row(np.iinfo(np.int64).max), row(1), row(1))
    head.input(0).replace_source_output(kept.output(0))
    decoder.validate_nodes_and_infer_types()


def _reported_device(compiled: object) -> str:
    devices = compiled.get_property("EXECUTION_DEVICES")
    return shown(devices if isinstance(devices, str) else ",".join(devices))
