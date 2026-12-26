"""Nemotron 3 Diarization with its model step on an Intel NPU through OpenVINO, without torch or a GPU.

The step is the model's encoder (31 bidirectional transformer layers), its projection, upsampler and speaker
classifier over the speaker cache, the FIFO queue and the new chunk: at most 264 + 264 + 13 frames. The NPU
compiles fixed shapes, so every step runs at ``STEP_ROWS`` with the rows past the real ones masked out of
attention and zeroed before the upsampler's convolution, which then sees the zero padding it would see at
the true end. The feature stacking, the speaker cache and the labels stay in NumPy, shared with the native
diarizer (``diarization``). The graph is built from ``model.safetensors`` the first time, into
``snapshots/<sha>/.openvino``.
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from skryb.core.exceptions import TranscriptionError
from skryb.meetings.diarization import OFFLINE, DiarizerStream, SpeakerCache, speaker_cache_settings
from skryb.transcription.openvino_devices import CPU, NPU, NPU_CONFIG, saved_as, shown
from skryb.transcription.openvino_graph import Graph, Safetensors, opset, save
from skryb.transcription.openvino_parakeet_adapter import (
    delete_cache_directory, delete_graph, import_openvino, set_numpy_blas_threads,
)

_logger = logging.getLogger(__name__)

GRAPH_FILENAME = "diarizer-step.xml"
EXPORT_DIRECTORY_NAME = ".openvino"
CACHE_DIRECTORY_NAME = "compiled"
_STALE_CACHE_DIRECTORY_NAME = "compiled-npu"
# The speaker cache (264), the FIFO queue (264) and a low-latency chunk with its look-ahead (9 + 4), rounded up.
# Early meeting steps and shorter meetings fit 288 rows (~30 ms vs 50 ms at 544 rows on a Core 5 320 NPU).
STEP_ROWS = 544
STEP_BUCKETS = (288, STEP_ROWS)
_NPU_DIARIZER_CONFIG = {**NPU_CONFIG, "PERFORMANCE_HINT": "LATENCY"}
_TOWER = "model.audio_tower."


def _graph_filename(rows: int) -> str:
    return f"diarizer-step-int8-{rows}.xml"


def build_step(openvino: object, weights: Safetensors, config: dict, rows: int = STEP_ROWS) -> object:
    """embeds [1, rows, 512] and the count of real rows -> speaker logits [rows * 8, num_speakers]."""
    g, ops = Graph(openvino, weights), opset(openvino)
    audio, head = config["audio_config"], config["head_config"]
    width, heads = audio["hidden_size"], audio["num_attention_heads"]
    head_dim = width // heads
    factor = head["subsampling_factor"]
    embeds = g.parameter([1, rows, width], openvino.Type.f32, "embeds")
    valid = g.parameter([1], openvino.Type.i64, "valid")

    theta = audio["rope_parameters"]["rope_theta"]
    inv_freq = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    freqs = np.arange(rows, dtype=np.float32)[:, None] * inv_freq[None, :]
    angles = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = g.const(np.cos(angles).astype(np.float32)), g.const(np.sin(angles).astype(np.float32))
    real = ops.less(g.const(np.arange(rows, dtype=np.int64)), valid)
    keys = ops.unsqueeze(real, g.const([0, 1, 2]))
    split = lambda t: ops.transpose(ops.reshape(t, g.const([1, rows, heads, head_dim]), False), g.const([0, 2, 1, 3]))

    def linear(inp: object, name: str, bias: bool = True) -> object:
        y = g.int8_linear(inp, name + ".weight")
        return ops.add(y, g.const(weights[name + ".bias"])) if bias else y

    x = g.layer_norm(embeds, f"{_TOWER}input_layer_norm")
    for i in range(audio["num_hidden_layers"]):
        p = f"{_TOWER}layers.{i}."
        h = g.layer_norm(x, p + "layer_norm1")
        q = g.rotate(split(linear(h, p + "self_attn.q_proj", bias=False)), cos, sin, head_dim)
        k = g.rotate(split(linear(h, p + "self_attn.k_proj", bias=False)), cos, sin, head_dim)
        v = split(linear(h, p + "self_attn.v_proj", bias=False))
        o = ops.scaled_dot_product_attention(q, k, v, keys, causal=False)
        o = ops.reshape(ops.transpose(o, g.const([0, 2, 1, 3])), g.const([1, rows, width]), False)
        x = ops.add(x, linear(o, p + "self_attn.o_proj"))
        h = g.layer_norm(x, p + "layer_norm2")
        x = ops.add(x, linear(ops.gelu(linear(h, p + "mlp.fc1"), "erf"), p + "mlp.fc2"))
    x = g.dense(g.layer_norm(x, f"{_TOWER}layer_norm"), "model.proj")
    x = ops.multiply(x, ops.unsqueeze(ops.convert(real, openvino.Type.f32), g.const([0, 2])))
    x = ops.convolution(ops.transpose(x, g.const([0, 2, 1])), g.const(weights["model.upsampler.conv.weight"]), [1], [1], [1], [1])
    x = ops.add(x, g.const(weights["model.upsampler.conv.bias"].reshape(1, -1, 1)))
    x = ops.reshape(ops.transpose(x, g.const([0, 2, 1])), g.const([rows * factor, head["hidden_size"]]), False)
    x = g.dense(ops.relu(x), "classifier.dense")
    logits = g.dense(ops.relu(x), "classifier.out_proj")
    logits.output(0).get_tensor().set_names({"logits"})
    return openvino.Model([ops.result(logits)], [embeds, valid], "nemotron-diarizer-step")


class OpenVinoDiarizer:
    """Who is talking, one label per 10 ms, with the model step on the NPU (or OpenVINO's CPU device)."""

    frame_seconds = 0.01

    def __init__(self, snapshot: Path, finished: bool = False) -> None:
        started_at = time.monotonic()
        openvino = import_openvino()
        config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        weights = Safetensors(snapshot / "model.safetensors")
        files = snapshot / EXPORT_DIRECTORY_NAME
        files.mkdir(parents=True, exist_ok=True)
        graph_paths = {rows: files / _graph_filename(rows) for rows in STEP_BUCKETS}
        for rows, path in graph_paths.items():
            if not path.is_file():
                save(openvino, build_step(openvino, weights, config, rows=rows), path, compress_to_fp16=False)
        core = openvino.Core()
        self._compiled_by_rows, self.device = self._compile_buckets(core, files, graph_paths)
        self._requests: dict[int, object] = {}
        self._last_rows: dict[int, int] = {}
        for rows, compiled in self._compiled_by_rows.items():
            req = compiled.create_infer_request()
            req.get_tensor("embeds").data.fill(0.0)
            self._requests[rows] = req
            self._last_rows[rows] = 0
        self._compiled = self._compiled_by_rows[STEP_ROWS]
        self._request = self._requests[STEP_ROWS]
        self._embedder = weights[f"{_TOWER}embedder.projection.weight"]
        self._embedder_T = np.ascontiguousarray(self._embedder.T)
        self._silence = weights["silence_embeds"]
        self._factor = int(config["head_config"]["subsampling_factor"])
        self._blas_threads_before = set_numpy_blas_threads(1) if self.device == NPU else None
        self._cache = SpeakerCache(speaker_cache_settings(config | OFFLINE, finished))
        self._stream = DiarizerStream(snapshot, self._model_step, finished, OFFLINE if finished else None)
        delete_graph(files / GRAPH_FILENAME)
        delete_cache_directory(files / _STALE_CACHE_DIRECTORY_NAME)
        _logger.info("[load diarizer openvino] on %s (%d buckets) in %.2fs",
                     self.device, len(self._compiled_by_rows), time.monotonic() - started_at)

    def _compile_buckets(
        self, core: object, files: Path, graph_paths: dict[int, Path],
    ) -> tuple[dict[int, object], str]:
        cache_dir = files / CACHE_DIRECTORY_NAME
        try:
            compiled = self._compile_buckets_on_npu(core, cache_dir, graph_paths)
        except RuntimeError:
            _logger.warning("The NPU refused the diarizer; it runs on the CPU", exc_info=True)
            compiled = {STEP_ROWS: core.compile_model(str(graph_paths[STEP_ROWS]), CPU)}
        return compiled, _reported_device(next(iter(compiled.values())))

    def _compile_buckets_on_npu(
        self, core: object, cache_dir: Path, graph_paths: dict[int, Path],
    ) -> dict[int, object]:
        opts_by_rows = {rows: saved_as(cache_dir, path, NPU, _NPU_DIARIZER_CONFIG) for rows, path in graph_paths.items()}
        all_cached = all(saved.is_file() for _, saved in opts_by_rows.values())
        if all_cached and len(opts_by_rows) > 1:
            with ThreadPoolExecutor(len(opts_by_rows)) as pool:
                futures = {rows: pool.submit(core.compile_model, str(graph_paths[rows]), NPU, opts)
                           for rows, (opts, _) in opts_by_rows.items()}
                return {rows: future.result() for rows, future in futures.items()}
        return {rows: core.compile_model(str(graph_paths[rows]), NPU, opts)
                for rows, (opts, _) in opts_by_rows.items()}

    def push(self, audio: np.ndarray, last: bool = False) -> list[int]:
        return self._stream.push(audio, last)

    def dispose(self) -> None:
        self._request = self._compiled = None
        self._requests.clear()
        self._compiled_by_rows.clear()
        if self._blas_threads_before is not None:
            set_numpy_blas_threads(self._blas_threads_before)
            self._blas_threads_before = None

    def _model_step(self, features: np.ndarray, lookahead: int) -> np.ndarray:
        factor = self._stream.factor
        padding = -len(features) % factor
        embeds = np.pad(features, ((0, padding), (0, 0))).reshape(-1, factor * features.shape[1]) @ self._embedder_T
        num_chunk_frames = len(embeds) - lookahead
        if num_chunk_frames < 1:
            raise TranscriptionError("a diarizer chunk had no frames to score")
        cached = self._cache.get_embeds()
        step_input = np.concatenate([cached, embeds]).astype(np.float32)
        logits = self.forward(step_input)
        self._cache.update(step_input, logits, self._silence, num_chunk_frames)
        start = len(cached) * factor
        return logits[start:start + num_chunk_frames * factor][:len(features)]

    def forward(self, step_input: np.ndarray) -> np.ndarray:
        rows = len(step_input)
        if rows > STEP_ROWS:
            raise TranscriptionError(f"a diarizer step had {rows} frames, more than the {STEP_ROWS} it was built for")
        bucket = min(size for size in self._requests if size >= rows)
        req = self._requests[bucket]
        buf = req.get_tensor("embeds").data
        buf[0, :rows] = step_input
        prev = self._last_rows[bucket]
        if prev > rows:
            buf[0, rows:prev] = 0.0
        self._last_rows[bucket] = rows
        req.get_tensor("valid").data[0] = rows
        req.infer()
        return np.asarray(req.get_tensor("logits").data)[:rows * self._factor].copy()


def _reported_device(compiled: object) -> str:
    devices = compiled.get_property("EXECUTION_DEVICES")
    return shown(devices if isinstance(devices, str) else ",".join(devices))
