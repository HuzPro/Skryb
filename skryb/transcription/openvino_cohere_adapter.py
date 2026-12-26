"""Cohere Transcribe 2.0 with the layers of its encoder on an Intel NPU, through OpenVINO: two thirds of the work with Nano, most with the 2B.

The processor's engine makes what goes into the first layer, takes what comes out of the last and writes the words. It is open within a
fraction of a second, and it does the layers too until the NPU has them, or once the NPU fails.

The layers all compute the same on weights of their own. So only one is compiled, for each length of sound: that takes a second or two and a
few MB. It then runs once for each layer, and the weights lie in the NPU's memory once for all lengths, 0.35 GB for Nano and 2 GB for the 2B.
"""

import ctypes
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from skryb.downloads.failure import in_words
from skryb.transcription.cohere_adapter import _FLOATS, CohereEngine
from skryb.transcription.cpu_cohere_adapter import CpuCohereAdapter, open_engine
from skryb.transcription.cpu_pack_file import fetch, read_pack
from skryb.transcription.cpu_parakeet_adapter import processor_engine
from skryb.transcription.openvino_cohere_graph import VERSION, X_SCALE, CohereLayers
from skryb.transcription.openvino_devices import CPU, NPU, NPU_CONFIG, compared_before, saved_as, shown, trusted
from skryb.transcription.openvino_parakeet_adapter import import_openvino, set_numpy_blas_threads

_logger = logging.getLogger(__name__)

# In rows of 80 ms, up to the 35 s that are read in one go. An NPU's program takes sound of one length and shorter sound is filled up, so
# more of them mean less work for nothing: a quarter of all dictations are under 2 s and half are under 5. 64 rows fill its multipliers.
# On Nano (width 768) 32 rows underfills the NPU and runs slower than 64 (44 ms vs 32 ms), so Nano starts at 64.
LENGTHS = (32, 64, 128, 192, 256, 320, 448)
_NANO_MAX_WIDTH = 768
_SCALE_IN = np.float32(X_SCALE)
_SCALE_OUT = np.float32(1.0 / X_SCALE)
_SAMPLES_PER_ROW = 1280


def lengths_for(width: int) -> tuple[int, ...]:
    """The fixed lengths to compile for an encoder of *width*: Nano starts at 64 rows where the NPU is faster than at 32."""
    return tuple(rows for rows in LENGTHS if rows >= 64) if 64 <= width <= _NANO_MAX_WIDTH else LENGTHS
CONFIG = {
    "PERFORMANCE_HINT": "LATENCY",
    # OpenVINO's own compiler on every NPU. On the oldest it would ask the driver's, which can be years old.
    "NPU_COMPILER_TYPE": "PLUGIN",
    # Squares of what goes through the layers don't fit into 16 bits.
    "NPU_COMPILATION_MODE_PARAMS": "compute-layers-with-higher-precision=RMS",
    # Weights that come in from outside stay in 8 bits, too. Without it a layer takes four times as long.
    "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES",
    # All layers can be handed over at once, and each still waits for the one before it.
    "NPU_RUN_INFERENCES_SEQUENTIALLY": "YES",
    **NPU_CONFIG,
}
_ONE_AT_A_TIME = threading.Lock()


class _Pass:
    """All layers, for sound of one length: a request for each, that reads what the one before it wrote."""

    def __init__(self, compiled: object, weights: list[dict[str, object]], tensors: list[object], heard: object) -> None:
        self.compiled, self._tensors, self._heard, self._requests = compiled, tensors, heard, []
        tensors[0].data.fill(0)
        heard.data.fill(0)
        self._last_len = 0
        for at, of_layer in enumerate(weights):
            request = compiled.create_infer_request()
            for name, tensor in {**of_layer, "x": tensors[at % 2], "heard": heard}.items():
                request.set_tensor(name, tensor)
            request.set_output_tensor(0, tensors[(at + 1) % 2])
            self._requests.append(request)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        taken, given = self._tensors[0].data[0], self._tensors[len(self._requests) % 2].data[0]
        taken[:n] = x * _SCALE_IN
        prev = self._last_len
        if n < prev:
            taken[n:prev] = 0
        if n != prev:
            heard = self._heard.data[0]
            if n > prev:
                heard[prev:n] = 1
            else:
                heard[n:prev] = 0
            self._last_len = n
        for request in self._requests:
            request.start_async()
        for request in self._requests:
            request.wait()
        return given[:n].astype(np.float32) * _SCALE_OUT


class LayersOnNpu:
    """The encoder's layers, for sound of every length added.

    On another *device*, or *whole*, as one program with all weights inside: to compare it with that (``scripts/check_npu.py``).
    """

    def __init__(
        self, openvino: object, packed: Path, folder: Path, device: str = NPU, config: dict[str, str] = CONFIG, whole: bool = False,
    ) -> None:
        self._openvino, self._core, self._layers = openvino, openvino.Core(), CohereLayers(packed)
        self._packed, self._folder, self._device, self._config = packed, folder, device, config
        self._new = openvino.Tensor if device == CPU else self._core.get_default_context(device).create_host_tensor
        self._all = range(self._layers.count) if whole else None
        self._passes: dict[int, _Pass] = {}
        self._lock = threading.Lock()
        with ThreadPoolExecutor(4) as pool:
            self._weights = [{}] if whole else list(pool.map(self._placed, range(self._layers.count)))

    @property
    def device(self) -> str:
        """Where OpenVINO says they run, not where they were meant to."""
        devices = next(iter(self._passes.values())).compiled.get_property("EXECUTION_DEVICES")
        return shown(devices if isinstance(devices, str) else ",".join(devices))

    @property
    def width(self) -> int:
        return self._layers.width

    def saved(self, rows: int) -> Path:
        """What is compiled for this length, once it has been."""
        return self._options(rows)[1]

    def add(self, rows: int) -> None:
        compiled = self._core.compile_model(self._layers.graph(self._openvino, rows, self._all), self._device, self._options(rows)[0])
        tensors = [self._tensor(np.float16, [1, rows, self.width]) for _ in range(2)]
        entry = _Pass(compiled, self._weights, tensors, self._tensor(np.float16, [1, rows]))
        with self._lock:
            self._passes = {**self._passes, rows: entry}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """What the last layer makes of the rows for the first."""
        return self._passes[min(rows for rows in self._passes if rows >= len(x))](x)

    def _options(self, rows: int) -> tuple[dict, Path]:
        return saved_as(self._folder, self._packed, self._device, self._config, (VERSION, rows, self._all))

    def _placed(self, layer: int) -> dict[str, object]:
        """The layer's weights where the device reads them."""
        placed = {}
        for name, value in self._layers.weights(layer).items():
            placed[name] = self._tensor(np.int8 if value.dtype == np.int8 else np.float16, value.shape)
            placed[name].data[...] = value
        return placed

    def _tensor(self, kind: type, shape: list[int] | tuple[int, ...]) -> object:
        return self._new(self._openvino.Type(kind), self._openvino.Shape(list(shape)))


class NpuCohereEngine(CohereEngine):
    """The processor's engine, but for the encoder's layers while the NPU has them."""

    def __init__(self, lib: ctypes.CDLL, handle: int, packed: Path) -> None:
        super().__init__(lib, handle, packed)
        lib.ct_begin.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, _FLOATS]
        lib.ct_finish.argtypes = [ctypes.c_void_p, _FLOATS, ctypes.c_int, ctypes.c_void_p]
        self.layers: LayersOnNpu | None = None
        self.note: str | None = None  # why they are not on the NPU
        self._x_buf: np.ndarray | None = None

    def listen(self, samples: np.ndarray, drop: ctypes.c_int | None = None, out: np.ndarray | None = None) -> int:
        if self.layers is not None:
            try:
                return self.listen_with(self.layers, samples, drop, out)
            except RuntimeError as failure:
                self._leave_the_npu(failure)
        return super().listen(samples, drop, out)

    def listen_with(
        self, layers: LayersOnNpu, samples: np.ndarray, drop: ctypes.c_int | None = None, out: np.ndarray | None = None,
    ) -> int:
        """The same as ``listen``, with *layers* in the place of the processor's own."""
        samples = np.ascontiguousarray(samples, np.float32)
        if self._x_buf is None or self._x_buf.shape[1] != layers.width:
            self._x_buf = np.empty((LENGTHS[-1], layers.width), np.float32)
        x = self._x_buf
        rows = self._lib.ct_begin(self.handle, samples, samples.size, x)
        if not rows or (drop is not None and drop.value):
            return 0
        x = layers(x[:rows])
        if drop is not None and drop.value:
            return 0
        return self._lib.ct_finish(self.handle, x, rows, None if out is None else out.ctypes.data)

    def _leave_the_npu(self, failure: RuntimeError) -> None:
        _logger.warning("The NPU stopped working, moving to the processor", exc_info=failure)
        self.layers, self.note = None, f"Your NPU stopped working, so your processor took over. {in_words(failure)}"


class OpenVinoCohereAdapter(CpuCohereAdapter):
    engine_class = NpuCohereEngine

    def __init__(self, snapshot: Path, language: str | None = None) -> None:
        super().__init__(snapshot, language)
        self._blas_threads_before: int | None = None

    def load_model(self) -> None:
        super().load_model()
        threading.Thread(target=self._hand_over, args=(self._engine,), daemon=True, name="npu-bring-up").start()

    def dispose(self) -> None:
        if self._blas_threads_before is not None:
            set_numpy_blas_threads(self._blas_threads_before)
            self._blas_threads_before = None
        super().dispose()

    @property
    def encoder_device(self) -> str:
        """Where nearly all of the hearing happens."""
        engine = self._engine
        layers = engine and engine.layers
        return layers.device if layers else CPU

    @property
    def device_note(self) -> str | None:
        engine = self._engine
        return engine and engine.note

    def recording_begins(self) -> None:
        # Windows may have dropped the layers' weights since the NPU has its own, and has no reason to read them again.
        fetch(self._packed, since="heard.n" if self.encoder_device == NPU else None)

    def _hand_over(self, engine: NpuCohereEngine) -> None:
        started_at = time.monotonic()
        try:
            with _ONE_AT_A_TIME:
                layers = self._layers_on_npu(engine)
        except Exception as failure:  # noqa: BLE001 - the processor goes on, and Skryb shows why
            _logger.warning("The NPU didn't take over from the processor", exc_info=True)
            engine.note = f"Your NPU couldn't run the model, so your processor took over. {in_words(failure)}"
        else:
            if layers is not None and self._blas_threads_before is None:
                self._blas_threads_before = set_numpy_blas_threads(1)
            engine.layers, engine.note = layers, None
            _logger.info("[load_model cohere npu] %s after %.2fs", "took over" if layers else "put away", time.monotonic() - started_at)

    def _layers_on_npu(self, engine: NpuCohereEngine) -> LayersOnNpu | None:
        """Ready for sound of every length, or None if the model was put away meanwhile."""
        layers = LayersOnNpu(import_openvino(), self._packed, self._snapshot / ".openvino")
        target_lengths = lengths_for(layers.width)
        if all(compared_before(layers.saved(rows)) for rows in target_lengths):
            with ThreadPoolExecutor(min(3, len(target_lengths))) as pool:
                futures = [pool.submit(self._add_if_active, engine, layers, rows) for rows in target_lengths]
                for future in futures:
                    future.result()
            return layers if self._engine is engine else None
        for rows in target_lengths:
            if self._engine is not engine:
                return None
            if not compared_before(layers.saved(rows)):
                engine.note = "Getting your NPU ready for the first time. Your processor is doing the work until then."
            self._add_length(layers, rows)
        return layers

    def _add_if_active(self, engine: NpuCohereEngine, layers: LayersOnNpu, rows: int) -> None:
        if self._engine is engine:
            self._add_length(layers, rows)

    def _add_length(self, layers: LayersOnNpu, rows: int) -> None:
        layers.add(rows)
        if not trusted(layers.saved(rows), lambda: self._hear_a_buzz(rows, layers), lambda: self._hear_a_buzz(rows)):
            _logger.warning("The NPU and the processor disagree on %d rows", rows)
            raise RuntimeError("Its results were wrong.")

    def _hear_a_buzz(self, rows: int, layers: LayersOnNpu | None = None) -> np.ndarray:
        """What the decoder gets of a sound that takes this length, on an engine of its own beside the one in use.

        A hoarse 120 Hz that swells four times a second: two engines that are both right come out 3% apart on it, and 15 to 31% on noise.
        """
        at = np.arange(rows * 7 // 8 * _SAMPLES_PER_ROW, dtype=np.float32) / 16_000
        buzz = 0.2 * (2 * (120 * at % 1) - 1) * np.abs(np.sin(4 * np.pi * at))
        heard = np.empty((rows, read_pack(self._packed)["config"].view(np.int32)[1]), np.float32)
        engine = open_engine(processor_engine("ct"), self._packed, NpuCohereEngine)
        try:
            return heard[:engine.listen(buzz, out=heard) if layers is None else engine.listen_with(layers, buzz, out=heard)]
        finally:
            engine.close()
