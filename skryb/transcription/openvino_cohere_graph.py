"""The layers of Cohere Transcribe 2.0's encoder as an OpenVINO graph for sound of one length, made from the processor engine's own file.

That engine (``native/cpu/ct_cpu.c``) makes the rows the first layer takes and goes on with what the last one gives, so the graph is only the
part in between that takes nearly all of the time. Sound shorter than the graph is masked the way the maker masks a padded batch: attention
skips the padded keys, and the convolution over time sees zeros past the end, as at the end of an unpadded one.

An NPU computes in 16 bits, where numbers end at 65,504 and get coarse below 0.00006. So x is 1/64 of what it is in the file, as the maker
stores it (it reaches 7,000 then), and factors sit where neither what is multiplied nor its product leaves that range.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from skryb.transcription.cohere_pack import unpacked
from skryb.transcription.cpu_pack_file import read_pack
from skryb.transcription.openvino_graph import Graph

X_SCALE = 1 / 64
# Changes with what the graph computes or how: then Skryb compiles it again.
VERSION = 1


class CohereLayers:
    """The encoder's layers, as weights and as graphs."""

    def __init__(self, packed: Path) -> None:
        self._tensors = read_pack(packed)
        config = self._tensors["config"].view(np.int32)
        self.count, self.width, self._heads = (int(size) for size in config[6:9])
        self._eps = float(config[10:11].view(np.float32)[0])
        self._theta = float(self._floats("thetas")[0])

    def weights(self, layer: int) -> dict[str, np.ndarray]:
        """What a layer multiplies by and adds. The matrices are in 8 bits, with a scale for each of their rows (``.s``)."""
        source = f"A{layer}."
        return {**self._feed_forward(source, "ff1"), **self._attention(source), **self._convolution(source), **self._feed_forward(source, "ff2")}

    def graph(self, openvino: object, rows: int, layers: Iterable[int] | None = None) -> object:
        """x [1, rows, width] and which rows of it are sound [1, rows] -> x after *layers*, which have their weights inside.

        Without *layers* it is a single one that takes its weights as further inputs, by the names ``weights`` gives them.
        """
        graph = _LayerGraph(openvino, rows, self.width, self._heads, self._eps, self._theta)
        x = graph.x
        for weights in (self.weights(layer) for layer in (layers if layers is not None else (0,))):
            x = graph.layer(x, weights, as_inputs=layers is None)
        return graph.model(x)

    def _floats(self, name: str) -> np.ndarray:
        return self._tensors[name].view(np.float32)

    def _feed_forward(self, source: str, name: str) -> dict[str, np.ndarray]:
        rows, scales, added = unpacked(self._tensors, f"{source}{name}.gu", self.width, gated=True)
        middle = len(rows) // 2
        down, down_scales, down_added = unpacked(self._tensors, f"{source}{name}.down", middle)
        return {
            f"{name}.n": self._floats(f"{source}{name}.n"),
            **_matrix(f"{name}.up", rows[:middle], scales[:middle] / 8, added[:middle] / 8),
            **_matrix(f"{name}.gate", rows[middle:], scales[middle:], added[middle:]),
            **_matrix(f"{name}.down", down, down_scales / 8, down_added * X_SCALE),
        }

    def _attention(self, source: str) -> dict[str, np.ndarray]:
        rows, scales, _ = unpacked(self._tensors, source + "att.in", self.width)
        width = self.width
        out, out_scales, out_added = unpacked(self._tensors, source + "att.out", width)
        return {
            **{f"att.{norm}": self._floats(f"{source}att.{norm}") for norm in ("n", "qn", "kn")},
            **_matrix("att.q", rows[:width], scales[:width]),
            **_matrix("att.k", rows[width:2 * width], scales[width:2 * width]),
            **_matrix("att.v", rows[2 * width:3 * width], scales[2 * width:3 * width] / 16),
            **_matrix("att.out", out, out_scales * 16, out_added * X_SCALE),
        }

    def _convolution(self, source: str) -> dict[str, np.ndarray]:
        rows, scales, added = unpacked(self._tensors, source + "pw1", self.width, gated=True)
        half = len(rows) // 2
        out, out_scales, out_added = unpacked(self._tensors, source + "pw2", self.width)
        return {
            "conv.n": self._floats(source + "conv.n"),
            **_matrix("conv.sound", rows[:half], scales[:half], added[:half]),
            **_matrix("conv.gate", rows[half:], scales[half:], added[half:]),
            "conv.taps": self._floats(source + "dw.w").reshape(-1, self.width).T[:, None, None],
            "conv.taps.b": self._floats(source + "dw.b")[None, :, None],
            **_matrix("conv.out", out, out_scales / 8, out_added * X_SCALE),
        }


def _matrix(name: str, rows: np.ndarray, scales: np.ndarray, added: np.ndarray | None = None) -> dict[str, np.ndarray]:
    parts = {name: rows, name + ".s": scales[:, None]}
    return parts if added is None else {**parts, name + ".b": added[None, None]}


class _LayerGraph(Graph):
    def __init__(self, openvino: object, rows: int, width: int, heads: int, eps: float, theta: float) -> None:
        super().__init__(openvino, None)
        self._f16, self._f32 = openvino.Type.f16, openvino.Type.f32
        self._rows, self._width, self._heads, self._eps = rows, width, heads, eps
        x, heard = self.parameter([1, rows, width], self._f16, "x"), self.parameter([1, rows], self._f16, "heard")
        self._inputs = [x, heard]
        self.x, heard = self._wide(x), self._wide(heard)
        self._keep = self._shaped(heard, [1, rows, 1])
        self._is_key = self.ops.greater(self._shaped(heard, [1, 1, 1, rows]), self.const(np.float32(0.5)))
        head = width // heads
        angles = np.arange(rows)[:, None] * theta ** (-2 * np.arange(head // 2) / head)
        self._cos, self._sin = (self.const(np.tile(wave(angles), 2).astype(np.float32)[None, None]) for wave in (np.cos, np.sin))

    def model(self, x: object) -> object:
        return self.ov.Model([self.ops.result(self.ops.convert(x, self._f16))], self._inputs, "cohere-layers")

    def layer(self, x: object, weights: dict[str, np.ndarray], as_inputs: bool) -> object:
        w = {name: self._input(name, value) if as_inputs else self._wide(self.const(value)) for name, value in weights.items()}
        x = self.ops.add(x, self._feed_forward(x, w, "ff1"))
        x = self.ops.add(x, self._attention(x, w))
        x = self.ops.add(x, self._convolution(x, w))
        return self.ops.add(x, self._feed_forward(x, w, "ff2"))

    def _input(self, name: str, value: np.ndarray) -> object:
        self._inputs.append(self.parameter(list(value.shape), self.ov.Type.i8 if value.dtype == np.int8 else self._f16, name))
        return self._wide(self._inputs[-1])

    def _wide(self, x: object) -> object:
        return x if x.get_element_type() == self._f32 else self.ops.convert(x, self._f32)

    def _shaped(self, x: object, shape: list[int]) -> object:
        return self.ops.reshape(x, self.const(shape), False)

    def _linear(self, x: object, w: dict[str, object], name: str, share: float = 1) -> object:
        y = self.ops.matmul(x, self.ops.multiply(w[name], w[name + ".s"]), transpose_a=False, transpose_b=True)
        if share != 1:
            y = self.ops.multiply(y, self.const(np.float32(share)))
        return self.ops.add(y, w[name + ".b"]) if name + ".b" in w else y

    def _norm(self, x: object, weight: object, eps: float) -> object:
        """In the steps from which the NPU's compiler makes one of its own, computed in 32 bits (``CONFIG`` in the adapter asks for it)."""
        ops = self.ops
        mean = ops.reduce_mean(ops.multiply(x, x), self.const([-1]), keep_dims=True)
        return ops.multiply(ops.divide(x, ops.sqrt(ops.add(mean, self.const(np.float32(eps))))), weight)

    def _norm_x(self, x: object, weight: object) -> object:
        return self._norm(x, weight, self._eps * X_SCALE**2)

    def _feed_forward(self, x: object, w: dict[str, object], name: str) -> object:
        h = self._norm_x(x, w[name + ".n"])
        return self._linear(self.ops.multiply(self.ops.swish(self._linear(h, w, name + ".gate")), self._linear(h, w, name + ".up")), w, name + ".down")

    def _attention(self, x: object, w: dict[str, object]) -> object:
        ops, h, head = self.ops, self._norm_x(x, w["att.n"]), self._width // self._heads
        apart = lambda t: ops.transpose(self._shaped(t, [1, self._rows, self._heads, head]), self.const([0, 2, 1, 3]))
        q, k, v = (apart(self._linear(h, w, "att." + part)) for part in "qkv")
        q, k = (self.rotate(self._norm(t, w[f"att.{part}n"], self._eps), self._cos, self._sin, head) for t, part in ((q, "q"), (k, "k")))
        scores = ops.multiply(ops.matmul(q, k, transpose_a=False, transpose_b=True), self.const(np.float32(head**-0.5)))
        mixed = ops.matmul(ops.softmax(ops.select(self._is_key, scores, self.const(np.float32(-np.inf))), 3), v, transpose_a=False, transpose_b=False)
        together = self._shaped(ops.transpose(mixed, self.const([0, 2, 1, 3])), [1, self._rows, self._width])
        return self._linear(together, w, "att.out", X_SCALE)

    def _convolution(self, x: object, w: dict[str, object]) -> object:
        ops, h, swap = self.ops, self._norm_x(x, w["conv.n"]), self.const([0, 2, 1])
        gated = ops.multiply(self._linear(h, w, "conv.sound"), ops.sigmoid(self._linear(h, w, "conv.gate")))
        side = [w["conv.taps"].output(0).get_shape()[3] // 2]
        mixed = ops.group_convolution(ops.transpose(ops.multiply(gated, self._keep), swap), w["conv.taps"], [1], side, side, [1])
        return self._linear(ops.transpose(ops.swish(ops.add(mixed, w["conv.taps.b"])), swap), w, "conv.out", 1 / 8)
