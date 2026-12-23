"""Parakeet's FastConformer encoder as an OpenVINO graph, built straight from the weights without torch.

The same sums as nano-parakeet's encoder, with int8 weights from the start. A clip padded to a fixed length is
masked the way NeMo masks a padded batch: every convolution over time sees zeros past the clip's end, as it would
at the edge of an unpadded clip, and attention skips the padded keys. Otherwise the padding leaks into the last
real frames.

All 24 layers are the same subgraph, which lets the NPU plugin compile one of them and run it 24 times.
"""

import os
from pathlib import Path

import numpy as np

from skryb.transcription.openvino_graph import Graph, opset, save
from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_hf_checkpoint import nano_parakeet_key
from skryb.transcription.parakeet_numpy import DECODING_TENSORS

_WIDTH, _HEADS, _HEAD_WIDTH, _LAYERS, _N_MELS = 1024, 8, 128, 24, 128
# Encoder frames the position table covers: 512 is 41 s, past the longest piece the adapter cuts (30.7 s).
_LONGEST = 512
_BATCH_NORM_EPS = 1e-5


def build_encoder(openvino: object, weights: object, layers: int = _LAYERS) -> object:
    """features [1, 128, T], length [1] -> encoded [1, T/8, 1024], encoded length [1].

    *weights* gives fp32 arrays by transformers' ``ParakeetForTDT`` names: a ``Safetensors``, ``PhononWeights`` or a dict.
    """
    g, ops, f32, i64 = Graph(openvino, weights), opset(openvino), openvino.Type.f32, openvino.Type.i64
    const = g.const
    compact = getattr(weights, "int8_rows", lambda name: int8_rows(weights[name]))

    def int8(q: np.ndarray, scale: np.ndarray) -> object:
        return ops.multiply(ops.convert(const(q), f32), const(scale))

    def linear(x: object, name: str) -> object:
        return ops.matmul(x, int8(*compact(name + ".weight")), transpose_a=False, transpose_b=True)

    def conv(x: object, name: str, stride: int = 1, pad: int = 0, depthwise: bool = False) -> object:
        q, scale = compact(name + ".weight")
        sides = q.ndim - 2
        step, pads, ones = [stride] * sides, [pad] * sides, [1] * sides
        if depthwise:
            return ops.group_convolution(x, int8(q[:, None], scale[:, None]), step, pads, pads, ones)
        return ops.convolution(x, int8(q, scale), step, pads, pads, ones)

    def bias(name: str) -> object:
        return const(weights[name + ".bias"].reshape(1, -1, 1, 1))

    def frames_kept(n: object, frames: object) -> object:
        """[frames] booleans: which of them lie before *n*, the clip's real length."""
        counting = ops.range(const(np.int64(0)), frames, const(np.int64(1)), i64)
        return ops.less(counting, n)

    def halved(n: object) -> object:
        return ops.add(ops.divide(ops.subtract(n, const(np.int64(1))), const(np.int64(2))), const(np.int64(1)))

    features, length = g.parameter([1, _N_MELS, -1], f32, "features"), g.parameter([1], i64, "length")
    x, n = ops.unsqueeze(ops.transpose(features, const([0, 2, 1])), const([1])), length
    stem = "encoder.subsampling.layers."
    for depthwise, pointwise in ((None, 0), (2, 3), (5, 6)):
        if depthwise is None:
            x = ops.add(conv(x, f"{stem}{pointwise}", 2, 1), bias(f"{stem}{pointwise}"))
        else:
            x = ops.add(conv(x, f"{stem}{depthwise}", 2, 1, depthwise=True), bias(f"{stem}{depthwise}"))
            x = ops.add(conv(x, f"{stem}{pointwise}"), bias(f"{stem}{pointwise}"))
        n = halved(n)
        kept = frames_kept(n, ops.gather(ops.shape_of(x), const(2), const(0)))
        x = ops.multiply(ops.relu(x), ops.reshape(ops.convert(kept, f32), const([1, 1, -1, 1]), False))
    x = ops.reshape(ops.transpose(x, const([0, 2, 1, 3])), const([1, -1, 256 * _N_MELS // 8]), False)
    x = ops.add(linear(x, "encoder.subsampling.linear"), const(weights["encoder.subsampling.linear.bias"]))

    frames = ops.gather(ops.shape_of(x), const([1]), const(0))
    first = ops.subtract(const(np.array([_LONGEST])), frames)
    last = ops.add(const(np.array([_LONGEST - 1])), frames)
    places = ops.slice(const(_positions()), first, last, const([1]), const([1]))
    keep = ops.reshape(ops.convert(kept, f32), const([1, -1, 1]), False)
    heard = ops.reshape(kept, const([1, 1, 1, -1]), False)

    heads = lambda t: ops.transpose(ops.reshape(t, const([1, -1, _HEADS, _HEAD_WIDTH]), False), const([0, 2, 1, 3]))
    minus_infinity, root = const(np.float32(-np.inf)), const(np.float32(np.sqrt(_HEAD_WIDTH)))

    def attention(x: object, p: str) -> object:
        q, k, v = (heads(linear(x, f"{p}{part}_proj")) for part in "qkv")
        where = heads(linear(places, p + "relative_k_proj"))
        u, w = (const(weights[p + name].reshape(1, _HEADS, 1, _HEAD_WIDTH)) for name in ("bias_u", "bias_v"))
        content = ops.matmul(ops.add(q, u), k, transpose_a=False, transpose_b=True)
        distance = ops.matmul(ops.add(q, w), where, transpose_a=False, transpose_b=True)
        # Transformer-XL's shift: row i of [T, 2T - 1] distances moves left by T - 1 - i, and the first T are kept.
        padded = ops.pad(distance, const([0, 0, 0, 1]), const([0, 0, 0, 0]), "constant", const(np.float32(0)))
        span = ops.concat([const(np.array([1, _HEADS, -1])), frames], 0)
        rows = ops.slice(ops.reshape(padded, span, False), const([1]), const([np.iinfo(np.int64).max]), const([1]), const([2]))
        width = ops.subtract(ops.multiply(frames, const(np.array([2]))), const(np.array([1])))
        shifted = ops.reshape(rows, ops.concat([const(np.array([1, _HEADS])), frames, width], 0), False)
        distance = ops.slice(shifted, const([0]), frames, const([1]), const([3]))
        scores = ops.select(heard, ops.divide(ops.add(content, distance), root), minus_infinity)
        mixed = ops.transpose(ops.matmul(ops.softmax(scores, 3), v, False, False), const([0, 2, 1, 3]))
        return linear(ops.reshape(mixed, const([1, -1, _WIDTH]), False), p + "o_proj")

    def convolution(x: object, p: str) -> object:
        x = ops.transpose(x, const([0, 2, 1]))
        gate = ops.split(conv(x, p + "pointwise_conv1"), const(1), 2)
        x = ops.multiply(gate.output(0), ops.sigmoid(gate.output(1)))
        # Batch norm is a fixed scale and shift per channel once trained.
        norm = {name: weights[f"{p}norm.{name}"] for name in ("weight", "bias", "running_mean", "running_var")}
        gain = norm["weight"] / np.sqrt(norm["running_var"] + _BATCH_NORM_EPS)
        q, scale = int8_rows(weights[p + "depthwise_conv.weight"] * gain[:, None, None])
        shift = (norm["bias"] - norm["running_mean"] * gain).reshape(1, -1, 1).astype(np.float32)
        side = [q.shape[-1] // 2]
        x = ops.add(ops.group_convolution(x, int8(q[:, None], scale[:, None]), [1], side, side, [1]), const(shift))
        return ops.transpose(conv(ops.swish(x), p + "pointwise_conv2"), const([0, 2, 1]))

    def feed_forward(x: object, p: str) -> object:
        return ops.multiply(linear(ops.swish(linear(x, p + "linear1")), p + "linear2"), const(np.float32(0.5)))

    for i in range(layers):
        p = f"encoder.layers.{i}."
        x = ops.add(x, feed_forward(g.layer_norm(x, p + "norm_feed_forward1"), p + "feed_forward1."))
        x = ops.add(x, attention(g.layer_norm(x, p + "norm_self_att"), p + "self_attn."))
        x = ops.add(x, convolution(ops.multiply(g.layer_norm(x, p + "norm_conv"), keep), p + "conv."))
        x = ops.add(x, feed_forward(g.layer_norm(x, p + "norm_feed_forward2"), p + "feed_forward2."))
        x = g.layer_norm(x, p + "norm_out")
    return openvino.Model([ops.result(x), ops.result(n)], [features, length], "parakeet-encoder")


def at_length(model: object, frames: int) -> object:
    """A copy of the encoder for clips of *frames* feature frames, with all that follows from the length worked out.

    OpenVINO 2026.4 and 2026.5 can't save a folded graph (see ``NPUW_FOLD``) when they come upon such a value
    themselves: they drop the step, trip over the hole and swallow the error, so every start would compile again.
    """
    from openvino.passes import ConstantFolding, Manager

    shaped = model.clone()
    shaped.reshape({"features": [1, _N_MELS, frames], "length": [1]})
    for op in shaped.get_ops():
        if op.get_type_name() == "Convert":  # these widen the int8 weights, which must stay int8
            op.get_rt_info()["DisableConstantFolding_0"] = True
    passes = Manager()
    passes.register_pass(ConstantFolding())
    passes.run_passes(shaped)
    return shaped


def _positions() -> np.ndarray:
    """The sine and cosine table for distances _LONGEST - 1 down to -(_LONGEST - 1), as NeMo builds it."""
    distance = np.arange(_LONGEST - 1, -_LONGEST, -1, dtype=np.float32)[:, None]
    rate = np.exp(np.arange(0, _WIDTH, 2, dtype=np.float32) * -np.float32(np.log(10000.0) / _WIDTH))
    table = np.empty((1, 2 * _LONGEST - 1, _WIDTH), np.float32)
    table[0, :, 0::2], table[0, :, 1::2] = np.sin(distance * rate), np.cos(distance * rate)
    return table


def write_encoder(openvino: object, weights: object, path: Path, layers: int = _LAYERS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save(openvino, build_encoder(openvino, weights, layers), path, compress_to_fp16=False)


def write_decoder(weights: object, path: Path) -> None:
    """The prediction net and joint as fp32 NumPy arrays under nano-parakeet's names, written atomically."""
    named = {nano_parakeet_key(name): name for name in getattr(weights, "header", weights)}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, **{name: weights[named[name]] for name in DECODING_TENSORS})
    os.replace(partial, path)
