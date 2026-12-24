"""Pack a Parakeet download (Phonon or Ultra) for the processor engine (``native/cpu/npk_cpu.c``).

One file serves every processor: each product's outputs go in blocks of 64, and inside a block every group of four
inputs is 256 bytes, [4 x 16 outputs][4 inputs], which is what VPDPBUSD (512 or 256 bit) and VPMADDUBSW read. Weights
are int8, or 4 bits for Phonon's rows of five values, which lose nothing. Only a few layers are in memory at a time.
"""

from collections.abc import Iterable, Iterator
from functools import partial

import numpy as np

from skryb.transcription.cpu_pack_file import PackWriter, rows_in_8_bits
from skryb.transcription.openvino_graph import widen_bf16
from skryb.transcription.parakeet_pack import (
    _LAYERS, Renamed, Weights, bf16, decoding_tensors, front_tensors, host_tensors, layer_tensors, tensors_of,
)

# What native/tdt needs, which makes int8 rows of its own at load.
_DECODING = ("dec.embed", "joint.enc.w", "joint.enc.b", "joint.pred.w", "joint.pred.b", "joint.out.w", "joint.out.b",
             "lstm0.ih", "lstm0.hh", "lstm1.ih", "lstm1.hh")


def pack(weights: Weights, out: PackWriter) -> None:
    w = Renamed(weights, getattr(weights, "five_values", None))
    layers = (partial(_layer, w, i) for i in range(_LAYERS))
    for name, array in tensors_of([partial(_front, w), *layers, partial(_decoding, w)]):
        out.tensor(name, array)


class _Part:
    """Some of parakeet.bin's tensors, as fp32."""

    def __init__(self, tensors: Iterable[tuple[str, np.ndarray]]) -> None:
        self._tensors = dict(tensors)

    def f32(self, name: str, *shape: int, fp32: bool = False) -> np.ndarray:
        array = self._tensors.pop(name)
        array = array if fp32 else widen_bf16(array)
        return array.reshape(shape) if shape else array.reshape(-1)

    def rows(self, name: str) -> np.ndarray:
        """A matrix as ``linear`` takes it."""
        array = self._tensors.pop(name)
        return array if array.dtype.names else widen_bf16(array)


def linear(name: str, w: np.ndarray, bias: np.ndarray | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """The tensors of one product, padded to whole blocks of 64 outputs and groups of 4 inputs. *w*: fp32, or the rows that
    ``PhononWeights.five_values`` reads."""
    outputs, inputs = (w["code"] if w.dtype.names else w).shape
    outs, ins = -(-outputs // 64) * 64, -(-inputs // 4) * 4

    def pad(values: np.ndarray) -> np.ndarray:
        return np.pad(values, (0, outs - len(values))).astype(np.float32)

    def in_blocks(q: np.ndarray) -> np.ndarray:
        q = np.pad(q, ((0, outs - outputs), (0, ins - inputs)))
        return q.reshape(outs // 64, 64, ins // 4, 4).transpose(0, 2, 1, 3)

    if w.dtype.names:
        # Per group: 64 bytes for outputs 0-31 (0-15 in the low halves, 16-31 in the high), 64 for outputs 32-63.
        c = in_blocks(w["code"]).reshape(outs // 64, ins // 4, 4, 64)
        yield name + ".q4", c[:, :, 0::2] | c[:, :, 1::2] << 4
        for form, (low, high, scale, total) in zip(("", "15"), _in_whole_numbers(w), strict=True):
            values = np.stack([0 * low, low, high, 0 * low], axis=1)  # [output][code]
            yield name + ".lut" + form, np.pad(values, ((0, outs - outputs), (0, 0)))
            yield name + ".s" + form, pad(scale)
            yield name + ".z" + form, pad(total)
    else:
        q, scale = rows_in_8_bits(w)
        yield name + ".q", in_blocks(q)
        yield name + ".s", pad(scale)
        yield name + ".z", pad(q.sum(axis=1, dtype=np.int32))
    yield name + ".b", pad(bias if bias is not None else np.zeros(outputs, np.float32))


def _in_whole_numbers(rows: np.ndarray) -> Iterator[tuple[np.ndarray, ...]]:
    """What the codes of each row stand for as int8 (64 to 127), then as the small weights AVX2 needs (8 to 15): the best
    pair for low:high, its scale and the row's sum."""
    code, low, high = rows["code"], rows["low"], rows["high"]
    lows_sum, highs_sum = (np.count_nonzero(code == c, axis=1) - np.count_nonzero(code == c + 8, axis=1) for c in (1, 2))
    ratio = (low / np.where(high == 0, 1, high))[:, None]
    for tops in np.arange(64, 128, dtype=np.float32), np.arange(8, 16, dtype=np.float32):
        lows = np.rint(ratio * tops)
        pick = np.abs(lows / tops - ratio).argmin(axis=1)
        top, bottom = tops[pick], lows[np.arange(len(rows)), pick]
        yield (bottom.astype(np.int8), top.astype(np.int8), np.where(high == 0, 1, high / top).astype(np.float32),
               lows_sum * bottom + highs_sum * top)


def _front(w: Renamed) -> Iterator[tuple[str, np.ndarray]]:
    d = _Part(front_tensors(w))
    for name in ("sub.conv0", "sub.dw1", "sub.dw2"):
        yield name + ".w", d.f32(name + ".w", 256, 9).T
        yield name + ".b", d.f32(name + ".b")
    yield from linear("sub.pw1", d.f32("sub.pw1.w", 256, 256), d.f32("sub.pw1.b"))
    yield from linear("sub.pw2", d.f32("sub.pw2.w", 256, 256), d.f32("sub.pw2.b"))
    yield from linear("sub.out", d.f32("sub.out.w", 1024, 4096), d.f32("sub.out.b"))


def _layer(w: Renamed, i: int) -> Iterator[tuple[str, np.ndarray]]:
    d, p = _Part(layer_tensors(w, i)), f"L{i}."
    # GLU's two halves share a block, so the kernel can multiply them while both are in registers.
    glu = np.arange(2048).reshape(2, 32, 32).transpose(1, 0, 2).reshape(-1)
    for ln in ("ff1.ln", "ln_att", "ln_conv", "ff2.ln", "ln_out"):
        yield p + ln + ".w", d.f32(p + ln + ".w")
        yield p + ln + ".b", d.f32(p + ln + ".b")
    for product in "ff1.w1", "ff1.w2", "ff2.w1", "ff2.w2", "qkv", "pos", "out":
        yield from linear(p + product, d.rows(p + product))
    yield from linear(p + "pw1", d.rows(p + "pw1")[glu])
    yield from linear(p + "pw2", d.rows(p + "pw2"))
    yield p + "u", d.f32(p + "u")
    yield p + "v", d.f32(p + "v")
    yield p + "dw.w", d.f32(p + "dw.w", 1024, 9, fp32=True).T
    yield p + "dw.b", d.f32(p + "dw.b", fp32=True)


def _decoding(w: Renamed) -> Iterator[tuple[str, np.ndarray]]:
    d = _Part(decoding_tensors(w))
    for name in _DECODING:
        yield name, bf16(d.f32(name))
    for i in (0, 1):
        yield f"lstm{i}.b", d.f32(f"lstm{i}.b", fp32=True)
    yield from host_tensors()
