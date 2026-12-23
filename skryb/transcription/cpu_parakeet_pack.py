"""Pack a Parakeet download (Phonon or Ultra) for the processor engine (``native/cpu/npk_cpu.c``).

One file serves every processor: each product's outputs go in blocks of 64, and inside a block every group of four
inputs is 256 bytes, [4 x 16 outputs][4 inputs], which is what VPDPBUSD (512 or 256 bit) and VPMADDUBSW read. Weights
are int8, or 4 bits where a row holds no more than five values, as Phonon's do: those lose nothing. Only a few layers are
in memory at a time.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Protocol

import numpy as np

from skryb.transcription.cpu_pack_file import PackWriter
from skryb.transcription.openvino_graph import widen_bf16
from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_hf_checkpoint import remap_hf_parakeet_state_dict
from skryb.transcription.parakeet_pack import _LAYERS, _vocab, bf16, decoding_tensors, front_tensors, layer_tensors

_THREADS = 4
# What native/tdt needs, which makes int8 rows of its own at load.
_DECODING = ("dec.embed", "joint.enc.w", "joint.enc.b", "joint.pred.w", "joint.pred.b", "joint.out.w", "joint.out.b",
             "lstm0.ih", "lstm0.hh", "lstm1.ih", "lstm1.hh")


class Weights(Protocol):
    """A download's tensors under transformers' names, listed in *header* and each expanded when asked for."""

    header: Mapping[str, object]

    def __getitem__(self, name: str) -> np.ndarray: ...


def pack(weights: Weights, out: PackWriter) -> None:
    w = _Renamed(weights)
    parts = [partial(_front, w), *(partial(_layer, w, i) for i in range(_LAYERS)), partial(_decoding, w)]
    with ThreadPoolExecutor(_THREADS) as pool:
        for at in range(0, len(parts), _THREADS):  # only these parts are in memory
            for tensors in pool.map(_made, parts[at:at + _THREADS]):
                for name, array in tensors:
                    out.tensor(name, array)


def _made(part: Callable[[], Iterator[tuple[str, np.ndarray]]]) -> list[tuple[str, np.ndarray]]:
    return list(part())


class _Part:
    """Some of parakeet.bin's tensors, as fp32."""

    def __init__(self, tensors: Iterable[tuple[str, np.ndarray]]) -> None:
        self._tensors = dict(tensors)

    def f32(self, name: str, *shape: int, fp32: bool = False) -> np.ndarray:
        array = self._tensors.pop(name)
        array = array if fp32 else widen_bf16(array)
        return array.reshape(shape) if shape else array.reshape(-1)


class _Renamed(dict):
    """nano-parakeet's names over transformers', nothing kept."""

    def __init__(self, weights: Weights) -> None:
        self._weights = weights
        self._names = remap_hf_parakeet_state_dict({name: name for name in weights.header})

    def __missing__(self, name: str) -> np.ndarray:
        return self._weights[self._names[name]]


def five_values(w: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, ...]]] | None:
    """Each row as {0, +-low, +-high}: the code of every weight (0 to 2, +8 when negative), then what they stand for as
    int8 (64 to 127) and as the small weights AVX2 needs (8 to 15): the best pair for low:high, its scale and the row's
    sum. None when a row holds more values, as in ordinary checkpoints."""
    a = np.abs(w)
    high = a.max(axis=1)
    low = np.where(a < high[:, None], a, 0).max(axis=1)
    is_high, is_low = (a == high[:, None]) & (a > 0), (a == low[:, None]) & (a > 0)
    if not (is_high | is_low | (a == 0)).all():
        return None
    code = is_low.view(np.uint8) | is_high.view(np.uint8) << 1 | (w < 0).view(np.uint8) << 3
    lows_sum, highs_sum = (np.count_nonzero(code == c, axis=1) - np.count_nonzero(code == c + 8, axis=1) for c in (1, 2))
    forms = []
    for tops in np.arange(64, 128, dtype=np.float32), np.arange(8, 16, dtype=np.float32):
        ratio = (low / np.where(high == 0, 1, high))[:, None]
        lows = np.rint(ratio * tops)
        pick = np.abs(lows / tops - ratio).argmin(axis=1)
        top, bottom = tops[pick], lows[np.arange(len(w)), pick]
        forms.append((bottom.astype(np.int8), top.astype(np.int8), np.where(high == 0, 1, high / top).astype(np.float32),
                      lows_sum * bottom + highs_sum * top))
    return code, forms


def linear(name: str, w: np.ndarray, bias: np.ndarray | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """The tensors of one product, padded to whole blocks of 64 outputs and groups of 4 inputs."""
    outs, ins = -(-w.shape[0] // 64) * 64, -(-w.shape[1] // 4) * 4

    def pad(values: np.ndarray) -> np.ndarray:
        return np.pad(values, (0, outs - len(values))).astype(np.float32)

    def in_blocks(q: np.ndarray) -> np.ndarray:
        q = np.pad(q, ((0, outs - w.shape[0]), (0, ins - w.shape[1])))
        return q.reshape(outs // 64, 64, ins // 4, 4).transpose(0, 2, 1, 3)

    five = five_values(w)
    if five:
        code, forms = five
        # Per group: 64 bytes for outputs 0-31 (0-15 in the low halves, 16-31 in the high), 64 for outputs 32-63.
        c = in_blocks(code).reshape(outs // 64, ins // 4, 4, 64)
        yield name + ".q4", c[:, :, 0::2] | c[:, :, 1::2] << 4
        for form, (low, high, scale, total) in zip(("", "15"), forms, strict=True):
            values = np.stack([0 * low, low, high, 0 * low], axis=1)  # [output][code]
            yield name + ".lut" + form, np.pad(values, ((0, outs - len(low)), (0, 0)))
            yield name + ".s" + form, pad(scale)
            yield name + ".z" + form, pad(total)
    else:
        q, scale = int8_rows(w)
        yield name + ".q", in_blocks(q)
        yield name + ".s", pad(scale.reshape(-1))
        yield name + ".z", pad(q.astype(np.int32).sum(axis=1))
    yield name + ".b", pad(bias if bias is not None else np.zeros(w.shape[0], np.float32))


def _front(w: _Renamed) -> Iterator[tuple[str, np.ndarray]]:
    d = _Part(front_tensors(w))
    for name in ("sub.conv0", "sub.dw1", "sub.dw2"):
        yield name + ".w", d.f32(name + ".w", 256, 9).T
        yield name + ".b", d.f32(name + ".b")
    yield from linear("sub.pw1", d.f32("sub.pw1.w", 256, 256), d.f32("sub.pw1.b"))
    yield from linear("sub.pw2", d.f32("sub.pw2.w", 256, 256), d.f32("sub.pw2.b"))
    yield from linear("sub.out", d.f32("sub.out.w", 1024, 4096), d.f32("sub.out.b"))


def _layer(w: _Renamed, i: int) -> Iterator[tuple[str, np.ndarray]]:
    d, p = _Part(layer_tensors(w, i)), f"L{i}."
    # GLU's two halves share a block, so the kernel can multiply them while both are in registers.
    glu = np.arange(2048).reshape(2, 32, 32).transpose(1, 0, 2).reshape(-1)
    for ln in ("ff1.ln", "ln_att", "ln_conv", "ff2.ln", "ln_out"):
        yield p + ln + ".w", d.f32(p + ln + ".w")
        yield p + ln + ".b", d.f32(p + ln + ".b")
    for ff in ("ff1", "ff2"):
        yield from linear(p + ff + ".w1", d.f32(p + ff + ".w1", 4096, 1024))
        yield from linear(p + ff + ".w2", d.f32(p + ff + ".w2", 1024, 4096))
    yield from linear(p + "qkv", d.f32(p + "qkv", 3072, 1024))
    yield from linear(p + "pos", d.f32(p + "pos", 1024, 1024))
    yield from linear(p + "out", d.f32(p + "out", 1024, 1024))
    yield from linear(p + "pw1", d.f32(p + "pw1", 2048, 1024)[glu])
    yield from linear(p + "pw2", d.f32(p + "pw2", 1024, 1024))
    yield p + "u", d.f32(p + "u")
    yield p + "v", d.f32(p + "v")
    yield p + "dw.w", d.f32(p + "dw.w", 1024, 9, fp32=True).T
    yield p + "dw.b", d.f32(p + "dw.b", fp32=True)


def _decoding(w: _Renamed) -> Iterator[tuple[str, np.ndarray]]:
    d = _Part(decoding_tensors(w))
    for name in _DECODING:
        yield name, bf16(d.f32(name))
    for i in (0, 1):
        yield f"lstm{i}.b", d.f32(f"lstm{i}.b", fp32=True)
    yield from zip(("vocab.offsets", "vocab.bytes"), _vocab())
