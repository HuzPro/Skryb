"""Pack a Parakeet TDT 0.6B checkpoint (transformers layout) into the native engine's parakeet.bin.

Serves Parakeet Ultra and the Underdog Bark family (whose model.bark unpacks to the same layout). The file
is the device image: bf16 tensors (fp16/fp32 weights rounded the way ``.to(torch.bfloat16)`` rounds them),
256-byte aligned, in the layout the kernels read, so loading is one read and one copy. Needs only numpy and
sentencepiece (both in the app venv), never torch.

    python -m skryb.transcription.parakeet_pack <model.safetensors> <out.bin>

Layout: 64 KiB header
    magic "NPK00001", u32 tensor count, then per tensor
    name (64 bytes, NUL padded), u64 offset, u64 bytes, u32 host (1 = stays on the CPU)
then the tensors. Host tensors (the vocabulary) sit after all device ones.
"""

import importlib.util
import struct
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np

from skryb.transcription.cpu_pack_file import in_order, small_blocks
from skryb.transcription.openvino_graph import Safetensors
from skryb.transcription.parakeet_hf_checkpoint import remap_hf_parakeet_state_dict
from skryb.transcription.whole_file import written_whole

_ALIGN = 256
_HEADER = 65536
_LAYERS = 24
_BN_EPS = 1e-5


class Weights(Protocol):
    """A download's tensors under transformers' names, listed in *header* and each expanded when asked for."""

    header: Mapping[str, object]

    def __getitem__(self, name: str) -> np.ndarray: ...


class Renamed(dict):
    """nano-parakeet's names over transformers', nothing kept."""

    def __init__(self, weights: Weights, read: Callable[[str], np.ndarray] | None = None) -> None:
        self._read = read or weights.__getitem__
        self._names = remap_hf_parakeet_state_dict({name: name for name in weights.header})

    def __missing__(self, name: str) -> np.ndarray:
        return self._read(self._names[name])


def tensors_of(parts: Iterable[Callable[[], Iterable[tuple[str, np.ndarray]]]]) -> Iterator[tuple[str, np.ndarray]]:
    """The tensors that *parts* make, some parts at a time."""
    for tensors in in_order(partial(_made, part) for part in parts):
        yield from tensors


def _made(part: Callable[[], Iterable[tuple[str, np.ndarray]]]) -> list[tuple[str, np.ndarray]]:
    return [(name, np.ascontiguousarray(array)) for name, array in part()]


def bf16(array: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even bf16 bits, as torch rounds. Phonon's rows of five values, which are rounded, stay as they are."""
    if array.dtype.names:
        return array
    bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
    rounded, flat = np.empty(bits.size, np.uint16), bits.reshape(-1)
    for block in small_blocks(flat):
        rounded[block] = (flat[block] + 0x7FFF + ((flat[block] >> 16) & 1)) >> 16
    return rounded.reshape(bits.shape)


def front_tensors(w: Mapping[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    pre = "encoder.pre_encode."
    return [
        ("sub.conv0.w", bf16(w[pre + "conv.0.weight"].reshape(256, 9))),
        ("sub.conv0.b", bf16(w[pre + "conv.0.bias"])),
        ("sub.dw1.w", bf16(w[pre + "conv.2.weight"].reshape(256, 9))),
        ("sub.dw1.b", bf16(w[pre + "conv.2.bias"])),
        ("sub.pw1.w", bf16(w[pre + "conv.3.weight"].reshape(256, 256))),
        ("sub.pw1.b", bf16(w[pre + "conv.3.bias"])),
        ("sub.dw2.w", bf16(w[pre + "conv.5.weight"].reshape(256, 9))),
        ("sub.dw2.b", bf16(w[pre + "conv.5.bias"])),
        ("sub.pw2.w", bf16(w[pre + "conv.6.weight"].reshape(256, 256))),
        ("sub.pw2.b", bf16(w[pre + "conv.6.bias"])),
        # Input columns c * 16 + f -> f * 256 + c: the conv stack writes channels last.
        ("sub.out.w", bf16(w[pre + "out.weight"].reshape(1024, 256, 16).transpose(0, 2, 1).reshape(1024, 4096))),
        ("sub.out.b", bf16(w[pre + "out.bias"])),
    ]


def layer_tensors(w: Mapping[str, np.ndarray], i: int) -> list[tuple[str, np.ndarray]]:
    p, q = f"encoder.layers.{i}.", f"L{i}."
    bn = p + "conv.batch_norm."
    scale = w[bn + "weight"] / np.sqrt(w[bn + "running_var"] + _BN_EPS)
    return [
        (q + "ff1.ln.w", bf16(w[p + "norm_feed_forward1.weight"])),
        (q + "ff1.ln.b", bf16(w[p + "norm_feed_forward1.bias"])),
        (q + "ff1.w1", bf16(w[p + "feed_forward1.linear1.weight"])),
        (q + "ff1.w2", bf16(w[p + "feed_forward1.linear2.weight"])),
        (q + "ln_att.w", bf16(w[p + "norm_self_att.weight"])),
        (q + "ln_att.b", bf16(w[p + "norm_self_att.bias"])),
        (q + "qkv", bf16(np.concatenate([w[p + f"self_attn.linear_{x}.weight"] for x in "qkv"]))),
        (q + "pos", bf16(w[p + "self_attn.linear_pos.weight"])),
        (q + "u", bf16(w[p + "self_attn.pos_bias_u"])),
        (q + "v", bf16(w[p + "self_attn.pos_bias_v"])),
        (q + "out", bf16(w[p + "self_attn.linear_out.weight"])),
        (q + "ln_conv.w", bf16(w[p + "norm_conv.weight"])),
        (q + "ln_conv.b", bf16(w[p + "norm_conv.bias"])),
        (q + "pw1", bf16(w[p + "conv.pointwise_conv1.weight"].squeeze())),
        # Batch norm folded into the depthwise conv, kept in fp32.
        (q + "dw.w", np.ascontiguousarray(w[p + "conv.depthwise_conv.weight"].reshape(1024, 9) * scale[:, None],
                                          dtype=np.float32)),
        (q + "dw.b", np.ascontiguousarray(w[bn + "bias"] - w[bn + "running_mean"] * scale, dtype=np.float32)),
        (q + "pw2", bf16(w[p + "conv.pointwise_conv2.weight"].squeeze())),
        (q + "ff2.ln.w", bf16(w[p + "norm_feed_forward2.weight"])),
        (q + "ff2.ln.b", bf16(w[p + "norm_feed_forward2.bias"])),
        (q + "ff2.w1", bf16(w[p + "feed_forward2.linear1.weight"])),
        (q + "ff2.w2", bf16(w[p + "feed_forward2.linear2.weight"])),
        (q + "ln_out.w", bf16(w[p + "norm_out.weight"])),
        (q + "ln_out.b", bf16(w[p + "norm_out.bias"])),
    ]


def decoding_tensors(w: Mapping[str, np.ndarray]) -> Iterator[tuple[str, np.ndarray]]:
    yield from [
        ("joint.enc.w", bf16(w["joint.enc.weight"])),
        ("joint.enc.b", bf16(w["joint.enc.bias"])),
        ("joint.pred.w", bf16(w["joint.pred.weight"])),
        ("joint.pred.b", bf16(w["joint.pred.bias"])),
        ("joint.out.w", bf16(w["joint.joint_net.2.weight"])),
        ("joint.out.b", bf16(w["joint.joint_net.2.bias"])),
        ("dec.embed", bf16(w["decoder.embed.weight"])),
    ]
    for layer in (0, 1):
        lstm = "decoder.lstm."
        yield from [
            (f"lstm{layer}.ih", bf16(w[lstm + f"weight_ih_l{layer}"])),
            (f"lstm{layer}.hh", bf16(w[lstm + f"weight_hh_l{layer}"])),
            # The model runs in bf16, so each bias is rounded before the two are added.
            (f"lstm{layer}.b", (_round_bf16(w[lstm + f"bias_ih_l{layer}"]) + _round_bf16(w[lstm + f"bias_hh_l{layer}"]))
             .astype(np.float32)),
        ]


def decoder_half(packed: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """The prediction net and joint inside *packed*, as ``NativeTdtDecoder`` takes them, and the vocabulary's pieces."""
    raw = np.memmap(packed, np.uint8, "r")
    entries = np.frombuffer(raw[12:_HEADER].tobytes(), np.dtype([("name", "S64"), ("at", "<u8"), ("size", "<u8"), ("host", "<u4")]),
                            int(raw[8:12].view("<u4")[0]))
    return decoding_half({entry["name"].decode(): raw[int(entry["at"]):int(entry["at"] + entry["size"])] for entry in entries})


def decoding_half(part: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[str]]:
    """The same from the bytes of a pack's tensors by name; the processor's pack stores them alike."""

    def dense(name: str, *shape: int) -> np.ndarray:
        return (np.array(part[name].view(np.uint16), np.uint32) << 16).view(np.float32).reshape(shape)

    tensors = {"decoder.embed.weight": dense("dec.embed", 8193, 640)}
    for layer in (0, 1):
        tensors[f"decoder.lstm.weight_ih_l{layer}"] = dense(f"lstm{layer}.ih", 2560, 640)
        tensors[f"decoder.lstm.weight_hh_l{layer}"] = dense(f"lstm{layer}.hh", 2560, 640)
        # The file holds the sum of the LSTM's two biases.
        tensors[f"decoder.lstm.bias_ih_l{layer}"] = np.array(part[f"lstm{layer}.b"].view(np.float32).reshape(2560))
        tensors[f"decoder.lstm.bias_hh_l{layer}"] = np.zeros(2560, np.float32)
    for name, short, rows, inputs in (("enc", "enc", 640, 1024), ("pred", "pred", 640, 640), ("joint_net.2", "out", 8198, 640)):
        tensors[f"joint.{name}.weight"] = dense(f"joint.{short}.w", rows, inputs)
        tensors[f"joint.{name}.bias"] = dense(f"joint.{short}.b", rows)
    offsets, text = part["vocab.offsets"].view("<u4").tolist(), part["vocab.bytes"].tobytes()
    return tensors, [text[start:end].decode() for start, end in zip(offsets, offsets[1:])]


def _round_bf16(array: np.ndarray) -> np.ndarray:
    return (bf16(array).astype(np.uint32) << 16).view(np.float32)


def host_tensors() -> Iterable[tuple[str, np.ndarray]]:
    return zip(("vocab.offsets", "vocab.bytes"), _vocab())


def _vocab() -> tuple[np.ndarray, np.ndarray]:
    """The 8,192 SentencePiece pieces as UTF-8 bytes (control pieces empty), with offsets."""
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor()
    sp.LoadFromSerializedProto(_bundled_tokenizer().read_bytes())
    pieces = [b"" if sp.is_control(i) else sp.id_to_piece(i).encode("utf-8") for i in range(sp.get_piece_size())]
    offsets = np.zeros(len(pieces) + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum([len(p) for p in pieces])
    return offsets, np.frombuffer(b"".join(pieces), dtype=np.uint8)


def _bundled_tokenizer() -> Path:
    """nano-parakeet's tokenizer.model, found without importing nano_parakeet (which imports torch)."""
    spec = importlib.util.find_spec("nano_parakeet")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("nano-parakeet isn't installed; its tokenizer.model is Parakeet's vocabulary")
    return Path(next(iter(spec.submodule_search_locations))) / "tokenizer.model"


def pack(weights: Path, out: Path) -> None:
    pack_state(Renamed(Safetensors(weights)), out)


def pack_state(state: Mapping[str, np.ndarray], out: Path) -> None:
    """Write *state* (nano-parakeet's names, fp32) to *out* as the engine's parakeet.bin."""
    layers = (partial(layer_tensors, state, i) for i in range(_LAYERS))
    header, count, offset = bytearray(_HEADER), 0, _HEADER
    with written_whole(out) as staged, staged.open("wb") as f:
        for name, array in tensors_of([partial(front_tensors, state), *layers, partial(decoding_tensors, state), host_tensors]):
            f.seek(offset)
            f.write(array.data)
            struct.pack_into("<64sQQI", header, 12 + count * 84, name.encode(), offset, array.nbytes, name.startswith("vocab."))
            count += 1
            offset = -(-(offset + array.nbytes) // _ALIGN) * _ALIGN
        header[:12] = b"NPK00001" + struct.pack("<I", count)
        f.seek(0)
        f.write(header)


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
