"""Pack the speaker model for the processor engine (``native/cpu/nd_cpu.c``), from NVIDIA's own small file of it (GGUF,
107 MB) or the full-size one.

The encoder's layers become ``cpu_qwen3_asr_pack``'s int8 blocks. What comes after them stays fp32, in blocks of 64
outputs. What the NumPy side needs, the projection in front and the embedding for silence, goes into the same file.
"""

import json
import re
import struct
from pathlib import Path

import numpy as np

from skryb.meetings.models import SMALL_DIARIZER
from skryb.transcription.cpu_pack_file import PackWriter
from skryb.transcription.cpu_qwen3_asr_pack import linear
from skryb.transcription.openvino_graph import Safetensors

_BLOCK = 64
# What the small file calls something -> what the full-size one does.
_FULL_SIZE_NAMES = {
    "encoder.pre_encode.proj": "model.audio_tower.embedder.projection", "encoder.embed_norm": "model.audio_tower.input_layer_norm",
    "encoder.final_norm": "model.audio_tower.layer_norm", "encoder_proj": "model.proj", "subpixel_upsample": "model.upsampler.conv",
    "head.first_hidden_to_hidden": "classifier.dense", "head.single_hidden_to_spks": "classifier.out_proj",
}
_FULL_SIZE_LAYER_NAMES = {
    "norm1": "layer_norm1", "norm2": "layer_norm2", "attn.out_proj": "self_attn.o_proj", "ffn.net.0": "mlp.fc1", "ffn.net.3": "mlp.fc2",
}


def pack(snapshot: Path, out: PackWriter) -> None:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["audio_config"]
    small = snapshot / SMALL_DIARIZER.weights
    pack_weights(Gguf(small) if small.is_file() else FullSize(snapshot / "model.safetensors"),
                 config["num_hidden_layers"], config["num_attention_heads"], out)


def pack_weights(weights: object, layers: int, heads: int, out: PackWriter) -> None:
    """*weights* gives an fp32 array for each of the small file's names."""
    for i in range(layers):
        _pack_layer(weights, f"encoder.layers.{i}.", f"A{i}.", out)
    _pack_norm(weights, "encoder.embed_norm", "in", out)
    _pack_norm(weights, "encoder.final_norm", "post", out)
    _pack_fp32("proj", weights["encoder_proj.weight"], weights["encoder_proj.bias"], out)
    upsampler = weights["subpixel_upsample.weight"]  # [output][input][the frame before, this one, the one after]
    _pack_fp32("up", upsampler.transpose(0, 2, 1).reshape(len(upsampler), -1), weights["subpixel_upsample.bias"], out)
    for name, source in ("dense", "head.first_hidden_to_hidden"), ("out", "head.single_hidden_to_spks"):
        _pack_fp32(name, weights[source + ".weight"], weights[source + ".bias"], out)
    out.tensor("embedder", weights["encoder.pre_encode.proj.weight"])
    out.tensor("silence", weights["learnable_sil_emb"].reshape(1, -1))
    width, middle = weights["encoder.layers.0.ffn.net.3.weight"].shape
    head, speakers = len(weights["encoder_proj.bias"]), len(weights["head.single_hidden_to_spks.bias"])
    out.tensor("config", np.array([layers, width, heads, middle, head, len(upsampler) // head, speakers], np.int32))


def _pack_layer(weights: object, source: str, name: str, out: PackWriter) -> None:
    _pack_norm(weights, source + "norm1", name + "n1", out)
    _pack_norm(weights, source + "norm2", name + "n2", out)
    linear(name + "qkv", [weights[source + "attn.w_qkv.weight"]], None, out)
    for short, dense in ("out", "attn.out_proj"), ("fc1", "ffn.net.0"), ("fc2", "ffn.net.3"):
        linear(name + short, [weights[f"{source}{dense}.weight"]], weights[f"{source}{dense}.bias"], out)


def _pack_norm(weights: object, source: str, name: str, out: PackWriter) -> None:
    out.tensor(name + ".w", weights[source + ".weight"])
    out.tensor(name + ".b", weights[source + ".bias"])


def _pack_fp32(name: str, weight: np.ndarray, bias: np.ndarray, out: PackWriter) -> None:
    missing = -len(weight) % _BLOCK
    blocks = np.pad(weight, ((0, missing), (0, 0))).reshape(-1, _BLOCK, weight.shape[1])
    out.tensor(name + ".w", np.ascontiguousarray(blocks.transpose(0, 2, 1)))
    out.tensor(name + ".b", np.pad(bias, (0, missing)))


class FullSize:
    """The full-size file under the small one's names, for a PC that has it already."""

    def __init__(self, path: Path) -> None:
        self._file = Safetensors(path)

    def __getitem__(self, name: str) -> np.ndarray:
        if name == "learnable_sil_emb":
            return self._file["silence_embeds"]
        of, _, part = name.rpartition(".")
        in_layer = re.fullmatch(r"encoder\.layers\.(\d+)\.(.+)", of)
        if in_layer is None:
            return self._file[f"{_FULL_SIZE_NAMES[of]}.{part}"]
        layer = f"model.audio_tower.layers.{in_layer[1]}."
        if in_layer[2] == "attn.w_qkv":
            return np.concatenate([self._file[f"{layer}self_attn.{each}_proj.weight"] for each in "qkv"])
        return self._file[f"{layer}{_FULL_SIZE_LAYER_NAMES[in_layer[2]]}.{part}"]


class Gguf:
    """The tensors of a GGUF file as fp32: those in fp32, fp16 and q8_0, which has 32 int8 values to an fp16 scale."""

    _FP32, _FP16, _Q8_0 = 0, 1, 8
    _NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    _STRING, _ARRAY = 8, 9

    def __init__(self, path: Path) -> None:
        self._path = path
        with path.open("rb") as self._file:
            magic, _version, tensors, settings = self._read("4sIQQ")
            if magic != b"GGUF":
                raise ValueError(f"{path.name} is damaged")
            alignment = {self._string(): self._value() for _ in range(settings)}.get("general.alignment", 32)
            self._tensors = {self._string(): self._place() for _ in range(tensors)}
            self._start = -(-self._file.tell() // alignment) * alignment

    def _read(self, form: str) -> tuple:
        return struct.unpack("<" + form, self._file.read(struct.calcsize("<" + form)))

    def _string(self) -> str:
        return self._file.read(self._read("Q")[0]).decode("utf-8")

    def _value(self) -> object:
        kind, = self._read("I")
        if kind != self._ARRAY:
            return self._one(kind)
        kind, count = self._read("IQ")
        return [self._one(kind) for _ in range(count)]

    def _one(self, kind: int) -> object:
        return self._string() if kind == self._STRING else self._read(self._NUMBERS[kind])[0]

    def _place(self) -> tuple[tuple[int, ...], int, int]:
        shape = self._read(f"{self._read('I')[0]}Q")[::-1]
        return (shape, *self._read("IQ"))

    def __getitem__(self, name: str) -> np.ndarray:
        shape, kind, offset = self._tensors[name]
        stored = {self._FP32: np.dtype("<f4"), self._FP16: np.dtype("<f2"), self._Q8_0: np.dtype([("scale", "<f2"), ("q", "i1", 32)])}[kind]
        count = int(np.prod(shape)) // (32 if kind == self._Q8_0 else 1)
        values = np.fromfile(self._path, stored, count, offset=self._start + offset)
        if kind == self._Q8_0:
            values = values["q"] * values["scale"].astype(np.float32)[:, None]
        return values.astype(np.float32).reshape(shape)
