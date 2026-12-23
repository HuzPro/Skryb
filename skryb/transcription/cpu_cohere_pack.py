"""Pack a Cohere Transcribe 2.0 download, of either size, for the processor engine (``native/cpu/ct_cpu.c``).

int8 weights with one scale per output, in ``cpu_qwen3_asr_pack``'s blocks. The tables the engine would have to work out at every start
are in there too, and so are the word pieces.
"""

import json
from pathlib import Path

import numpy as np

from skryb.transcription.cpu_pack_file import PackWriter
from skryb.transcription.cpu_qwen3_asr_pack import _stacked, linear
from skryb.transcription.openvino_graph import open_checkpoint
from skryb.transcription.parakeet_numpy import _filterbank, _window

# What the engine makes of its longest piece, 35 s, and the most tokens it reads.
_ROWS_HEARD, _TOKENS = 448, 512
_CHANNELS, _HEAD, _HALF_WINDOW, _BINS, _FFT = 256, 128, 200, 256, 512
_BATCH_NORM_EPS = 1e-5
_FRONT, _DECODER = "encoder.pre_encode.", "transf_decoder._decoder."


def pack(snapshot: Path, out: PackWriter) -> None:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    encoder, decoder = config["encoder_config"], config["decoder_config"]
    width, heads = encoder["hidden_size"], encoder["num_attention_heads"]
    weights = open_checkpoint(snapshot)
    out.tensor("config", np.array([
        decoder["num_hidden_layers"], decoder["hidden_size"], decoder["num_attention_heads"], decoder["num_key_value_heads"],
        decoder["intermediate_size"], decoder["vocab_size"], encoder["num_hidden_layers"], width, heads, encoder["intermediate_size"],
        np.float32(encoder["rms_norm_eps"]).view(np.int32),
    ], np.int32))
    out.tensor("vocab", _pieces(snapshot, decoder["vocab_size"]))
    _pack_sound_features(out)
    _pack_front(weights, out)
    out.tensor("turn.heard", _turns(_ROWS_HEARD, width // heads, encoder["rope_parameters"]["rope_theta"]))
    for i in range(encoder["num_hidden_layers"]):
        _pack_encoder_layer(weights, f"encoder.layers.{i}.", f"A{i}.", out)
    out.tensor("heard.n", weights["encoder.final_norm.weight"])
    linear("bridge", [weights[_DECODER + "encoder_bridge.weight"]], None, out)
    out.tensor("turn.text", _turns(_TOKENS, _HEAD, decoder["rope_parameters"]["rope_theta"]))
    for i in range(decoder["num_hidden_layers"]):
        _pack_decoder_layer(weights, f"{_DECODER}layers.{i}.", f"T{i}.", out)
    out.tensor("text.n", weights[_DECODER + "final_norm.weight"])
    words = _DECODER + "embedding.token_embedding.weight"
    linear("head", [weights[words]], None, out)
    out.tensor("words", weights.bf16_rows(words))


def _pieces(snapshot: Path, count: int) -> np.ndarray:
    """What each token stands for, control tokens included, as a JSON list."""
    tokenizer = json.loads((snapshot / "tokenizer.json").read_text(encoding="utf-8"))
    pieces = [""] * count
    for piece, token in tokenizer["model"]["vocab"].items():
        pieces[token] = piece
    return np.frombuffer(json.dumps(pieces).encode(), np.uint8)


def _pack_sound_features(out: PackWriter) -> None:
    """A frame's Fourier transform from its middle outwards, with the window in it. The highest bin counts in no band."""
    window = _window()[_FFT // 2:_FFT // 2 + _HALF_WINDOW, None]
    angles = 2 * np.pi * (np.arange(_HALF_WINDOW)[:, None] + 0.5) * np.arange(_BINS) / _FFT
    out.tensor("cosines", (window * np.cos(angles)).astype(np.float32))
    out.tensor("sines", (window * np.sin(angles)).astype(np.float32))
    out.tensor("filters", _filterbank()[:, :_BINS].T)


def _turns(rows: int, head: int, theta: float) -> np.ndarray:
    """[position][cosines, then sines], for the two halves of a head."""
    angles = np.arange(rows)[:, None] * theta ** (-2 * np.arange(head // 2) / head)
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def _pack_front(weights: object, out: PackWriter) -> None:
    for name, i in ("conv0", 0), ("dw1", 2), ("dw2", 5):
        out.tensor(name + ".w", weights[f"{_FRONT}conv.{i}.weight"].reshape(_CHANNELS, 9).T)
        out.tensor(name + ".b", weights[f"{_FRONT}conv.{i}.bias"])
    for name, i in ("pw1", 3), ("pw2", 6):
        _dense(weights, f"{_FRONT}conv.{i}", name, out)
    last = weights[_FRONT + "out.weight"]  # [out][channel * 16 + bin] -> [out][bin * 256 + channel]
    linear("sub", [last.reshape(len(last), _CHANNELS, 16).transpose(0, 2, 1).reshape(len(last), -1)], weights[_FRONT + "out.bias"], out)


def _pack_encoder_layer(weights: object, source: str, name: str, out: PackWriter) -> None:
    att, conv = source + "self_attn.", source + "conv."
    for i in (1, 2):
        out.tensor(f"{name}ff{i}.n", weights[f"{source}norm_feed_forward{i}.weight"])
        ups = [f"{source}feed_forward{i}.{half}_proj" for half in ("up", "gate")]
        _gated(f"{name}ff{i}.gu", _stacked(weights, ups, ".weight"), _stacked(weights, ups, ".bias"), out)
        _dense(weights, f"{source}feed_forward{i}.down_proj", f"{name}ff{i}.down", out, share=0.5)  # a layer adds half of each
    _pack_attention(weights, source + "norm_self_att", att, ["linear_q", "linear_k", "linear_v"], name + "att", out)
    _dense(weights, att + "linear_out", name + "att.out", out)
    out.tensor(name + "conv.n", weights[source + "norm_conv.weight"])
    first = conv + "pointwise_conv1"
    _gated(name + "pw1", _flat(weights[first + ".weight"]), weights[first + ".bias"], out)
    norm = {part: weights[f"{conv}batch_norm.{part}"] for part in ("weight", "bias", "running_mean", "running_var")}
    scale = norm["weight"] / np.sqrt(norm["running_var"] + _BATCH_NORM_EPS)
    out.tensor(name + "dw.w", (_flat(weights[conv + "depthwise_conv.weight"]) * scale[:, None]).T)
    out.tensor(name + "dw.b", (weights[conv + "depthwise_conv.bias"] - norm["running_mean"]) * scale + norm["bias"])
    _dense(weights, conv + "pointwise_conv2", name + "pw2", out)


def _pack_decoder_layer(weights: object, source: str, name: str, out: PackWriter) -> None:
    itself, sound = source + "self_attention.", source + "cross_attention."
    _pack_attention(weights, source + "self_norm", itself, ["q_proj", "k_proj", "v_proj"], name + "self", out)
    linear(name + "self.out", [weights[itself + "o_proj.weight"]], None, out)
    _pack_attention(weights, source + "cross_norm", sound, ["q_proj"], name + "cross", out)
    linear(name + "cross.out", [weights[sound + "o_proj.weight"]], None, out)
    linear(name + "cross.kv", [_stacked(weights, [sound + "k_proj", sound + "v_proj"], ".weight")], None, out)
    out.tensor(name + "ff.n", weights[source + "ffn_norm.weight"])
    _gated(name + "ff.gu", _stacked(weights, [source + "ffn.up_proj", source + "ffn.gate_proj"], ".weight"), None, out)
    linear(name + "ff.down", [weights[source + "ffn.down_proj.weight"]], None, out)


def _pack_attention(weights: object, norm: str, source: str, parts: list[str], name: str, out: PackWriter) -> None:
    for short, row in ("n", norm), ("qn", source + "q_norm"), ("kn", source + "k_norm"):
        out.tensor(f"{name}.{short}", weights[row + ".weight"])
    linear(name + ".in", [_stacked(weights, [source + part for part in parts], ".weight")], None, out)


def _gated(name: str, weight: np.ndarray, bias: np.ndarray | None, out: PackWriter) -> None:
    """A product whose first half of outputs is multiplied by its second: 32 of each share a block, for the kernel to do it."""
    pairs = np.arange(len(weight)).reshape(2, -1, 32).transpose(1, 0, 2).reshape(-1)
    linear(name, [weight[pairs]], bias if bias is None else bias[pairs], out)


def _dense(weights: object, source: str, name: str, out: PackWriter, share: float = 1.0) -> None:
    linear(name, [share * _flat(weights[source + ".weight"])], share * weights[source + ".bias"], out)


def _flat(weight: np.ndarray) -> np.ndarray:
    return weight.reshape(len(weight), -1)
