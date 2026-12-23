"""Parakeet's encoder as an OpenVINO graph, against nano-parakeet's own encoder on one random layer.

The random weights are rounded to 8 bits first, so both sides compute with the same numbers.
"""

import numpy as np
import pytest
import torch

openvino = pytest.importorskip("openvino")

from skryb.transcription.openvino_int8_weights import int8_rows  # noqa: E402
from skryb.transcription.openvino_parakeet_graph import (  # noqa: E402
    at_length, build_encoder, write_decoder, write_encoder,
)
from skryb.transcription.parakeet_hf_checkpoint import nano_parakeet_key  # noqa: E402
from skryb.transcription.parakeet_numpy import DECODING_TENSORS  # noqa: E402

_LONGEST = 401
# Without OpenVINO's own rounding of what flows through, so only the graph itself is compared.
_EXACT = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}


def _transformers_names() -> list[str]:
    from transformers import ParakeetForTDT, ParakeetTDTConfig

    config = ParakeetTDTConfig(encoder_config={
        "num_mel_bins": 128, "attention_bias": False, "convolution_bias": False, "num_hidden_layers": 1,
    })
    with torch.device("meta"):
        return list(ParakeetForTDT(config).state_dict())


@pytest.fixture(scope="module")
def reference() -> torch.nn.Module:
    from nano_parakeet.model import FastConformerEncoder

    torch.manual_seed(7)
    encoder = FastConformerEncoder(n_layers=1).eval()
    for layer in encoder.layers:
        layer.conv.batch_norm.running_mean.uniform_(-0.5, 0.5)
        layer.conv.batch_norm.running_var.uniform_(0.5, 2.0)
    for module in encoder.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)):
            rows, scale = int8_rows(module.weight.detach().numpy())
            module.weight.data = torch.from_numpy(rows * scale)
    return encoder


@pytest.fixture(scope="module")
def weights(reference) -> dict[str, np.ndarray]:
    """The encoder's weights under the names a downloaded checkpoint has."""
    state = {f"encoder.{name}": tensor.numpy() for name, tensor in reference.state_dict().items()}
    return {name: state[nano_parakeet_key(name)] for name in _transformers_names() if name.startswith("encoder.")}


@pytest.fixture(scope="module")
def graph(weights):
    return openvino.Core().compile_model(build_encoder(openvino, weights, layers=1), "CPU", _EXACT)


def _clip(length: int) -> np.ndarray:
    return np.random.default_rng(length).standard_normal((1, 128, length)).astype(np.float32)


def _padded(features: np.ndarray) -> np.ndarray:
    return np.pad(features, ((0, 0), (0, 0), (0, _LONGEST - features.shape[-1])))


def _expected(reference: torch.nn.Module, features: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        return reference(torch.from_numpy(features), torch.tensor([features.shape[-1]]))[0][0].numpy()


@pytest.mark.parametrize("length", [9, 200, 201, 203, 208, _LONGEST])
def test_a_padded_clip_encodes_like_the_unpadded_one_does_in_nano_parakeet(reference, graph, length: int) -> None:
    features = _clip(length)
    expected = _expected(reference, features)

    encoded, frames = graph([_padded(features), np.array([length])]).values()

    assert frames[0] == len(expected)
    np.testing.assert_allclose(encoded[0, :len(expected)], expected, atol=2e-3)


def test_a_clip_that_is_not_padded_encodes_the_same_too(reference, graph) -> None:
    features = _clip(77)

    encoded, _ = graph([features, np.array([77])]).values()

    np.testing.assert_allclose(encoded[0], _expected(reference, features), atol=2e-3)


def test_told_that_the_padding_is_speech_the_last_real_frames_come_out_different(reference, graph) -> None:
    features = _clip(203)
    expected = _expected(reference, features)

    leaked, _ = graph([_padded(features), np.array([_LONGEST])]).values()

    assert not np.allclose(leaked[0, len(expected) - 1], expected[-1], atol=1e-2)


def _large_constants(model: object) -> list[str]:
    constants = [op for op in model.get_ops() if op.get_type_name() == "Constant"]
    return sorted(op.get_element_type().get_type_name() for op in constants if np.prod(op.get_output_shape(0)) > 100_000)


def test_fixed_to_one_length_the_graph_has_nothing_left_to_work_out_and_keeps_its_weights_in_8_bits(weights, graph) -> None:
    any_length = build_encoder(openvino, weights, layers=1)

    fixed = at_length(any_length, _LONGEST)

    assert not {"ShapeOf", "Range"} & {op.get_type_name() for op in fixed.get_ops()}
    assert _large_constants(fixed).count("i8") == 12
    assert any_length.input("features").get_partial_shape()[2].is_dynamic
    clip = [_padded(_clip(208)), np.array([208])]
    encoded = openvino.Core().compile_model(fixed, "CPU", _EXACT)(clip)[0]
    np.testing.assert_allclose(encoded[0, :26], graph(clip)[0][0, :26], atol=1e-3)


def test_the_written_graph_keeps_its_large_weights_in_8_bits_and_leaves_no_staged_files(weights, tmp_path) -> None:
    path = tmp_path / ".openvino" / "parakeet-encoder.xml"

    write_encoder(openvino, weights, path, layers=1)

    # The projection after the subsampling, eleven in the layer, and the table of position waves in full.
    assert _large_constants(openvino.Core().read_model(str(path))) == ["f32"] + ["i8"] * 12
    assert sorted(file.name for file in path.parent.iterdir()) == ["parakeet-encoder.bin", "parakeet-encoder.xml"]


def test_the_decoders_tensors_are_written_under_the_names_the_decoders_read(tmp_path) -> None:
    rng = np.random.default_rng(3)
    names = {nano_parakeet_key(name): name for name in _transformers_names()}
    checkpoint = {names[name]: rng.standard_normal((4, 3)).astype(np.float32) for name in DECODING_TENSORS}
    path = tmp_path / ".openvino" / "decoder.npz"

    write_decoder(checkpoint, path)

    with np.load(path) as written:
        assert set(written) == set(DECODING_TENSORS)
        assert all(np.array_equal(written[name], checkpoint[names[name]]) for name in DECODING_TENSORS)
    assert [file.name for file in path.parent.iterdir()] == ["decoder.npz"]
