"""Unit specs for the clean-room ``.nemo`` key remapper.

``remap_state_dict`` rewrites NeMo's checkpoint key names onto our module
hierarchy. It is pure string-keyed dict work (no torch ops, no GPU, no real
checkpoint), so a wrong rename rule can be caught here in milliseconds instead
of only surfacing as a strict-load mismatch when the 2.4GB weights are present.
"""
from __future__ import annotations

from pathlib import Path
import pickle
import tarfile
import tempfile
from unittest.mock import patch

import pytest
import torch

from skryb.transcription.streaming.cache_aware.loader import _load_checkpoint, load_streaming_model, remap_state_dict

_W = "WINDOW_BUFFER"
_FB = "FILTERBANK_BUFFER"
_V = "PARAM_VALUE"


def test_rejects_unsafe_checkpoint_without_unrestricted_retry() -> None:
    with patch(
        "skryb.transcription.streaming.cache_aware.loader.torch.load",
        side_effect=ValueError("unsafe checkpoint"),
    ) as load:
        with pytest.raises(ValueError, match="unsafe checkpoint"):
            _load_checkpoint(Path("model.ckpt"))

    load.assert_called_once_with("model.ckpt", map_location="cpu", weights_only=True, mmap=True)


def test_rejects_pickled_objects_in_a_real_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.ckpt"
    torch.save({"unexpected": Path("private")}, checkpoint)

    with pytest.raises(pickle.UnpicklingError):
        _load_checkpoint(checkpoint)


def test_loads_tensor_weights_without_unrestricted_pickle(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.ckpt"
    expected = {"encoder.weight": torch.arange(3)}
    torch.save(expected, checkpoint)

    loaded = _load_checkpoint(checkpoint)

    assert isinstance(loaded, dict)
    assert torch.equal(loaded["encoder.weight"], expected["encoder.weight"])


class _SmallModel(torch.nn.Module):
    """Two of the real model's parts, under the names they have there."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = torch.nn.ModuleDict({"embed": torch.nn.Embedding(1025, 64), "lstm": torch.nn.LSTM(64, 64, num_layers=2)})
        self.joint = torch.nn.Linear(64, 1025)
        self.sp: object | None = None


@pytest.mark.parametrize("nested", [False, True])
def test_the_weights_of_a_downloaded_model_end_up_in_it_and_the_unpacked_copy_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool,
) -> None:
    trained = _SmallModel().state_dict()
    in_file = {
        name.replace("decoder.embed.", "decoder.prediction.embed.").replace("decoder.lstm.", "decoder.prediction.dec_rnn.lstm."): weight
        for name, weight in trained.items()
    }
    torch.save({"state_dict": in_file} if nested else in_file, tmp_path / "model_weights.ckpt")
    with tarfile.open(tmp_path / "nemotron.nemo", "w") as bundle:
        bundle.add(tmp_path / "model_weights.ckpt", "./model_weights.ckpt")
    unpacked = tmp_path / "temp"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    monkeypatch.setattr("skryb.transcription.streaming.cache_aware.model.CacheAwareStreamingParakeet", _SmallModel)
    monkeypatch.setattr("skryb.transcription.streaming.cache_aware.loader.load_tokenizer", lambda nemo: f"words of {Path(nemo).name}")

    model = load_streaming_model(tmp_path / "nemotron.nemo", device="cpu")

    assert isinstance(model, _SmallModel) and not model.training and model.sp == "words of nemotron.nemo"
    assert {name: torch.equal(weight, trained[name]) for name, weight in model.state_dict().items()} == dict.fromkeys(trained, True)
    assert list(unpacked.iterdir()) == []


class TestRemapStateDict:
    def test_renames_preprocessor_featurizer_window_and_fb(self) -> None:
        sd = {
            "preprocessor.featurizer.window": _W,
            "preprocessor.featurizer.fb": _FB,
        }

        remapped = remap_state_dict(sd)

        assert remapped == {"preprocessor.window": _W, "preprocessor.fb": _FB}

    def test_renames_prediction_embedding_to_decoder_embed(self) -> None:
        sd = {"decoder.prediction.embed.weight": _V}

        remapped = remap_state_dict(sd)

        assert remapped == {"decoder.embed.weight": _V}

    def test_lstm_prefix_maps_to_decoder_lstm_not_generic_prediction(self) -> None:
        # The LSTM rule must win over the generic ``decoder.prediction.*`` rule,
        # otherwise the key would become ``decoder.dec_rnn.lstm.*`` and miss.
        sd = {"decoder.prediction.dec_rnn.lstm.weight_ih_l0": _V}

        remapped = remap_state_dict(sd)

        assert remapped == {"decoder.lstm.weight_ih_l0": _V}

    def test_conv_batch_norm_is_renamed_to_conv_norm(self) -> None:
        sd = {"encoder.layers.3.conv.batch_norm.weight": _V}

        remapped = remap_state_dict(sd)

        assert remapped == {"encoder.layers.3.conv.norm.weight": _V}

    def test_other_prediction_params_drop_the_prediction_segment(self) -> None:
        sd = {"decoder.prediction.foo.weight": _V}

        remapped = remap_state_dict(sd)

        assert remapped == {"decoder.foo.weight": _V}

    def test_unmatched_keys_pass_through_unchanged(self) -> None:
        sd = {"encoder.layers.0.self_attn.linear_q.weight": _V}

        remapped = remap_state_dict(sd)

        assert remapped == {"encoder.layers.0.self_attn.linear_q.weight": _V}

    def test_preserves_values_by_identity(self) -> None:
        value = object()
        sd = {"decoder.prediction.embed.weight": value}

        remapped = remap_state_dict(sd)

        assert remapped["decoder.embed.weight"] is value
