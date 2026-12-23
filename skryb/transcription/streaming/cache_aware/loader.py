"""Load the streaming Parakeet ``.nemo`` (weights + tokenizer) without NeMo.

A ``.nemo`` is a tar of ``model_config.yaml``, ``model_weights.ckpt`` and a
SentencePiece ``tokenizer.model``. We extract the ckpt to disk and
memory-map it (loading the 2.4GB blob fully into RAM crashes), remap NeMo
key names onto :mod:`...cache_aware.model`'s module hierarchy, and load the
bundled tokenizer.
"""
from __future__ import annotations

import tarfile
import tempfile
from pathlib import Path

import torch

_CKPT_SUFFIX = "model_weights.ckpt"
_TOKENIZER_SUFFIX = "tokenizer.model"
_PREDICTION_PREFIX = "decoder.prediction."
_LSTM_PREFIX = "decoder.prediction.dec_rnn.lstm."


def _extract_member(nemo_path: Path, suffix: str, dest_dir: Path) -> Path:
    with tarfile.open(nemo_path, "r:*") as tar:
        name = next((n for n in tar.getnames() if n.endswith(suffix)), None)
        if name is None:
            raise FileNotFoundError(f"{suffix} not found in {nemo_path}")
        dest = dest_dir / Path(name).name
        src = tar.extractfile(name)
        with open(dest, "wb") as out:
            while True:
                block = src.read(1 << 20)
                if not block:
                    break
                out.write(block)
    return dest


def _load_checkpoint(ckpt_path: Path) -> dict:
    return torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)


def _copy_weights(ckpt_path: Path, model: torch.nn.Module) -> None:
    """Each weight goes from the mapped file to where the model is, or the graphics memory would hold all of them twice.

    PyTorch keeps what it once took there. Nothing here may outlive the call: Windows deletes no file that is mapped.
    """
    state = _load_checkpoint(ckpt_path)
    model.load_state_dict(remap_state_dict(state.get("state_dict", state)))


def remap_state_dict(sd: dict) -> dict:
    """Map NeMo checkpoint key names onto our module hierarchy."""
    remapped: dict = {}
    for key, value in sd.items():
        if key == "preprocessor.featurizer.window":
            remapped["preprocessor.window"] = value
        elif key == "preprocessor.featurizer.fb":
            remapped["preprocessor.fb"] = value
        elif key == "decoder.prediction.embed.weight":
            remapped["decoder.embed.weight"] = value
        elif key.startswith(_LSTM_PREFIX):
            remapped["decoder.lstm." + key[len(_LSTM_PREFIX):]] = value
        elif ".conv.batch_norm." in key:
            remapped[key.replace(".conv.batch_norm.", ".conv.norm.")] = value
        elif key.startswith(_PREDICTION_PREFIX):
            # Any other prediction-net params keep their tail under decoder.*
            remapped["decoder." + key[len(_PREDICTION_PREFIX):]] = value
        else:
            remapped[key] = value
    return remapped


def load_tokenizer(nemo_path: str | Path) -> object:
    import sentencepiece as spm

    nemo_path = Path(nemo_path)
    with tempfile.TemporaryDirectory() as tmp:
        model_file = _extract_member(nemo_path, _TOKENIZER_SUFFIX, Path(tmp))
        proto = model_file.read_bytes()
    sp = spm.SentencePieceProcessor()
    sp.LoadFromSerializedProto(proto)
    return sp


def load_streaming_model(nemo_path: str | Path, device: str = "cuda") -> object:
    """Build the model on the device, and load its weights and tokenizer."""
    from skryb.transcription.streaming.cache_aware.model import (
        CacheAwareStreamingParakeet,
    )

    # On the device first, so that its random weights have left the memory before the real ones come.
    model = CacheAwareStreamingParakeet().to(device).eval()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        _copy_weights(_extract_member(Path(nemo_path), _CKPT_SUFFIX, Path(tmp)), model)
    model.sp = load_tokenizer(nemo_path)
    return model
