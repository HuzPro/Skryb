"""The NPU diarizer's model step against transformers' Nemotron 3 Diarization, on a tiny random model and the CPU."""

import numpy as np
import pytest
import torch

openvino = pytest.importorskip("openvino")

from transformers import Nemotron3DiarizationConfig, Nemotron3DiarizationForAudioFrameClassification  # noqa: E402

from skryb.meetings.openvino_diarizer import build_step  # noqa: E402
from skryb.transcription.openvino_graph import Safetensors  # noqa: E402

_ROWS = 48


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    config = Nemotron3DiarizationConfig(
        audio_config={"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                      "num_key_value_heads": 4, "num_mel_bins": 128, "subsampling_factor": 8,
                      "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 1.0}},
        head_config={"audio_hidden_size": 64, "hidden_size": 32, "num_speakers": 8, "subsampling_factor": 8},
    )
    model = Nemotron3DiarizationForAudioFrameClassification(config).eval()
    folder = tmp_path_factory.mktemp("diarizer")
    model.save_pretrained(folder)
    graph = build_step(openvino, Safetensors(folder / "model.safetensors"), config.to_dict(), rows=_ROWS)
    return model, openvino.Core().compile_model(graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})


@pytest.mark.parametrize("rows", [1, 13, 47, 48])
def test_a_padded_step_gives_the_unpadded_steps_speaker_logits_for_its_real_rows(tiny, rows: int) -> None:
    model, compiled = tiny
    step = (np.random.default_rng(rows).standard_normal((rows, 64)) * 0.5).astype(np.float32)
    padded = np.zeros((1, _ROWS, 64), np.float32)
    padded[0, :rows] = step
    padded[0, rows:] = 7.0  # whatever sits past the real rows must not reach them

    got = compiled.create_infer_request().infer({"embeds": padded, "valid": np.array([rows])})["logits"][:rows * 8]
    with torch.no_grad():
        expected = model.classifier(model.model(inputs_embeds=torch.from_numpy(step)[None]).last_hidden_state)[0].numpy()

    scale = np.abs(expected).max()
    assert np.abs(got - expected).max() < 0.05 * scale
    assert np.linalg.norm(got - expected) < 0.05 * np.linalg.norm(expected)


def test_diarizer_uses_smallest_fitting_bucket_and_clears_stale_tail_rows() -> None:
    from skryb.meetings.openvino_diarizer import STEP_BUCKETS, _NPU_DIARIZER_CONFIG, OpenVinoDiarizer

    assert _NPU_DIARIZER_CONFIG["NPU_TURBO"] == "YES"
    assert _NPU_DIARIZER_CONFIG["MODEL_PRIORITY"] == "HIGH"
    assert STEP_BUCKETS == (288, 544)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.data = arr

    class _FakeReq:
        def __init__(self, size: int) -> None:
            self.embeds = _FakeTensor(np.zeros((1, size, 4), np.float32))
            self.valid = _FakeTensor(np.zeros((1,), np.int64))
            self.logits = _FakeTensor(np.ones((size * 8, 2), np.float32))
            self.calls = 0

        def get_tensor(self, name: str) -> _FakeTensor:
            return {"embeds": self.embeds, "valid": self.valid, "logits": self.logits}[name]

        def infer(self) -> None:
            self.calls += 1
            n = int(self.valid.data[0])
            assert not self.embeds.data[0, n:].any(), "stale tail rows must be zeroed"

    diar = OpenVinoDiarizer.__new__(OpenVinoDiarizer)
    diar._requests = {288: _FakeReq(288), 544: _FakeReq(544)}
    diar._last_rows = {288: 0, 544: 0}
    diar._factor = 8

    out_small = diar.forward(np.ones((200, 4), np.float32))
    out_smaller = diar.forward(np.ones((50, 4), np.float32))
    out_large = diar.forward(np.ones((350, 4), np.float32))

    assert out_small.shape == (200 * 8, 2)
    assert out_smaller.shape == (50 * 8, 2)
    assert out_large.shape == (350 * 8, 2)
    assert diar._requests[288].calls == 2
    assert diar._requests[544].calls == 1
