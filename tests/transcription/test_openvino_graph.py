"""Reading a checkpoint for the OpenVINO graphs: a big matrix in blocks gives what it gives in one piece."""

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from skryb.transcription.openvino_graph import Safetensors, ShardedSafetensors, _int8_rows


@pytest.fixture(params=[torch.bfloat16, torch.float16, torch.float32])
def table(request, tmp_path: Path) -> tuple[torch.Tensor, Path]:
    """A word table of thousands of rows, ending in a part block, with a row of zeros and one far larger than the rest."""
    values = torch.from_numpy(np.random.default_rng(0).normal(0, 0.05, (2_500, 48))).to(request.param)
    values[1_030] = 0
    values[2_499] *= 100
    path = tmp_path / "model.safetensors"
    save_file({"words": values, "bias": torch.zeros(3, dtype=request.param)}, path)
    return values, path


def test_eight_bit_rows_read_in_blocks_are_the_ones_of_the_whole_matrix(table) -> None:
    values, path = table
    whole = values.float().numpy()
    scale = np.abs(whole).max(axis=1, keepdims=True) / 127
    scale[scale == 0] = 1

    q, scales = _int8_rows(Safetensors(path), "words")

    np.testing.assert_array_equal(scales, scale)
    np.testing.assert_array_equal(q, np.clip(np.round(whole / scale), -127, 127))
    assert q.dtype == np.int8 and not q[1_030].any()


def test_any_run_of_rows_reads_the_same_from_one_file_or_from_shards(table) -> None:
    values, path = table

    for weights in (Safetensors(path), ShardedSafetensors([path])):
        for start, stop in ((0, 1), (1_000, 2_048), (2_048, 9_999)):
            np.testing.assert_array_equal(weights.rows("words", start, stop), values[start:stop].float().numpy())
        np.testing.assert_array_equal(weights["words"], values.float().numpy())
