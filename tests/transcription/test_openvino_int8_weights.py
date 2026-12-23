"""Weights as int8 with one scale per output row."""

import numpy as np

from skryb.transcription.openvino_int8_weights import int8_rows


def test_int8_rows_are_within_half_a_step_of_the_weights_for_any_rank() -> None:
    rng = np.random.default_rng(3)
    for shape in [(300, 70), (96, 16, 3), (8, 4, 3, 3)]:
        weight = rng.standard_normal(shape).astype(np.float32) * 3

        q, scale = int8_rows(weight)

        assert q.dtype == np.int8 and q.shape == shape
        assert scale.shape == (shape[0],) + (1,) * (len(shape) - 1)
        assert np.all(np.abs(q.astype(np.float32) * scale - weight) <= scale / 2 + 1e-6)


def test_an_all_zero_row_stays_zero_instead_of_dividing_by_zero() -> None:
    weight = np.zeros((3, 8), np.float32)
    weight[1] = 0.5

    q, scale = int8_rows(weight)

    assert np.isfinite(scale).all()
    assert not q[0].any() and not q[2].any()
