"""Tests of the business-as-usual generator and summary helpers."""

import numpy as np
import pytest

from mmm_loop import bau
from mmm_loop.constants import BAU


def test_bau_rng_is_deterministic() -> None:
    a, b = bau.bau_rng(), bau.bau_rng()
    assert a.integers(2**32) == b.integers(2**32)


def test_bau_summary_rounding() -> None:
    capture = {
        "oracle_capture_pct": 94.123,
        "missing_pct": 5.877,
        "missing_usd": 2_938_500.0,
        "mad_vs_oracle": 23.456,
        "alloc_weekly": [100.0] * 6,
    }
    rel_widths = np.array([0.5, 0.1, 2.0, 0.4, 1.9, 0.6])
    payload = bau.bau_summary(capture, rel_widths)
    assert payload["oracle_capture_pct"] == 94.1
    assert payload["missing_pct"] == 5.9
    assert payload["missing_usd_M"] == 2.9
    assert payload["width_ratio_worst_best"] == 20.0
    assert payload["lambda_rel_width"] == [0.5, 0.1, 2.0, 0.4, 1.9, 0.6]


@pytest.mark.slow
def test_generate_bau_data_shapes_and_reproducibility(stationary_regime) -> None:
    x1, y1 = bau.generate_bau_data(stationary_regime, bau.bau_rng())
    assert len(x1) == BAU.t_bau
    assert list(x1.columns) == ["date", *stationary_regime.world.channels]
    assert len(y1) == BAU.t_bau
    assert np.all(x1[stationary_regime.world.channels].to_numpy() > 0)
    x2, y2 = bau.generate_bau_data(stationary_regime, bau.bau_rng())
    np.testing.assert_array_equal(
        x1[stationary_regime.world.channels].to_numpy(),
        x2[stationary_regime.world.channels].to_numpy(),
    )
    np.testing.assert_array_equal(y1.to_numpy(), y2.to_numpy())
