"""Regression pins of the study's frozen configuration."""

import pytest

from mmm_loop import constants


def test_frozen_values() -> None:
    assert constants.BUDGET == 600.0
    assert constants.SIGMA_OBS == 25.0
    assert constants.T_WAVES == 52
    assert constants.L_ADSTOCK == 6
    assert constants.Z94 == 1.8808
    assert constants.MASTER_SEED == 42
    assert constants.NOISE_SEED == 53
    assert constants.ACT_SEED == 65
    assert constants.TRANSFER_STEP_FRACS == (0.10, 0.25)
    assert constants.MULTI_START_WAVES == frozenset({0, 13, 26, 39})
    assert constants.SIGMA_MASKED == 1e6
    assert constants.PRIOR_SD == (0.5, 0.3, 0.5)
    assert constants.SPREAD_HOLD == 4
    assert constants.S_MIN_FRAC == 1e-6
    assert constants.ANNUAL_REVENUE_USD == 50_000_000.0
    assert constants.SWEEP_TUNE == 200
    assert constants.SWEEP_DRAWS == 200
    assert constants.SWEEP_CHAINS == 4
    assert constants.N_SWEEP_SEEDS == 20
    assert constants.GEM_FUNDED_MEAN_FRAC == 0.02
    assert constants.PRIOR_WIDTH_LAMBDA1_RECORDED == 108.21


@pytest.mark.parametrize(("value", "expected"), [("1", True), ("0", False)])
def test_fast_mode_reads_env_at_call_time(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("MMM_LOOP_FAST", value)
    assert constants.fast_mode() is expected


def test_fast_mode_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MMM_LOOP_FAST", raising=False)
    assert constants.fast_mode() is False


def test_loop_settings_both_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMM_LOOP_FAST", "1")
    assert constants.loop_settings() == constants.LoopSettings(
        chains=2, tune=200, draws=200
    )
    monkeypatch.setenv("MMM_LOOP_FAST", "0")
    assert constants.loop_settings() == constants.LoopSettings(
        chains=4, tune=500, draws=500
    )
