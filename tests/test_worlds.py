"""Tests of the world, prior, and regime definitions."""

import numpy as np
import pytest

from mmm_loop import response, worlds
from mmm_loop.constants import BUDGET, L_ADSTOCK, PRIOR_SD, T_WAVES


def test_stationary_parameters_pinned(stationary_regime: worlds.Regime) -> None:
    w = stationary_regime.world
    np.testing.assert_array_equal(w.targets, [170.0, 230.0, 0.0, 80.0, 60.0, 60.0])
    np.testing.assert_array_equal(w.alpha, [0.8, 3.0, 1.5, 0.9, 0.7, 2.0])
    np.testing.assert_array_equal(w.lam, [40.0, 160.0, 300.0, 80.0, 120.0, 60.0])
    np.testing.assert_array_equal(w.delta, [0.6, 0.4, 0.5, 0.3, 0.5, 0.2])
    assert w.beta[2] == 180.0  # the dark channel's direct ceiling
    assert w.mu_star == 0.5
    assert w.budget == BUDGET
    assert w.channels == ["ch1", "ch2", "ch3", "ch4", "ch5", "ch6"]


@pytest.mark.parametrize("regime_name", ["gem_regime", "shock_regime"])
def test_gem_world_parameters_pinned(
    regime_name: str, request: pytest.FixtureRequest
) -> None:
    regime = request.getfixturevalue(regime_name)
    w = regime.world
    np.testing.assert_array_equal(w.targets, [140.0, 180.0, 150.0, 50.0, 40.0, 40.0])
    np.testing.assert_array_equal(w.alpha, [0.8, 3.0, 0.7, 0.9, 0.7, 2.0])
    np.testing.assert_array_equal(w.lam, [40.0, 160.0, 50.0, 80.0, 120.0, 60.0])
    np.testing.assert_array_equal(w.delta, [0.6, 0.4, 0.5, 0.3, 0.5, 0.2])
    assert regime.gem_channel == 2


@pytest.mark.parametrize("regime_name", ["stationary_regime", "gem_regime"])
def test_build_world_kkt_calibration(
    regime_name: str, request: pytest.FixtureRequest
) -> None:
    w = request.getfixturevalue(regime_name).world
    funded = w.targets > 0
    h = response.hill(w.targets[funded], 1.0, w.alpha[funded], w.lam[funded])
    expected = w.mu_star * w.targets[funded] / (w.alpha[funded] * h * (1.0 - h))
    np.testing.assert_allclose(w.beta[funded], expected, rtol=1e-9)


def test_eta_true_consistency(gem_regime: worlds.Regime) -> None:
    w = gem_regime.world
    eta = w.eta_true
    assert eta.shape == (6, 3)
    np.testing.assert_allclose(np.exp(eta[:, 0]), w.beta)
    np.testing.assert_allclose(np.exp(eta[:, 1]), w.alpha)
    np.testing.assert_allclose(np.exp(eta[:, 2]), w.lam)


def test_gem_trap_calibration(gem_regime: worlds.Regime) -> None:
    gem_ch = gem_regime.gem_channel
    assert gem_regime.oracle_pre[0][gem_ch] > 0.15 * BUDGET
    assert gem_regime.s_prior_mean[gem_ch] < 0.05 * BUDGET


def test_shock_trap_calibration(shock_regime: worlds.Regime) -> None:
    gem_ch = shock_regime.gem_channel
    assert shock_regime.oracle_post[0][gem_ch] > 0.15 * BUDGET
    assert shock_regime.s_prior_mean[gem_ch] < 0.05 * BUDGET


def test_shock_epoch_switch(shock_regime: worlds.Regime) -> None:
    gem_ch = shock_regime.gem_channel
    base = shock_regime.world.beta[gem_ch]
    assert shock_regime.beta_at(25)[gem_ch] == pytest.approx(0.45 * base)
    assert shock_regime.beta_at(26)[gem_ch] == pytest.approx(1.7 * base)
    other = np.delete(np.arange(6), gem_ch)
    np.testing.assert_array_equal(
        shock_regime.beta_at(25)[other], shock_regime.world.beta[other]
    )
    assert shock_regime.oracle_at(25)[1] == shock_regime.oracle_pre[1]
    assert shock_regime.oracle_at(26)[1] == shock_regime.oracle_post[1]


def test_stationary_beta_constant(stationary_regime: worlds.Regime) -> None:
    np.testing.assert_array_equal(
        stationary_regime.beta_at(0), stationary_regime.beta_at(51)
    )
    assert stationary_regime.oracle_at(30) == stationary_regime.oracle_pre


def test_burn_in_policies(
    stationary_regime: worlds.Regime,
    gem_regime: worlds.Regime,
    shock_regime: worlds.Regime,
) -> None:
    fair = stationary_regime.burn_in
    assert fair.shape == (L_ADSTOCK + 1, 6)
    np.testing.assert_allclose(fair, BUDGET / 6)
    for regime in (gem_regime, shock_regime):
        parked = regime.burn_in
        assert parked.shape == (L_ADSTOCK + 1, 6)
        np.testing.assert_allclose(
            parked, np.tile(regime.s_prior_mean, (L_ADSTOCK + 1, 1))
        )


def test_imperfect_prior_offsets(stationary_regime: worlds.Regime) -> None:
    w = stationary_regime.world
    m0 = stationary_regime.prior.m0
    np.testing.assert_allclose(m0[:, 0], w.eta_true[:, 0] + np.log(0.7))
    np.testing.assert_allclose(m0[:, 1], 0.7 * w.eta_true[:, 1])
    np.testing.assert_allclose(m0[:, 2], w.eta_true[:, 2] + np.log(1.3))
    np.testing.assert_allclose(stationary_regime.prior.sd, np.tile(PRIOR_SD, (6, 1)))


@pytest.mark.parametrize("regime_name", ["gem_regime", "shock_regime"])
def test_misspecified_prior_gem_row(
    regime_name: str, request: pytest.FixtureRequest
) -> None:
    regime = request.getfixturevalue(regime_name)
    m0, sd = regime.prior.m0, regime.prior.sd
    gem_ch = regime.gem_channel
    np.testing.assert_allclose(m0[gem_ch], [np.log(120.0), np.log(1.0), np.log(2000.0)])
    np.testing.assert_allclose(sd[gem_ch], [1.5, 0.4, 1.8])
    other = np.delete(np.arange(6), gem_ch)
    np.testing.assert_allclose(sd[other], np.tile(PRIOR_SD, (5, 1)))
    w = regime.world
    np.testing.assert_allclose(m0[other, 0], w.eta_true[other, 0] + np.log(0.7))
    np.testing.assert_allclose(m0[other, 1], 0.7 * w.eta_true[other, 1])
    np.testing.assert_allclose(m0[other, 2], w.eta_true[other, 2] + np.log(1.3))


def test_arrays_are_read_only(gem_regime: worlds.Regime) -> None:
    with pytest.raises(ValueError, match="read-only"):
        gem_regime.world.beta[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        gem_regime.prior.m0[0, 0] = 1.0


def test_annual_oracle_units(
    stationary_regime: worlds.Regime,
    gem_regime: worlds.Regime,
    shock_regime: worlds.Regime,
) -> None:
    # The fleet report's recorded dollar anchors, one per world.
    assert stationary_regime.annual_oracle_units == pytest.approx(40803.1, abs=0.5)
    assert gem_regime.annual_oracle_units == pytest.approx(43880.3, abs=0.5)
    assert shock_regime.annual_oracle_units == pytest.approx(45848.0, abs=0.5)
    assert shock_regime.annual_oracle_units == pytest.approx(
        26 * shock_regime.oracle_pre[1] + (T_WAVES - 26) * shock_regime.oracle_post[1]
    )


def test_calibration_report_keys(
    gem_regime: worlds.Regime, shock_regime: worlds.Regime
) -> None:
    report = worlds.calibration_report(gem_regime)
    assert report["oracle_gem_spend"] > report["gem_funded_threshold"]
    assert report["prior_mean_gem_spend"] < report["gem_parked_threshold"]
    assert report["true_gem_beta"] > report["believed_gem_beta"]
    shock_report = worlds.calibration_report(shock_regime)
    assert "oracle_wave_revenue_post" in shock_report
    assert (
        shock_report["oracle_wave_revenue_post"] > shock_report["oracle_wave_revenue"]
    )
