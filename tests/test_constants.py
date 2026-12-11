"""Regression pins of the study's frozen configuration."""

import pytest

from mmm_loop import constants
from mmm_loop.constants import SamplerSettings


def test_frozen_values() -> None:
    assert constants.MARKET.budget == 600.0
    assert constants.MARKET.sigma_obs == 25.0
    assert constants.MARKET.t_waves == 52
    assert constants.MARKET.l_adstock == 6
    assert constants.MARKET.annual_revenue_usd == 50_000_000.0
    assert constants.REFIT.z94 == 1.8808
    assert constants.REFIT.sigma_masked == 1e6
    assert constants.REFIT.prior_sd == (0.5, 0.3, 0.5)
    assert constants.SEEDS.master == 42
    assert constants.SEEDS.noise == 53
    assert constants.SEEDS.act == 65
    assert constants.EXPLORATION.transfer_step_fracs == (0.10, 0.25)
    assert constants.EXPLORATION.spread_hold == 4
    assert constants.EXPLORATION.ucb_kappa == 1.5
    assert constants.EXPLORATION.anneal_eps_max == 0.14
    assert constants.EXPLORATION.anneal_eps_floor == 0.02
    assert constants.EXPLORATION.anneal_step_u == 0.25
    assert constants.ALLOCATOR.multi_start_waves == frozenset({0, 13, 26, 39})
    assert constants.ALLOCATOR.s_min_frac == 1e-6
    assert constants.FLEET.sampler == SamplerSettings(chains=4, tune=200, draws=200)
    assert constants.FLEET.n_seeds == 20
    assert constants.FLEET.gem_funded_mean_frac == 0.02
    assert constants.FLEET.prior_width_lambda1_recorded == 108.21


def test_frozen_world_specs() -> None:
    assert constants.STATIONARY_WORLD == constants.WorldSpec(
        targets=(170.0, 230.0, 0.0, 80.0, 60.0, 60.0),
        alphas=(0.8, 3.0, 1.5, 0.9, 0.7, 2.0),
        lambdas=(40.0, 160.0, 300.0, 80.0, 120.0, 60.0),
        deltas=(0.6, 0.4, 0.5, 0.3, 0.5, 0.2),
        betas_direct=(0.0, 0.0, 180.0, 0.0, 0.0, 0.0),
        mu_star=0.5,
    )
    assert constants.GEM_WORLD == constants.WorldSpec(
        targets=(140.0, 180.0, 150.0, 50.0, 40.0, 40.0),
        alphas=(0.8, 3.0, 0.7, 0.9, 0.7, 2.0),
        lambdas=(40.0, 160.0, 50.0, 80.0, 120.0, 60.0),
        deltas=(0.6, 0.4, 0.5, 0.3, 0.5, 0.2),
        betas_direct=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        mu_star=0.5,
    )


def test_frozen_component_values() -> None:
    assert constants.IMPERFECT_PRIOR == constants.ImperfectPrior(
        beta_mult=0.7, lam_mult=1.3, log_alpha_shrink=0.7
    )
    assert constants.GEM == constants.Gem(
        channel=2,
        prior_sd=(1.5, 0.4, 1.8),
        believed_beta=120.0,
        believed_alpha=1.0,
        believed_lam=2000.0,
        funded_threshold_frac=0.15,
        parked_threshold_frac=0.05,
    )
    assert constants.SHOCK == constants.Shock(t_shock=26, pre_mult=0.45, post_mult=1.7)
    assert constants.BAU == constants.Bau(
        t_bau=104,
        intercept_true=400.0,
        y_sigma_true=60.0,
        season_amplitude=80.0,
        h_opt=8,
    )
    assert constants.MOVE_SIZE == constants.MoveSize(
        history_weeks=13,
        seed=20260730,
        sampler=SamplerSettings(chains=4, tune=500, draws=500),
    )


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
    assert constants.loop_settings() == SamplerSettings(chains=2, tune=200, draws=200)
    monkeypatch.setenv("MMM_LOOP_FAST", "0")
    assert constants.loop_settings() == SamplerSettings(chains=4, tune=500, draws=500)
