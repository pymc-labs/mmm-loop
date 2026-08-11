"""Tests of the closed plan/act/observe/refit loop."""

import numpy as np
import pytest

from mmm_loop import worlds
from mmm_loop.constants import BUDGET
from mmm_loop.estimate import RefitSampler
from mmm_loop.explore import spread_design_spend
from mmm_loop.loop import run_loop

RECORD_KEYS = {
    "spend",
    "ci_lambda",
    "revenue",
    "regret",
    "cum_regret",
    "decision_ok",
    "divergences",
    "eps_t",
    "u_t",
    "explored",
    "move",
    "x_log",
    "y_log",
    "s_report",
    "eta_mean",
    "rev_obs",
    "n_feasible",
    "propensity",
    "oracle",
}


def test_record_schema_and_shapes(stationary_regime, stub_sampler_factory) -> None:
    n_waves = 10
    out = run_loop(
        stationary_regime,
        "greedy",
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    assert set(out) == RECORD_KEYS  # fresh runs log the oracle in every regime
    assert np.all(out["oracle"] == out["oracle"][0])  # constant outside shock
    assert out["spend"].shape == (n_waves, 6)
    assert out["ci_lambda"].shape == (n_waves, 6)
    assert out["move"].shape == (n_waves, 2)
    assert out["decision_ok"].dtype == bool
    assert isinstance(out["divergences"], int)
    np.testing.assert_allclose(out["cum_regret"], np.cumsum(out["regret"]))
    np.testing.assert_allclose(out["spend"].sum(axis=1), BUDGET, rtol=1e-4)


def test_refit_seed_plumbing(stationary_regime, stub_sampler_factory) -> None:
    n_waves = 6
    stub = stub_sampler_factory(stationary_regime, n_waves)
    run_loop(
        stationary_regime, "greedy", seed_base=5_000, sampler=stub, n_waves=n_waves
    )
    # Wave-0 prior fit at seed_base, then one refit per wave at seed_base + t + 1.
    assert stub.calls == [(0, 5_000)] + [(t + 1, 5_000 + t + 1) for t in range(n_waves)]


def test_act_stream_only_affects_exploring_policies(
    stationary_regime, stub_sampler_factory
) -> None:
    n_waves = 8
    greedy_a = run_loop(
        stationary_regime,
        "greedy",
        act_seed=65,
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    greedy_b = run_loop(
        stationary_regime,
        "greedy",
        act_seed=999,
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    np.testing.assert_array_equal(greedy_a["spend"], greedy_b["spend"])
    eps_a = run_loop(
        stationary_regime,
        "eps_greedy",
        eps=0.9,
        act_seed=65,
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    eps_b = run_loop(
        stationary_regime,
        "eps_greedy",
        eps=0.9,
        act_seed=999,
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    assert not np.array_equal(eps_a["spend"], eps_b["spend"])


def test_noise_stream_changes_observations(
    stationary_regime, stub_sampler_factory
) -> None:
    n_waves = 6
    a = run_loop(
        stationary_regime,
        "greedy",
        noise_seed=53,
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    b = run_loop(
        stationary_regime,
        "greedy",
        noise_seed=54,
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    assert not np.array_equal(a["y_log"], b["y_log"])
    np.testing.assert_array_equal(a["x_log"], b["x_log"])  # same acted spends


def test_spread_acts_the_design(stationary_regime, stub_sampler_factory) -> None:
    n_waves = 9
    out = run_loop(
        stationary_regime,
        "spread",
        sampler=stub_sampler_factory(stationary_regime, n_waves),
        n_waves=n_waves,
    )
    expected = np.stack([spread_design_spend(t, 6, BUDGET) for t in range(n_waves)])
    np.testing.assert_allclose(out["spend"], expected)
    assert not out["explored"].any()


def test_shock_regime_logs_moving_oracle(stub_sampler_factory) -> None:
    regime = worlds.shock(t_shock=3)
    n_waves = 6
    out = run_loop(
        regime, "greedy", sampler=stub_sampler_factory(regime, n_waves), n_waves=n_waves
    )
    assert "oracle" in out
    oracle = out["oracle"]
    np.testing.assert_allclose(oracle[:3], regime.oracle_pre[1])
    np.testing.assert_allclose(oracle[3:], regime.oracle_post[1])
    assert regime.oracle_post[1] > regime.oracle_pre[1]


def test_sampler_shape_mismatch_raises(stationary_regime, stub_sampler_factory) -> None:
    with pytest.raises(ValueError, match="waves"):
        run_loop(
            stationary_regime,
            "greedy",
            sampler=stub_sampler_factory(stationary_regime, n_waves=5),
            n_waves=6,
        )


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["greedy", "directed", "spread", "thompson"])
def test_tiny_mcmc_loop(gem_regime, policy: str) -> None:
    n_waves = 5
    sampler = RefitSampler(gem_regime, n_waves=n_waves)
    out = run_loop(
        gem_regime,
        policy,
        seed_base=100,
        mcmc_tune=25,
        mcmc_draws=25,
        chains=2,
        n_waves=n_waves,
        sampler=sampler,
    )
    assert out["spend"].shape == (n_waves, 6)
    assert np.all(np.isfinite(out["revenue"]))
    np.testing.assert_allclose(out["cum_regret"], np.cumsum(out["regret"]))
    np.testing.assert_allclose(out["spend"].sum(axis=1), BUDGET, rtol=1e-4)


@pytest.mark.slow
def test_tiny_mcmc_shock_loop() -> None:
    regime = worlds.shock(t_shock=3)
    n_waves = 5
    sampler = RefitSampler(regime, n_waves=n_waves)
    out = run_loop(
        regime,
        "directed",
        seed_base=100,
        mcmc_tune=25,
        mcmc_draws=25,
        chains=2,
        n_waves=n_waves,
        sampler=sampler,
    )
    assert "oracle" in out
    assert out["oracle"][2] < out["oracle"][3]


class TestOffPolicyLogging:
    """The logging hook: plan, model state, realized randomization, outcome."""

    def test_log_shapes_and_outcome(
        self, stationary_regime, stub_sampler_factory
    ) -> None:
        n_waves = 8
        out = run_loop(
            stationary_regime,
            "greedy",
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        assert out["s_report"].shape == (n_waves, 6)
        assert out["eta_mean"].shape == (n_waves, 6, 3)
        assert out["n_feasible"].dtype == int
        np.testing.assert_allclose(out["rev_obs"], out["y_log"].sum(axis=1))
        np.testing.assert_allclose(out["s_report"].sum(axis=1), BUDGET, rtol=1e-4)

    def test_eps_greedy_propensities(
        self, stationary_regime, stub_sampler_factory
    ) -> None:
        n_waves = 12
        eps = 0.9
        out = run_loop(
            stationary_regime,
            "eps_greedy",
            eps=eps,
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        explored = out["explored"]
        assert explored.any() and not explored.all()
        np.testing.assert_allclose(
            out["propensity"][explored], eps / out["n_feasible"][explored]
        )
        np.testing.assert_allclose(out["propensity"][~explored], 1.0 - eps)
        assert np.all(out["n_feasible"][explored] > 0)

    def test_directed_and_deterministic_propensities(
        self, stationary_regime, stub_sampler_factory
    ) -> None:
        n_waves = 10
        directed = run_loop(
            stationary_regime,
            "directed",
            eps=0.8,
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        expected = np.where(directed["explored"], 0.8, 1.0 - 0.8)
        np.testing.assert_allclose(directed["propensity"], expected)
        greedy = run_loop(
            stationary_regime,
            "greedy",
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        np.testing.assert_array_equal(greedy["propensity"], 1.0)
        spread = run_loop(
            stationary_regime,
            "spread",
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        np.testing.assert_array_equal(spread["propensity"], 1.0)
        thompson = run_loop(
            stationary_regime,
            "thompson",
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        assert np.all(np.isnan(thompson["propensity"]))
        # Matched Thompson's pick hinges on a random posterior draw, so the
        # marginal propensity of its realized transfer is below eps_t and not
        # cheaply computable: it must log NaN, never eps_t.
        matched = run_loop(
            stationary_regime,
            "thompson_matched",
            eps=0.8,
            sampler=stub_sampler_factory(stationary_regime, n_waves),
            n_waves=n_waves,
        )
        assert np.all(np.isnan(matched["propensity"]))
