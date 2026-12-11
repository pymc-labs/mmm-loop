"""Tests of the world, prior, and regime definitions."""

import numpy as np
import pytest
from scipy.optimize import minimize

from mmm_loop import response, worlds
from mmm_loop.constants import MARKET, REFIT
from mmm_loop.response import hill


def test_stationary_parameters_pinned(stationary_regime: worlds.Regime) -> None:
    w = stationary_regime.world
    np.testing.assert_array_equal(w.targets, [170.0, 230.0, 0.0, 80.0, 60.0, 60.0])
    np.testing.assert_array_equal(w.alpha, [0.8, 3.0, 1.5, 0.9, 0.7, 2.0])
    np.testing.assert_array_equal(w.lam, [40.0, 160.0, 300.0, 80.0, 120.0, 60.0])
    np.testing.assert_array_equal(w.delta, [0.6, 0.4, 0.5, 0.3, 0.5, 0.2])
    assert w.beta[2] == 180.0  # the dark channel's direct ceiling
    assert w.mu_star == 0.5
    assert w.budget == MARKET.budget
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
    assert gem_regime.oracle_pre[0][gem_ch] > 0.15 * MARKET.budget
    assert gem_regime.s_prior_mean[gem_ch] < 0.05 * MARKET.budget


def test_shock_trap_calibration(shock_regime: worlds.Regime) -> None:
    gem_ch = shock_regime.gem_channel
    assert shock_regime.oracle_post[0][gem_ch] > 0.15 * MARKET.budget
    assert shock_regime.s_prior_mean[gem_ch] < 0.05 * MARKET.budget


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
    assert fair.shape == (MARKET.l_adstock + 1, 6)
    np.testing.assert_allclose(fair, MARKET.budget / 6)
    for regime in (gem_regime, shock_regime):
        parked = regime.burn_in
        assert parked.shape == (MARKET.l_adstock + 1, 6)
        np.testing.assert_allclose(
            parked, np.tile(regime.s_prior_mean, (MARKET.l_adstock + 1, 1))
        )


def test_imperfect_prior_offsets(stationary_regime: worlds.Regime) -> None:
    w = stationary_regime.world
    m0 = stationary_regime.prior.m0
    np.testing.assert_allclose(m0[:, 0], w.eta_true[:, 0] + np.log(0.7))
    np.testing.assert_allclose(m0[:, 1], 0.7 * w.eta_true[:, 1])
    np.testing.assert_allclose(m0[:, 2], w.eta_true[:, 2] + np.log(1.3))
    np.testing.assert_allclose(
        stationary_regime.prior.sd, np.tile(REFIT.prior_sd, (6, 1))
    )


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
    np.testing.assert_allclose(sd[other], np.tile(REFIT.prior_sd, (5, 1)))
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
        26 * shock_regime.oracle_pre[1]
        + (MARKET.t_waves - 26) * shock_regime.oracle_post[1]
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


# Certified global-optimum revenues of the four truths (per-week units), from
# the S-channel grid decomposition and dual bound replicated by the slow tier
# below. The regime oracles must reproduce them; a battery regression that
# reintroduces a local optimum (the pre-fix gem oracle earned 839.14) fails
# here immediately.
ORACLE_CERTIFIED = {
    "stationary": 784.674,
    "gem": 843.851,
    "shock_pre": 663.856,
    "shock_post": 1099.529,
}


def _truths() -> dict[str, tuple[worlds.Regime, np.ndarray, float]]:
    stat, gem, shock = worlds.stationary(), worlds.gem(), worlds.shock()
    assert shock.t_shock is not None
    return {
        "stationary": (stat, stat.eta_true_at(0), stat.oracle_pre[1]),
        "gem": (gem, gem.eta_true_at(0), gem.oracle_pre[1]),
        "shock_pre": (shock, shock.eta_true_at(0), shock.oracle_pre[1]),
        "shock_post": (shock, shock.eta_true_at(shock.t_shock), shock.oracle_post[1]),
    }


class TestOracleValidity:
    def test_oracles_match_certified_values(self) -> None:
        for name, (_, _, rev) in _truths().items():
            assert rev == pytest.approx(ORACLE_CERTIFIED[name], abs=5e-3), name

    def test_no_profitable_single_channel_defund(self) -> None:
        # Necessary global condition: defunding any one funded channel and
        # re-optimizing the rest must not beat the oracle. The pre-fix gem
        # oracle failed exactly this (defunding its last S-channel gained
        # 4.7 units per week); the corrected battery brackets that basin.
        for name, (reg, eta, rev) in _truths().items():
            key = "oracle_post" if name == "shock_post" else "oracle_pre"
            s_star = getattr(reg, key)[0]
            beta, alpha, lam = np.exp(eta.T)
            budget = reg.world.budget
            for c in np.flatnonzero(s_star > 1.0):
                defunded = self._best_without(beta, alpha, lam, budget, int(c))
                assert defunded <= float(rev) + 1e-4, (name, int(c))

    @staticmethod
    def _best_without(beta, alpha, lam, budget: float, dropped: int) -> float:
        keep = np.array([i for i in range(len(beta)) if i != dropped])
        b, a, la_ = beta[keep], alpha[keep], lam[keep]
        s_curve = a > 1.0
        starts = [np.full(len(keep), budget / len(keep))]
        if s_curve.any():
            # bracket every defund-subset basin of the remaining S-channels
            s_pos = np.flatnonzero(s_curve)
            concave_share = np.where(~s_curve, 1.0 / max(1, (~s_curve).sum()), 0.0)
            for bits in range(2 ** len(s_pos)):
                defund = np.zeros(len(keep), dtype=bool)
                defund[s_pos] = [bool(bits >> i & 1) for i in range(len(s_pos))]
                start = np.where(s_curve & ~defund, 1.2 * la_, 0.0)
                rest = budget - start.sum()
                if rest <= 0:
                    continue
                starts.append(start + rest * concave_share)
        best = -np.inf
        for x0 in starts:
            x0 = x0 * (budget / x0.sum())
            res = minimize(
                lambda s: -hill(np.clip(s, 1e-12, None), b, a, la_).sum(),
                x0,
                method="SLSQP",
                bounds=[(0.0, budget)] * len(keep),
                constraints=[{"type": "eq", "fun": lambda s: s.sum() - budget}],
                options={"maxiter": 300, "ftol": 1e-11},
            )
            if res.success:
                best = max(best, float(-res.fun))
        return best


def test_prior_width_is_the_lognormal_closed_form() -> None:
    regime = worlds.stationary()
    m = float(regime.prior.m0[0, 2])
    s = float(regime.prior.sd[0, 2])
    expected = 2.0 * np.exp(m) * np.sinh(REFIT.z94 * s)
    assert regime.prior_width_lambda1 == pytest.approx(expected, rel=1e-12)
    assert regime.prior_width_lambda1 == pytest.approx(112.87, abs=0.01)


# ---------------------------------------------------------------------------
# Slow tier: oracle certification
# ---------------------------------------------------------------------------
def _dual_bound(beta, alpha, lam, budget: float) -> float:
    """Lagrangian dual bound: a rigorous upper bound on the oracle revenue."""

    s_grid = np.linspace(0.0, budget, 4001)
    resp = hill(
        np.clip(s_grid, 1e-12, None)[:, None],
        beta[None, :],
        alpha[None, :],
        lam[None, :],
    )  # (grid, channels)

    def g(mu: float) -> float:
        return float(np.max(resp - mu * s_grid[:, None], axis=0).sum() + mu * budget)

    mus = np.linspace(1e-4, 1.5, 600)
    return min(g(mu) for mu in mus)


def _grid_certified(beta, alpha, lam, budget: float, n: int = 61) -> float:
    """Global optimum by exhaustive grid over the S-channels (the only
    nonconvex coordinates) with the concave remainder solved exactly."""
    s_idx = np.flatnonzero(alpha > 1.0)
    c_idx = np.flatnonzero(alpha <= 1.0)
    assert len(s_idx) == 2, "helper written for the two-S-channel worlds"

    def concave_best(rem: float) -> float:
        if rem <= 0:
            return 0.0
        b, a, la_ = beta[c_idx], alpha[c_idx], lam[c_idx]
        res = minimize(
            lambda s: -hill(np.clip(s, 1e-12, None), b, a, la_).sum(),
            np.full(len(c_idx), rem / len(c_idx)),
            method="SLSQP",
            bounds=[(0.0, rem)] * len(c_idx),
            constraints=[{"type": "eq", "fun": lambda s: s.sum() - rem}],
            options={"maxiter": 300, "ftol": 1e-11},
        )
        return float(-res.fun)

    def value(s1: float, s2: float) -> float:
        s_pair = np.array([s1, s2])
        r_s = hill(
            np.clip(s_pair, 1e-12, None), beta[s_idx], alpha[s_idx], lam[s_idx]
        ).sum()
        return float(r_s) + concave_best(budget - s1 - s2)

    grid = np.linspace(0.0, budget, n)
    best, best_pt = -np.inf, (0.0, 0.0)
    for s1 in grid:
        for s2 in grid:
            if s1 + s2 > budget:
                continue
            v = value(s1, s2)
            if v > best:
                best, best_pt = v, (s1, s2)
    span = budget / (n - 1)
    for s1 in np.linspace(max(0, best_pt[0] - span), best_pt[0] + span, 21):
        for s2 in np.linspace(max(0, best_pt[1] - span), best_pt[1] + span, 21):
            if s1 + s2 > budget:
                continue
            best = max(best, value(s1, s2))
    return best


@pytest.mark.slow
class TestOracleCertification:
    def test_stationary_certified_by_dual_bound(self) -> None:
        # The stationary problem has a numerically tight duality gap, so the
        # dual bound alone certifies its oracle.
        reg = worlds.stationary()
        beta, alpha, lam = np.exp(reg.eta_true_at(0).T)
        bound = _dual_bound(beta, alpha, lam, reg.world.budget)
        assert reg.oracle_pre[1] >= bound - 0.05

    @pytest.mark.parametrize("case", ["gem", "shock_pre", "shock_post"])
    def test_nonconvex_truths_certified_by_grid(self, case: str) -> None:
        truths = _truths()
        reg, eta, rev = truths[case]
        beta, alpha, lam = np.exp(eta.T)
        certified = _grid_certified(beta, alpha, lam, reg.world.budget)
        # The oracle must attain the exhaustive-grid optimum (small tolerance
        # for the grid's resolution and the allocator's s_min floor).
        assert rev == pytest.approx(certified, abs=0.05)
