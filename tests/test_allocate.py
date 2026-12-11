"""Tests of the SLSQP budget allocator."""

import numpy as np
import pytest

from mmm_loop import allocate, response, worlds
from mmm_loop.constants import ALLOCATOR, MARKET

REGIME_FIXTURES = ["stationary_regime", "gem_regime", "shock_regime"]


@pytest.mark.parametrize("regime_name", REGIME_FIXTURES)
def test_budget_constraint_and_bounds(
    regime_name: str, request: pytest.FixtureRequest
) -> None:
    regime = request.getfixturevalue(regime_name)
    s, r = allocate.slsqp_allocate(
        regime.world.eta_true, MARKET.budget, multi_start=True, maxiter=200
    )
    assert s.sum() == pytest.approx(MARKET.budget, abs=1e-4)
    assert np.all(s >= ALLOCATOR.s_min_frac * MARKET.budget - 1e-12)
    assert np.all(s <= MARKET.budget + 1e-12)
    assert r > 0


@pytest.mark.parametrize("regime_name", REGIME_FIXTURES)
def test_warm_start_determinism(
    regime_name: str, request: pytest.FixtureRequest
) -> None:
    regime = request.getfixturevalue(regime_name)
    warm = np.full(6, MARKET.budget / 6)
    s1, r1 = allocate.slsqp_allocate(regime.prior.m0, MARKET.budget, warm=warm)
    s2, r2 = allocate.slsqp_allocate(regime.prior.m0, MARKET.budget, warm=warm)
    np.testing.assert_array_equal(s1, s2)
    assert r1 == r2


def test_multi_start_beats_single_start_on_gem_prior(gem_regime: worlds.Regime) -> None:
    # The trap depends on the basin battery: a single warm-started solve may
    # strand an S-channel in the wrong basin.
    warm = np.full(6, MARKET.budget / 6)
    _, r_single = allocate.slsqp_allocate(gem_regime.prior.m0, MARKET.budget, warm=warm)
    _, r_multi = allocate.slsqp_allocate(
        gem_regime.prior.m0, MARKET.budget, multi_start=True, maxiter=200
    )
    assert r_multi >= r_single - 1e-9


@pytest.mark.parametrize("regime_name", REGIME_FIXTURES)
def test_oracle_beats_equal_split(
    regime_name: str, request: pytest.FixtureRequest
) -> None:
    regime = request.getfixturevalue(regime_name)
    w = regime.world
    s_oracle, r_oracle = allocate.oracle_allocation(w)
    r_equal = response.hill(np.full(6, MARKET.budget / 6), w.beta, w.alpha, w.lam).sum()
    assert r_oracle >= r_equal - 1e-9
    assert s_oracle.sum() == pytest.approx(MARKET.budget, abs=1e-4)


def test_oracle_matches_calibration_targets(stationary_regime: worlds.Regime) -> None:
    # The world was built so its oracle sits on the calibration targets.
    s_oracle, _ = allocate.oracle_allocation(stationary_regime.world)
    np.testing.assert_allclose(
        s_oracle, stationary_regime.world.targets, atol=0.01 * MARKET.budget
    )


@pytest.mark.parametrize(
    ("regime_name", "post_shock"),
    [(name, False) for name in REGIME_FIXTURES] + [("shock_regime", True)],
)
def test_oracle_battery_never_worse_than_small_battery(
    regime_name: str, post_shock: bool, request: pytest.FixtureRequest
) -> None:
    reg = request.getfixturevalue(regime_name)
    eta = reg.eta_true_at(reg.t_shock if post_shock else 0)
    _, small = allocate.slsqp_allocate(eta, reg.world.budget, multi_start=True)
    _, full = allocate.slsqp_allocate(
        eta, reg.world.budget, multi_start=True, oracle_battery=True
    )
    assert float(full) >= float(small) - 1e-6


class TestSolveSelection:
    """A failed SLSQP exit must not outrank a successful one on raw objective."""

    @staticmethod
    def _fake_result(fun: float, x: np.ndarray, success: bool):
        from types import SimpleNamespace

        return SimpleNamespace(fun=np.float64(fun), x=x, success=success)

    def test_successful_solve_outranks_lower_failed_one(
        self, stationary_regime: worlds.Regime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        good = self._fake_result(-100.0, np.full(6, MARKET.budget / 6), success=True)
        # Lower objective, but a failed exit violating the budget constraint.
        bad = self._fake_result(-999.0, np.full(6, MARKET.budget), success=False)
        results = iter([bad, good, bad, bad])
        monkeypatch.setattr(allocate, "minimize", lambda *args, **kwargs: next(results))
        s, r = allocate.slsqp_allocate(
            stationary_regime.world.eta_true, MARKET.budget, multi_start=True
        )
        np.testing.assert_array_equal(s, good.x)
        assert r == 100.0

    def test_failed_solves_fall_back_only_when_budget_holds(
        self, stationary_regime: worlds.Regime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feasible = self._fake_result(
            -50.0, np.full(6, MARKET.budget / 6), success=False
        )
        infeasible = self._fake_result(-999.0, np.full(6, MARKET.budget), success=False)
        results = iter([infeasible, feasible, infeasible, infeasible])
        monkeypatch.setattr(allocate, "minimize", lambda *args, **kwargs: next(results))
        s, r = allocate.slsqp_allocate(
            stationary_regime.world.eta_true, MARKET.budget, multi_start=True
        )
        np.testing.assert_array_equal(s, feasible.x)
        assert r == 50.0

    def test_raises_when_nothing_usable(
        self, stationary_regime: worlds.Regime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        infeasible = self._fake_result(-999.0, np.full(6, MARKET.budget), success=False)
        monkeypatch.setattr(allocate, "minimize", lambda *args, **kwargs: infeasible)
        with pytest.raises(RuntimeError, match="SLSQP failed"):
            allocate.slsqp_allocate(
                stationary_regime.world.eta_true, MARKET.budget, multi_start=True
            )
