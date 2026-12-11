"""Tests of the eight budget policies and their rng consumption contract."""

import numpy as np
import pytest

from mmm_loop import explore
from mmm_loop.constants import EXPLORATION, MARKET

ENGINE_POLICIES = [
    "greedy",
    "eps_greedy",
    "directed",
    "thompson",
    "ucb_matched",
    "directed_anneal",
    "thompson_matched",
]

STEPS = [frac * MARKET.budget for frac in EXPLORATION.transfer_step_fracs]
PAIRS = explore.transfer_menu(6)
FAIR_SHARE = np.full(6, MARKET.budget / 6)


def _apply(policy, eps, rng, *, eta_draws, s_report=None, t=0):
    return explore.apply_policy(
        policy,
        eps,
        t,
        MARKET.t_waves,
        FAIR_SHARE if s_report is None else s_report,
        eta_draws,
        rng,
        budget=MARKET.budget,
        pairs=PAIRS,
        steps=STEPS,
        sigma_obs=MARKET.sigma_obs,
    )


def test_policy_order_pinned() -> None:
    # The sweep seed of each policy is derived from its index here; reordering
    # silently changes every fleet artifact.
    assert explore.POLICY_ORDER == (
        "greedy",
        "spread",
        "eps-greedy 0.10",
        "directed 0.10",
        "thompson",
        "ucb",
        "annealed directed",
        "thompson matched",
    )
    assert tuple(explore.POLICY_MENU) == explore.POLICY_ORDER
    assert explore.POLICY_MENU == {
        "greedy": ("greedy", 0.0),
        "spread": ("spread", 0.0),
        "eps-greedy 0.10": ("eps_greedy", 0.10),
        "directed 0.10": ("directed", 0.10),
        "thompson": ("thompson", 0.0),
        "ucb": ("ucb_matched", 0.10),
        "annealed directed": ("directed_anneal", 0.10),
        "thompson matched": ("thompson_matched", 0.10),
    }
    assert EXPLORATION.ucb_kappa == 1.5
    assert EXPLORATION.anneal_eps_max == 0.14
    assert EXPLORATION.anneal_eps_floor == 0.02


@pytest.mark.parametrize("policy", ENGINE_POLICIES)
def test_record_schema_budget_and_bounds(
    policy: str, eta_draws_synthetic: np.ndarray
) -> None:
    rng = np.random.default_rng(0)
    s_act, record = _apply(policy, 1.0, rng, eta_draws=eta_draws_synthetic)
    assert set(record) == {"eps_t", "explored", "move", "u_t", "n_feasible"}
    assert isinstance(record["explored"], bool)
    assert isinstance(record["move"], tuple) and len(record["move"]) == 2
    assert s_act.sum() == pytest.approx(MARKET.budget, abs=1e-4)
    assert np.all(s_act >= -1e-9)
    assert np.all(s_act <= MARKET.budget + 1e-9)
    if record["explored"]:
        assert record["u_t"] in tuple(EXPLORATION.transfer_step_fracs)
        assert record["move"] != (-1, -1)
    else:
        assert record["u_t"] == 0.0
        assert record["move"] == (-1, -1)


def test_spread_rejected_by_engine(eta_draws_synthetic: np.ndarray) -> None:
    with pytest.raises(ValueError, match="spread"):
        _apply("spread", 0.0, np.random.default_rng(0), eta_draws=eta_draws_synthetic)


class TestRngConsumptionContract:
    """Each policy must consume rng_act exactly as the committed artifacts did."""

    @staticmethod
    def _assert_stream_position(
        rng: np.random.Generator, twin: np.random.Generator
    ) -> None:
        assert rng.random() == twin.random()

    def test_greedy_consumes_nothing(self, eta_draws_synthetic: np.ndarray) -> None:
        rng, twin = np.random.default_rng(11), np.random.default_rng(11)
        _apply("greedy", 0.0, rng, eta_draws=eta_draws_synthetic)
        self._assert_stream_position(rng, twin)

    def test_thompson_one_integers_no_gate(
        self, eta_draws_synthetic: np.ndarray
    ) -> None:
        rng, twin = np.random.default_rng(11), np.random.default_rng(11)
        _apply("thompson", 0.0, rng, eta_draws=eta_draws_synthetic)
        twin.integers(eta_draws_synthetic.shape[0])
        self._assert_stream_position(rng, twin)

    @pytest.mark.parametrize("policy", ["directed", "directed_anneal", "ucb_matched"])
    @pytest.mark.parametrize("seed", [11, 12, 13, 14])
    def test_directed_family_one_gate_only(
        self, policy: str, seed: int, eta_draws_synthetic: np.ndarray
    ) -> None:
        # One random() gate, and NOTHING else, whether or not the gate passes
        # (the candidate argmax is deterministic).
        rng, twin = np.random.default_rng(seed), np.random.default_rng(seed)
        _apply(policy, 0.5, rng, eta_draws=eta_draws_synthetic)
        twin.random()
        self._assert_stream_position(rng, twin)

    def test_eps_greedy_gate_plus_menu_pick(
        self, eta_draws_synthetic: np.ndarray
    ) -> None:
        rng, twin = np.random.default_rng(11), np.random.default_rng(11)
        _apply(
            "eps_greedy", 1.0, rng, eta_draws=eta_draws_synthetic
        )  # gate always passes
        gate = twin.random()
        assert gate < 1.0
        feasible = explore._feasible_transfers(FAIR_SHARE, PAIRS, STEPS, MARKET.budget)
        twin.integers(len(feasible))
        self._assert_stream_position(rng, twin)

    def test_eps_greedy_failed_gate_consumes_gate_only(
        self, eta_draws_synthetic: np.ndarray
    ) -> None:
        rng, twin = np.random.default_rng(11), np.random.default_rng(11)
        _apply(
            "eps_greedy", 0.0, rng, eta_draws=eta_draws_synthetic
        )  # gate never passes
        twin.random()
        self._assert_stream_position(rng, twin)

    def test_thompson_matched_gate_plus_draw_pick(
        self, eta_draws_synthetic: np.ndarray
    ) -> None:
        # The conditional extra draw indexes the POSTERIOR DRAWS, not the menu.
        rng, twin = np.random.default_rng(11), np.random.default_rng(11)
        _apply("thompson_matched", 1.0, rng, eta_draws=eta_draws_synthetic)
        twin.random()
        twin.integers(eta_draws_synthetic.shape[0])
        self._assert_stream_position(rng, twin)

    @pytest.mark.parametrize("policy", ["eps_greedy", "thompson_matched"])
    def test_empty_menu_early_return_after_gate(
        self, policy: str, eta_draws_synthetic: np.ndarray
    ) -> None:
        # All transfers infeasible (every channel below the smallest step): the
        # gate is consumed, the conditional pick draw is NOT.
        s_report = np.full(6, 30.0)
        rng, twin = np.random.default_rng(11), np.random.default_rng(11)
        s_act, record = _apply(
            policy, 1.0, rng, s_report=s_report, eta_draws=eta_draws_synthetic
        )
        twin.random()
        self._assert_stream_position(rng, twin)
        assert not record["explored"]
        np.testing.assert_array_equal(s_act, s_report)


def test_anneal_schedule() -> None:
    assert explore.anneal_eps(0, MARKET.t_waves) == pytest.approx(0.14)
    assert explore.anneal_eps(MARKET.t_waves - 1, MARKET.t_waves) == pytest.approx(0.02)
    schedule = [explore.anneal_eps(t, MARKET.t_waves) for t in range(MARKET.t_waves)]
    assert all(a >= b for a, b in zip(schedule, schedule[1:]))
    assert min(schedule) >= EXPLORATION.anneal_eps_floor
    # The schedule spans n_waves, so a short test run anneals faster.
    assert explore.anneal_eps(2, 5) < explore.anneal_eps(2, MARKET.t_waves)


def test_directed_aims_at_uncertainty(stationary_regime) -> None:
    # Give one channel (ch4) a huge ceiling variance: the information gain of
    # any transfer INTO it dominates, so directed must pick a move to ch4.
    rng_build = np.random.default_rng(5)
    eta_true = stationary_regime.world.eta_true
    eta_draws = eta_true[None, :, :] + 0.01 * rng_build.standard_normal((300, 6, 3))
    eta_draws[:, 3, 0] = eta_true[3, 0] + 2.0 * rng_build.standard_normal(300)
    s_act, record = _apply(
        "directed", 1.0, np.random.default_rng(21), eta_draws=eta_draws
    )
    assert record["explored"]
    assert record["move"][1] == 3
    assert s_act[3] > FAIR_SHARE[3]


def test_directed_scores_match_formula(eta_draws_synthetic: np.ndarray) -> None:
    # Pin the directed information score numerically (not just directionally):
    # sum_c log1p(Var_draws[r_c(candidate)] / sigma^2), argmax over the menu.
    s_act, record = _apply(
        "directed", 1.0, np.random.default_rng(31), eta_draws=eta_draws_synthetic
    )
    assert record["explored"]
    feasible = explore._feasible_transfers(FAIR_SHARE, PAIRS, STEPS, MARKET.budget)
    cand = explore._candidate_grid(FAIR_SHARE, feasible)
    from mmm_loop.response import hill

    r_cand = hill(
        np.clip(cand, 1e-3, None)[:, None, :],
        np.exp(eta_draws_synthetic[None, :, :, 0]),
        np.exp(eta_draws_synthetic[None, :, :, 1]),
        np.exp(eta_draws_synthetic[None, :, :, 2]),
    )
    gain = np.log1p(r_cand.var(axis=1) / MARKET.sigma_obs**2).sum(axis=1)
    expected = feasible[int(np.argmax(gain))]
    assert record["move"] == (expected[0], expected[1])


def test_ucb_scores_match_formula(eta_draws_synthetic: np.ndarray) -> None:
    s_act, record = _apply(
        "ucb_matched", 1.0, np.random.default_rng(31), eta_draws=eta_draws_synthetic
    )
    assert record["explored"]
    feasible = explore._feasible_transfers(FAIR_SHARE, PAIRS, STEPS, MARKET.budget)
    cand = explore._candidate_grid(FAIR_SHARE, feasible)
    from mmm_loop.response import hill

    r_cand = hill(
        np.clip(cand, 1e-3, None)[:, None, :],
        np.exp(eta_draws_synthetic[None, :, :, 0]),
        np.exp(eta_draws_synthetic[None, :, :, 1]),
        np.exp(eta_draws_synthetic[None, :, :, 2]),
    )
    score = (r_cand.mean(axis=1) + EXPLORATION.ucb_kappa * r_cand.std(axis=1)).sum(
        axis=1
    )
    expected = feasible[int(np.argmax(score))]
    assert record["move"] == (expected[0], expected[1])


def test_transfer_menu() -> None:
    pairs = explore.transfer_menu(6)
    assert len(pairs) == 30
    assert all(i != j for i, j in pairs)
    assert explore.transfer_menu(2) == [(0, 1), (1, 0)]


def test_feasible_transfers_boundaries() -> None:
    # Nothing feasible when every donor is below the smallest step.
    assert (
        explore._feasible_transfers(np.full(6, 30.0), PAIRS, STEPS, MARKET.budget) == []
    )
    # From fair share every pair supports the small step, only some the large.
    feasible = explore._feasible_transfers(FAIR_SHARE, PAIRS, STEPS, MARKET.budget)
    assert {(i, j) for i, j, _ in feasible} == set(PAIRS)
    small = [f for f in feasible if f[2] == STEPS[0]]
    assert len(small) == len(PAIRS)


def test_spread_design_rotation() -> None:
    s0 = explore.spread_design_spend(0, 6, MARKET.budget)
    assert s0.sum() == pytest.approx(MARKET.budget)
    for t in range(1, EXPLORATION.spread_hold):
        np.testing.assert_array_equal(
            explore.spread_design_spend(t, 6, MARKET.budget), s0
        )
    s_next = explore.spread_design_spend(EXPLORATION.spread_hold, 6, MARKET.budget)
    assert not np.array_equal(s_next, s0)
    np.testing.assert_allclose(sorted(s_next), sorted(s0))
    # Full rotation returns to the start.
    np.testing.assert_allclose(
        explore.spread_design_spend(6 * EXPLORATION.spread_hold, 6, MARKET.budget), s0
    )


def test_n_feasible_in_record(eta_draws_synthetic: np.ndarray) -> None:
    _, gated = _apply(
        "directed", 1.0, np.random.default_rng(3), eta_draws=eta_draws_synthetic
    )
    assert gated["n_feasible"] == len(
        explore._feasible_transfers(FAIR_SHARE, PAIRS, STEPS, MARKET.budget)
    )
    _, ungated = _apply(
        "directed", 0.0, np.random.default_rng(3), eta_draws=eta_draws_synthetic
    )
    assert ungated["n_feasible"] == 0
    _, none_menu = _apply(
        "greedy", 0.0, np.random.default_rng(3), eta_draws=eta_draws_synthetic
    )
    assert none_menu["n_feasible"] == 0
