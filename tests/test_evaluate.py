"""Tests of the fleet reductions, including the reproduction guard."""

import json
from pathlib import Path

import numpy as np
import pytest

from mmm_loop import artifacts, evaluate, worlds
from mmm_loop.constants import FLEET, MOVE_SIZE

REPO = Path(__file__).resolve().parent.parent
COMMITTED_NUMBERS = REPO / "data" / "fleet" / "fleet_numbers.json"


def test_names_are_display_order_not_engine_order() -> None:
    from mmm_loop.explore import POLICY_ORDER

    assert evaluate.NAMES == [
        "greedy",
        "thompson matched",
        "ucb matched",
        "eps-greedy 0.10",
        "thompson aggressive",
        "annealed directed",
        "directed 0.10",
        "spread",
    ]
    assert set(evaluate.NAMES) == {
        artifacts.CANONICAL_LABELS.get(la, la) for la in POLICY_ORDER
    }
    assert evaluate.ACTIVE == [la for la in evaluate.NAMES if la != "spread"]


class TestSyntheticReductions:
    def test_oracle_path_identity(self, synthetic_runs, stationary_regime) -> None:
        oracle = evaluate.oracle_path(synthetic_runs, stationary_regime)
        r0 = synthetic_runs[0]["greedy"]
        np.testing.assert_allclose(
            oracle.sum(), np.sum(r0["revenue"]) + r0["cum_regret"][-1], rtol=1e-12
        )
        assert np.all(oracle == oracle[0])  # constant path outside the shock regime

    def test_reduce_stationary_hand_checks(
        self, synthetic_runs, stationary_regime
    ) -> None:
        stat = evaluate.reduce_stationary(
            synthetic_runs,
            stationary_regime,
            prior_width=FLEET.prior_width_lambda1_recorded,
        )
        assert stat.n_seeds == 2
        assert stat.t_waves == 52
        # Median terminal width of greedy, recomputed by hand.
        expected = np.median([r["greedy"]["ci_lambda"][-1, 0] for r in synthetic_runs])
        assert np.median(stat.width["greedy"]) == expected
        # Paired dollars: greedy versus itself is exactly zero.
        np.testing.assert_array_equal(stat.extra_m["greedy"], 0.0)
        # rpct is regret over the annual oracle, in percent.
        np.testing.assert_allclose(
            stat.rpct["spread"], 100.0 * stat.regret["spread"] / stat.annual
        )
        assert set(stat.counts) >= {
            "directed_tighter_than_eps",
            "greedy_blurriest_of_active",
        }
        assert set(stat.land) == set(evaluate.AIMED_POLICIES)

    def test_reduce_regime_hand_checks(self, synthetic_runs, gem_regime) -> None:
        red = evaluate.reduce_regime(synthetic_runs, gem_regime)
        assert red.world == "gem"
        assert red.gem_spend_med["greedy"].shape == (52,)
        assert red.share["greedy"].shape == (52,)
        # Cumulative share at wave 0 equals revenue over oracle at wave 0.
        r0 = [r["greedy"]["revenue"][0] for r in synthetic_runs]
        expected = 100.0 * np.median(np.array(r0) / red.oracle[0])
        np.testing.assert_allclose(red.share["greedy"][0], expected)
        assert all(0 <= v <= red.n_seeds for v in red.funds_gem.values())

    def test_dials_schema(self, synthetic_runs, stationary_regime) -> None:
        stat = evaluate.reduce_stationary(
            synthetic_runs,
            stationary_regime,
            prior_width=FLEET.prior_width_lambda1_recorded,
        )
        # Non-exploring policies carry the reduced 3-key schema.
        assert stat.dials["greedy"] == {
            "explore_rate": 0.0,
            "large_step_share": None,
            "eps_mean": 0.0,
        }
        exploring = [la for la, d in stat.dials.items() if d.get("moves_total")]
        for la in exploring:
            assert set(stat.dials[la]) == {
                "explore_rate",
                "large_step_share",
                "eps_mean",
                "moves_total",
                "moves_first_half",
                "moves_second_half",
            }


def test_dollars_ledger(synthetic_runs, stationary_regime) -> None:
    ledger = evaluate.dollars_ledger(synthetic_runs[0], stationary_regime)
    greedy = ledger["greedy"]
    assert greedy["extra_vs_greedy_usd"] == 0.0
    for row in ledger.values():
        np.testing.assert_allclose(
            row["earned_usd"] + row["regret_usd"], 50_000_000.0, rtol=1e-9
        )


def test_move_size_curves(eta_draws_synthetic, stationary_regime) -> None:
    panel = evaluate.move_size_curves(eta_draws_synthetic, stationary_regime)
    assert panel.gain_share.max() == pytest.approx(1.0)
    assert np.all(panel.cost_pct >= -1e-9)
    assert len(panel.deltas) == len(panel.chosen)
    assert set(panel.step_stats) == {"0.10", "0.25"}


def test_move_size_meta_schema(eta_draws_synthetic, stationary_regime) -> None:
    # No knee field: the gain curve is convex in the slice size, so a single
    # best-gain-per-cost point would be a grid-edge artifact (see the
    # move_size_curves docstring); the menu steps carry the summary.
    panel = evaluate.move_size_curves(eta_draws_synthetic, stationary_regime)
    meta = evaluate.move_size_meta(panel, 13)
    assert set(meta) == {"history_weeks", "steps"}
    assert meta["history_weeks"] == 13
    assert meta["steps"] == panel.step_stats


@pytest.fixture(scope="module")
def committed() -> dict:
    if not COMMITTED_NUMBERS.is_file():
        pytest.skip(f"{COMMITTED_NUMBERS} not committed yet")
    return json.loads(COMMITTED_NUMBERS.read_text())


@pytest.fixture(scope="module")
def regenerated(fleet_root, committed) -> dict:
    from mmm_loop import report, worlds

    stationary_regime = worlds.stationary()
    gem_regime = worlds.gem()
    shock_regime = worlds.shock()
    stat = evaluate.reduce_stationary(
        artifacts.load_world(fleet_root, "stationary"),
        stationary_regime,
        prior_width=committed["meta"]["prior_width_lambda1"],
    )
    gem_red = evaluate.reduce_regime(
        artifacts.load_world(fleet_root, "gem"), gem_regime
    )
    shock_red = evaluate.reduce_regime(
        artifacts.load_world(fleet_root, "shock"), shock_regime
    )
    # The move-size block reduces the frozen posterior draws, so the payload
    # comparison below covers it too (no injection of the committed values).
    if not report.MOVE_SIZE_DRAWS_PATH.is_file():
        pytest.skip(
            f"frozen move-size draws not committed: {report.MOVE_SIZE_DRAWS_PATH}"
        )
    panel = evaluate.move_size_curves(report.load_move_size_draws(), stationary_regime)
    return evaluate.fleet_payload(
        stat,
        gem_red,
        shock_red,
        gem_oracle_spend=float(gem_regime.oracle_pre[0][gem_regime.gem_channel]),
        move_size=evaluate.move_size_meta(panel, MOVE_SIZE.history_weeks),
        dark_channel=stationary_regime.gem_channel,
    )


class TestReproductionGuard:
    """The committed fleet must reduce to the committed number sheet, exactly."""

    def test_payload_matches_committed_exactly(self, regenerated, committed) -> None:
        assert regenerated == committed

    def test_headline_numbers(self, regenerated) -> None:
        gem = regenerated["gem"]["policies"]
        assert gem["greedy"]["regret_pct_med"] == 33.94
        assert gem["directed 0.10"]["regret_pct_med"] == 4.0
        assert gem["annealed directed"]["regret_pct_med"] == 3.41
        assert gem["thompson aggressive"]["regret_pct_med"] == 3.52
        assert gem["ucb matched"]["regret_pct_med"] == 3.91
        assert gem["thompson matched"]["regret_pct_med"] == 14.21
        assert gem["eps-greedy 0.10"]["regret_pct_med"] == 33.21
        assert gem["spread"]["regret_pct_med"] == 10.98
        assert gem["directed 0.10"]["extra_M_vs_greedy"] == 14.94
        assert gem["spread"]["extra_M_vs_greedy"] == 11.48
        assert regenerated["shock"]["policies"]["greedy"]["regret_pct_med"] == 36.77
        stationary = regenerated["stationary"]
        assert stationary["premium_usd_50M"] == 177808
        assert regenerated["gem"]["funds_gem"]["greedy"] == 0
        assert regenerated["gem"]["funds_gem"]["thompson matched"] == 15
        assert regenerated["gem"]["funds_gem"]["eps-greedy 0.10"] == 10

    def test_annual_oracle_anchors(self, regenerated) -> None:
        annual = regenerated["meta"]["annual_oracle"]
        assert annual == {"stationary": 40803.1, "gem": 43880.3, "shock": 45848.0}


class TestFleetRegretAccounting:
    """Regret recomputed from the oracle-free revenue log against the
    certified oracle: cumulative regret is positive in every committed run,
    while weekly regret keeps a small negative tail (the carryover transient
    the paper's oracle fine print names)."""

    # (negative weekly-regret count out of 8320, minimum terminal cum regret)
    EXPECTED = {
        "stationary": (146, 212.9),
        "gem": (99, 406.4),
        "shock": (65, 853.0),
    }

    @pytest.mark.parametrize("world", ["stationary", "gem", "shock"])
    def test_accounting(self, fleet_root, world: str) -> None:
        regime = getattr(worlds, world)()
        runs = artifacts.load_world(fleet_root, world)
        oracle = np.array([regime.oracle_at(t)[1] for t in range(52)])
        n_neg = 0
        min_final = np.inf
        for r in runs:
            for rec in r.values():
                regret_t = oracle - np.asarray(rec["revenue"])
                n_neg += int((regret_t < -1e-9).sum())
                min_final = min(min_final, float(regret_t.sum()))
        exp_neg, exp_min = self.EXPECTED[world]
        assert n_neg == exp_neg
        assert min_final == pytest.approx(exp_min, abs=0.1)
        assert min_final > 0.0

    def test_stationary_identity_with_stored_arrays(self, fleet_root) -> None:
        # The stationary oracle is unchanged by the battery fix, so there the
        # recompute must reproduce the loop's stored cum_regret exactly.
        regime = worlds.stationary()
        runs = artifacts.load_world(fleet_root, "stationary")
        oracle = np.array([regime.oracle_at(t)[1] for t in range(52)])
        for r in runs:
            for rec in r.values():
                recomputed = np.cumsum(oracle - np.asarray(rec["revenue"]))
                np.testing.assert_allclose(
                    recomputed, np.asarray(rec["cum_regret"]), atol=1e-6
                )


def test_premium_is_the_paired_median(fleet_root) -> None:
    regime = worlds.stationary()
    stat = evaluate.reduce_stationary(
        artifacts.load_world(fleet_root, "stationary"),
        regime,
        prior_width=regime.prior_width_lambda1,
    )
    paired = float(np.median(stat.rpct["directed 0.10"] - stat.rpct["greedy"]))
    assert stat.premium_pts == pytest.approx(paired, abs=1e-12)
