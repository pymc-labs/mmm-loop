"""Tests of the off-policy evaluation estimators and their frozen numbers."""

import json
from pathlib import Path

import numpy as np
import pytest

from mmm_loop import offpolicy, worlds
from mmm_loop.constants import EXPLORATION, MARKET
from mmm_loop.explore import transfer_menu
from mmm_loop.offpolicy import evaluate_fund_dark_rule
from mmm_loop.response import hill

REPO = Path(__file__).resolve().parent.parent
EPS = 0.10
STEPS = [frac * MARKET.budget for frac in EXPLORATION.transfer_step_fracs]
PAIRS = transfer_menu(6)


def _true_revenue(world, spend: np.ndarray) -> float:
    return float(hill(spend, world.beta, world.alpha, world.lam).sum())


def _make_log(regime, weeks: list[dict]) -> dict:
    """Assemble a slim eps-greedy record from per-week specs.

    Each spec gives the plan and optionally an explore move ``(i, j)`` using
    the small step; propensities, spends, and rewards are derived so the log
    is internally consistent (truth-centered model, zero noise).
    """
    world = regime.world
    t_waves = len(weeks)
    log = {
        "s_report": np.zeros((t_waves, 6)),
        "explored": np.zeros(t_waves, dtype=bool),
        "move": np.full((t_waves, 2), -1, dtype=int),
        "propensity": np.ones(t_waves),
        "n_feasible": np.zeros(t_waves, dtype=int),
        "eta_mean": np.tile(world.eta_true, (t_waves, 1, 1)),
        "rev_obs": np.zeros(t_waves),
        "spend": np.zeros((t_waves, 6)),
        "revenue": np.zeros(t_waves),
    }
    for t, spec in enumerate(weeks):
        plan = np.asarray(spec["plan"], dtype=float)
        feas = offpolicy._feasible_from_plan(plan, PAIRS, STEPS, MARKET.budget)
        log["s_report"][t] = plan
        spend = plan.copy()
        if "move" in spec:
            i, j = spec["move"]
            spend[i] -= STEPS[0]
            spend[j] += STEPS[0]
            log["explored"][t] = True
            log["move"][t] = (i, j)
            log["propensity"][t] = EPS / len(feas)
            log["n_feasible"][t] = len(feas)
        else:
            log["propensity"][t] = 1.0 - EPS
        log["spend"][t] = spend
        log["revenue"][t] = _true_revenue(world, spend)
        log["rev_obs"][t] = log["revenue"][t]  # zero observation noise
    return log


@pytest.fixture(scope="module")
def plan() -> list[float]:
    return [100.0] * 6


def test_dr_is_exact_under_truth_centered_model(stationary_regime, plan) -> None:
    # With eta_mean = truth and zero noise, the DR correction vanishes and
    # every week's DR term equals the rule's true value at that context.
    log = _make_log(
        stationary_regime,
        [
            {"plan": plan},
            {"plan": plan, "move": (0, 2)},
            {"plan": plan, "move": (0, 1)},
        ],
    )
    result = offpolicy.evaluate_fund_dark_rule(
        [log], stationary_regime, eps_behavior=EPS
    )
    np.testing.assert_allclose(result.dr_runs, result.true_runs, rtol=1e-12)
    assert result.matched_per_run.tolist() == [1]


def test_weights_by_week_type(stationary_regime, plan) -> None:
    log = _make_log(
        stationary_regime,
        [
            {"plan": plan},
            {"plan": plan, "move": (0, 2)},
            {"plan": plan, "move": (0, 1)},
        ],
    )
    world = stationary_regime.world
    result = offpolicy.evaluate_fund_dark_rule(
        [log], stationary_regime, eps_behavior=EPS
    )
    feas = offpolicy._feasible_from_plan(np.asarray(plan), PAIRS, STEPS, MARKET.budget)
    n_targets = sum(1 for _, j, _ in feas if j == 2)
    # Matched explore week: w = |feasible| / |targets into ch3|.
    assert result.max_weight == pytest.approx(len(feas) / n_targets)
    # Reconstruct the per-week IPS terms: non-explore week has w = 1 (reward =
    # plan revenue), mismatched explore week has w = 0.
    rev_plan = _true_revenue(world, np.asarray(plan))
    spend_matched = np.asarray(plan, dtype=float)
    spend_matched[0] -= STEPS[0]
    spend_matched[2] += STEPS[0]
    expected_ips = (
        1.0 * rev_plan
        + (len(feas) / n_targets) * _true_revenue(world, spend_matched)
        + 0.0
    ) / 3.0
    assert result.ips_runs[0] == pytest.approx(expected_ips)


def test_mismatched_only_run_counts_zero_matches(stationary_regime, plan) -> None:
    log = _make_log(stationary_regime, [{"plan": plan, "move": (0, 1)}, {"plan": plan}])
    result = offpolicy.evaluate_fund_dark_rule(
        [log], stationary_regime, eps_behavior=EPS
    )
    assert result.zero_match_runs == 1
    # With no matched week, IPS sees only the no-move weeks' reward mass.
    assert result.ips_runs[0] == pytest.approx(
        _true_revenue(stationary_regime.world, np.asarray(plan)) / 2.0
    )


def test_propensity_mismatch_raises(stationary_regime, plan) -> None:
    log = _make_log(stationary_regime, [{"plan": plan}])
    log["propensity"][0] = 0.5  # inconsistent with the reconstructed 1 - eps
    with pytest.raises(ValueError, match="propensity"):
        offpolicy.evaluate_fund_dark_rule([log], stationary_regime, eps_behavior=EPS)


def test_result_derived_properties() -> None:
    result = offpolicy.OffPolicyResult(
        true_runs=np.array([100.0, 100.0]),
        ips_runs=np.array([90.0, 110.0]),
        dr_runs=np.array([99.0, 101.0]),
        ips_raw_runs=np.array([90.0, 110.0]),
        dr_raw_runs=np.array([99.0, 101.0]),
        matched_per_run=np.array([0, 2]),
        max_weight=5.0,
    )
    assert result.true_value == 100.0
    assert result.ips_std == pytest.approx(10.0)
    assert result.dr_std == pytest.approx(1.0)
    assert result.spread_ratio == pytest.approx(10.0)
    assert result.zero_match_runs == 1


def test_spread_ratio_of_constant_dr_is_infinite() -> None:
    result = offpolicy.OffPolicyResult(
        true_runs=np.array([100.0, 100.0]),
        ips_runs=np.array([90.0, 110.0]),
        dr_runs=np.array([100.0, 100.0]),
        ips_raw_runs=np.array([90.0, 110.0]),
        dr_raw_runs=np.array([100.0, 100.0]),
        matched_per_run=np.array([1, 1]),
        max_weight=1.0,
    )
    assert result.spread_ratio == float("inf")


def test_slim_record_projection(stationary_regime, plan) -> None:
    log = _make_log(stationary_regime, [{"plan": plan}])
    extra = dict(log, ci_lambda=np.zeros((1, 6)), divergences=0)
    slim = offpolicy.slim_record(extra)
    assert set(slim) == set(offpolicy.SLIM_KEYS)


@pytest.fixture(scope="module")
def committed() -> dict:
    if not offpolicy.OPE_NUMBERS_PATH.is_file():
        pytest.skip("data/ope not committed yet")
    return json.loads(offpolicy.OPE_NUMBERS_PATH.read_text())


class TestFrozenNumbersGuard:
    """The committed OPE logs must reduce to the committed number sheet."""

    def test_recomputed_matches_committed(self, committed, stationary_regime) -> None:
        logs = offpolicy.load_ope_logs()
        result = offpolicy.evaluate_fund_dark_rule(logs, stationary_regime)
        regenerated = offpolicy.payload(result)
        committed_no_provenance = {
            k: v for k, v in committed.items() if k != "provenance"
        }
        assert regenerated == committed_no_provenance

    def test_headline_story_holds(self, committed) -> None:
        # The robust claim: DR lands on the truth with a several-fold tighter
        # spread than plain IPS, which suffers zero-match replications.
        assert committed["dr_error_pct"] <= 1.0
        assert committed["spread_ratio"] >= 3.0
        assert committed["zero_match_runs"] >= 1


MC_N_REPS = 200
MC_T = 52
MC_EPS = 0.10


@pytest.fixture(scope="module")
def result():
    regime = worlds.stationary()
    world = regime.world
    budget = world.budget
    steps = [frac * budget for frac in EXPLORATION.transfer_step_fracs]
    pairs = transfer_menu(world.n_channels)
    plan = np.full(world.n_channels, budget / world.n_channels)
    feas = [
        (i, j, s)
        for (i, j) in pairs
        for s in steps
        if plan[i] - s >= 0.0 and plan[j] + s <= budget
    ]
    sigma_total = world.sigma * np.sqrt(world.n_channels)

    def make_run(seed: int) -> dict:
        rng = np.random.default_rng(seed)
        keys = (
            "s_report",
            "explored",
            "move",
            "propensity",
            "n_feasible",
            "eta_mean",
            "rev_obs",
            "spend",
            "revenue",
        )
        rec: dict[str, list] = {k: [] for k in keys}
        for _ in range(MC_T):
            explored = bool(rng.random() < MC_EPS)
            if explored:
                i, j, s = feas[rng.integers(len(feas))]
                spend = plan.copy()
                spend[i] -= s
                spend[j] += s
                prop, move = MC_EPS / len(feas), (i, j)
            else:
                spend, prop, move = plan.copy(), 1.0 - MC_EPS, (-1, -1)
            rev = float(hill(spend, world.beta, world.alpha, world.lam).sum())
            rec["s_report"].append(plan.copy())
            rec["explored"].append(explored)
            rec["move"].append(move)
            rec["propensity"].append(prop)
            rec["n_feasible"].append(len(feas))
            rec["eta_mean"].append(regime.prior.m0.copy())  # misspecified q
            rec["revenue"].append(rev)
            rec["rev_obs"].append(rev + rng.normal(0.0, sigma_total))
            rec["spend"].append(spend)
        return {
            k: (np.array(v, dtype=int) if k == "move" else np.array(v))
            for k, v in rec.items()
        }

    runs = [make_run(1000 + s) for s in range(MC_N_REPS)]
    return evaluate_fund_dark_rule(runs, regime)


class TestOffPolicyMonteCarlo:
    """IPS/DR recovery on synthetic logs with nonzero noise and a deliberately
    MISSPECIFIED q-model (the prior mean): IPS must be unbiased, DR must keep
    its bias inside noise while cutting the spread."""

    def test_ips_is_unbiased(self, result) -> None:
        se = result.ips_std / np.sqrt(MC_N_REPS)
        assert abs(result.ips_mean - result.true_value) < 4.0 * se

    def test_dr_bias_within_noise(self, result) -> None:
        se = result.dr_std / np.sqrt(MC_N_REPS)
        assert abs(result.dr_mean - result.true_value) < 4.0 * se

    def test_dr_cuts_the_spread(self, result) -> None:
        assert result.dr_std < 0.7 * result.ips_std
