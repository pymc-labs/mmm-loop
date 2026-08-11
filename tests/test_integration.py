"""Mechanism integration tests: the claims behind the paper, run live.

Fast tier (no MCMC): certified-oracle validity, the greedy gem trap and its
exploration escape with deterministic stub posteriors, regret accounting on
the committed fleet, adstock non-conservation, off-policy Monte-Carlo
recovery, and the paired-premium and closed-form-denominator conventions.

Slow tier (``-m slow``): global-optimality certification of the oracle by
Lagrangian dual bound and S-channel grid decomposition, and tiny-MCMC runs of
the paper's central identification-ordering claim. MCMC is platform-sensitive,
so the slow assertions use coarse margins; they are local smoke checks of the
mechanism, not bit-exact guards.
"""

import numpy as np
import pytest
from scipy.optimize import minimize

from mmm_loop import artifacts, evaluate, worlds
from mmm_loop.constants import GEM_FUNDED_MEAN_FRAC, TRANSFER_STEP_FRACS, Z94
from mmm_loop.explore import transfer_menu
from mmm_loop.loop import run_loop
from mmm_loop.offpolicy import evaluate_fund_dark_rule
from mmm_loop.response import adstock_now, hill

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

    def test_oracle_battery_never_worse_than_small_battery(self) -> None:
        from mmm_loop.allocate import slsqp_allocate

        for name, (reg, eta, _) in _truths().items():
            _, small = slsqp_allocate(eta, reg.world.budget, multi_start=True)
            _, full = slsqp_allocate(
                eta, reg.world.budget, multi_start=True, oracle_battery=True
            )
            assert float(full) >= float(small) - 1e-6, name


class _PriorStub:
    """Posterior stub pinned at the prior; optionally learns a channel's truth
    once the loop has actually observed it above ``learn_threshold`` effective
    spend. No MCMC: the trap mechanism becomes a deterministic statement."""

    def __init__(
        self,
        regime: worlds.Regime,
        n_waves: int,
        learn_threshold: float | None = None,
    ) -> None:
        self._regime = regime
        self.n_waves = n_waves
        self._thr = learn_threshold
        self._gem = regime.gem_channel

    def sample(self, x_hist, y_hist, n_obs, seed, *, tune, draws, chains):
        rng = np.random.default_rng(seed)
        m0 = self._regime.prior.m0.copy()
        sd = self._regime.prior.sd.copy()
        if (
            self._thr is not None
            and n_obs > 0
            and np.asarray(x_hist)[:n_obs, self._gem].max() > self._thr
        ):
            m0[self._gem] = self._regime.world.eta_true[self._gem]
            sd[self._gem] = 0.01
        eta = m0[None] + sd[None] * rng.standard_normal((80, *m0.shape))
        return eta, 0


class _TruthStub:
    """Posterior stub concentrated on the truth: what a fully informed
    allocator would do."""

    def __init__(self, regime: worlds.Regime, n_waves: int) -> None:
        self._regime = regime
        self.n_waves = n_waves

    def sample(self, x_hist, y_hist, n_obs, seed, *, tune, draws, chains):
        rng = np.random.default_rng(seed)
        eta_true = self._regime.eta_true_at(0)
        return eta_true[None] + 0.02 * rng.standard_normal((80, *eta_true.shape)), 0


class TestGemTrapMechanism:
    """The paper's central trap claim as a deterministic statement: greedy
    cannot correct a belief about a channel it never funds, and an explorer
    aimed at uncertainty escapes as soon as it observes the channel once."""

    N_WAVES = 12

    def test_greedy_stays_trapped_even_when_learning_is_possible(
        self, gem_regime
    ) -> None:
        # The stub WOULD reveal the gem's truth after one real observation of
        # it; greedy never produces that observation, so it stays at the
        # allocator floor all year.
        out = run_loop(
            gem_regime,
            "greedy",
            sampler=_PriorStub(gem_regime, self.N_WAVES, learn_threshold=30.0),
            n_waves=self.N_WAVES,
        )
        budget = gem_regime.world.budget
        gem_spend = out["spend"][:, gem_regime.gem_channel]
        assert gem_spend.max() < GEM_FUNDED_MEAN_FRAC * budget

    def test_informed_allocator_funds_the_gem(self, gem_regime) -> None:
        out = run_loop(
            gem_regime,
            "greedy",
            sampler=_TruthStub(gem_regime, self.N_WAVES),
            n_waves=self.N_WAVES,
        )
        assert out["spend"][-1, gem_regime.gem_channel] > 100.0

    def test_directed_explorer_escapes_the_trap(self, gem_regime) -> None:
        # Same learning stub, same world: directed (gate forced open) aims its
        # first move at the gem (the widest posterior), the observation trips
        # the stub's learning, and the plan funds the gem from then on.
        out = run_loop(
            gem_regime,
            "directed",
            eps=1.0,
            sampler=_PriorStub(gem_regime, self.N_WAVES, learn_threshold=30.0),
            n_waves=self.N_WAVES,
        )
        gem_spend = out["spend"][:, gem_regime.gem_channel]
        assert gem_spend[0] > 100.0  # the first explore move lands on the gem
        assert np.all(gem_spend[1:] > 100.0)  # and the plan keeps funding it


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


def test_adstock_reallocation_does_not_conserve_effective_spend() -> None:
    # Normalized geometric adstock conserves effective spend only on constant
    # paths: switching the whole budget from the slowest-decay channel to the
    # fastest realizes the old channel's tail on top of the new channel's
    # immediate weight. This is why the steady-state oracle is not a weekly
    # upper bound.
    world = worlds.gem().world
    history = np.zeros((7, world.n_channels))
    history[:, 0] = world.budget  # delta = 0.6, all budget for six weeks
    switched = np.vstack([history[1:], np.zeros((1, world.n_channels))])
    switched[-1, 5] = world.budget  # delta = 0.2 channel gets the whole budget
    assert adstock_now(switched, world.delta).sum() == pytest.approx(833.09, abs=0.05)
    steady = adstock_now(history, world.delta).sum()
    assert steady == pytest.approx(world.budget, abs=1e-9)


class TestOffPolicyMonteCarlo:
    """IPS/DR recovery on synthetic logs with nonzero noise and a deliberately
    MISSPECIFIED q-model (the prior mean): IPS must be unbiased, DR must keep
    its bias inside noise while cutting the spread."""

    N_REPS = 200
    T = 52
    EPS = 0.10

    @pytest.fixture(scope="class")
    def result(self):
        regime = worlds.stationary()
        world = regime.world
        budget = world.budget
        steps = [frac * budget for frac in TRANSFER_STEP_FRACS]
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
            for _ in range(self.T):
                explored = bool(rng.random() < self.EPS)
                if explored:
                    i, j, s = feas[rng.integers(len(feas))]
                    spend = plan.copy()
                    spend[i] -= s
                    spend[j] += s
                    prop, move = self.EPS / len(feas), (i, j)
                else:
                    spend, prop, move = plan.copy(), 1.0 - self.EPS, (-1, -1)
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

        runs = [make_run(1000 + s) for s in range(self.N_REPS)]
        return evaluate_fund_dark_rule(runs, regime)

    def test_ips_is_unbiased(self, result) -> None:
        se = result.ips_std / np.sqrt(self.N_REPS)
        assert abs(result.ips_mean - result.true_value) < 4.0 * se

    def test_dr_bias_within_noise(self, result) -> None:
        se = result.dr_std / np.sqrt(self.N_REPS)
        assert abs(result.dr_mean - result.true_value) < 4.0 * se

    def test_dr_cuts_the_spread(self, result) -> None:
        assert result.dr_std < 0.7 * result.ips_std


class TestReductionConventions:
    def test_premium_is_the_paired_median(self, fleet_root) -> None:
        regime = worlds.stationary()
        stat = evaluate.reduce_stationary(
            artifacts.load_world(fleet_root, "stationary"),
            regime,
            prior_width=regime.prior_width_lambda1,
        )
        paired = float(np.median(stat.rpct["directed 0.10"] - stat.rpct["greedy"]))
        assert stat.premium_pts == pytest.approx(paired, abs=1e-12)

    def test_prior_width_is_the_lognormal_closed_form(self) -> None:
        regime = worlds.stationary()
        m = float(regime.prior.m0[0, 2])
        s = float(regime.prior.sd[0, 2])
        expected = 2.0 * np.exp(m) * np.sinh(Z94 * s)
        assert regime.prior_width_lambda1 == pytest.approx(expected, rel=1e-12)
        assert regime.prior_width_lambda1 == pytest.approx(112.87, abs=0.01)

    def test_prior_width_matches_estimate_helper(self) -> None:
        from mmm_loop.estimate import ci_width_lambda_prior

        regime = worlds.stationary()
        widths = ci_width_lambda_prior(regime.prior.m0[:, 2], regime.prior.sd[:, 2])
        assert regime.prior_width_lambda1 == pytest.approx(float(widths[0]))


# ---------------------------------------------------------------------------
# Slow tier: certification and tiny-MCMC mechanism runs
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


@pytest.mark.slow
class TestTinyMcmcMechanism:
    """The paper's identification and discovery claims on live (tiny) MCMC.

    Coarse margins on purpose: MCMC digits are platform-sensitive, and these
    runs use far fewer waves and draws than the fleet.
    """

    def test_identification_ordering_small(self) -> None:
        from mmm_loop.estimate import RefitSampler

        regime = worlds.stationary()
        n_waves = 12
        sampler = RefitSampler(regime, n_waves=n_waves)
        widths: dict[str, list[float]] = {}
        for policy in ("greedy", "eps_greedy", "directed"):
            finals = []
            for seed in range(2):
                out = run_loop(
                    regime,
                    policy,
                    eps=0.30,  # raised gate so 12 waves see several moves
                    seed_base=1000 + 100_000 * seed,
                    noise_seed=53 + 1000 * seed,
                    act_seed=65 + 1000 * seed,
                    mcmc_tune=50,
                    mcmc_draws=50,
                    chains=2,
                    n_waves=n_waves,
                    sampler=sampler,
                )
                finals.append(float(out["ci_lambda"][-1, 0]))
            widths[policy] = finals
        assert np.median(widths["directed"]) < np.median(widths["greedy"])

    def test_gem_discovery_mcmc(self) -> None:
        from mmm_loop.estimate import RefitSampler

        regime = worlds.gem()
        n_waves = 16
        sampler = RefitSampler(regime, n_waves=n_waves)
        gem_ch = regime.gem_channel
        budget = regime.world.budget
        greedy = run_loop(
            regime,
            "greedy",
            n_waves=n_waves,
            sampler=sampler,
            mcmc_tune=50,
            mcmc_draws=50,
            chains=2,
        )
        directed = run_loop(
            regime,
            "directed",
            eps=0.30,
            n_waves=n_waves,
            sampler=sampler,
            mcmc_tune=50,
            mcmc_draws=50,
            chains=2,
        )
        assert greedy["spend"][:, gem_ch].mean() < GEM_FUNDED_MEAN_FRAC * budget
        assert directed["spend"][:, gem_ch].mean() > GEM_FUNDED_MEAN_FRAC * budget
