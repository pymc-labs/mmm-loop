"""The closed plan / act / observe / refit loop of the study.

One simulated year, one policy. Each wave ``t``:

1. **Plan.** SLSQP on the current posterior mean gives the reported greedy
   allocation (full multi-start basin battery on ``MULTI_START_WAVES``).
2. **Act.** The policy perturbs (or replaces) the plan: greedy acts the plan,
   ``spread`` acts its rotating design, the others go through
   :func:`mmm_loop.explore.apply_policy`.
3. **Observe.** The acted spend enters the adstock history; the world returns
   noisy per-channel revenue at the effective spend under the truth of wave
   ``t`` (which moves in the shock regime).
4. **Refit.** The Bayesian refit updates the belief with the new observation
   (seed ``seed_base + t + 1``; the wave-0 prior fit uses ``seed_base``).

Scoring is against the oracle of wave ``t``: regret is oracle revenue minus
realized revenue, and ``decision_ok`` marks waves whose reported plan earns at
least :math:`95\\%` of oracle revenue. The generalized loop reduces exactly to
the stationary/gem originals because their truth and oracle are constant in
``t``.

The random-stream contract (three independent streams) is part of the
reproducibility contract of the committed fleet artifacts: ``rng_noise``
(observation noise, one ``normal`` per wave), ``rng_act`` (exploration, per
the table in :mod:`mmm_loop.explore`), and the refit seeds above.

References
----------
.. [1] ``docs/simulation_design.md``, section 5.
.. [2] Kasy, M. and Sautmann, A. (2021). "Adaptive Treatment Assignment in
   Experiments for Policy Choice." Econometrica 89(1).
"""

from typing import NotRequired, TypedDict

import numpy as np

from mmm_loop.constants import (
    ACT_SEED,
    MULTI_START_WAVES,
    NOISE_SEED,
    T_WAVES,
    TRANSFER_STEP_FRACS,
    loop_settings,
)
from mmm_loop.estimate import RefitSampler, Sampler
from mmm_loop.explore import (
    PolicyRecord,
    apply_policy,
    spread_design_spend,
    transfer_menu,
)
from mmm_loop.response import adstock_now, hill
from mmm_loop.worlds import Regime

from mmm_loop.allocate import slsqp_allocate  # isort: skip


class RunRecord(TypedDict):
    """One policy's year of loop outputs (a plain dict at runtime, pickle-safe).

    Array shapes use ``T`` for the number of waves and ``C`` for channels.
    ``oracle`` and the last five keys (the off-policy logging hook: reported
    plan, realized randomization, decision-time model state, observed
    outcome) are ``NotRequired`` because records in the committed fleet
    tarball predate them (there, ``oracle`` was only logged under shock);
    fresh runs emit all of them, and every reducer tolerates their absence.
    """

    spend: np.ndarray
    ci_lambda: np.ndarray
    revenue: np.ndarray
    regret: np.ndarray
    cum_regret: np.ndarray
    decision_ok: np.ndarray
    divergences: int
    eps_t: np.ndarray
    u_t: np.ndarray
    explored: np.ndarray
    move: np.ndarray
    x_log: np.ndarray
    y_log: np.ndarray
    oracle: NotRequired[np.ndarray]
    s_report: NotRequired[np.ndarray]
    eta_mean: NotRequired[np.ndarray]
    rev_obs: NotRequired[np.ndarray]
    n_feasible: NotRequired[np.ndarray]
    propensity: NotRequired[np.ndarray]


def run_loop(
    regime: Regime,
    policy: str,
    eps: float = 0.10,
    *,
    seed_base: int = 1_000,
    noise_seed: int = NOISE_SEED,
    act_seed: int = ACT_SEED,
    mcmc_tune: int | None = None,
    mcmc_draws: int | None = None,
    chains: int | None = None,
    n_waves: int = T_WAVES,
    sampler: Sampler | None = None,
) -> RunRecord:
    """Run one policy through one simulated year of the closed loop.

    Parameters
    ----------
    regime : Regime
        World, prior, burn-in, and (possibly moving) truth and oracle.
    policy : str
        Policy key (``POLICY_MENU`` values), including ``"spread"``.
    eps : float, default 0.10
        Gate probability of the gated explorers.
    seed_base : int, default 1000
        Refit seed of wave 0's prior fit; wave ``t``'s refit uses
        ``seed_base + t + 1``.
    noise_seed, act_seed : int
        Seeds of the observation-noise and exploration streams.
    mcmc_tune, mcmc_draws, chains : int, optional
        Refit sampler settings; None means :func:`~mmm_loop.constants.loop_settings`.
    n_waves : int, default T_WAVES
        Number of waves; must equal the sampler's compiled shape.
    sampler : Sampler, optional
        Injectable refit sampler (shared across policies in the sweep, stubbed
        in tests). None builds a :class:`~mmm_loop.estimate.RefitSampler`.

    Returns
    -------
    dict
        The run record, artifact-compatible with the committed fleet: arrays
        ``spend (T, C)``, ``ci_lambda (T, C)`` (3rd to 97th percentile width
        of each channel's half-saturation), ``revenue``, ``regret``,
        ``cum_regret``, ``decision_ok``, ``eps_t``, ``u_t``, ``explored``,
        ``move (T, 2)``, ``x_log``, ``y_log``, the int ``divergences``, the
        per-wave ``oracle`` revenue, and the off-policy logging hook.
    """
    settings = loop_settings()
    mcmc_tune = settings.tune if mcmc_tune is None else mcmc_tune
    mcmc_draws = settings.draws if mcmc_draws is None else mcmc_draws
    chains = settings.chains if chains is None else chains
    if sampler is None:
        sampler = RefitSampler(regime, n_waves=n_waves)
    if sampler.n_waves != n_waves:
        raise ValueError(
            f"sampler compiled for {sampler.n_waves} waves cannot serve a {n_waves}-wave loop"
        )

    world = regime.world
    n_ch = world.n_channels
    budget = world.budget
    rng_noise = np.random.default_rng(noise_seed)
    rng_act = np.random.default_rng(act_seed)
    steps = [frac * budget for frac in TRANSFER_STEP_FRACS]
    pairs = transfer_menu(n_ch)
    history = regime.burn_in.copy()
    x_log = np.zeros((n_waves, n_ch))
    y_log = np.zeros((n_waves, n_ch))
    warm = np.full(n_ch, budget / n_ch)
    cum_regret = 0.0
    spend = np.zeros((n_waves, n_ch))
    ci_lambda = np.zeros((n_waves, n_ch))
    revenue = np.zeros(n_waves)
    regret = np.zeros(n_waves)
    cum_regret_arr = np.zeros(n_waves)
    oracle = np.zeros(n_waves)
    decision_ok = np.zeros(n_waves, dtype=bool)
    divergences = 0
    eps_arr = np.zeros(n_waves)
    u_arr = np.zeros(n_waves)
    explored = np.zeros(n_waves, dtype=bool)
    move = np.full((n_waves, 2), -1, dtype=int)
    s_report_log = np.zeros((n_waves, n_ch))
    eta_mean_log = np.zeros((n_waves, n_ch, 3))
    rev_obs = np.zeros(n_waves)
    n_feasible = np.zeros(n_waves, dtype=int)
    propensity = np.ones(n_waves)

    eta_draws, n_div = sampler.sample(
        x_log, y_log, 0, seed_base, tune=mcmc_tune, draws=mcmc_draws, chains=chains
    )
    divergences += n_div
    for t in range(n_waves):
        beta_t = regime.beta_at(t)
        r_oracle_t = regime.oracle_at(t)[1]
        eta_mean = eta_draws.mean(axis=0)
        s_report, _ = slsqp_allocate(
            eta_mean,
            budget,
            warm=warm,
            multi_start=t in MULTI_START_WAVES,
        )
        warm = s_report
        if policy == "spread":
            s_act = spread_design_spend(t, n_ch, budget)
            rec: PolicyRecord = {
                "eps_t": 0.0,
                "explored": False,
                "move": (-1, -1),
                "u_t": 0.0,
                "n_feasible": 0,
            }
        else:
            s_act, rec = apply_policy(
                policy,
                eps,
                t,
                n_waves,
                s_report,
                eta_draws,
                rng_act,
                budget=budget,
                pairs=pairs,
                steps=steps,
                sigma_obs=world.sigma,
            )
        eps_arr[t] = rec["eps_t"]
        explored[t] = rec["explored"]
        move[t] = rec["move"]
        u_arr[t] = rec["u_t"]
        s_report_log[t] = s_report
        eta_mean_log[t] = eta_mean
        n_feasible[t] = rec["n_feasible"]
        # Propensity of the realized action under the policy (rng-free
        # bookkeeping): the quantity off-policy evaluation consumes. The
        # directed-family and UCB picks are deterministic given the posterior,
        # so conditional on the gate the chosen transfer has probability one;
        # eps-greedy's uniform pick gives the classic eps / |menu| propensity.
        # Matched Thompson's pick depends on a RANDOM posterior draw, so the
        # marginal probability of its realized transfer is strictly below
        # eps_t and is not cheaply computable; like aggressive Thompson
        # (which acts off the menu entirely) it logs NaN.
        if policy == "eps_greedy":
            propensity[t] = (
                rec["eps_t"] / rec["n_feasible"]
                if rec["explored"]
                else 1.0 - rec["eps_t"]
            )
        elif policy in ("directed", "directed_anneal", "ucb_matched"):
            propensity[t] = rec["eps_t"] if rec["explored"] else 1.0 - rec["eps_t"]
        elif policy in ("thompson", "thompson_matched"):
            propensity[t] = np.nan
        # greedy and spread act deterministically: propensity stays 1.0
        history = np.vstack([history[1:], s_act[None, :]])
        x_t = adstock_now(history, world.delta)
        r_true = hill(x_t, beta_t, world.alpha, world.lam)
        y_t = r_true + rng_noise.normal(0.0, world.sigma, n_ch)
        x_log[t] = x_t
        y_log[t] = y_t
        rev_obs[t] = y_t.sum()
        eta_draws, n_div = sampler.sample(
            x_log,
            y_log,
            t + 1,
            seed_base + t + 1,
            tune=mcmc_tune,
            draws=mcmc_draws,
            chains=chains,
        )
        divergences += n_div
        lam_draws = np.exp(eta_draws[..., 2])
        q_lo, q_hi = np.quantile(lam_draws, [0.03, 0.97], axis=0)
        rev_true = r_true.sum()
        regret_t = r_oracle_t - rev_true
        cum_regret += regret_t
        rev_plan = hill(s_report, beta_t, world.alpha, world.lam).sum()
        spend[t] = s_act
        ci_lambda[t] = q_hi - q_lo
        revenue[t] = rev_true
        regret[t] = regret_t
        cum_regret_arr[t] = cum_regret
        oracle[t] = r_oracle_t
        decision_ok[t] = rev_plan >= 0.95 * r_oracle_t
    out: RunRecord = {
        "spend": spend,
        "ci_lambda": ci_lambda,
        "revenue": revenue,
        "regret": regret,
        "cum_regret": cum_regret_arr,
        "decision_ok": decision_ok,
        "divergences": divergences,
        "eps_t": eps_arr,
        "u_t": u_arr,
        "explored": explored,
        "move": move,
        "x_log": x_log,
        "y_log": y_log,
        "s_report": s_report_log,
        "eta_mean": eta_mean_log,
        "rev_obs": rev_obs,
        "n_feasible": n_feasible,
        "propensity": propensity,
        "oracle": oracle,
    }
    return out
