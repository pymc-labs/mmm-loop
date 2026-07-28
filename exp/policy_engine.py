"""Single source of truth for the closed-loop exploration policies.

Every world (the stationary notebook, the hidden-gem driver, the market-shock
driver) runs the SAME eight policies with byte-identical branch logic. Before
this module the dispatch was copy-pasted into three places and silently drifted
out of sync (the regime drivers carried only five of the eight policies, and two
of the eight had no committed definition at all). Consolidating the Step-2
"perturb / act" decision here makes it impossible for a policy to exist in one
world but not another, and makes the roster reproducible from committed code.

The canonical roster, in a fixed order so the first five keep their original
per-policy MCMC seeds (seed_base = 1000*(k+1) + 100000*s):

    k=0 greedy              posterior-mean allocation, never perturbs
    k=1 spread              rotating fixed-fraction reference design
    k=2 eps-greedy 0.10     random budget-neutral transfer, 1-in-10
    k=3 directed 0.10       information-gain-aimed transfer, 1-in-10
    k=4 thompson            aggressive: re-solve whole budget on one draw, every wave
    k=5 ucb                 matched-cadence UCB: optimism-scored transfer, 1-in-10
    k=6 annealed directed   directed transfer, eps annealed 0.14 -> 0.02
    k=7 thompson matched    matched-cadence Thompson: one-draw-scored transfer, 1-in-10

`apply_policy` is pure with respect to world state: every world-specific object
(the world's `hill`, `slsqp_allocate`, budget, transfer menu) is passed in, and
the only side effect is advancing the caller's `rng_act` stream. It returns the
acted allocation plus the per-wave logging record the reducer needs.
"""
from __future__ import annotations

import numpy as np

# Canonical menu shared by every world. label -> (policy_key, eps).
POLICY_MENU: dict[str, tuple[str, float]] = {
    "greedy": ("greedy", 0.0),
    "spread": ("spread", 0.0),
    "eps-greedy 0.10": ("eps_greedy", 0.10),
    "directed 0.10": ("directed", 0.10),
    "thompson": ("thompson", 0.0),
    "ucb": ("ucb_matched", 0.10),
    "annealed directed": ("directed_anneal", 0.10),
    "thompson matched": ("thompson_matched", 0.10),
}

UCB_KAPPA = 1.5          # optimism weight for matched-cadence UCB (mean + kappa*sd)
ANNEAL_EPS_MAX = 0.14    # annealed explorer starting eps (~1-in-7)
ANNEAL_EPS_FLOOR = 0.02  # annealed explorer floor eps (~1-in-50), permanent drift insurance


def anneal_eps(t: int, n_waves: int) -> float:
    """Linear eps schedule 0.14 -> 0.02 over the run, floored (drift insurance)."""
    frac = t / (n_waves - 1)
    return max(ANNEAL_EPS_FLOOR, ANNEAL_EPS_MAX + (ANNEAL_EPS_FLOOR - ANNEAL_EPS_MAX) * frac)


def _feasible_transfers(s_report, pairs, steps, budget):
    """Budget-neutral pairwise transfers that keep both channels inside [0, B]."""
    return [
        (i, j, step)
        for (i, j) in pairs
        for step in steps
        if s_report[i] - step >= 0.0 and s_report[j] + step <= budget
    ]


def _candidate_grid(s_report, feasible):
    """Materialize the post-transfer allocations, one row per feasible move."""
    cand = np.tile(s_report, (len(feasible), 1))
    for k, (i, j, step) in enumerate(feasible):
        cand[k, i] -= step
        cand[k, j] += step
    return cand


def apply_policy(
    policy,
    eps,
    t,
    n_waves,
    s_report,
    eta_draws,
    rng_act,
    *,
    hill,
    slsqp_allocate,
    budget,
    pairs,
    steps,
    sigma_obs,
):
    """Decide the acted allocation for one wave.

    Returns (s_act, record) where record has keys eps_t, explored (bool),
    move (from_ch, to_ch or (-1, -1)), u_t (transfer fraction of budget, 0.0 if
    no explore). `rng_act` is advanced exactly as the original inline dispatch
    did, so the five legacy policies reproduce their committed seeds:
        thompson              -> one rng_act.integers
        eps_greedy/directed*  -> one rng_act.random (gate), eps_greedy adds one
                                 rng_act.integers on the pick
    """
    s_act = s_report.copy()
    eps_t = anneal_eps(t, n_waves) if policy == "directed_anneal" else eps
    record = {"eps_t": eps_t, "explored": False, "move": (-1, -1), "u_t": 0.0}

    assert policy != "spread", "spread is a fixed design; the world loop applies it"
    if policy == "greedy":
        return s_act, record
    if policy == "thompson":
        # Aggressive Thompson: re-solve the WHOLE budget on one posterior draw,
        # every wave (no gate, no capped-slice menu).
        draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
        s_act, _ = slsqp_allocate(draw, budget, warm=s_report)
        return s_act, record

    gated = policy in ("eps_greedy", "directed", "directed_anneal",
                       "thompson_matched", "ucb_matched")
    if not (gated and rng_act.random() < eps_t):
        return s_act, record

    feasible = _feasible_transfers(s_report, pairs, steps, budget)
    if not feasible:
        return s_act, record

    if policy == "eps_greedy":
        pick = feasible[rng_act.integers(len(feasible))]
    elif policy == "thompson_matched":
        # Matched-cadence Thompson: same gate + capped-slice menu as directed;
        # score each candidate transfer by total revenue under ONE sampled
        # posterior draw. Thompson's act-on-a-draw analog of UCB optimism at the
        # matched 1-in-10 cadence.
        draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
        cand = _candidate_grid(s_report, feasible)
        r_cand = hill(
            np.clip(cand, 1e-3, None),
            np.exp(draw[:, 0]), np.exp(draw[:, 1]), np.exp(draw[:, 2]),
        )  # (candidates, channels) under the single sampled world
        pick = feasible[int(np.argmax(r_cand.sum(axis=1)))]
    elif policy == "ucb_matched":
        # Matched-cadence UCB: same gate + menu; score each candidate by
        # optimistic total revenue, sum_c(mean + kappa*sd) over the posterior.
        cand = _candidate_grid(s_report, feasible)
        r_cand = hill(
            np.clip(cand, 1e-3, None)[:, None, :],
            np.exp(eta_draws[None, :, :, 0]),
            np.exp(eta_draws[None, :, :, 1]),
            np.exp(eta_draws[None, :, :, 2]),
        )  # (candidates, draws, channels)
        score = (r_cand.mean(axis=1) + UCB_KAPPA * r_cand.std(axis=1)).sum(axis=1)
        pick = feasible[int(np.argmax(score))]
    else:
        # directed / directed_anneal: draw-based D-style information gain.
        cand = _candidate_grid(s_report, feasible)
        r_cand = hill(
            np.clip(cand, 1e-3, None)[:, None, :],
            np.exp(eta_draws[None, :, :, 0]),
            np.exp(eta_draws[None, :, :, 1]),
            np.exp(eta_draws[None, :, :, 2]),
        )  # (candidates, draws, channels)
        gain = np.log1p(r_cand.var(axis=1) / sigma_obs**2).sum(axis=1)
        pick = feasible[int(np.argmax(gain))]

    s_act[pick[0]] -= pick[2]
    s_act[pick[1]] += pick[2]
    record["explored"] = True
    record["move"] = (pick[0], pick[1])
    record["u_t"] = pick[2] / budget
    return s_act, record


# The "large" transfer step, used by the reducer to read the annealed schedule.
# Defined after import of the caller's TRANSFER_STEP_FRACS is not possible, so it
# is pinned to the known menu (0.10, 0.25); asserted against the caller's steps.
ANNEAL_STEP_U = 0.25
