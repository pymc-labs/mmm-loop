"""Reductions from raw fleet runs to every number the white paper quotes.

A world-scoped rewrite of PR #20's ``exp/fleet_report.py`` arithmetic: pure
numpy over the per-seed run records, no notebook execution, no import-time
work. :func:`reduce_stationary` and :func:`reduce_regime` each need only their
own world's records; :func:`fleet_payload` assembles the reduced worlds into
the ``data/fleet/fleet_numbers.json`` schema (a documented superset of PR
#20's: it adds ``meta.gem_oracle_spend``, ``meta.move_size_panel``, the
per-world ``funds_gem`` counts, and rounds the ``dials`` values).

Deliberately preserved quirks of the original reducer, because the committed
numbers depend on them: the display order :data:`NAMES` differs from the
engine's roster order; ``dials`` has a 3-key schema for policies that never
set ``explored`` (greedy, spread, and aggressive Thompson, which re-plans the
whole budget rather than perturbing it); ``decision_ok_worst_pct`` is a
minimum over the capped explorers plus greedy, excluding aggressive Thompson;
argmin/argmax winner counts break ties by :data:`ACTIVE` order.

References
----------
.. [1] ``data/fleet/README.md`` for the fleet's provenance.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmm_loop.artifacts import canonicalize
from mmm_loop.constants import ANNUAL_REVENUE_USD, GEM_FUNDED_MEAN_FRAC
from mmm_loop.explore import ANNEAL_STEP_U
from mmm_loop.response import hill
from mmm_loop.worlds import Regime

NAMES = [
    "greedy",
    "thompson matched",
    "ucb matched",
    "eps-greedy 0.10",
    "thompson aggressive",
    "annealed directed",
    "directed 0.10",
    "spread",
]
"""Display order of the paper's figures and tables (not the engine order)."""

ACTIVE = [la for la in NAMES if la != "spread"]
"""The seven policies that follow the model (spread ignores it)."""

AIMED_POLICIES = ("eps-greedy 0.10", "directed 0.10")
"""The paired-by-seed duo of the aimed-versus-unaimed comparison.

They share world and noise seeds but not ``rng_act`` streams: the two sit in
different consumption classes of the :mod:`mmm_loop.explore` table, so they
explore on different weeks. The stream-matched partners are directed with ucb
and eps-greedy with matched Thompson.
"""


@dataclass(frozen=True, eq=False)
class StationaryReduction:
    """Reduced stationary fleet: everything the paper's easy regime quotes."""

    n_seeds: int
    t_waves: int
    prior_width: float
    annual: float
    width: dict[str, NDArray[np.float64]]
    regret: dict[str, NDArray[np.float64]]
    rpct: dict[str, NDArray[np.float64]]
    extra_m: dict[str, NDArray[np.float64]]
    width_traj: dict[str, NDArray[np.float64]]
    counts: dict[str, int]
    pcts: dict[str, float]
    dials: dict[str, dict[str, Any]]
    blur: dict[str, float]
    premium_pts: float
    payback: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]
    decision_ok_worst: float
    land: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]]
    anneal_eps: NDArray[np.float64]
    anneal_u: NDArray[np.float64]
    anneal_explored: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class RegimeReduction:
    """Reduced gem or shock fleet: the earn-side numbers and curves."""

    world: str
    n_seeds: int
    t_waves: int
    annual: float
    oracle: NDArray[np.float64]
    width: dict[str, NDArray[np.float64]]
    regret: dict[str, NDArray[np.float64]]
    rpct: dict[str, NDArray[np.float64]]
    extra_m: dict[str, NDArray[np.float64]]
    gem_spend_med: dict[str, NDArray[np.float64]]
    share: dict[str, NDArray[np.float64]]
    funds_gem: dict[str, int]


def _canonical(runs: list[dict[str, dict]]) -> list[dict[str, dict]]:
    seeds = [canonicalize(r) for r in runs]
    for r in seeds:
        if set(r) != set(NAMES):
            raise ValueError(f"unexpected policy roster in run records: {sorted(r)}")
    return seeds


def oracle_path(runs: list[dict[str, dict]], regime: Regime) -> NDArray[np.float64]:
    """Per-wave oracle revenue of a world, from the regime's certified oracle.

    Built from ``regime.oracle_at`` rather than from the stored ``regret`` /
    ``cum_regret`` / ``oracle`` arrays: the committed fleet tarball predates
    the oracle start-battery fix, so its stored oracle-side arrays embed a
    suboptimal (locally optimal) gem/shock oracle. Every reduction therefore
    recomputes regret from the stored ``revenue`` (the noiseless realized
    response, which is oracle-free) against this path; see
    :func:`_cum_regret`.

    Parameters
    ----------
    runs : list of dict
        The world's per-seed records (bare or canonical labels); used only
        for the wave count.
    regime : Regime
        Supplies the (possibly moving) oracle.

    Returns
    -------
    numpy.ndarray
        Oracle revenue per wave, shape ``(T,)``.
    """
    r0 = runs[0].get("greedy")
    if r0 is None:
        raise ValueError("oracle_path needs the greedy record of the first seed")
    t = int(np.asarray(r0["revenue"]).shape[0])
    return np.array([regime.oracle_at(w)[1] for w in range(t)])


def _cum_regret(
    seeds: list[dict[str, dict]], oracle: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Per-seed cumulative-regret paths recomputed against the regime oracle.

    ``cumsum(oracle - revenue)`` reproduces the loop's stored ``cum_regret``
    exactly (to 1e-10 across the whole committed fleet) whenever the oracle
    matches the one the loop ran with, and corrects it when the stored arrays
    embed a stale oracle. ``decision_ok`` is the one stored oracle-derived
    array that cannot be recomputed this way (the reported plan is not in the
    records); it is only ever quoted for the stationary world, whose oracle
    the battery fix provably does not change.
    """
    return {
        la: np.stack([np.cumsum(oracle - np.asarray(r[la]["revenue"])) for r in seeds])
        for la in NAMES
    }


def _per_seed(runs: list[dict[str, dict]], extract) -> dict[str, NDArray[np.float64]]:
    return {la: np.array([extract(r[la]) for r in runs]) for la in NAMES}


def _dollars(
    regret: dict[str, NDArray], annual: float
) -> dict[str, NDArray[np.float64]]:
    # Paired per-seed dollars over greedy (all policies share a seed's noise).
    return {
        la: (regret["greedy"] - regret[la]) / annual * ANNUAL_REVENUE_USD / 1e6
        for la in NAMES
    }


def reduce_stationary(
    runs: list[dict[str, dict]], regime: Regime, *, prior_width: float
) -> StationaryReduction:
    """Reduce the stationary fleet to the paper's easy-regime quantities.

    Parameters
    ----------
    runs : list of dict
        The stationary per-seed records (bare engine labels accepted).
    regime : Regime
        The stationary regime (supplies the world curves for the aimed
        figure's landing positions).
    prior_width : float
        The prior :math:`94\\%` width of ``lambda_1`` anchoring the
        blur-removed axis (use the exact closed form,
        ``regime.prior_width_lambda1``).

    Returns
    -------
    StationaryReduction
        The reduced fleet.
    """
    seeds = _canonical(runs)
    oracle = oracle_path(seeds, regime)
    annual = float(oracle.sum())
    t_waves = len(oracle)
    width = _per_seed(seeds, lambda r: r["ci_lambda"][-1, 0])
    cum = _cum_regret(seeds, oracle)
    regret = {la: cum[la][:, -1] for la in NAMES}
    rpct = {la: 100.0 * regret[la] / annual for la in NAMES}
    extra_m = _dollars(regret, annual)
    width_traj = {
        la: np.stack([r[la]["ci_lambda"][:, 0] for r in seeds]) for la in NAMES
    }

    def cnt(a: NDArray, b: NDArray) -> int:
        return int(np.sum(a < b))

    def pct_tighter(a: str, b: str) -> float:
        return float(np.median(100 * (1 - width[a] / width[b])))

    counts = {
        "directed_tighter_than_eps": cnt(
            width["directed 0.10"], width["eps-greedy 0.10"]
        ),
        "directed_tighter_than_greedy": cnt(width["directed 0.10"], width["greedy"]),
        "eps_tighter_than_greedy": cnt(width["eps-greedy 0.10"], width["greedy"]),
        "ucb_tighter_than_greedy": cnt(width["ucb matched"], width["greedy"]),
        "matched_tighter_than_greedy": cnt(width["thompson matched"], width["greedy"]),
        "annealed_tighter_than_greedy": cnt(
            width["annealed directed"], width["greedy"]
        ),
        "directed_tighter_than_matched": cnt(
            width["directed 0.10"], width["thompson matched"]
        ),
        "annealed_tighter_than_directed": cnt(
            width["annealed directed"], width["directed 0.10"]
        ),
        "annealed_cheaper_than_directed": cnt(
            regret["annealed directed"], regret["directed 0.10"]
        ),
        "ucb_cheaper_than_greedy": cnt(regret["ucb matched"], regret["greedy"]),
        "matched_earns_more_than_directed": cnt(
            regret["thompson matched"], regret["directed 0.10"]
        ),
        "aggressive_earns_more_than_eps": cnt(
            regret["thompson aggressive"], regret["eps-greedy 0.10"]
        ),
        "aggressive_earns_more_than_directed": cnt(
            regret["thompson aggressive"], regret["directed 0.10"]
        ),
    }
    pcts = {
        "directed_vs_eps_pct_tighter": pct_tighter("directed 0.10", "eps-greedy 0.10"),
        "directed_vs_greedy_pct_tighter": pct_tighter("directed 0.10", "greedy"),
        "directed_vs_matched_pct_tighter": pct_tighter(
            "directed 0.10", "thompson matched"
        ),
        "spread_vs_greedy_pct_tighter": pct_tighter("spread", "greedy"),
    }
    w_active = np.stack([width[la] for la in ACTIVE])
    winners = np.array(ACTIVE)[w_active.argmin(axis=0)]  # ties break by ACTIVE order
    counts["directed_family_sharpest_of_active"] = int(
        np.sum((winners == "directed 0.10") | (winners == "annealed directed"))
    )
    counts["greedy_blurriest_of_active"] = int(
        np.sum(np.array(ACTIVE)[w_active.argmax(axis=0)] == "greedy")
    )

    dials: dict[str, dict[str, Any]] = {}
    for la in NAMES:
        ex = np.stack([r[la]["explored"] for r in seeds])
        u = np.stack([r[la]["u_t"] for r in seeds])
        eps = np.stack([r[la]["eps_t"] for r in seeds])
        if not ex.any():
            dials[la] = {"explore_rate": 0.0, "large_step_share": None, "eps_mean": 0.0}
            continue
        mid = ex.shape[1] // 2
        dials[la] = {
            "explore_rate": round(float(ex.mean()), 4),
            "large_step_share": round(
                100.0 * float(np.mean(u[ex] >= ANNEAL_STEP_U)), 2
            ),
            "eps_mean": round(float(eps.mean()), 4),
            "moves_total": int(ex.sum()),
            "moves_first_half": int(ex[:, :mid].sum()),
            "moves_second_half": int(ex[:, mid:].sum()),
        }

    payback = {}
    for la in ("greedy", "directed 0.10"):
        xs = 100.0 * cum[la] / annual
        ys = np.stack(
            [100.0 * (1.0 - r[la]["ci_lambda"][:, 0] / prior_width) for r in seeds]
        )
        payback[la] = (np.median(xs, axis=0), np.median(ys, axis=0))
    blur = {
        la: float(np.median(100.0 * (1.0 - width[la] / prior_width))) for la in NAMES
    }
    # Paired per-seed median, the same convention as _dollars and the gem/shock
    # extra_M_vs_greedy figures (all policies share a seed's noise stream).
    premium_pts = float(np.median(rpct["directed 0.10"] - rpct["greedy"]))
    ok_min = min(
        float(r[la]["decision_ok"].mean())
        for la in ACTIVE
        if la != "thompson aggressive"
        for r in seeds
    )

    world = regime.world
    land = {}
    for la in AIMED_POLICIES:
        moves = np.concatenate([r[la]["move"][r[la]["explored"]] for r in seeds])
        spends = np.concatenate([r[la]["spend"][r[la]["explored"]] for r in seeds])
        recip = moves[:, 1].astype(int)
        s_land = spends[np.arange(len(recip)), recip]
        h = hill(s_land, 1.0, world.alpha[recip], world.lam[recip])
        land[la] = (recip, h)

    return StationaryReduction(
        n_seeds=len(seeds),
        t_waves=t_waves,
        prior_width=prior_width,
        annual=annual,
        width=width,
        regret=regret,
        rpct=rpct,
        extra_m=extra_m,
        width_traj=width_traj,
        counts=counts,
        pcts=pcts,
        dials=dials,
        blur=blur,
        premium_pts=premium_pts,
        payback=payback,
        decision_ok_worst=ok_min,
        land=land,
        anneal_eps=np.stack([r["annealed directed"]["eps_t"] for r in seeds]),
        anneal_u=np.stack([r["annealed directed"]["u_t"] for r in seeds]),
        anneal_explored=np.stack([r["annealed directed"]["explored"] for r in seeds]),
    )


def reduce_regime(runs: list[dict[str, dict]], regime: Regime) -> RegimeReduction:
    """Reduce a gem or shock fleet to the paper's earn-side quantities.

    Parameters
    ----------
    runs : list of dict
        The world's per-seed records (bare engine labels accepted).
    regime : Regime
        The gem or shock regime.

    Returns
    -------
    RegimeReduction
        The reduced fleet: per-seed regret percentages and paired dollars
        versus greedy, the gem-spend and cumulative-revenue-share median
        curves, and the gem-funding counts.
    """
    seeds = _canonical(runs)
    oracle = oracle_path(seeds, regime)
    annual = float(oracle.sum())
    gem_ch = regime.gem_channel
    budget = regime.world.budget
    width = _per_seed(seeds, lambda r: r["ci_lambda"][-1, 0])
    cum = _cum_regret(seeds, oracle)
    regret = {la: cum[la][:, -1] for la in NAMES}
    rpct = {la: 100.0 * regret[la] / annual for la in NAMES}
    extra_m = _dollars(regret, annual)
    gem_spend_med = {
        la: np.median(
            np.stack([np.asarray(r[la]["spend"])[:, gem_ch] for r in seeds]), axis=0
        )
        for la in NAMES
    }
    cum_oracle = np.cumsum(oracle)
    share = {
        la: 100.0
        * np.median(
            np.stack(
                [np.cumsum(np.asarray(r[la]["revenue"])) / cum_oracle for r in seeds]
            ),
            axis=0,
        )
        for la in NAMES
    }
    funds_gem = {
        la: int(
            np.sum(
                np.stack([np.asarray(r[la]["spend"])[:, gem_ch] for r in seeds]).mean(
                    axis=1
                )
                > GEM_FUNDED_MEAN_FRAC * budget
            )
        )
        for la in NAMES
    }
    return RegimeReduction(
        world=regime.name,
        n_seeds=len(seeds),
        t_waves=len(oracle),
        annual=annual,
        oracle=oracle,
        width=width,
        regret=regret,
        rpct=rpct,
        extra_m=extra_m,
        gem_spend_med=gem_spend_med,
        share=share,
        funds_gem=funds_gem,
    )


def dollars_ledger(
    runs: Mapping[str, Mapping[str, Any]], regime: Regime
) -> dict[str, dict[str, float]]:
    """Per-policy annual regret and dollars versus greedy, for one seed.

    The notebook's featured-run ledger: cumulative regret converted to the
    paper's dollar anchor.

    Parameters
    ----------
    runs : dict
        One seed's ``{policy_label: run_record}``.
    regime : Regime
        Supplies the annual oracle units and the gem channel.

    Returns
    -------
    dict
        Per policy: regret in revenue units and percent of oracle, dollars
        earned and given up, dollars versus greedy, and terminal gem spend.
    """
    annual_units = regime.annual_oracle_units
    usd_per_unit = ANNUAL_REVENUE_USD / annual_units
    # Regret is recomputed from the oracle-free revenue log rather than read
    # from the stored cum_regret, so records produced before the oracle
    # battery fix reduce against the corrected oracle too.
    greedy_cr = annual_units - float(np.sum(np.asarray(runs["greedy"]["revenue"])))
    rows = {}
    for label, record in runs.items():
        cr = annual_units - float(np.sum(np.asarray(record["revenue"])))
        rows[label] = {
            "cum_regret_units": cr,
            "regret_pct_of_oracle": 100.0 * cr / annual_units,
            "regret_usd": cr * usd_per_unit,
            "earned_usd": ANNUAL_REVENUE_USD - cr * usd_per_unit,
            "extra_vs_greedy_usd": (greedy_cr - cr) * usd_per_unit,
            "gem_terminal_spend": float(record["spend"][-1, regime.gem_channel]),
        }
    return rows


@dataclass(frozen=True, eq=False)
class MoveSizePanel:
    """The slice-size sweep behind the paper's two-dials figure (left panel)."""

    deltas: NDArray[np.float64]
    gain_share: NDArray[np.float64]
    cost_pct: NDArray[np.float64]
    chosen: list[tuple[int, int]]
    s_plan: NDArray[np.float64]
    step_stats: dict[str, dict[str, float]]


def move_size_curves(
    eta_draws: NDArray[np.float64],
    regime: Regime,
    *,
    max_frac: float = 0.30,
    n_grid: int = 60,
) -> MoveSizePanel:
    """What a transfer of each size would teach, and what it would cost.

    Both curves come from the posterior the loop actually carries (the same
    quantity the directed policy maximizes), not from the true curves: for
    each candidate slice size the best-scoring feasible transfer is taken,
    scored by the directed information gain, and priced by the posterior-mean
    revenue given up against the plan.

    Parameters
    ----------
    eta_draws : numpy.ndarray
        Posterior draws in eta-space, shape ``(S, C, 3)`` (the paper uses the
        posterior after 13 weeks of the greedy plan).
    regime : Regime
        Supplies the budget and observation noise.
    max_frac : float, default 0.30
        Largest slice size considered, as a budget fraction (past this only a
        couple of channels can donate, so the best move jumps around).
    n_grid : int, default 60
        Grid resolution over slice sizes.

    Returns
    -------
    MoveSizePanel
        Normalized information-gain and cost curves over the feasible sizes
        and the menu-step summaries. No single "knee" is reported: the gain
        curve is convex in the slice size (a bigger probe teaches
        disproportionately more, and costs even more disproportionately), so
        a best-gain-per-cost point either diverges to the smallest grid
        point or needs an arbitrary cost floor; the two menu steps are the
        decision-relevant summaries.
    """
    from mmm_loop.allocate import slsqp_allocate

    budget = regime.world.budget
    sigma_obs = regime.world.sigma
    s_plan, _ = slsqp_allocate(eta_draws.mean(axis=0), budget)
    beta, alpha, lam = (np.exp(eta_draws[None, :, :, k]) for k in range(3))

    def score(cand: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
        r = hill(np.clip(cand, 1e-3, None)[:, None, :], beta, alpha, lam)
        gain = np.log1p(r.var(axis=1) / sigma_obs**2).sum(axis=1)
        return gain, r.mean(axis=1).sum(axis=1)

    n_ch = len(s_plan)
    pairs = [(i, j) for i in range(n_ch) for j in range(n_ch) if i != j]
    deltas = np.linspace(0.01 * budget, max_frac * budget, n_grid)
    gain0, rev0 = score(s_plan[None, :])
    usable, gain_raw, cost_pct, chosen = [], [], [], []
    for d in deltas:
        feas = [
            (i, j)
            for (i, j) in pairs
            if s_plan[i] - d >= 0.0 and s_plan[j] + d <= budget
        ]
        if not feas:  # no channel is funded well enough to donate a slice this big
            break
        usable.append(d)
        cand = np.tile(s_plan, (len(feas), 1))
        for k, (i, j) in enumerate(feas):
            cand[k, i] -= d
            cand[k, j] += d
        g, r = score(cand)
        best = int(np.argmax(g))
        gain_raw.append(float(g[best] - gain0[0]))
        cost_pct.append(100.0 * float(rev0[0] - r[best]) / rev0[0])
        chosen.append(feas[best])
    deltas_used = np.array(usable)
    gain_share = np.array(gain_raw) / np.max(gain_raw)
    cost = np.array(cost_pct)
    step_stats = {}
    for frac in (0.10, 0.25):
        i = int(np.argmin(np.abs(deltas_used - frac * budget)))
        step_stats[f"{frac:.2f}"] = {
            "gain_share_pct": round(100.0 * float(gain_share[i]), 1),
            "weekly_cost_pct": round(float(cost[i]), 2),
        }
    return MoveSizePanel(
        deltas=deltas_used,
        gain_share=gain_share,
        cost_pct=cost,
        chosen=chosen,
        s_plan=s_plan,
        step_stats=step_stats,
    )


def move_size_meta(panel: MoveSizePanel, history_weeks: int) -> dict[str, Any]:
    """Reduce a :class:`MoveSizePanel` to the ``meta.move_size_panel`` block.

    Parameters
    ----------
    panel : MoveSizePanel
        The slice-size sweep.
    history_weeks : int
        Posterior vintage of the panel (recorded as provenance).

    Returns
    -------
    dict
        The json block of ``fleet_numbers.json``.
    """
    return {"history_weeks": history_weeks, "steps": panel.step_stats}


def fleet_payload(
    stationary: StationaryReduction,
    gem: RegimeReduction,
    shock: RegimeReduction,
    *,
    gem_oracle_spend: float,
    move_size: dict[str, Any] | None,
    dark_channel: int = 2,
) -> dict[str, Any]:
    """Assemble the ``fleet_numbers.json`` payload from the reduced worlds.

    The schema is PR #20's plus a documented superset: ``meta`` gains
    ``gem_oracle_spend`` and ``move_size_panel``, each regime block gains
    ``funds_gem``, and ``dials`` values are rounded.

    Parameters
    ----------
    stationary, gem, shock : StationaryReduction, RegimeReduction
        The three reduced worlds.
    gem_oracle_spend : float
        The gem regime's oracle spend on the gem channel (for the trap
        figure's caption).
    move_size : dict, optional
        The :func:`move_size_meta` block, or None when the panel is
        unavailable.
    dark_channel : int, default 2
        The channel the data leaves dark (the aimed block's target); pass
        ``regime.gem_channel``.

    Returns
    -------
    dict
        The json payload.
    """
    dollar_anchor = int(ANNUAL_REVENUE_USD)
    sw, rpct = stationary.width, stationary.rpct
    payload: dict[str, Any] = {
        "meta": {
            "n_seeds": stationary.n_seeds,
            "waves": stationary.t_waves,
            "dollar_anchor_usd": dollar_anchor,
            "prior_width_lambda1": round(stationary.prior_width, 2),
            "annual_oracle": {
                "stationary": round(stationary.annual, 1),
                "gem": round(gem.annual, 1),
                "shock": round(shock.annual, 1),
            },
            "canonical_names": NAMES,
            "gem_oracle_spend": round(gem_oracle_spend, 1),
            "move_size_panel": move_size,
            "provenance": (
                "8-policy fleet from mmm_loop, 20 seeds x 3 worlds, tune=draws=200; "
                "regenerate with 'pixi run report'"
            ),
        },
        "stationary": {
            "policies": {
                la: {
                    "width_med": round(float(np.median(sw[la])), 1),
                    "width_iqr": [
                        round(float(np.quantile(sw[la], 0.25)), 1),
                        round(float(np.quantile(sw[la], 0.75)), 1),
                    ],
                    "regret_pct_med": round(float(np.median(rpct[la])), 2),
                    "dollars_given_up_M": round(
                        float(np.median(rpct[la])) / 100 * dollar_anchor / 1e6, 3
                    ),
                    "blur_removed_pct": round(stationary.blur[la], 0),
                    "dials": stationary.dials[la],
                }
                for la in NAMES
            },
            "counts": stationary.counts,
            "pcts": {k: round(v, 0) for k, v in stationary.pcts.items()},
            "premium_pts_directed_vs_greedy": round(stationary.premium_pts, 2),
            "premium_usd_50M": round(stationary.premium_pts / 100 * dollar_anchor),
            "payback_year_end": {
                la: [round(float(x[-1]), 2), round(float(y[-1]), 0)]
                for la, (x, y) in stationary.payback.items()
            },
            "payback_year_end_usd_k": {
                la: round(float(x[-1]) / 100 * dollar_anchor / 1e3)
                for la, (x, _) in stationary.payback.items()
            },
            "decision_ok_worst_pct": round(100 * stationary.decision_ok_worst, 0),
            "aimed": {
                la: {
                    "explore_weeks": int(len(recip)),
                    "into_dark_pct": round(100 * float(np.mean(recip == dark_channel))),
                    "bend_band_pct": round(
                        100
                        * float(np.mean(np.abs(h[recip != dark_channel] - 0.5) <= 0.2))
                        if np.any(recip != dark_channel)
                        else 0.0
                    ),
                }
                for la, (recip, h) in stationary.land.items()
            },
        },
    }
    for red in (gem, shock):
        payload[red.world] = {
            "policies": {
                la: {
                    "regret_pct_med": round(float(np.median(red.rpct[la])), 2),
                    "extra_M_vs_greedy": round(float(np.median(red.extra_m[la])), 2),
                    "beats_greedy": int(np.sum(red.regret[la] < red.regret["greedy"])),
                    "width_med": round(float(np.median(red.width[la])), 1),
                    "final_share_pct": round(float(red.share[la][-1]), 1),
                }
                for la in NAMES
            },
            "funds_gem": red.funds_gem,
        }
    return payload


def render_sheet(payload: dict[str, Any]) -> str:
    """Render the human-readable number sheet from the json payload.

    Unlike PR #20's emitter, each world's lines stay inside their own block
    and the sheet ends with a newline.

    Parameters
    ----------
    payload : dict
        The output of :func:`fleet_payload`.

    Returns
    -------
    str
        The ``fleet_numbers.txt`` content.
    """
    meta = payload["meta"]
    lines = [
        f"fleet: {meta['n_seeds']} seeds x 8 policies x 3 worlds, {meta['waves']} waves, "
        "engine=mmm_loop.explore",
        "annual oracle: "
        + ", ".join(f"{w}={v:.1f}" for w, v in meta["annual_oracle"].items()),
        f"prior 94% width on lambda_1 = {meta['prior_width_lambda1']:.2f}",
        f"dollar anchor = ${meta['dollar_anchor_usd'] / 1e6:.0f}M annual revenue",
    ]
    stat = payload["stationary"]["policies"]
    lines.append("")
    lines.append("===== stationary: terminal 94% width on lambda_1 =====")
    lines.append(
        f"{'policy':22s} {'med':>6s} {'q25':>6s} {'q75':>6s} {'regret%':>8s} {'$M/yr':>7s}"
    )
    for la in sorted(NAMES, key=lambda la: -stat[la]["width_med"]):
        p = stat[la]
        lines.append(
            f"{la:22s} {p['width_med']:6.1f} {p['width_iqr'][0]:6.1f} {p['width_iqr'][1]:6.1f} "
            f"{p['regret_pct_med']:8.2f} {p['dollars_given_up_M']:7.2f}"
        )
    lines.append("")
    lines.append("===== stationary win-counts (of 20) =====")
    for k, v in payload["stationary"]["counts"].items():
        lines.append(f"  {k:38s} {v}")
    for k, v in payload["stationary"]["pcts"].items():
        lines.append(f"  {k:38s} {v:.0f}%")
    lines.append(
        f"  directed premium over greedy: {payload['stationary']['premium_pts_directed_vs_greedy']}"
        f" pts -> ${payload['stationary']['premium_usd_50M'] / 1e3:.0f}k on $50M"
    )
    lines.append(
        "  blur removed by policy: "
        + ", ".join(f"{la}={stat[la]['blur_removed_pct']:.0f}%" for la in NAMES)
    )
    lines.append(
        "  worst decision_ok share (capped explorers + greedy): "
        f"{payload['stationary']['decision_ok_worst_pct']:.0f}% of weeks"
    )
    for world in ("gem", "shock"):
        block = payload[world]["policies"]
        lines.append("")
        lines.append(f"===== {world.upper()} =====")
        lines.append(
            f"{'policy':22s} {'regret%':>8s} {'$M vs greedy':>13s} {'beats/20':>9s} {'width':>7s}"
        )
        for la in NAMES:
            p = block[la]
            lines.append(
                f"{la:22s} {p['regret_pct_med']:8.2f} {p['extra_M_vs_greedy']:13.2f} "
                f"{p['beats_greedy']:9d} {p['width_med']:7.1f}"
            )
        lines.append(
            "  funds the gem (mean weekly spend > 2% of budget) in k/20 runs: "
            + ", ".join(f"{la}={payload[world]['funds_gem'][la]}" for la in NAMES)
        )
        lines.append(
            f"  {world} final cumulative revenue share of oracle: "
            + ", ".join(f"{la}={block[la]['final_share_pct']:.0f}%" for la in NAMES)
        )
    return "\n".join(lines) + "\n"


def write_fleet_numbers(payload: dict[str, Any], json_path, txt_path) -> None:
    """Write the number sheet as json and text.

    Parameters
    ----------
    payload : dict
        The output of :func:`fleet_payload`.
    json_path, txt_path : path-like
        Destinations for the machine and human formats.
    """
    import json
    from pathlib import Path

    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(payload, indent=2) + "\n")
    Path(txt_path).write_text(render_sheet(payload))
