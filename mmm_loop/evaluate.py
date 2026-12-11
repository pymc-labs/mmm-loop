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

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmm_loop.artifacts import canonicalize
from mmm_loop.constants import EXPLORATION, FLEET, GEM, MARKET
from mmm_loop.names import (
    Aimed,
    Count,
    Dial,
    FleetKey,
    LedgerKey,
    MoveSizeKey,
    Pct,
    PolicyLabel,
    PolicyStat,
    RegimeName,
    RunKey,
)
from mmm_loop.response import hill
from mmm_loop.worlds import Regime

NAMES = [
    PolicyLabel.GREEDY,
    PolicyLabel.THOMPSON_MATCHED,
    PolicyLabel.UCB_MATCHED,
    PolicyLabel.EPS_GREEDY,
    PolicyLabel.THOMPSON_AGGRESSIVE,
    PolicyLabel.ANNEALED_DIRECTED,
    PolicyLabel.DIRECTED,
    PolicyLabel.SPREAD,
]
"""Display order of the paper's figures and tables (not the engine order)."""

ACTIVE = [la for la in NAMES if la != PolicyLabel.SPREAD]
"""The seven policies that follow the model (spread ignores it)."""

AIMED_POLICIES = (PolicyLabel.EPS_GREEDY, PolicyLabel.DIRECTED)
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
    r0 = runs[0].get(PolicyLabel.GREEDY)
    if r0 is None:
        raise ValueError("oracle_path needs the greedy record of the first seed")
    t = int(np.asarray(r0[RunKey.REVENUE]).shape[0])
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
        la: np.stack(
            [np.cumsum(oracle - np.asarray(r[la][RunKey.REVENUE])) for r in seeds]
        )
        for la in NAMES
    }


def _per_seed(runs: list[dict[str, dict]], extract) -> dict[str, NDArray[np.float64]]:
    return {la: np.array([extract(r[la]) for r in runs]) for la in NAMES}


def _dollars(
    regret: dict[str, NDArray], annual: float
) -> dict[str, NDArray[np.float64]]:
    # Paired per-seed dollars over greedy (all policies share a seed's noise).
    return {
        la: (regret[PolicyLabel.GREEDY] - regret[la])
        / annual
        * MARKET.annual_revenue_usd
        / 1e6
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
    width = _per_seed(seeds, lambda r: r[RunKey.CI_LAMBDA][-1, 0])
    cum = _cum_regret(seeds, oracle)
    regret = {la: cum[la][:, -1] for la in NAMES}
    rpct = {la: 100.0 * regret[la] / annual for la in NAMES}
    extra_m = _dollars(regret, annual)
    width_traj = {
        la: np.stack([r[la][RunKey.CI_LAMBDA][:, 0] for r in seeds]) for la in NAMES
    }

    def cnt(a: NDArray, b: NDArray) -> int:
        return int(np.sum(a < b))

    def pct_tighter(a: str, b: str) -> float:
        return float(np.median(100 * (1 - width[a] / width[b])))

    greedy, eps, directed = (
        PolicyLabel.GREEDY,
        PolicyLabel.EPS_GREEDY,
        PolicyLabel.DIRECTED,
    )
    matched, annealed = PolicyLabel.THOMPSON_MATCHED, PolicyLabel.ANNEALED_DIRECTED
    ucb, aggressive = PolicyLabel.UCB_MATCHED, PolicyLabel.THOMPSON_AGGRESSIVE
    counts = {
        Count.DIRECTED_TIGHTER_THAN_EPS: cnt(width[directed], width[eps]),
        Count.DIRECTED_TIGHTER_THAN_GREEDY: cnt(width[directed], width[greedy]),
        Count.EPS_TIGHTER_THAN_GREEDY: cnt(width[eps], width[greedy]),
        Count.UCB_TIGHTER_THAN_GREEDY: cnt(width[ucb], width[greedy]),
        Count.MATCHED_TIGHTER_THAN_GREEDY: cnt(width[matched], width[greedy]),
        Count.ANNEALED_TIGHTER_THAN_GREEDY: cnt(width[annealed], width[greedy]),
        Count.DIRECTED_TIGHTER_THAN_MATCHED: cnt(width[directed], width[matched]),
        Count.ANNEALED_TIGHTER_THAN_DIRECTED: cnt(width[annealed], width[directed]),
        Count.ANNEALED_CHEAPER_THAN_DIRECTED: cnt(regret[annealed], regret[directed]),
        Count.UCB_CHEAPER_THAN_GREEDY: cnt(regret[ucb], regret[greedy]),
        Count.MATCHED_EARNS_MORE_THAN_DIRECTED: cnt(regret[matched], regret[directed]),
        Count.AGGRESSIVE_EARNS_MORE_THAN_EPS: cnt(regret[aggressive], regret[eps]),
        Count.AGGRESSIVE_EARNS_MORE_THAN_DIRECTED: cnt(
            regret[aggressive], regret[directed]
        ),
    }
    pcts = {
        Pct.DIRECTED_VS_EPS_PCT_TIGHTER: pct_tighter(directed, eps),
        Pct.DIRECTED_VS_GREEDY_PCT_TIGHTER: pct_tighter(directed, greedy),
        Pct.DIRECTED_VS_MATCHED_PCT_TIGHTER: pct_tighter(directed, matched),
        Pct.SPREAD_VS_GREEDY_PCT_TIGHTER: pct_tighter(PolicyLabel.SPREAD, greedy),
    }
    w_active = np.stack([width[la] for la in ACTIVE])
    winners = np.array(ACTIVE)[w_active.argmin(axis=0)]  # ties break by ACTIVE order
    counts[Count.DIRECTED_FAMILY_SHARPEST_OF_ACTIVE] = int(
        np.sum((winners == directed) | (winners == annealed))
    )
    counts[Count.GREEDY_BLURRIEST_OF_ACTIVE] = int(
        np.sum(np.array(ACTIVE)[w_active.argmax(axis=0)] == greedy)
    )

    dials: dict[str, dict[str, Any]] = {}
    for la in NAMES:
        ex = np.stack([r[la][RunKey.EXPLORED] for r in seeds])
        u = np.stack([r[la][RunKey.U_T] for r in seeds])
        eps_t = np.stack([r[la][RunKey.EPS_T] for r in seeds])
        if not ex.any():
            dials[la] = {
                Dial.EXPLORE_RATE: 0.0,
                Dial.LARGE_STEP_SHARE: None,
                Dial.EPS_MEAN: 0.0,
            }
            continue
        mid = ex.shape[1] // 2
        dials[la] = {
            Dial.EXPLORE_RATE: round(float(ex.mean()), 4),
            Dial.LARGE_STEP_SHARE: round(
                100.0 * float(np.mean(u[ex] >= EXPLORATION.anneal_step_u)), 2
            ),
            Dial.EPS_MEAN: round(float(eps_t.mean()), 4),
            Dial.MOVES_TOTAL: int(ex.sum()),
            Dial.MOVES_FIRST_HALF: int(ex[:, :mid].sum()),
            Dial.MOVES_SECOND_HALF: int(ex[:, mid:].sum()),
        }

    payback = {}
    for la in (greedy, directed):
        xs = 100.0 * cum[la] / annual
        ys = np.stack(
            [100.0 * (1.0 - r[la][RunKey.CI_LAMBDA][:, 0] / prior_width) for r in seeds]
        )
        payback[la] = (np.median(xs, axis=0), np.median(ys, axis=0))
    blur = {
        la: float(np.median(100.0 * (1.0 - width[la] / prior_width))) for la in NAMES
    }
    # Paired per-seed median, the same convention as _dollars and the gem/shock
    # extra_M_vs_greedy figures (all policies share a seed's noise stream).
    premium_pts = float(np.median(rpct[directed] - rpct[greedy]))
    ok_min = min(
        float(r[la][RunKey.DECISION_OK].mean())
        for la in ACTIVE
        if la != aggressive
        for r in seeds
    )

    world = regime.world
    land = {}
    for la in AIMED_POLICIES:
        moves = np.concatenate(
            [r[la][RunKey.MOVE][r[la][RunKey.EXPLORED]] for r in seeds]
        )
        spends = np.concatenate(
            [r[la][RunKey.SPEND][r[la][RunKey.EXPLORED]] for r in seeds]
        )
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
        anneal_eps=np.stack([r[annealed][RunKey.EPS_T] for r in seeds]),
        anneal_u=np.stack([r[annealed][RunKey.U_T] for r in seeds]),
        anneal_explored=np.stack([r[annealed][RunKey.EXPLORED] for r in seeds]),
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
    width = _per_seed(seeds, lambda r: r[RunKey.CI_LAMBDA][-1, 0])
    cum = _cum_regret(seeds, oracle)
    regret = {la: cum[la][:, -1] for la in NAMES}
    rpct = {la: 100.0 * regret[la] / annual for la in NAMES}
    extra_m = _dollars(regret, annual)
    gem_spend_med = {
        la: np.median(
            np.stack([np.asarray(r[la][RunKey.SPEND])[:, gem_ch] for r in seeds]),
            axis=0,
        )
        for la in NAMES
    }
    cum_oracle = np.cumsum(oracle)
    share = {
        la: 100.0
        * np.median(
            np.stack(
                [
                    np.cumsum(np.asarray(r[la][RunKey.REVENUE])) / cum_oracle
                    for r in seeds
                ]
            ),
            axis=0,
        )
        for la in NAMES
    }
    funds_gem = {
        la: int(
            np.sum(
                np.stack(
                    [np.asarray(r[la][RunKey.SPEND])[:, gem_ch] for r in seeds]
                ).mean(axis=1)
                > FLEET.gem_funded_mean_frac * budget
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
    usd_per_unit = MARKET.annual_revenue_usd / annual_units
    # Regret is recomputed from the oracle-free revenue log rather than read
    # from the stored cum_regret, so records produced before the oracle
    # battery fix reduce against the corrected oracle too.
    greedy_cr = annual_units - float(
        np.sum(np.asarray(runs[PolicyLabel.GREEDY][RunKey.REVENUE]))
    )
    rows = {}
    for label, record in runs.items():
        cr = annual_units - float(np.sum(np.asarray(record[RunKey.REVENUE])))
        rows[label] = {
            LedgerKey.CUM_REGRET_UNITS: cr,
            LedgerKey.REGRET_PCT_OF_ORACLE: 100.0 * cr / annual_units,
            LedgerKey.REGRET_USD: cr * usd_per_unit,
            LedgerKey.EARNED_USD: MARKET.annual_revenue_usd - cr * usd_per_unit,
            LedgerKey.EXTRA_VS_GREEDY_USD: (greedy_cr - cr) * usd_per_unit,
            LedgerKey.GEM_TERMINAL_SPEND: float(
                record[RunKey.SPEND][-1, regime.gem_channel]
            ),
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
    for frac in EXPLORATION.transfer_step_fracs:
        i = int(np.argmin(np.abs(deltas_used - frac * budget)))
        step_stats[f"{frac:.2f}"] = {
            MoveSizeKey.GAIN_SHARE_PCT: round(100.0 * float(gain_share[i]), 1),
            MoveSizeKey.WEEKLY_COST_PCT: round(float(cost[i]), 2),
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
    return {
        MoveSizeKey.HISTORY_WEEKS: history_weeks,
        MoveSizeKey.STEPS: panel.step_stats,
    }


def fleet_payload(
    stationary: StationaryReduction,
    gem: RegimeReduction,
    shock: RegimeReduction,
    *,
    gem_oracle_spend: float,
    move_size: dict[str, Any] | None,
    dark_channel: int = GEM.channel,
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
    dark_channel : int, default ``GEM.channel``
        The channel the data leaves dark (the aimed block's target); pass
        ``regime.gem_channel``.

    Returns
    -------
    dict
        The json payload.
    """
    dollar_anchor = int(MARKET.annual_revenue_usd)
    sw, rpct = stationary.width, stationary.rpct
    payload: dict[str, Any] = {
        FleetKey.META: {
            FleetKey.N_SEEDS: stationary.n_seeds,
            FleetKey.WAVES: stationary.t_waves,
            FleetKey.DOLLAR_ANCHOR_USD: dollar_anchor,
            FleetKey.PRIOR_WIDTH_LAMBDA1: round(stationary.prior_width, 2),
            FleetKey.ANNUAL_ORACLE: {
                RegimeName.STATIONARY: round(stationary.annual, 1),
                RegimeName.GEM: round(gem.annual, 1),
                RegimeName.SHOCK: round(shock.annual, 1),
            },
            FleetKey.CANONICAL_NAMES: NAMES,
            FleetKey.GEM_ORACLE_SPEND: round(gem_oracle_spend, 1),
            FleetKey.MOVE_SIZE_PANEL: move_size,
            FleetKey.PROVENANCE: (
                "8-policy fleet from mmm_loop, 20 seeds x 3 worlds, tune=draws=200; "
                "regenerate with 'pixi run report'"
            ),
        },
        RegimeName.STATIONARY: {
            FleetKey.POLICIES: {
                la: {
                    PolicyStat.WIDTH_MED: round(float(np.median(sw[la])), 1),
                    PolicyStat.WIDTH_IQR: [
                        round(float(np.quantile(sw[la], 0.25)), 1),
                        round(float(np.quantile(sw[la], 0.75)), 1),
                    ],
                    PolicyStat.REGRET_PCT_MED: round(float(np.median(rpct[la])), 2),
                    PolicyStat.DOLLARS_GIVEN_UP_M: round(
                        float(np.median(rpct[la])) / 100 * dollar_anchor / 1e6, 3
                    ),
                    PolicyStat.BLUR_REMOVED_PCT: round(stationary.blur[la], 0),
                    PolicyStat.DIALS: stationary.dials[la],
                }
                for la in NAMES
            },
            FleetKey.COUNTS: stationary.counts,
            FleetKey.PCTS: {k: round(v, 0) for k, v in stationary.pcts.items()},
            FleetKey.PREMIUM_PTS_DIRECTED_VS_GREEDY: round(stationary.premium_pts, 2),
            FleetKey.PREMIUM_USD_50M: round(
                stationary.premium_pts / 100 * dollar_anchor
            ),
            FleetKey.PAYBACK_YEAR_END: {
                la: [round(float(x[-1]), 2), round(float(y[-1]), 0)]
                for la, (x, y) in stationary.payback.items()
            },
            FleetKey.PAYBACK_YEAR_END_USD_K: {
                la: round(float(x[-1]) / 100 * dollar_anchor / 1e3)
                for la, (x, _) in stationary.payback.items()
            },
            FleetKey.DECISION_OK_WORST_PCT: round(
                100 * stationary.decision_ok_worst, 0
            ),
            FleetKey.AIMED: {
                la: {
                    Aimed.EXPLORE_WEEKS: int(len(recip)),
                    Aimed.INTO_DARK_PCT: round(
                        100 * float(np.mean(recip == dark_channel))
                    ),
                    Aimed.BEND_BAND_PCT: round(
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
            FleetKey.POLICIES: {
                la: {
                    PolicyStat.REGRET_PCT_MED: round(float(np.median(red.rpct[la])), 2),
                    PolicyStat.EXTRA_M_VS_GREEDY: round(
                        float(np.median(red.extra_m[la])), 2
                    ),
                    PolicyStat.BEATS_GREEDY: int(
                        np.sum(red.regret[la] < red.regret[PolicyLabel.GREEDY])
                    ),
                    PolicyStat.WIDTH_MED: round(float(np.median(red.width[la])), 1),
                    PolicyStat.FINAL_SHARE_PCT: round(float(red.share[la][-1]), 1),
                }
                for la in NAMES
            },
            FleetKey.FUNDS_GEM: red.funds_gem,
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
    meta = payload[FleetKey.META]
    lines = [
        f"fleet: {meta[FleetKey.N_SEEDS]} seeds x 8 policies x 3 worlds, "
        f"{meta[FleetKey.WAVES]} waves, engine=mmm_loop.explore",
        "annual oracle: "
        + ", ".join(f"{w}={v:.1f}" for w, v in meta[FleetKey.ANNUAL_ORACLE].items()),
        f"prior 94% width on lambda_1 = {meta[FleetKey.PRIOR_WIDTH_LAMBDA1]:.2f}",
        f"dollar anchor = ${meta[FleetKey.DOLLAR_ANCHOR_USD] / 1e6:.0f}M annual revenue",
    ]
    stationary = payload[RegimeName.STATIONARY]
    stat = stationary[FleetKey.POLICIES]
    lines.append("")
    lines.append("===== stationary: terminal 94% width on lambda_1 =====")
    lines.append(
        f"{'policy':22s} {'med':>6s} {'q25':>6s} {'q75':>6s} {'regret%':>8s} {'$M/yr':>7s}"
    )
    for la in sorted(NAMES, key=lambda la: -stat[la][PolicyStat.WIDTH_MED]):
        p = stat[la]
        iqr = p[PolicyStat.WIDTH_IQR]
        lines.append(
            f"{la:22s} {p[PolicyStat.WIDTH_MED]:6.1f} {iqr[0]:6.1f} {iqr[1]:6.1f} "
            f"{p[PolicyStat.REGRET_PCT_MED]:8.2f} {p[PolicyStat.DOLLARS_GIVEN_UP_M]:7.2f}"
        )
    lines.append("")
    lines.append("===== stationary win-counts (of 20) =====")
    for k, v in stationary[FleetKey.COUNTS].items():
        lines.append(f"  {k:38s} {v}")
    for k, v in stationary[FleetKey.PCTS].items():
        lines.append(f"  {k:38s} {v:.0f}%")
    lines.append(
        "  directed premium over greedy: "
        f"{stationary[FleetKey.PREMIUM_PTS_DIRECTED_VS_GREEDY]}"
        f" pts -> ${stationary[FleetKey.PREMIUM_USD_50M] / 1e3:.0f}k on $50M"
    )
    lines.append(
        "  blur removed by policy: "
        + ", ".join(
            f"{la}={stat[la][PolicyStat.BLUR_REMOVED_PCT]:.0f}%" for la in NAMES
        )
    )
    lines.append(
        "  worst decision_ok share (capped explorers + greedy): "
        f"{stationary[FleetKey.DECISION_OK_WORST_PCT]:.0f}% of weeks"
    )
    for world in (RegimeName.GEM, RegimeName.SHOCK):
        block = payload[world][FleetKey.POLICIES]
        lines.append("")
        lines.append(f"===== {world.upper()} =====")
        lines.append(
            f"{'policy':22s} {'regret%':>8s} {'$M vs greedy':>13s} {'beats/20':>9s} {'width':>7s}"
        )
        for la in NAMES:
            p = block[la]
            lines.append(
                f"{la:22s} {p[PolicyStat.REGRET_PCT_MED]:8.2f} "
                f"{p[PolicyStat.EXTRA_M_VS_GREEDY]:13.2f} "
                f"{p[PolicyStat.BEATS_GREEDY]:9d} {p[PolicyStat.WIDTH_MED]:7.1f}"
            )
        lines.append(
            "  funds the gem (mean weekly spend > 2% of budget) in k/20 runs: "
            + ", ".join(
                f"{la}={payload[world][FleetKey.FUNDS_GEM][la]}" for la in NAMES
            )
        )
        lines.append(
            f"  {world} final cumulative revenue share of oracle: "
            + ", ".join(
                f"{la}={block[la][PolicyStat.FINAL_SHARE_PCT]:.0f}%" for la in NAMES
            )
        )
    return "\n".join(lines) + "\n"


def write_fleet_numbers(
    payload: dict[str, Any], json_path: Path | str, txt_path: Path | str
) -> None:
    """Write the number sheet as json and text.

    Parameters
    ----------
    payload : dict
        The output of :func:`fleet_payload`.
    json_path, txt_path : pathlib.Path or str
        Destinations for the machine and human formats.
    """
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(payload, indent=2) + "\n")
    Path(txt_path).write_text(render_sheet(payload))
