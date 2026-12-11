"""Every figure of the white paper and the notebooks, from reduced data.

One generator per figure. Paper figures (the :data:`PAPER_FIGURES` set) are
written by ``python -m mmm_loop.report`` into ``docs/white_paper/figures/``
through :func:`save_figure`, which fails loudly when any label falls off the
canvas; notebook-only figures are displayed inline and never written there.

All figures render under the ``arviz-darkgrid`` style: call :func:`style`
once per process before drawing (the report CLI and both notebooks do), and
build multi-axes figures with ``layout="constrained"`` so labels never
overlap the plot.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from mmm_loop.constants import EXPLORATION, MARKET
from mmm_loop.evaluate import NAMES, MoveSizePanel, RegimeReduction, StationaryReduction
from mmm_loop.names import FigureName, Group, MMMVar, PolicyLabel, RunKey
from mmm_loop.response import hill
from mmm_loop.worlds import Regime

COLORS = {
    PolicyLabel.GREEDY: "C7",
    PolicyLabel.THOMPSON_AGGRESSIVE: "C0",
    PolicyLabel.EPS_GREEDY: "C1",
    PolicyLabel.DIRECTED: "C3",
    PolicyLabel.SPREAD: "C2",
    PolicyLabel.THOMPSON_MATCHED: "C9",
    PolicyLabel.ANNEALED_DIRECTED: "C4",
    PolicyLabel.UCB_MATCHED: "C6",
}
"""Per-policy colors; single styling source of paper and notebooks."""

LS = {
    PolicyLabel.THOMPSON_MATCHED: "--",
    PolicyLabel.ANNEALED_DIRECTED: "--",
    PolicyLabel.UCB_MATCHED: "-.",
}
"""Per-policy line styles (solid unless listed)."""

GLOSS = {
    PolicyLabel.GREEDY: "no exploration",
    PolicyLabel.SPREAD: "measurement ceiling",
    PolicyLabel.EPS_GREEDY: "unaimed",
    PolicyLabel.DIRECTED: "aimed at learning",
    PolicyLabel.ANNEALED_DIRECTED: "aimed, annealed rate",
    PolicyLabel.THOMPSON_MATCHED: "aimed at revenue",
    PolicyLabel.UCB_MATCHED: "aimed at revenue via optimism",
    PolicyLabel.THOMPSON_AGGRESSIVE: "uncapped",
}
"""The plain-language tag the paper attaches to each policy name."""

PAPER_FIGURES = (
    FigureName.SATURATION_CURVES,
    FigureName.POLICY_COMPARISON,
    FigureName.AIMED_VS_UNAIMED,
    FigureName.REGRET_TRADEOFF,
    FigureName.PAYBACK_CURVE,
    FigureName.DOLLARS_PAYBACK,
    FigureName.MOVE_SIZE_ANNEALING,
    FigureName.GEM_SPEND,
    FigureName.EARN_CURVE,
    FigureName.DOLLARS_BAR,
    FigureName.SHOCK_TRAJECTORY,
    FigureName.CURVE_PROBE_SCHEMATIC,
    FigureName.INFORMATIVENESS,
    FigureName.LEARNING_BAND_COLLAPSE,
)
"""The fourteen figures the white paper embeds, in order of appearance."""

DOLLAR_ANCHOR = MARKET.annual_revenue_usd


def style() -> None:
    """Apply the study's plotting style (arviz-darkgrid plus label sizing).

    arviz-darkgrid sizes axis labels for a full-width notebook figure; the
    paper's figures are roughly half that size, so one smaller label size is
    set for every figure. Darkgrid also turns constrained layout on globally,
    which :func:`save_figure`'s clip detector is calibrated against.
    """
    import arviz as az

    az.style.use("arviz-darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        }
    )


def _drawn_texts(fig: matplotlib.figure.Figure) -> list:
    """Every text artist the renderer will actually put on the canvas.

    Tick labels for locations the axis limits exclude stay alive as artists
    at stale positions; they are never drawn, so they must not count as
    clipped. Staleness is judged in display space (is the label's center
    inside the axes span, plus a pixel of slack?) because a secondary axis
    reports its tick locations in its own units, which the parent's view
    interval cannot be compared against.
    """
    from matplotlib.text import Text

    stale = set()
    axes = list(fig.axes)
    for ax in fig.axes:
        # Secondary axes live in child_axes, not fig.axes; without this their
        # undrawn tick labels would be checked at stale positions.
        axes.extend(getattr(ax, "child_axes", []))
    for ax in axes:
        bb = ax.get_window_extent()
        for axis, lo, hi in (
            (ax.xaxis, bb.x0, bb.x1),
            (ax.yaxis, bb.y0, bb.y1),
        ):
            along_x = axis is ax.xaxis
            for label in axis.get_ticklabels():
                e = label.get_window_extent()
                center = (e.x0 + e.x1) / 2 if along_x else (e.y0 + e.y1) / 2
                if not lo - 1 <= center <= hi + 1:
                    stale.add(id(label))
    return [
        t
        for t in fig.findobj(Text)
        if id(t) not in stale and t.get_visible() and t.get_text().strip()
    ]


_OVERLAP_FRAC = 0.20
"""Pairwise overlap tolerance: flag when the bbox intersection exceeds this
fraction of the smaller bbox's area (mere adjacency of tick labels is fine)."""


def _overlapping_pairs(texts: list[Any]) -> list[tuple[str, str]]:
    """Label pairs whose drawn bboxes materially overlap.

    A pair counts only when the intersection exceeds ``_OVERLAP_FRAC`` of the
    smaller bbox's area, so tick labels that merely touch stay legal. Two
    exemptions: a pair with the same text at (near) the same position renders
    as one label (twin axes redraw the shared axis's ticks in place), and
    rotated text is skipped entirely because its axis-aligned bbox overstates
    the drawn glyphs.
    """
    extents = []
    for t in texts:
        if t.get_rotation() % 180 != 0:
            continue
        e = t.get_window_extent()
        if e.width <= 0 or e.height <= 0:
            continue
        extents.append((t, e))
    bad = []
    for a in range(len(extents)):
        ta, ea = extents[a]
        for b in range(a + 1, len(extents)):
            tb, eb = extents[b]
            ix = min(ea.x1, eb.x1) - max(ea.x0, eb.x0)
            iy = min(ea.y1, eb.y1) - max(ea.y0, eb.y0)
            if ix <= 0 or iy <= 0:
                continue
            if (
                ta.get_text() == tb.get_text()
                and abs(ea.x0 - eb.x0) <= 1
                and abs(ea.y0 - eb.y0) <= 1
            ):
                continue
            smaller = min(ea.width * ea.height, eb.width * eb.height)
            if ix * iy > _OVERLAP_FRAC * smaller:
                bad.append((ta.get_text(), tb.get_text()))
    return bad


def save_figure(
    fig: matplotlib.figure.Figure, path: Path | str, dpi: int = 160
) -> None:
    """Save a figure, or fail loudly on a clipped or overlapping label.

    Constrained layout sizes the axes so labels fit, but it cannot shrink a
    label longer than the figure is tall and it does not see secondary axes
    at all; both failures are silent clips. Two labels drawn over each other
    are just as unreadable and no layout engine reports them. Every paper
    figure goes through here so a clipped or overlapping label is a build
    error instead of something a reader spots in the PDF.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save (closed afterwards).
    path : path-like
        Destination file.
    dpi : int, default 160
        Raster resolution.

    Raises
    ------
    RuntimeError
        If any drawn label straddles the canvas edge, or two drawn labels
        overlap by more than ``_OVERLAP_FRAC`` of the smaller one's bbox
        (legend-internal pairs excluded; the legend lays its own texts out).
    """
    from matplotlib.legend import Legend
    from matplotlib.text import Text

    fig.canvas.draw()
    canvas = fig.bbox
    clipped = []
    texts = _drawn_texts(fig)
    for t in texts:
        e = t.get_window_extent()
        overflows = (
            e.x0 < canvas.x0 - 1
            or e.y0 < canvas.y0 - 1
            or e.x1 > canvas.x1 + 1
            or e.y1 > canvas.y1 + 1
        )
        # A label that straddles an edge is the bug; one sitting wholly off
        # the canvas is an undrawn artist _drawn_texts could not classify.
        if overflows and canvas.overlaps(e):
            clipped.append(t.get_text())
    if clipped:
        raise RuntimeError(f"{path}: these labels do not fit the canvas: {clipped}")
    legend_texts = {
        id(t) for legend in fig.findobj(Legend) for t in legend.findobj(Text)
    }
    overlapping = _overlapping_pairs([t for t in texts if id(t) not in legend_texts])
    if overlapping:
        raise RuntimeError(f"{path}: these label pairs overlap: {overlapping}")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _sty(la: str, lw: float = 2) -> dict[str, Any]:
    return dict(color=COLORS[la], ls=LS.get(la, "-"), lw=lw, label=la)


def _dollar_secondary_x(ax, unit: str = "M") -> Any:
    scale = 1e6 if unit == "M" else 1e3
    sec = ax.secondary_xaxis(
        "top",
        functions=(
            lambda p: p / 100 * DOLLAR_ANCHOR / scale,
            lambda d: d * scale / DOLLAR_ANCHOR * 100,
        ),
    )
    sec.set_xlabel(
        f"the same, in dollars on a \\${DOLLAR_ANCHOR / 1e6:.0f}M business (\\${unit}/yr)"
    )
    return sec


# --------------------------------------------------------------------------
# paper figures, stationary regime
# --------------------------------------------------------------------------
def saturation_curves(regime: Regime) -> matplotlib.figure.Figure:
    """The six true Hill curves with the oracle operating points (fig-saturation).

    Parameters
    ----------
    regime : Regime
        Supplies the true curves and the oracle spend.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    world = regime.world
    s_oracle = regime.oracle_pre[0]
    s_grid = np.linspace(0.0, world.budget, 400)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharex=True)
    for c, ax in enumerate(axes.ravel()):
        ax.plot(s_grid, hill(s_grid, world.beta[c], world.alpha[c], world.lam[c]))
        ax.axvline(world.lam[c], color="C2", ls=":", label=r"$\lambda_c$")
        r_star = hill(s_oracle[c], world.beta[c], world.alpha[c], world.lam[c])
        ax.plot(s_oracle[c], r_star, "o", color="C3", ms=8, label=r"one-shot $s^*_c$")
        ax.set_title(f"{world.channels[c]} " + rf"($\alpha={world.alpha[c]:.1f}$)")
        if c == 0:
            ax.legend()
    fig.suptitle(
        "The optimizer parks each channel at one operating point",
        fontsize=18,
        fontweight="bold",
    )
    fig.supxlabel(r"weekly channel spend $s_c$ (budget units)")
    fig.supylabel(r"steady-state revenue contribution $r_c(s_c)$")
    return fig


def policy_comparison(stat: StationaryReduction) -> matplotlib.figure.Figure:
    """Median identification trajectories across re-runs (fig-policies).

    Parameters
    ----------
    stat : StationaryReduction
        The reduced stationary fleet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    waves = np.arange(1, stat.t_waves + 1)
    fig, ax = plt.subplots(figsize=(12, 7))
    for la in (PolicyLabel.GREEDY, PolicyLabel.DIRECTED, PolicyLabel.SPREAD):
        q1, q3 = np.quantile(stat.width_traj[la], [0.25, 0.75], axis=0)
        ax.fill_between(waves, q1, q3, color=COLORS[la], alpha=0.15)
    for la in NAMES:
        ax.plot(waves, np.median(stat.width_traj[la], axis=0), **_sty(la))
    ax.axhline(
        stat.prior_width, color="gray", ls=":", label="prior width (before any data)"
    )
    ax.set(
        xlabel="week of the closed loop",
        ylabel=r"$94\%$ interval width on $\lambda_1$ (half-saturation of ch1)",
    )
    fig.legend(loc="outside lower center", ncol=3)
    ax.set_title(
        f"Identification of the flagship channel across {stat.n_seeds} re-runs",
        fontsize=17,
        fontweight="bold",
    )
    return fig


def aimed_vs_unaimed(
    stat: StationaryReduction, regime: Regime
) -> matplotlib.figure.Figure:
    """Who receives the moved slice, and where it lands on the curve (fig-aimed).

    Parameters
    ----------
    stat : StationaryReduction
        The reduced stationary fleet.
    regime : Regime
        The stationary regime (supplies the channel names).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    world = regime.world
    gem_ch = regime.gem_channel
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    bw = 0.38
    for off, la in (
        (-bw / 2, PolicyLabel.EPS_GREEDY),
        (bw / 2, PolicyLabel.DIRECTED),
    ):
        recip = stat.land[la][0]
        share = 100.0 * np.bincount(recip, minlength=world.n_channels) / len(recip)
        axes[0].bar(
            np.arange(world.n_channels) + off,
            share,
            bw,
            color=COLORS[la],
            label=f"{la} ({GLOSS[la]})",
        )
    axes[0].set_xticks(np.arange(world.n_channels), world.channels)
    axes[0].set(
        xlabel="recipient channel",
        ylabel=r"share of explore weeks receiving the slice ($\%$)",
    )
    axes[0].set_title("who receives the moved slice")
    axes[0].legend()
    for la in (PolicyLabel.EPS_GREEDY, PolicyLabel.DIRECTED):
        axes[1].hist(
            stat.land[la][1],
            bins=np.linspace(0, 1, 26),
            density=True,
            alpha=0.55,
            color=COLORS[la],
            label=f"{la} ({GLOSS[la]})",
        )
    axes[1].axvline(0.5, color="C2", ls=":", lw=2, label=r"the bend ($h=0.5$)")
    axes[1].set(
        xlabel=r"recipient's landing position on its curve, $h = r_c/\beta_c$",
        ylabel="density over explore weeks",
    )
    axes[1].set_title("where the recipient lands on its own curve")
    axes[1].legend()
    fig.suptitle(
        f"Where the exploration landed: aimed versus unaimed transfers "
        f"(pooled over {stat.n_seeds} re-runs)",
        fontsize=18,
        fontweight="bold",
    )
    del gem_ch
    return fig


def regret_tradeoff(stat: StationaryReduction) -> matplotlib.figure.Figure:
    """Cost paid versus identification bought, per policy (fig-cost).

    Parameters
    ----------
    stat : StationaryReduction
        The reduced stationary fleet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(11, 6.8))
    for la in NAMES:
        ax.scatter(
            stat.rpct[la], stat.width[la], color=COLORS[la], s=16, alpha=0.30, zorder=2
        )
        x, y = np.median(stat.rpct[la]), np.median(stat.width[la])
        ax.scatter(
            x,
            y,
            color=COLORS[la],
            marker="D",
            s=130,
            edgecolor="k",
            linewidth=0.6,
            zorder=4,
            label=f"{la} ({GLOSS[la]})",
        )
    ax.set_xscale("log")
    ticks = [0.6, 0.8, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.set(
        xlabel="revenue given up over the year (% of annual revenue, log scale)",
        ylabel=r"terminal $94\%$ interval width on $\lambda_1$ (lower = sharper)",
    )
    sec = ax.secondary_xaxis(
        "top",
        functions=(
            lambda p: p / 100 * DOLLAR_ANCHOR / 1e6,
            lambda d: d * 1e6 / DOLLAR_ANCHOR * 100,
        ),
    )
    sec.set_xlabel(
        f"the same cost in dollars on a \\${DOLLAR_ANCHOR / 1e6:.0f}M business (\\$M/yr)"
    )
    sec.set_xticks([0.3, 0.5, 0.75, 1, 2.5, 5, 8])
    sec.set_xticklabels(
        [r"\$0.3M", r"\$0.5M", r"\$0.75M", r"\$1M", r"\$2.5M", r"\$5M", r"\$8M"]
    )
    fig.legend(loc="outside lower center", ncol=3, fontsize=9)
    ax.set_title(
        "What each policy paid and what it learned (down-left is better)",
        fontsize=17,
        fontweight="bold",
    )
    return fig


def payback_curve(stat: StationaryReduction) -> matplotlib.figure.Figure:
    """Identification bought per point of revenue given up (fig-payback).

    Parameters
    ----------
    stat : StationaryReduction
        The reduced stationary fleet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    marks = [12, 25, 38, 51]
    for la in (PolicyLabel.GREEDY, PolicyLabel.DIRECTED):
        x, y = stat.payback[la]
        ax.plot(x, y, color=COLORS[la], lw=2.2, label=f"{la} ({GLOSS[la]})")
        ax.scatter(x[marks], y[marks], color=COLORS[la], s=45, zorder=3)
        for wk in marks:
            ax.annotate(
                f"w{wk + 1}",
                (x[wk], y[wk]),
                textcoords="offset points",
                xytext=(6, -4),
                fontsize=13,
            )
    for la, (x, y) in stat.payback.items():
        ax.annotate(
            f"${x[-1] / 100 * DOLLAR_ANCHOR / 1e3:.0f}k/yr",
            (x[-1], y[-1]),
            textcoords="offset points",
            xytext=(-4, 10),
            fontsize=12,
            color=COLORS[la],
            fontweight="bold",
            ha="right",
        )
    xt = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{t:g}%" for t in xt])
    ax.set(
        xlabel="cumulative revenue given up to date (% of annual revenue)",
        ylabel=r"identification bought (% of the prior $\lambda_1$ width eliminated)",
    )
    sec = _dollar_secondary_x(ax, unit="k")
    del sec
    ax.legend(loc="lower right")
    ax.set_title(
        "The payback curve: identification bought per point of revenue given up",
        fontsize=17,
        fontweight="bold",
    )
    return fig


def dollars_payback(stat: StationaryReduction) -> matplotlib.figure.Figure:
    """The cost of each loop in dollars, and the premium across scales (fig-dollars).

    Parameters
    ----------
    stat : StationaryReduction
        The reduced stationary fleet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    pols = [PolicyLabel.GREEDY, PolicyLabel.THOMPSON_MATCHED, PolicyLabel.DIRECTED]
    dnames = [
        "greedy\n(just optimize)",
        "matched Thompson\n(aimed at revenue)",
        "directed\n(aimed at learning)",
    ]
    axd = axes[0]
    dollars = [float(np.median(stat.rpct[p])) / 100 * DOLLAR_ANCHOR / 1e3 for p in pols]
    axd.bar(np.arange(3), dollars, 0.55, color=[COLORS[p] for p in pols])
    for xi, p, d in zip(range(3), pols, dollars):
        axd.text(
            xi,
            d + 8,
            f"\\${d:,.0f}k\n({np.median(stat.rpct[p]):.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=COLORS[p],
            fontweight="bold",
        )
        axd.text(
            xi,
            6,
            f"{stat.blur[p]:.0f}% blur\nremoved",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="white",
        )
    axd.set_xticks(np.arange(3))
    axd.set_xticklabels(dnames, fontsize=8.5)
    axd.set_ylabel(r"annual revenue given up (\$k/yr)")
    axd.set_ylim(0, max(dollars) * 1.35)
    rot = float(np.median(stat.rpct[PolicyLabel.SPREAD]))
    axd.set_title(
        f"What each loop costs on \\${DOLLAR_ANCHOR / 1e6:.0f}M/yr\n"
        f"(constant rotation is off-scale: {rot:.0f}% = "
        f"\\${rot / 100 * DOLLAR_ANCHOR / 1e6:.1f}M/yr, never run it)",
        fontsize=9,
    )
    axd.spines[["top", "right"]].set_visible(False)
    axr = axes[1]
    scales = [10_000_000, 50_000_000, 200_000_000]
    prem = [stat.premium_pts / 100 * sc / 1e3 for sc in scales]
    axr.bar(np.arange(3), prem, 0.55, color=COLORS[PolicyLabel.DIRECTED])
    for xi, pr in zip(range(3), prem):
        axr.text(
            xi,
            pr + max(prem) * 0.02,
            f"\\${pr:,.0f}k/yr",
            ha="center",
            va="bottom",
            fontsize=9,
            color=COLORS[PolicyLabel.DIRECTED],
            fontweight="bold",
        )
    axr.set_xticks(np.arange(3))
    axr.set_xticklabels([f"\\${sc / 1e6:.0f}M" for sc in scales])
    axr.set_xlabel("business size: annual modeled revenue")
    axr.set_ylabel(r"directed's extra cost (\$k/yr)")
    axr.set_ylim(0, max(prem) * 1.25)
    axr.set_title(
        f"The premium to keep learning: {stat.premium_pts:.1f} points of revenue\n"
        "buys about half the model's blur removed instead of a quarter",
        fontsize=9,
    )
    axr.spines[["top", "right"]].set_visible(False)
    return fig


def move_size_annealing(
    stat: StationaryReduction, panel: MoveSizePanel, regime: Regime
) -> matplotlib.figure.Figure:
    """The two exploration dials: how far to move, and how often (fig-dials).

    Parameters
    ----------
    stat : StationaryReduction
        The reduced stationary fleet (supplies the annealed policy's moves).
    panel : MoveSizePanel
        The slice-size sweep of :func:`mmm_loop.evaluate.move_size_curves`.
    regime : Regime
        The stationary regime (supplies the budget).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    budget = regime.world.budget
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 6.8), layout="constrained")
    ax_l.plot(
        100 * panel.deltas / budget,
        panel.gain_share,
        color="C0",
        lw=2.2,
        label="what the best move at that size would teach (posterior information gain)",
    )
    ax_cost = ax_l.twinx()
    ax_cost.plot(
        100 * panel.deltas / budget,
        panel.cost_pct,
        color="C3",
        lw=2.2,
        label="what it would cost that week (posterior-mean revenue given up)",
    )
    ax_cost.set_ylabel("revenue given up that week (% of the week)", color="C3")
    ax_cost.grid(None)
    for frac in EXPLORATION.transfer_step_fracs:
        ax_l.axvline(100 * frac, color="gray", ls=":")
        ax_l.annotate(
            f"menu step: {frac:.0%} of the weekly budget",
            (100 * frac, 0.03),
            rotation=90,
            fontsize=11,
            textcoords="offset points",
            xytext=(5, 0),
        )
    ax_l.set(
        xlabel="slice size the policy is allowed to move (% of the weekly budget)",
        ylabel="information gain (share of the best available)",
    )
    ax_l.set_title(
        "how far to move: what a bigger slice teaches, and what it costs\n"
        "(computed from the model's own posterior, no answer key)",
        fontsize=12,
    )
    hl, ll = ax_l.get_legend_handles_labels()
    hc, lc = ax_cost.get_legend_handles_labels()
    fig.legend(hl + hc, ll + lc, loc="outside lower left", fontsize=9)

    # Right panel: where the annealed policy's moves actually landed in time.
    eps = stat.anneal_eps
    u = stat.anneal_u
    ex = stat.anneal_explored.astype(bool)
    t_waves = stat.t_waves
    block = EXPLORATION.spread_hold
    n_blocks = t_waves // block
    centers = np.arange(n_blocks) * block + block / 2.0 + 0.5
    realized = (
        ex[:, : n_blocks * block]
        .reshape(stat.n_seeds, n_blocks, block)
        .sum(axis=(0, 2))
    )
    expected = (
        eps[:, : n_blocks * block]
        .reshape(stat.n_seeds, n_blocks, block)
        .sum(axis=(0, 2))
    )
    half = t_waves // 2
    n_h1, n_h2 = int(ex[:, :half].sum()), int(ex[:, half:].sum())
    share_big = 100.0 * float(np.mean(u[ex] >= 0.25))
    ax_r.bar(
        centers,
        realized,
        width=block * 0.82,
        color="C4",
        alpha=0.8,
        label=f"moves actually made, pooled over the {stat.n_seeds} re-runs",
    )
    ax_r.plot(
        centers,
        expected,
        color="gray",
        lw=1.6,
        ls="--",
        marker=".",
        label=r"what the annealed gate $\epsilon_t$ expects (the design input)",
    )
    ax_r.axvline(half + 0.5, color="k", lw=1.0, alpha=0.5)
    ax_r.text(
        half * 0.5,
        ax_r.get_ylim()[1] * 0.94,
        f"first half: {n_h1} moves",
        ha="center",
        fontsize=11,
        color="C4",
        fontweight="bold",
    )
    ax_r.text(
        half * 1.5,
        ax_r.get_ylim()[1] * 0.94,
        f"second half: {n_h2}",
        ha="center",
        fontsize=11,
        color="C4",
        fontweight="bold",
    )
    ax_r.set(
        xlabel="week of the closed loop (four-week blocks)",
        ylabel=f"explore weeks per block, all {stat.n_seeds} re-runs",
    )
    ax_r.set_title(
        "how often to move: where the annealed rate actually spent its moves\n"
        f"(front-loaded; every move re-picks its step, and {share_big:.0f}% took the larger one)",
        fontsize=12,
    )
    fig.legend(*ax_r.get_legend_handles_labels(), loc="outside lower right", fontsize=9)
    fig.suptitle(
        "The two exploration dials: how far to move, and how often",
        fontsize=17,
        fontweight="bold",
    )
    return fig


# --------------------------------------------------------------------------
# paper figures, gem and shock regimes
# --------------------------------------------------------------------------
def gem_spend(red: RegimeReduction, regime: Regime) -> matplotlib.figure.Figure:
    """Median weekly spend on the hidden gem per policy (fig-trap).

    Parameters
    ----------
    red : RegimeReduction
        The reduced gem fleet.
    regime : Regime
        The gem regime (supplies the budget, gem channel and oracle).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    budget = regime.world.budget
    oracle_gem = float(regime.oracle_pre[0][regime.gem_channel])
    waves = np.arange(1, red.t_waves + 1)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for la in NAMES:
        ax.plot(waves, red.gem_spend_med[la], **_sty(la))
    ax.axhline(
        oracle_gem,
        color="k",
        ls="--",
        lw=1.2,
        label=f"oracle gem spend ({oracle_gem:.0f}, "
        f"{100 * oracle_gem / budget:.0f}% of the budget)",
    )
    ax.set(
        xlabel="week of the closed loop",
        ylabel=f"weekly spend on the hidden gem (ch{regime.gem_channel + 1})",
    )
    ax.set_ylim(bottom=-5)
    sec = ax.secondary_yaxis(
        "right", functions=(lambda s: 100 * s / budget, lambda p: p / 100 * budget)
    )
    sec.set_ylabel("% of the weekly budget")
    fig.legend(loc="outside lower center", ncol=3, fontsize=8)
    return fig


def _share_figure(
    red: RegimeReduction, vline: float | None, vline_text: str | None
) -> matplotlib.figure.Figure:
    waves = np.arange(1, red.t_waves + 1)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for la in NAMES:
        ax.plot(waves, red.share[la], **_sty(la))
    ax.axhline(
        100,
        color="gray",
        ls=":",
        lw=1.2,
        label="oracle" + (" (moving)" if vline else ""),
    )
    if vline is not None and vline_text is not None:
        ax.axvline(vline, color="k", lw=1.0, alpha=0.5)
        ax.text(
            vline + 0.4,
            ax.get_ylim()[0] + 3,
            vline_text,
            fontsize=8,
            rotation=90,
            va="bottom",
        )
    ax.set(
        xlabel="week of the closed loop",
        ylabel="cumulative revenue (% of oracle to date)",
    )
    sec = ax.secondary_yaxis(
        "right",
        functions=(
            lambda p: p / 100 * DOLLAR_ANCHOR / 1e6,
            lambda d: d * 1e6 / DOLLAR_ANCHOR * 100,
        ),
    )
    sec.set_ylabel(f"run-rate (\\$M/yr on \\${DOLLAR_ANCHOR / 1e6:.0f}M)")
    fig.legend(loc="outside lower center", ncol=3, fontsize=8)
    return fig


def earn_curve(red: RegimeReduction) -> matplotlib.figure.Figure:
    """Cumulative revenue share of oracle in the gem regime (fig-earn).

    Parameters
    ----------
    red : RegimeReduction
        The reduced gem fleet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    return _share_figure(red, None, None)


def shock_trajectory(red: RegimeReduction, regime: Regime) -> matplotlib.figure.Figure:
    """Cumulative revenue share around the mid-year shock (fig-shock).

    The truth changes on the boundary just after the last pre-shock week
    (wave ``t_shock`` is the first post-shock week, week ``t_shock + 1`` in
    the 1-based coordinates of the figure), so the marker sits at
    ``t_shock + 0.5``.

    Parameters
    ----------
    red : RegimeReduction
        The reduced shock fleet.
    regime : Regime
        The shock regime (supplies ``t_shock``).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    assert regime.t_shock is not None
    return _share_figure(
        red, regime.t_shock + 0.5, f"mid-year shock (after wk {regime.t_shock})"
    )


def dollars_bar(red: RegimeReduction) -> matplotlib.figure.Figure:
    """Extra annual revenue versus greedy in the gem regime (fig-dollars-hard).

    Parameters
    ----------
    red : RegimeReduction
        The reduced gem fleet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    bars = [la for la in NAMES if la != PolicyLabel.GREEDY]
    vals = [float(np.median(red.extra_m[la])) for la in bars]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.bar(range(len(bars)), vals, color=[COLORS[la] for la in bars])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels(
        [f"{la}\n({GLOSS[la]})" for la in bars], rotation=30, ha="right", fontsize=7.5
    )
    ax.set(ylabel=r"extra annual revenue vs greedy (\$M/yr)")
    ax.set_ylim(top=max(vals) * 1.12)  # headroom for the value labels
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, f"\\${v:.1f}M", ha="center", fontsize=8)
    return fig


# --------------------------------------------------------------------------
# paper figures, appendix (reimplemented; PR #20 committed only the images)
# --------------------------------------------------------------------------
def curve_probe_schematic() -> matplotlib.figure.Figure:
    """Illustration: what probing away from the operating point reveals (fig-probe).

    Purely schematic (no simulation data): a Hill curve observed only near one
    operating point supports many plausible curves; two probes away from it
    collapse the family.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    beta, alpha, lam = 300.0, 1.0, 90.0
    s_grid = np.linspace(0.0, 400.0, 300)
    truth = beta * s_grid**alpha / (s_grid**alpha + lam**alpha)
    rng = np.random.default_rng(7)
    plausible = []
    for _ in range(60):
        b = beta * np.exp(rng.normal(0.0, 0.25))
        la_ = lam * np.exp(rng.normal(0.0, 0.45))
        a = alpha * np.exp(rng.normal(0.0, 0.15))
        plausible.append((b, a, la_))
    s_op = 180.0
    r_op = beta * s_op / (s_op + lam)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for ax, probes, title in (
        (axes[0], [s_op], "observed only near the operating point"),
        (axes[1], [s_op, 40.0, 320.0], "two probes away from it"),
    ):
        kept = []
        for b, a, la_ in plausible:
            curve = b * s_grid**a / (s_grid**a + la_**a)
            ok = all(
                abs(
                    b * p**a / (p**a + la_**a)
                    - (beta * p**alpha / (p**alpha + lam**alpha))
                )
                < 18.0
                for p in probes
            )
            if ok:
                kept.append(curve)
                ax.plot(s_grid, curve, color="C0", alpha=0.12, lw=1)
        ax.plot(s_grid, truth, "k--", lw=2, label="true curve")
        for p in probes:
            r_p = beta * p**alpha / (p**alpha + lam**alpha)
            ax.plot(p, r_p, "o", color="C3", ms=9, zorder=5)
        ax.set_title(f"{title}\n({len(kept)} plausible curves remain)", fontsize=11)
        ax.set_xlabel("weekly spend")
    axes[0].plot([], [], color="C0", alpha=0.5, label="curves consistent with the data")
    axes[0].plot([], [], "o", color="C3", label="observed spend levels")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("revenue response")
    fig.suptitle(
        "Why probes teach: observations away from the operating point prune the curve family",
        fontsize=15,
        fontweight="bold",
    )
    del r_op
    return fig


def informativeness(
    regime: Regime, eta_draws: NDArray[np.float64], channel: int = 0
) -> matplotlib.figure.Figure:
    """Expected information per spend level for one channel (fig-informativeness).

    Scores each spend level by the directed policy's own objective for that
    channel, :math:`\\log(1 + \\operatorname{Var}[r_c(s)]/\\sigma^2)`, from a
    posterior the loop actually carries.

    Parameters
    ----------
    regime : Regime
        Supplies the budget, observation noise and channel names.
    eta_draws : numpy.ndarray
        Posterior draws in eta-space, shape ``(S, C, 3)``.
    channel : int, default 0
        The channel to score.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    world = regime.world
    s_grid = np.linspace(1.0, world.budget, 250)
    beta = np.exp(eta_draws[:, channel, 0])[None, :]
    alpha = np.exp(eta_draws[:, channel, 1])[None, :]
    lam = np.exp(eta_draws[:, channel, 2])[None, :]
    r = hill(s_grid[:, None], beta, alpha, lam)  # (grid, draws)
    gain = np.log1p(r.var(axis=1) / world.sigma**2)
    from mmm_loop.allocate import slsqp_allocate

    s_plan, _ = slsqp_allocate(eta_draws.mean(axis=0), world.budget)
    s_c = float(s_plan[channel])
    gain_at_plan = float(np.interp(s_c, s_grid, gain))
    peak_share = 100.0 * gain_at_plan / float(gain.max())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        s_grid,
        gain,
        color="C0",
        lw=2.2,
        label="expected information of one observation",
    )
    ax.axvline(s_c, color="C3", ls="--", lw=1.6)
    ax.annotate(
        f"the plan's spend\n({peak_share:.0f}% of the peak)",
        (s_c, gain_at_plan),
        textcoords="offset points",
        xytext=(10, 10),
        fontsize=10,
        color="C3",
    )
    idx_peak = int(np.argmax(gain))
    ax.plot(s_grid[idx_peak], gain[idx_peak], "o", color="C0", ms=8)
    ax.set(
        xlabel=f"weekly spend on {world.channels[channel]}",
        ylabel=r"information score $\log(1 + \mathrm{Var}[r_c(s)]/\sigma^2)$",
    )
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(
        "Scoring what one more week of data teaches,\nfrom the model's own posterior",
        fontsize=13,
        fontweight="bold",
    )
    return fig


def learning_band_collapse(regime: Regime, seed: int = 11) -> matplotlib.figure.Figure:
    """Grid-Bayes illustration: probes collapse the plausible-curve band (fig-collapse).

    A one-channel toy of the loop's estimation problem: LogNormal prior over
    the channel's ceiling and half-saturation (shape fixed at truth), exact
    grid posterior, response band before and after a handful of probe
    observations. Returns the figure; the achieved band-width reduction is
    printed in the axes title (the paper quotes it).

    Parameters
    ----------
    regime : Regime
        Supplies the true curve of the first channel and the noise.
    seed : int, default 11
        Seed of the probe observation noise.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    world = regime.world
    c = 0
    beta_true, alpha_true, lam_true = world.beta[c], world.alpha[c], world.lam[c]
    rng = np.random.default_rng(seed)
    log_beta = np.log(beta_true * 0.7) + np.linspace(-1.5, 1.5, 81) * 0.5
    log_lam = np.log(lam_true * 1.3) + np.linspace(-1.5, 1.5, 81) * 0.5
    lb, ll = np.meshgrid(log_beta, log_lam, indexing="ij")
    log_prior = (
        -0.5 * ((lb - np.log(beta_true * 0.7)) / 0.5) ** 2
        - 0.5 * ((ll - np.log(lam_true * 1.3)) / 0.5) ** 2
    )
    s_grid = np.linspace(1.0, world.budget * 0.6, 160)

    def band(log_post: NDArray[np.float64]) -> tuple[NDArray, NDArray, float]:
        w = np.exp(log_post - log_post.max()).ravel()
        w /= w.sum()
        curves = (
            np.exp(lb).ravel()[:, None]
            * s_grid[None, :] ** alpha_true
            / (
                s_grid[None, :] ** alpha_true
                + np.exp(ll).ravel()[:, None] ** alpha_true
            )
        )
        order = np.argsort(curves, axis=0)
        cdf = np.cumsum(
            np.take_along_axis(w[:, None] * np.ones_like(curves), order, axis=0), axis=0
        )
        sorted_curves = np.take_along_axis(curves, order, axis=0)
        lo = np.array(
            [
                np.interp(0.03, cdf[:, g], sorted_curves[:, g])
                for g in range(len(s_grid))
            ]
        )
        hi = np.array(
            [
                np.interp(0.97, cdf[:, g], sorted_curves[:, g])
                for g in range(len(s_grid))
            ]
        )
        return lo, hi, float(np.mean(hi - lo))

    lo0, hi0, w0 = band(log_prior)
    probes = np.array([40.0, 120.0, 260.0])
    y_obs = beta_true * probes**alpha_true / (
        probes**alpha_true + lam_true**alpha_true
    ) + rng.normal(0.0, world.sigma, len(probes))
    log_post = log_prior.copy()
    for s_p, y_p in zip(probes, y_obs):
        mu = np.exp(lb) * s_p**alpha_true / (s_p**alpha_true + np.exp(ll) ** alpha_true)
        log_post = log_post - 0.5 * ((y_p - mu) / world.sigma) ** 2
    lo1, hi1, w1 = band(log_post)
    reduction = 100.0 * (1.0 - w1 / w0)
    truth_curve = (
        beta_true * s_grid**alpha_true / (s_grid**alpha_true + lam_true**alpha_true)
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for ax, (lo, hi), title in (
        (axes[0], (lo0, hi0), "before: the prior's plausible responses"),
        (
            axes[1],
            (lo1, hi1),
            f"after {len(probes)} probes: {reduction:.0f}% narrower on average",
        ),
    ):
        ax.fill_between(s_grid, lo, hi, color="C0", alpha=0.30, label=r"$94\%$ band")
        ax.plot(s_grid, truth_curve, "k--", lw=2, label="true curve")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("weekly spend")
    axes[1].plot(probes, y_obs, "o", color="C3", ms=9, label="probe observations")
    axes[0].set_ylabel("revenue response")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle(
        "What learning looks like on the saturation curve",
        fontsize=15,
        fontweight="bold",
    )
    return fig


# --------------------------------------------------------------------------
# notebook-only figures (never written to docs/white_paper/figures/)
# --------------------------------------------------------------------------
def prior_vs_truth(regime: Regime, channel: int = 0) -> matplotlib.figure.Figure:
    """Imperfect prior beliefs versus ground truth for one channel.

    Parameters
    ----------
    regime : Regime
        Supplies the prior and the truth.
    channel : int, default 0
        The channel to plot.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import preliz as pz

    world = regime.world
    m0 = regime.prior.m0
    sd = regime.prior.sd
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    truths = [world.beta[channel], world.alpha[channel], world.lam[channel]]
    for j, tex in enumerate([r"$\beta_1$", r"$\alpha_1$", r"$\lambda_1$"]):
        pz.LogNormal(mu=m0[channel, j], sigma=sd[channel, j]).plot_pdf(
            ax=axes[j], legend=None
        )
        axes[j].axvline(truths[j], color="C3", ls="--", label="truth")
        axes[j].set_title(f"prior vs truth: {tex}")
        axes[j].legend()
    fig.suptitle(
        "Imperfect prior beliefs versus ground truth for the plateau channel (ch1)",
        fontsize=18,
        fontweight="bold",
    )
    return fig


def curve_recovery(
    idata: Any, x_bau: Any, regime: Regime
) -> tuple[matplotlib.figure.Figure, NDArray[np.float64]]:
    """Fitted response curves against the truth, with :math:`94\\%` HDI bands.

    The notebook's curve-level recovery figure: for each channel, the MMM's
    posterior curves in original units against the true Hill curve, plus the
    per-channel relative half-saturation interval widths (the "five times
    blurrier" table's data).

    Parameters
    ----------
    idata : arviz.InferenceData
        The fitted MMM trace.
    x_bau : pandas.DataFrame
        The spend frame the MMM was fit on (fixes the scalers).
    regime : Regime
        Supplies the true curves.

    Returns
    -------
    tuple
        ``(fig, lam_rel_width)``.
    """
    import arviz as az

    world = regime.world
    m_c = x_bau[world.channels].max().to_numpy()
    post = az.extract(
        idata,
        group=Group.POSTERIOR,
        var_names=[
            MMMVar.SATURATION_SLOPE,
            MMMVar.SATURATION_KAPPA,
            MMMVar.SATURATION_BETA,
        ],
        num_samples=500,
        random_seed=1,
    )
    sat_slope = post[MMMVar.SATURATION_SLOPE].to_numpy()  # each is (channel, sample)
    sat_kappa = post[MMMVar.SATURATION_KAPPA].to_numpy()
    sat_beta = post[MMMVar.SATURATION_BETA].to_numpy()
    m_y = 1.0  # target scaler; the generator builds y in revenue units
    s_grid = np.linspace(0.0, 350.0, 200)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharex=True)
    lam_rel_width = np.zeros(world.n_channels)
    for c, ax in enumerate(axes.ravel()):
        beta_hat = m_y * sat_beta[c][:, None]
        alpha_hat = sat_slope[c][:, None]
        lam_hat = sat_kappa[c][:, None] * m_c[c]
        curves = hill(s_grid[None, :], beta_hat, alpha_hat, lam_hat)
        band = az.hdi(curves.T, prob=0.94)
        truth_curve = hill(s_grid, world.beta[c], world.alpha[c], world.lam[c])
        ax.plot(s_grid, curves.mean(axis=0), label="MMM posterior mean")
        ax.fill_between(s_grid, band[:, 0], band[:, 1], alpha=0.3, label=r"$94\%$ HDI")
        ax.plot(s_grid, truth_curve, "k--", label="true Hill curve")
        lam_lo, lam_hi = az.hdi(sat_kappa[c] * m_c[c], prob=0.94)
        lam_rel_width[c] = (lam_hi - lam_lo) / world.lam[c]
        ax.set_title(f"{world.channels[c]} " + rf"($\alpha={world.alpha[c]:.1f}$)")
        if c == 0:
            ax.legend()
    fig.suptitle(
        "Curve-level recovery: matched Hill MMM fit on business-as-usual data",
        fontsize=18,
        fontweight="bold",
    )
    fig.supxlabel(r"weekly channel spend $s_c$ (budget units)")
    fig.supylabel(r"steady-state revenue contribution $r_c(s_c)$")
    return fig, lam_rel_width


def measurement_decay(
    runs: Mapping[str, Mapping[str, Any]], stat_prior_width: float
) -> matplotlib.figure.Figure:
    """Featured-run identification trajectories (the notebook's trap figure).

    Parameters
    ----------
    runs : dict
        One seed's ``{policy_label: run_record}``.
    stat_prior_width : float
        The prior :math:`94\\%` width of ``lambda_1`` (drawn as a reference line).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(11, 5.5))
    t = len(next(iter(runs.values()))[RunKey.REVENUE])
    waves = np.arange(1, t + 1)
    for la, record in runs.items():
        color = COLORS.get(la, None)
        ax.plot(waves, record[RunKey.CI_LAMBDA][:, 0], lw=2, label=la, color=color)
    ax.axhline(stat_prior_width, color="gray", ls=":", label="prior width")
    ax.set(
        xlabel="week of the closed loop",
        ylabel=r"$94\%$ interval width on $\lambda_1$",
    )
    ax.set_title(
        "Optimized budgets stop teaching the model: identification under each policy",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend()
    return fig


def optimizer_vs_oracle(
    alloc_weekly: Iterable[float], regime: Regime
) -> matplotlib.figure.Figure:
    """Budget-optimizer allocation against the true oracle (notebook demo).

    Parameters
    ----------
    alloc_weekly : iterable of float
        The optimizer's weekly spend per channel.
    regime : Regime
        Supplies the oracle spend and channel names.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    world = regime.world
    s_oracle = regime.oracle_pre[0]
    alloc = np.asarray(list(alloc_weekly), dtype=float)
    fig, ax = plt.subplots(figsize=(10, 4))
    x_pos = np.arange(world.n_channels)
    width = 0.36
    ax.bar(x_pos - width / 2, s_oracle, width, label="true oracle")
    ax.bar(x_pos + width / 2, alloc, width, label="BudgetOptimizer (weekly)")
    ax.set_xticks(x_pos, world.channels)
    ax.set_xlabel("channel")
    ax.set_ylabel("weekly spend allocated (budget units)")
    ax.set_title(
        "Allocation under a weakly identified posterior:\nhedged, and away from the oracle",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend()
    return fig


def shock_schedule(regime: Regime) -> matplotlib.figure.Figure:
    """The shock regime's moving truth and oracle (no MCMC; notebook figure).

    Parameters
    ----------
    regime : Regime
        The shock regime.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    assert regime.t_shock is not None
    t_grid = np.arange(MARKET.t_waves)
    gem_ch = regime.gem_channel
    beta_path = np.array([regime.beta_at(int(t))[gem_ch] for t in t_grid])
    oracle_path_ = np.array([regime.oracle_at(int(t))[1] for t in t_grid])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained", sharex=True)
    axes[0].step(t_grid + 1, beta_path, where="post", color="C3", lw=2)
    axes[0].set_ylabel(f"true ceiling of ch{gem_ch + 1}")
    axes[0].set_title("the truth moves mid-year", fontsize=12)
    axes[1].step(t_grid + 1, oracle_path_, where="post", color="C0", lw=2)
    axes[1].set_ylabel("oracle weekly revenue")
    axes[1].set_xlabel("week of the closed loop")
    axes[1].set_title("so the target the loop is chasing jumps", fontsize=12)
    for ax in axes:
        ax.axvline(regime.t_shock + 0.5, color="k", lw=1.0, alpha=0.5)
    fig.suptitle(
        f"The mid-year shock: the gem's ceiling surges after week {regime.t_shock}",
        fontsize=15,
        fontweight="bold",
    )
    return fig


def demo_gem_spend(
    runs: Mapping[str, Mapping[str, Any]], regime: Regime
) -> matplotlib.figure.Figure:
    """Featured-run gem spend trajectories (notebook demo of the trap).

    Parameters
    ----------
    runs : dict
        One seed's ``{policy_label: run_record}``.
    regime : Regime
        Supplies the gem channel and its oracle spend.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    oracle_gem = float(regime.oracle_pre[0][regime.gem_channel])
    t = len(next(iter(runs.values()))[RunKey.REVENUE])
    waves = np.arange(1, t + 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for la, record in runs.items():
        ax.plot(waves, record[RunKey.SPEND][:, regime.gem_channel], lw=2, label=la)
    ax.axhline(
        oracle_gem, color="k", ls="--", label=f"oracle gem spend ({oracle_gem:.0f})"
    )
    ax.set(
        xlabel="week of the closed loop",
        ylabel=f"weekly spend on the gem (ch{regime.gem_channel + 1})",
    )
    ax.set_title(
        "The trap in one run: greedy never funds the gem; the explorer finds it",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend()
    return fig


def ope_comparison(result: Any) -> matplotlib.figure.Figure:
    """IPS versus doubly robust estimates of the unrun rule (notebook figure).

    One dot per replication for each estimator, against the rule's true value;
    the picture behind the paper's "reusing the exploration log" appendix.

    Parameters
    ----------
    result : mmm_loop.offpolicy.OffPolicyResult
        The evaluated demo.

    Returns
    -------
    matplotlib.figure.Figure
        The comparison figure.
    """
    n = len(result.ips_runs)
    x_jitter = np.linspace(-0.12, 0.12, n)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.scatter(
        np.zeros(n) + x_jitter,
        result.ips_runs,
        color="C1",
        alpha=0.75,
        s=45,
        label="IPS, one dot per replication",
    )
    ax.scatter(
        np.ones(n) + x_jitter,
        result.dr_runs,
        color="C0",
        alpha=0.75,
        s=45,
        label="doubly robust, one dot per replication",
    )
    ax.axhline(
        result.true_value,
        color="C3",
        ls="--",
        label=f"true value ({result.true_value:.0f})",
    )
    ax.set_xticks([0, 1], ["IPS", "doubly robust"])
    ax.set_xlim(-0.6, 1.6)
    ax.set(ylabel="estimated weekly steady-state revenue of the unrun rule")
    ax.set_title(
        "Scoring an unrun budget rule from the eps-greedy logs:\nIPS vs doubly robust",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend()
    return fig
