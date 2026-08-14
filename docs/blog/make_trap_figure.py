"""Blog-only variant of the ``policy_comparison`` figure.

The white paper's ``policy_comparison`` figure plots all eight budget
policies, which is right for a paper that has already defined them. The blog
post shows this figure in the section that establishes the trap, before the
exploration policies are introduced, so the eight-line version would put six
undefined names in front of the reader. This script draws the same underlying
trajectories restricted to the two policies that section does define: the
greedy loop, and constant rotation as the fastest-learning bound.

Data and reduction are the paper's: the committed fleet tarball reduced by
:func:`mmm_loop.evaluate.reduce_stationary`, so the lines here are the same
medians the paper plots, just fewer of them. No MCMC runs.

Usage
-----
    python docs/blog/make_trap_figure.py [--out PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmm_loop import artifacts, evaluate, figures

PRIOR_WIDTH_LAMBDA1 = 112.87
"""Exact lognormal closed form for the prior width (``Regime.prior_width_lambda1``).

Hardcoded so the figure can be drawn without building the world, which needs
PyMC; ``data/fleet/README.md`` documents this as the value the report uses.
"""

SHOWN = ("greedy", "spread")
"""The only two policies the blog has defined by the time this figure appears."""

LABELS = {
    "greedy": "greedy: spend the recommendation",
    "spread": "constant rotation: keep every channel moving",
}

STYLE = {"greedy": "-", "spread": "--"}
"""Greedy and rotation are both greens in the paper's palette, which is legible
across eight lines but not across two, so rotation is dashed here."""

FLATLINE_WEEK = 8
"""Roughly two months in, where the greedy trajectory stops falling."""


def trap_figure(width_traj: dict[str, np.ndarray], t_waves: int, n_seeds: int):
    """Draw the two-policy identification trajectory."""
    waves = np.arange(1, t_waves + 1)
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    for label in SHOWN:
        traj = width_traj[label]
        median = np.median(traj, axis=0)
        q1, q3 = np.quantile(traj, [0.25, 0.75], axis=0)
        ax.fill_between(waves, q1, q3, color=figures.COLORS[label], alpha=0.13)
        ax.plot(
            waves,
            median,
            color=figures.COLORS[label],
            ls=STYLE[label],
            lw=2.8,
            label=LABELS[label],
        )
        ax.annotate(
            LABELS[label],
            xy=(t_waves, median[-1]),
            xytext=(-6, 12 if label == "greedy" else -20),
            textcoords="offset points",
            ha="right",
            fontsize=12,
            fontweight="bold",
            color=figures.COLORS[label],
        )
    ax.axhline(PRIOR_WIDTH_LAMBDA1, color="gray", ls=":", lw=1.6)
    ax.annotate(
        "prior width, before any data",
        xy=(1.5, PRIOR_WIDTH_LAMBDA1),
        xytext=(0, -16),
        textcoords="offset points",
        fontsize=11,
        color="gray",
    )
    ax.axvline(FLATLINE_WEEK, color=figures.COLORS["greedy"], ls=":", lw=1.6)
    ax.annotate(
        "greedy stops improving here,\nabout two months in",
        xy=(FLATLINE_WEEK + 1, 96),
        fontsize=11.5,
        color=figures.COLORS["greedy"],
    )
    ax.set(
        xlabel="week of the closed loop",
        ylabel="uncertainty about the flagship channel's\nhalf-saturation point (94% interval width)",
        xlim=(1, t_waves),
    )
    ax.set_title(
        f"Same number of weeks, different variety: median of {n_seeds} re-runs",
        fontsize=15,
        fontweight="bold",
    )
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/blog/figures/trap_two_policies.png"),
        help="where to write the png",
    )
    args = parser.parse_args(argv)

    figures.style()
    root = artifacts.ensure_fleet(None)
    seeds = evaluate._canonical(artifacts.load_world(root, "stationary"))
    width_traj = {
        label: np.stack([record[label]["ci_lambda"][:, 0] for record in seeds])
        for label in SHOWN
    }
    t_waves = width_traj["greedy"].shape[1]

    fig = trap_figure(width_traj, t_waves, len(seeds))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
