"""Regenerate the cost/identification trade-off figure (paper Figure 4) in a
marketer-facing revenue framing.

This is a standalone, engine-free rebuild of the `regret_tradeoff.png` panel
that `reduce_paper.py` produces. It reads the committed 20-seed stationary sweep
(`exp/ucb/results/seed_*.pkl`) and needs only numpy + matplotlib, no PyMC / no
notebook engine, because every quantity it plots (per-run terminal cum_regret
and terminal 94% width on lambda_1) is already reduced inside each pickle.

Changes versus the old panel, addressing review notes on readability:
  * x-axis is stated as revenue GIVEN UP as a % of annual revenue (this is the
    regret defined in the text), not raw revenue units, with explicit dense
    tick labels and a dollar reference for a $50M advertiser.
  * policy names move to a legend, so the eight labels no longer overlap on top
    of the clustered diamonds.
  * "down-left is better" is preserved (low give-up, low remaining uncertainty).

annual_oracle is recovered from the pickles as revenue.sum()+regret.sum() per
seed (equal across policies within a seed, == T_WAVES * r_oracle == 40803.07),
so the percentages match reduce_paper.py and tbl-uncert exactly.
"""
import glob
import os
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "..", "docs", "white_paper", "figures", "regret_tradeoff.png")

seed_files = sorted(
    glob.glob(os.path.join(RESULTS, "seed_*.pkl")),
    key=lambda p: int(p.split("_")[-1].split(".")[0]),
)
runs = [pickle.load(open(f, "rb")) for f in seed_files]
labels = list(runs[0].keys())

# per-seed oracle total (== T_WAVES * r_oracle); identical across policies in a seed
oracle_seed = np.array(
    [np.median([r[la]["revenue"].sum() + r[la]["regret"].sum() for la in labels]) for r in runs]
)

term_w = {la: np.array([r[la]["ci_lambda"][-1, 0] for r in runs]) for la in labels}
give_up_pct = {
    la: 100.0 * np.array([r[la]["cum_regret"][-1] / oracle_seed[i] for i, r in enumerate(runs)])
    for la in labels
}

# canonical palette (matches reduce_paper.py) + marketer-facing display names
style = {
    "greedy": ("C7", "greedy"),
    "thompson aggressive": ("C0", "thompson aggressive"),
    "eps-greedy 0.10": ("C1", "eps-greedy (random shifts)"),
    "directed 0.10": ("C3", "directed"),
    "spread": ("C2", "spread (measurement ceiling)"),
    "thompson matched": ("C9", "thompson matched"),
    "annealed directed": ("C4", "annealed directed"),
    "ucb matched": ("C6", "optimistic UCB"),
}
order = [
    "greedy", "eps-greedy 0.10", "directed 0.10", "annealed directed",
    "thompson matched", "ucb matched", "thompson aggressive", "spread",
]

fig, ax = plt.subplots(figsize=(11, 6.5))
for la in order:
    color = style[la][0]
    ax.scatter(give_up_pct[la], term_w[la], color=color, s=16, alpha=0.28, zorder=2)
    x, y = np.median(give_up_pct[la]), np.median(term_w[la])
    ax.scatter(x, y, color=color, marker="D", s=150, edgecolor="k", linewidth=0.7, zorder=4)

ax.set_xscale("log")
xticks = [0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 17.0]
ax.xaxis.set_major_locator(FixedLocator(xticks))
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
ax.set_xlim(0.7, 20)
ax.yaxis.set_major_locator(FixedLocator(np.arange(45, 85, 5)))
ax.set_ylim(44, 84)
ax.grid(True, which="major", ls=":", alpha=0.4)

ax.set_xlabel(
    "Revenue given up vs. a perfectly-informed allocation\n"
    r"(% of annual revenue, log scale — at a \$50M advertiser, 1% $\approx$ \$500k/yr)",
    fontsize=11,
)
ax.set_ylabel(r"Remaining uncertainty: terminal 94% interval width on $\lambda_1$", fontsize=11)
ax.set_title(
    "What each policy learns, and what it gives up (down-left is better)",
    fontsize=15, fontweight="bold",
)
ax.annotate(
    "better\n(learns more,\ngives up less)", xy=(0.82, 47), fontsize=9, color="green",
    ha="center", va="center",
)

legend_handles = [
    Line2D([0], [0], marker="D", color="w", markerfacecolor=style[la][0],
           markeredgecolor="k", markersize=10, label=style[la][1])
    for la in order
]
ax.legend(handles=legend_handles, loc="upper right", fontsize=9, framealpha=0.95,
          title="policy (diamond = median of 20 runs)", title_fontsize=9)

fig.tight_layout()
fig.savefig(OUT, dpi=160, bbox_inches="tight")
print("wrote", os.path.normpath(OUT))
print("annual_oracle (median across seeds):", round(float(np.median(oracle_seed)), 2))
for la in order:
    print(f"  {la:22s} give-up% median={np.median(give_up_pct[la]):5.2f}  width median={np.median(term_w[la]):5.1f}")
