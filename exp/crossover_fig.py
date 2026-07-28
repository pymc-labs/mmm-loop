"""Cumulative extra-$-vs-greedy per week, built from a featured.npz on disk.

Shows Rocco's point directly: an explorer runs BEHIND greedy early (it pays to
probe), then crosses above once it discovers the parked gem and reallocates.
Reads only numpy arrays already saved by harder_regime.main(); no MCMC, no refit.

Usage: python exp/crossover_fig.py <result_dir>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/appuser/app/results_gem"
summary = json.load(open(f"{RESULT_DIR}/summary.json"))
USD_PER_UNIT = summary["usd_per_unit"]
regime = summary["regime"]
npz = np.load(f"{RESULT_DIR}/featured.npz")

ACTIVE = ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10"]
colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",
          "directed 0.10": "C3"}
greedy_cum = npz["greedy__cum_regret"]
T = len(greedy_cum)
waves = np.arange(1, T + 1)


def sustained_crossover_idx(extra):
    """0-based week from which cumulative `extra` goes and *stays* >= 0
    through the final week; None if it is still negative at the end.
    A temporary early cross that later dips back below 0 does not count."""
    neg = np.where(extra < 0)[0]
    if len(neg) == 0:
        return 0
    last_neg = int(neg[-1])
    if last_neg == len(extra) - 1:
        return None
    return last_neg + 1



fig, ax = plt.subplots(figsize=(11, 5.5))
for lbl in ACTIVE:
    # extra $ earned vs greedy, cumulative to each week
    extra = (greedy_cum - npz[f"{lbl}__cum_regret"]) * USD_PER_UNIT / 1e6
    ax.plot(waves, extra, color=colors[lbl], label=lbl, lw=2)
    if lbl != "greedy":
        # mark the crossover week (first week extra goes and stays >= 0)
        ci = sustained_crossover_idx(extra)
        if ci is not None:
            ax.axvline(ci + 1, color=colors[lbl], ls=":", lw=1, alpha=0.5)

ax.axhline(0, color="k", lw=0.9)
ax.set(xlabel="wave (week of the closed loop)",
       ylabel="cumulative extra revenue vs greedy, $M")
ax.set_title("The crossover: exploration pays early, then out-earns greedy",
             fontsize=15, fontweight="bold")
ax.annotate("below 0 = paying to probe",
            xy=(2, ax.get_ylim()[0] * 0.5), fontsize=10, color="gray")
ax.legend(loc="lower right")
out = f"{RESULT_DIR}/crossover_dollars.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)

# print the numbers behind the figure so they can go in the paper text
print(f"regime={regime}  T={T}  usd_per_unit={USD_PER_UNIT:.1f}")
for lbl in ACTIVE:
    extra = (greedy_cum - npz[f"{lbl}__cum_regret"]) * USD_PER_UNIT / 1e6
    trough = extra.min()
    trough_wk = int(extra.argmin()) + 1
    ci = sustained_crossover_idx(extra)
    xover = (ci + 1) if ci is not None else None
    print(f"{lbl:16s} trough ${trough:+7.3f}M @wk{trough_wk:2d} | "
          f"crossover wk {xover} | final ${extra[-1]:+7.3f}M")
print(f"saved -> {out}")
