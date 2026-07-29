"""Regenerate the four harder-regime figures from the banked 8-policy fleet,
using the SAME canonical palette / linestyles / names as the stationary figures
(exp/ucb/reduce_paper.py), so every figure in the paper speaks one policy language.

  gem world   -> gem_spend.png (fig-trap), earn_curve.png (fig-earn),
                 dollars_bar.png (fig-dollars-hard)
  shock world -> shock_trajectory.png (fig-shock)

The raw fleet pkls are not committed (20 seeds x 3 worlds is too large for git).
Point the script at an unpacked fleet with the env vars below; the defaults are
the scratch layout used on the Fly compute session that ran the sweep.

Reads : $MMM_FLEET_ROOT/{gem,shock}/seed_*.pkl  (default /tmp/_fleet_peek/bundle_raw)
Writes: $MMM_FIGS_OUT/{gem_spend,earn_curve,dollars_bar,shock_trajectory}.png
        (default docs/white_paper/figures, i.e. in place)
"""
import glob
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("MMM_FLEET_ROOT", "/tmp/_fleet_peek/bundle_raw")
OUT = os.environ.get("MMM_FIGS_OUT", os.path.join(_REPO, "docs/white_paper/figures"))
os.makedirs(OUT, exist_ok=True)

# The fleet's bare keys are the full-replan variants: `thompson` re-plans the
# whole budget from a posterior draw every wave, and `ucb` re-plans the whole
# budget from an optimism-tilted posterior mean every wave (see the `ucb` branch
# in exp/drift_regime.py / exp/sweeps/patch_drift.py). Neither is the capped,
# one-week-in-ten transfer that `thompson matched` / `ucb matched` denote in the
# stationary sweep (exp/ucb/ucb_worker.py), so both canonicalize to "aggressive".
CANON = {"thompson": "thompson aggressive", "ucb": "ucb aggressive"}
GEM = 2
DOLLAR_ANCHOR = 50_000_000

policy_colors = {
    "greedy": "C7", "thompson aggressive": "C0", "eps-greedy 0.10": "C1",
    "directed 0.10": "C3", "spread": "C2", "thompson matched": "C9",
    "annealed directed": "C4", "ucb aggressive": "C6",
}
# UCB keeps its stationary color (C6) but takes a solid line here, because the
# aggressive rules are solid and dash-dot is reserved for matched-cadence UCB.
policy_ls = {"thompson matched": "--", "annealed directed": "--"}
# stationary story order, with UCB in its aggressive slot next to aggressive
# Thompson (the two full-replan rules) rather than in the matched-cadence slot
ORDER = ["greedy", "thompson matched", "eps-greedy 0.10",
         "thompson aggressive", "ucb aggressive", "directed 0.10",
         "annealed directed", "spread"]


def load(world):
    fs = sorted(glob.glob(f"{ROOT}/{world}/seed_*.pkl"),
                key=lambda p: int(p.split("_")[-1].split(".")[0]))
    if not fs:
        raise SystemExit(
            f"no seed_*.pkl under {ROOT}/{world}. The raw fleet is not committed; "
            f"unpack it and set MMM_FLEET_ROOT to the directory holding "
            f"gem/ and shock/ (see the module docstring)."
        )
    return [{CANON.get(k, k): v for k, v in pickle.load(open(f, "rb")).items()} for f in fs]


def sty(la):
    return dict(color=policy_colors[la], ls=policy_ls.get(la, "-"), lw=2, label=la)


gem = load("gem")
shock = load("shock")
T = np.asarray(gem[0]["greedy"]["revenue"]).shape[0]
waves = np.arange(1, T + 1)  # weeks are 1..T, matching shock_regime.py and the prose

# annual oracles (derived, world-constant) ------------------------------------
def annual_oracle(runs, world):
    if world == "shock":
        return np.asarray(runs[0]["greedy"]["oracle"], dtype=float)  # per-wave path
    r0 = runs[0]["greedy"]
    tot = float(np.sum(r0["revenue"])) + float(np.asarray(r0["cum_regret"])[-1])
    return np.full(T, tot / T)  # constant per-wave oracle

orc_gem = annual_oracle(gem, "gem")
orc_shock = annual_oracle(shock, "shock")
ann_gem = float(orc_gem.sum())


def median_share(runs, orc_path):
    """median across seeds of cumsum(revenue)/cumsum(oracle) * 100, per wave."""
    cum_orc = np.cumsum(orc_path)
    out = {}
    for la in ORDER:
        s = np.stack([np.cumsum(np.asarray(r[la]["revenue"])) / cum_orc for r in runs])
        out[la] = np.median(s, axis=0) * 100.0
    return out


# ---- fig-trap: gem_spend.png -------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for la in ORDER:
    med = np.median(np.stack([np.asarray(r[la]["spend"])[:, GEM] for r in gem]), axis=0)
    ax.plot(waves, med, **sty(la))
ax.axhline(150, color="k", ls="--", lw=1.2, label="oracle gem spend (~1/4 budget)")
ax.set(xlabel="wave (week of the closed loop)",
       ylabel=f"weekly spend on the hidden gem (ch{GEM+1}), budget units")
ax.set_ylim(bottom=-5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
fig.savefig(f"{OUT}/gem_spend.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- fig-earn: earn_curve.png (gem) -----------------------------------------
share_gem = median_share(gem, orc_gem)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for la in ORDER:
    ax.plot(waves, share_gem[la], **sty(la))
ax.axhline(100, color="gray", ls=":", lw=1.2, label="oracle")
ax.set(xlabel="wave (week of the closed loop)",
       ylabel="cumulative revenue, % of oracle to date")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
fig.savefig(f"{OUT}/earn_curve.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- fig-shock: shock_trajectory.png ----------------------------------------
share_shock = median_share(shock, orc_shock)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for la in ORDER:
    ax.plot(waves, share_shock[la], **sty(la))
ax.axhline(100, color="gray", ls=":", lw=1.2, label="moving oracle")
ax.axvline(26, color="k", ls="-", lw=1.0, alpha=0.5)
ax.text(26.4, ax.get_ylim()[0] + 3, "mid-year shock (wk 26)", fontsize=8, rotation=90, va="bottom")
ax.set(xlabel="wave (week of the closed loop)",
       ylabel="cumulative revenue, % of the moving oracle to date")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
fig.savefig(f"{OUT}/shock_trajectory.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- fig-dollars-hard: dollars_bar.png (gem, earnings over greedy) ----------
term_reg = {la: np.array([np.asarray(r[la]["cum_regret"])[-1] for r in gem]) for la in ORDER}
extra_M = {la: np.median((term_reg["greedy"] - term_reg[la]) / ann_gem * DOLLAR_ANCHOR / 1e6)
           for la in ORDER}
bars = [la for la in ORDER if la != "greedy"]
vals = [extra_M[la] for la in bars]
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.bar(range(len(bars)), vals, color=[policy_colors[la] for la in bars])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(bars)))
ax.set_xticklabels(bars, rotation=30, ha="right", fontsize=8)
ax.set(ylabel="extra annual revenue vs greedy, $M ($50M anchor)")
for i, v in enumerate(vals):
    ax.text(i, v + 0.2, f"${v:.1f}M", ha="center", fontsize=8)
fig.savefig(f"{OUT}/dollars_bar.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# echo the numbers that must appear in prose
print(f"gem annual_oracle={ann_gem:.1f}")
print("GEM extra$M over greedy:", {la: round(extra_M[la], 2) for la in ORDER})
print("GEM final earn-share %:", {la: round(share_gem[la][-1], 1) for la in ORDER})
print("SHOCK final earn-share %:", {la: round(share_shock[la][-1], 1) for la in ORDER})
print("SHOCK min share after shock (wk26+):",
      {la: round(float(np.min(share_shock[la][26:])), 1) for la in ORDER})
print("wrote figs to", OUT)
