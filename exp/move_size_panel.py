"""The two-dials figure, computed from the model's own posterior.

Left panel: how much a transfer of size Delta would teach, and what it would
cost, as a function of Delta. Both curves are computed from the POSTERIOR the
loop actually carries after one quarter of business as usual -- the same
quantity the directed policy maximises -- not from the simulation's true curves.
That matters twice over: it is the honest provenance for the two step sizes the
explorers are allowed to use, and it is a calculation a real team can run on
their own fitted model, with no answer key.

Right panel: the annealed policy's realized gate schedule and step choice over
the 20-seed fleet.

  reads : $MMM_FLEET_ROOT/stationary/seed_*.pkl (default /tmp/results)
  writes: $MMM_FIGS_OUT/move_size_annealing.png, exp/results/move_size_panel.txt
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "0"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTENSOR_FLAGS", "compiledir=/home/appuser/app/.pytensor")

import glob
import json
import pickle
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
ROOT = os.environ.get("MMM_FLEET_ROOT", "/tmp/results")
OUT = os.environ.get("MMM_FIGS_OUT", os.path.join(_REPO, "docs/white_paper/figures"))
NUMDIR = os.path.join(_REPO, "exp/results")

WEEKS_OF_HISTORY = 13   # one quarter of the greedy loop, i.e. business as usual
DONOR, RECIPIENT = 0, 2  # flagship channel -> the channel the plan leaves dark
ANNEAL_EPS_FLOOR, ANNEAL_EPS_MAX, LARGE_STEP_U = 0.02, 0.14, 0.25

# ---- world constants + the loop's own refit, from the committed notebook ----
nb = json.load(open(os.path.join(_REPO, "notebooks/adaptive_budget_simulation.ipynb")))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
G = {}
for idx in [0, 1, 2, 3, 4, 5, 15]:
    body = "\n".join(l for l in "".join(cells[idx]["source"]).splitlines()
                     if not l.lstrip().startswith("%"))
    exec(compile(body, "<cell>", "exec"), G)
hill, slsqp_allocate = G["hill"], G["slsqp_allocate"]
BUDGET, SIGMA_OBS, T_WAVES = G["BUDGET"], G["SIGMA_OBS"], G["T_WAVES"]
refit_mcmc, CHANNELS = G["refit_mcmc"], G["CHANNELS"]

runs = [pickle.load(open(f, "rb")) for f in sorted(
    glob.glob(f"{ROOT}/stationary/seed_*.pkl"),
    key=lambda p: int(p.split("_")[-1].split(".")[0]))]
greedy = runs[0]["greedy"]

# posterior after WEEKS_OF_HISTORY weeks of the greedy plan (no truth involved)
eta, _ = refit_mcmc(greedy["x_log"], greedy["y_log"], WEEKS_OF_HISTORY,
                    seed=20260730, tune=500, draws=500)
s_plan, _ = slsqp_allocate(eta.mean(axis=0), BUDGET)
beta, alpha, lam = (np.exp(eta[None, :, :, k]) for k in range(3))


def score(cand):
    """(information gain, expected revenue cost) of a candidate allocation.

    Information gain is the directed policy's own objective: how much the
    posterior's plausible curves disagree about the response the allocation
    would produce, relative to the observation noise. Cost is the posterior-mean
    revenue given up against the plan. Both use posterior draws only.
    """
    r = hill(np.clip(cand, 1e-3, None)[:, None, :], beta, alpha, lam)
    gain = np.log1p(r.var(axis=1) / SIGMA_OBS ** 2).sum(axis=1)
    return gain, r.mean(axis=1).sum(axis=1)


# For each candidate slice size, ask what the policy would actually do with it:
# take the best-scoring transfer available at that size, and price that transfer.
n_ch = len(s_plan)
pairs = [(i, j) for i in range(n_ch) for j in range(n_ch) if i != j]
# stop at 30%: past that only a couple of channels are funded well enough to
# donate, so the 'best move at this size' jumps between very different transfers
deltas = np.linspace(0.01 * BUDGET, 0.30 * BUDGET, 60)
gain0, rev0 = score(s_plan[None, :])
gain_n, cost_pct, chosen = [], [], []
usable = []
for d in deltas:
    feas = [(i, j) for (i, j) in pairs if s_plan[i] - d >= 0.0 and s_plan[j] + d <= BUDGET]
    if not feas:  # no channel is funded well enough to donate a slice this big
        break
    usable.append(d)
    cand = np.tile(s_plan, (len(feas), 1))
    for k, (i, j) in enumerate(feas):
        cand[k, i] -= d
        cand[k, j] += d
    g, r = score(cand)
    best = int(np.argmax(g))
    gain_n.append(float(g[best] - gain0[0]))
    cost_pct.append(100.0 * float(rev0[0] - r[best]) / rev0[0])
    chosen.append(feas[best])
deltas = np.array(usable)
gain_n = np.array(gain_n)
gain_n = gain_n / gain_n.max()
cost_pct = np.array(cost_pct)

knee = int(np.argmax(gain_n / np.maximum(cost_pct, 1e-9)))
lines = [
    f"posterior after {WEEKS_OF_HISTORY} weeks of the greedy plan (seed 0), "
    f"{eta.shape[0]} draws; at each slice size the best-scoring transfer is taken",
    f"plan: " + ", ".join(f"{c}={s:.0f}" for c, s in zip(CHANNELS, s_plan))
    + f" of a {BUDGET:.0f} weekly budget",
]
for frac in (0.10, 0.25):
    i = int(np.argmin(np.abs(deltas - frac * BUDGET)))
    lines.append(f"  step {frac:.0%} of budget ({deltas[i]:.0f}): "
                 f"{100*gain_n[i]:.0f}% of the information available at any size, "
                 f"weekly cost {cost_pct[i]:.2f}% of that week's revenue, "
                 f"chosen move {CHANNELS[chosen[i][0]]}->{CHANNELS[chosen[i][1]]}")
lines.append(f"  best information per unit cost at delta={deltas[knee]:.0f} "
             f"({deltas[knee]/BUDGET:.0%} of budget)")
lines.append(f"  a one-week-in-ten cadence turns a {cost_pct[int(np.argmin(np.abs(deltas-0.25*BUDGET)))]:.1f}% "
             f"weekly cost into roughly "
             f"{cost_pct[int(np.argmin(np.abs(deltas-0.25*BUDGET)))]/10:.1f}% of annual revenue")

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 6.6), layout="constrained")
ax_l.plot(100 * deltas / BUDGET, gain_n, color="C0", lw=2.2,
          label="what the best move at that size would teach (posterior information gain)")
ax_cost = ax_l.twinx()
ax_cost.plot(100 * deltas / BUDGET, cost_pct, color="C3", lw=2.2,
             label="what it would cost that week (posterior-mean revenue given up)")
ax_cost.set_ylabel("expected revenue given up in an explore week (% of the week)", color="C3")
ax_cost.grid(None)
for frac in (0.10, 0.25):
    ax_l.axvline(100 * frac, color="gray", ls=":")
    ax_l.annotate(f"menu step: {frac:.0%} of the weekly budget", (100 * frac, 0.03),
                  rotation=90, fontsize=11, textcoords="offset points", xytext=(5, 0))
ax_l.set(xlabel="slice size the policy is allowed to move (% of the weekly budget)",
         ylabel="information gain about the curves (share of the best available)")
ax_l.set_title("how far to move: what a bigger slice teaches, and what it costs\n"
               "(computed from the model's own posterior, no answer key)", fontsize=12)
hl, ll = ax_l.get_legend_handles_labels()
hc, lc = ax_cost.get_legend_handles_labels()
ax_l.legend(hl + hc, ll + lc, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)

eps = np.stack([r["annealed directed"]["eps_t"] for r in runs])
u = np.stack([r["annealed directed"]["u_t"] for r in runs])
waves = np.arange(1, T_WAVES + 1)
lo, hi = np.quantile(eps, [0.25, 0.75], axis=0)
ax_r.fill_between(waves, lo, hi, color="C4", alpha=0.2)
ax_r.plot(waves, np.median(eps, axis=0), color="C4", lw=2.2,
          label=r"how often it explores: gate probability $\epsilon_t$")
ax_r.axhline(ANNEAL_EPS_FLOOR, color="gray", ls="--",
             label="permanent floor, one week in fifty (drift insurance)")
ax_r.axhline(0.10, color="gray", ls=":", label="the fixed rule's one week in ten")
ax_share = ax_r.twinx()
ex = np.stack([r["annealed directed"]["explored"] for r in runs])
big = np.where(ex, u >= LARGE_STEP_U, np.nan)
with np.errstate(invalid="ignore"):
    share_big = 100.0 * np.nanmean(big, axis=0)  # among the re-runs that explored that week
ax_share.plot(waves, share_big, color="C2", ls=":", lw=2, marker=".", ms=4,
              label="of the moves actually made that week, share taking the larger (25%) step")
ax_share.set_ylabel("share of that week's moves at the larger step (%)", color="C2")
ax_share.set_ylim(-2, 102)
ax_share.grid(None)
ax_r.set(xlabel="week of the closed loop", ylabel=r"gate probability $\epsilon_t$",
         ylim=(0.0, ANNEAL_EPS_MAX * 1.1))
ax_r.set_title("how often to move: the annealed rate the policy actually ran\n"
               "(the step size is not annealed; it is re-chosen every explore week)",
               fontsize=12)
hr, lr = ax_r.get_legend_handles_labels()
hs, ls_ = ax_share.get_legend_handles_labels()
ax_r.legend(hr + hs, lr + ls_, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)
fig.suptitle("The two exploration dials: how far to move, and how often",
             fontsize=17, fontweight="bold")
fig.savefig(f"{OUT}/move_size_annealing.png", dpi=160, bbox_inches="tight")
plt.close(fig)

open(f"{NUMDIR}/move_size_panel.txt", "w").write("\n".join(lines))
print("\n".join(lines))
print("wrote", f"{OUT}/move_size_annealing.png")
