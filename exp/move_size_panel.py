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

from exp.figsave import save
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
# arviz-darkgrid sizes axis labels for a full-width notebook figure. The paper's
# figures are roughly half that size, so a long label ends up taller than the
# axes and matplotlib clips it. One smaller label size for every figure here.
plt.rcParams.update({"axes.labelsize": 11, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 9})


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

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 6.8), layout="constrained")
ax_l.plot(100 * deltas / BUDGET, gain_n, color="C0", lw=2.2,
          label="what the best move at that size would teach (posterior information gain)")
ax_cost = ax_l.twinx()
ax_cost.plot(100 * deltas / BUDGET, cost_pct, color="C3", lw=2.2,
             label="what it would cost that week (posterior-mean revenue given up)")
ax_cost.set_ylabel("revenue given up that week (% of the week)", color="C3")
ax_cost.grid(None)
for frac in (0.10, 0.25):
    ax_l.axvline(100 * frac, color="gray", ls=":")
    ax_l.annotate(f"menu step: {frac:.0%} of the weekly budget", (100 * frac, 0.03),
                  rotation=90, fontsize=11, textcoords="offset points", xytext=(5, 0))
ax_l.set(xlabel="slice size the policy is allowed to move (% of the weekly budget)",
         ylabel="information gain (share of the best available)")
ax_l.set_title("how far to move: what a bigger slice teaches, and what it costs\n"
               "(computed from the model's own posterior, no answer key)", fontsize=12)
hl, ll = ax_l.get_legend_handles_labels()
hc, lc = ax_cost.get_legend_handles_labels()
fig.legend(hl + hc, ll + lc, loc="outside lower left", fontsize=9)

# Right panel: the moves the annealed policy actually made. Plotting the gate
# schedule on its own would be a tautology -- eps_t is a deterministic input, so
# every seed traces the identical ramp. What is a result is where the moves
# landed: the annealing front-loads them into the first half of the year.
eps = np.stack([r["annealed directed"]["eps_t"] for r in runs])
u = np.stack([r["annealed directed"]["u_t"] for r in runs])
ex = np.stack([r["annealed directed"]["explored"] for r in runs])
BLOCK = 4
n_blocks = T_WAVES // BLOCK
centers = np.arange(n_blocks) * BLOCK + BLOCK / 2.0 + 0.5
realized = ex[:, :n_blocks * BLOCK].reshape(len(runs), n_blocks, BLOCK).sum(axis=(0, 2))
expected = eps[:, :n_blocks * BLOCK].reshape(len(runs), n_blocks, BLOCK).sum(axis=(0, 2))
half = T_WAVES // 2
n_h1, n_h2 = int(ex[:, :half].sum()), int(ex[:, half:].sum())
n_moves = int(ex.sum())
share_big = 100.0 * float(np.mean(u[ex] >= LARGE_STEP_U))
ax_r.bar(centers, realized, width=BLOCK * 0.82, color="C4", alpha=0.8,
         label=f"moves actually made, pooled over the {len(runs)} re-runs")
ax_r.plot(centers, expected, color="gray", lw=1.6, ls="--", marker=".",
          label=r"what the annealed gate $\epsilon_t$ expects (the design input)")
ax_r.axvline(half + 0.5, color="k", lw=1.0, alpha=0.5)
ax_r.text(half * 0.5, ax_r.get_ylim()[1] * 0.94, f"first half: {n_h1} moves",
          ha="center", fontsize=11, color="C4", fontweight="bold")
ax_r.text(half * 1.5, ax_r.get_ylim()[1] * 0.94, f"second half: {n_h2}",
          ha="center", fontsize=11, color="C4", fontweight="bold")
ax_r.set(xlabel="week of the closed loop (four-week blocks)",
         ylabel=f"explore weeks per block, all {len(runs)} re-runs")
ax_r.set_title("how often to move: where the annealed rate actually spent its moves\n"
               f"(front-loaded; every move re-picks its step, and {share_big:.0f}% took the "
               "larger one)", fontsize=12)
fig.legend(*ax_r.get_legend_handles_labels(), loc="outside lower right", fontsize=9)
lines.append(f"annealed realized moves: {n_moves} over {len(runs)} seeds "
             f"({n_h1} in weeks 1-{half}, {n_h2} in weeks {half+1}-{T_WAVES}); "
             f"{share_big:.0f}% took the 25% step")
fig.suptitle("The two exploration dials: how far to move, and how often",
             fontsize=17, fontweight="bold")
save(fig, f"{OUT}/move_size_annealing.png", dpi=160)

open(f"{NUMDIR}/move_size_panel.txt", "w").write("\n".join(lines))
print("\n".join(lines))
print("wrote", f"{OUT}/move_size_annealing.png")
