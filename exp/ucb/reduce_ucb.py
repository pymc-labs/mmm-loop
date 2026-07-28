"""Reduce the full-roster sweep (7 paper policies + matched UCB, 20 seeds) into
the paper's stationary scorecard and roster figures, with UCB folded in as a
first-class line. Ports the notebook's own plotting + scorecard code verbatim,
adding UCB to the colour/label dicts. All numbers come from one consistent env
(committed pixi.lock), so everything reproduces from committed code.

Reads : /tmp/results/full/seed_*.pkl
Writes: /tmp/results/fig/{policy_comparison,regret_tradeoff,aimed_vs_unaimed}.png
        /tmp/results/fig/scorecard.txt
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "0"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTENSOR_FLAGS", "compiledir=/home/appuser/app/.pytensor")

import json
import glob
import pickle
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "/tmp/results/fig"
os.makedirs(FIG, exist_ok=True)

# --- reconstruct the cheap engine constants (world, oracle, T_WAVES, prior) ---
NB = "notebooks/adaptive_budget_simulation.ipynb"
nb = json.load(open(NB))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
G = {}


def run_cell(src):
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    exec(compile(body, "<cell>", "exec"), G)


for idx in [0, 1, 2, 3, 4, 5, 16]:
    run_cell("".join(cells[idx]["source"]))
T_WAVES = G["T_WAVES"]
r_oracle = G["r_oracle"]
world = G["world"]
s_oracle = G["s_oracle"]
refit_mcmc = G["refit_mcmc"]
# prior width on lambda_1: single prior fit (no data), matches run_loop's prior fit
eta0, _ = refit_mcmc(np.zeros((T_WAVES, world["C"])), np.zeros((T_WAVES, world["C"])), 0,
                     seed=1000, tune=200, draws=200)
lam0 = np.exp(eta0[..., 2])
prior_width = np.subtract(*np.quantile(lam0, [0.97, 0.03], axis=0))

# --- load the 20-seed full sweep ---
seed_files = sorted(glob.glob("/tmp/results/full/seed_*.pkl"),
                    key=lambda p: int(p.split("_")[-1].split(".")[0]))
runs = [pickle.load(open(f, "rb")) for f in seed_files]
N_SEEDS = len(runs)
labels = list(runs[0].keys())
sweep_runs = {la: [r[la] for r in runs] for la in labels}
print(f"loaded {N_SEEDS} seeds; policies: {labels}")

# ordering + styling (UCB appended as a first-class solid line)
policy_colors = {
    "greedy": "C7",
    "thompson aggressive": "C0",
    "eps-greedy 0.10": "C1",
    "directed 0.10": "C3",
    "spread": "C2",
    "thompson matched": "C9",
    "annealed directed": "C4",
    "ucb matched": "C6",
}
policy_ls = {"thompson matched": "--", "annealed directed": "--", "ucb matched": "-."}
names = ["greedy", "thompson aggressive", "thompson matched", "ucb matched",
         "eps-greedy 0.10", "directed 0.10", "annealed directed", "spread"]
names_v1 = ["greedy", "thompson aggressive", "eps-greedy 0.10", "directed 0.10", "spread"]
active_v1 = ["greedy", "thompson aggressive", "eps-greedy 0.10", "directed 0.10"]

# ---------- Figure: policy_comparison (sweep medians + middle-half bands) ----------
w_traj = {la: np.stack([r["ci_lambda"][:, 0] for r in sweep_runs[la]]) for la in policy_colors}
fig, ax = plt.subplots(figsize=(12, 7))
band_policies = ("greedy", "directed 0.10", "spread")
for la in band_policies:
    q1, q3 = np.quantile(w_traj[la], [0.25, 0.75], axis=0)
    ax.fill_between(np.arange(T_WAVES), q1, q3, color=policy_colors[la], alpha=0.15)
for la in policy_colors:
    ax.plot(np.median(w_traj[la], axis=0), label=la, color=policy_colors[la],
            ls=policy_ls.get(la, "-"), lw=2)
ax.axhline(prior_width[0], color="gray", ls=":", label="prior width")
ax.set(xlabel="wave (week of the closed loop)",
       ylabel=r"$94\%$ interval width on $\lambda_1$ (half-saturation of ch1)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4)
ax.set_title(f"Identification of the plateau channel across {N_SEEDS} replications",
             fontsize=18, fontweight="bold")
fig.savefig(f"{FIG}/policy_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- terminal outcomes + scorecard ----------
term_w = {la: np.array([r["ci_lambda"][-1, 0] for r in sweep_runs[la]]) for la in names}
term_regret = {la: np.array([r["cum_regret"][-1] for r in sweep_runs[la]]) for la in names}
annual_oracle = T_WAVES * r_oracle
term_regret_pct = {la: 100.0 * term_regret[la] / annual_oracle for la in names}

sweep_summary = pl.DataFrame({
    "policy": names,
    "width_med": [float(np.median(term_w[la])) for la in names],
    "width_q10": [float(np.quantile(term_w[la], 0.10)) for la in names],
    "width_q90": [float(np.quantile(term_w[la], 0.90)) for la in names],
    "regret_pct_med": [float(np.median(term_regret_pct[la])) for la in names],
    "regret_pct_q10": [float(np.quantile(term_regret_pct[la], 0.10)) for la in names],
    "regret_pct_q90": [float(np.quantile(term_regret_pct[la], 0.90)) for la in names],
}).with_columns(pl.col(pl.Float64).round(2))

w_stack_v1 = np.stack([term_w[la] for la in active_v1])
n_dir_tightest = int(np.sum(np.stack([term_w[la] for la in names_v1]).argmin(axis=0)
                            == names_v1.index("directed 0.10")))
n_greedy_widest = int(np.sum(w_stack_v1.argmax(axis=0) == active_v1.index("greedy")))
n_dir_beats_eps = int(np.sum(term_w["directed 0.10"] < term_w["eps-greedy 0.10"]))
n_dir_dominates_tho = int(np.sum((term_w["directed 0.10"] <= term_w["thompson aggressive"])
                                 & (term_regret["directed 0.10"] <= term_regret["thompson aggressive"])))
n_dir_tightest_active = int(np.sum(w_stack_v1.argmin(axis=0) == active_v1.index("directed 0.10")))
n_dir_beats_spread = int(np.sum(term_w["directed 0.10"] < term_w["spread"]))
# UCB-specific reads
n_ucb_sharper_greedy = int(np.sum(term_w["ucb matched"] < term_w["greedy"]))
ucb_regret_rank = np.mean([np.mean(term_regret["ucb matched"] <= term_regret[la]) for la in names])

lines = []
lines.append(f"loaded {N_SEEDS} seeds; env=committed pixi.lock (pytensor 3.0.7 / arviz 1.2.0)")
lines.append(f"annual_oracle={annual_oracle:.1f}  prior_width_lambda1={prior_width[0]:.1f}")
lines.append("\nterminal outcomes across %d replications, median and [q10,q90]:" % N_SEEDS)
lines.append(str(sweep_summary))
lines.append(f"\npaired win counts out of {N_SEEDS} replications (original menu):")
lines.append(f"  directed tighter than eps-greedy at matched eps:      {n_dir_beats_eps}")
lines.append(f"  directed tightest of the original four active:        {n_dir_tightest_active}")
lines.append(f"  directed tightest of the original five (with spread): {n_dir_tightest}")
lines.append(f"  directed tighter than the spread reference:           {n_dir_beats_spread}")
lines.append(f"  greedy widest of the original four active:            {n_greedy_widest}")
lines.append(f"  directed Pareto-dominates aggressive Thompson:        {n_dir_dominates_tho}")
lines.append(f"\nUCB reads:")
lines.append(f"  ucb sharper than greedy on lambda_1:                  {n_ucb_sharper_greedy}/{N_SEEDS}")
lines.append(f"  ucb median terminal width:                            {np.median(term_w['ucb matched']):.1f}")
lines.append(f"  ucb median regret %% of oracle:                        {np.median(term_regret_pct['ucb matched']):.2f}")
lines.append(f"  greedy median terminal width:                         {np.median(term_w['greedy']):.1f}")
report = "\n".join(lines)
print(report)
open(f"{FIG}/scorecard.txt", "w").write(report)

# ---------- Figure: regret_tradeoff (median point per policy) ----------
fig, ax = plt.subplots(figsize=(11, 6.5))
for la in policy_colors:
    x = np.median(term_regret[la]); y = np.median(term_w[la])
    ax.scatter(x, y, color=policy_colors[la], s=90, zorder=3)
    ax.annotate(la, (x, y), textcoords="offset points", xytext=(8, 5), fontsize=9)
ax.set(xlabel="cumulative revenue regret vs. oracle at wave 52 (median, revenue units)",
       ylabel=r"terminal $94\%$ interval width on $\lambda_1$ (median)")
ax.set_title("The trade-off: identification bought per unit of regret (down-left is better)",
             fontsize=17, fontweight="bold")
fig.savefig(f"{FIG}/regret_tradeoff.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Figure: aimed_vs_unaimed (eps-greedy vs directed landings) ----------
# ceiling fraction h = r_c/beta_c of the recipient channel at each explore-week transfer
hill = G["hill"]
beta = world["beta"]; alpha = world["alpha"]; lam = world["lam"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, la in zip(axes, ["eps-greedy 0.10", "directed 0.10"]):
    recip, hfrac = [], []
    for r in sweep_runs[la]:
        sp = r["spend"]
        # infer transfers wave-to-wave is not logged here; approximate landing as
        # the per-wave recipient = channel that gained spend vs the reported plan.
        for t in range(1, T_WAVES):
            d = sp[t] - sp[t - 1]
            j = int(np.argmax(d))
            if d[j] > 1e-6:
                rj = hill(np.array([sp[t, j]]), beta[j], alpha[j], lam[j])[0]
                recip.append(j); hfrac.append(rj / beta[j])
    ax.hist(hfrac, bins=np.linspace(0, 1, 21), color=policy_colors[la])
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_title(la); ax.set_xlabel(r"recipient landing $h=r_c/\beta_c$ (bend at 0.5)")
axes[0].set_ylabel("explore-week landings (pooled over sweep)")
fig.suptitle("Where the exploration transfers land: unaimed vs aimed", fontsize=15, fontweight="bold")
fig.savefig(f"{FIG}/aimed_vs_unaimed.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print("\nWROTE:", os.listdir(FIG))
