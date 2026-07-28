"""One authoritative reduce for the paper's STATIONARY sections.

Reads the full-roster 20-seed sweep (7 paper policies + matched-cadence UCB) at
the committed pixi.lock, regenerates every stationary figure with UCB folded in
as a first-class line, and prints a labelled NUMBER SHEET mapping each figure to
the exact value the prose must state. All estimand definitions are ported
verbatim from notebooks/adaptive_budget_simulation.ipynb (cells 28, 29, 30, 33)
so the numbers match the notebook engine; only UCB is added and the featured
single-run instrument checks (which need `res`) are dropped.

Reads : /tmp/results/full/seed_*.pkl
Writes: /tmp/results/fig2/{policy_comparison,regret_tradeoff,aimed_vs_unaimed,
                           payback_curve,move_size_annealing}.png
        /tmp/results/fig2/number_sheet.txt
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

FIG = "/tmp/results/fig2"
os.makedirs(FIG, exist_ok=True)

# --- reconstruct the cheap engine constants from the notebook ---
NB = "notebooks/adaptive_budget_simulation.ipynb"
nb = json.load(open(NB))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
G = {}


def run_cell(src):
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    exec(compile(body, "<cell>", "exec"), G)


for idx in [0, 1, 2, 3, 4, 5, 7, 16]:
    run_cell("".join(cells[idx]["source"]))

T_WAVES = G["T_WAVES"]
r_oracle = G["r_oracle"]
world = G["world"]
s_oracle = G["s_oracle"]
hill = G["hill"]
dr_dlam_pinned = G["dr_dlam_pinned"]
BUDGET = G["BUDGET"]
CHANNELS = G["CHANNELS"]
refit_mcmc = G["refit_mcmc"]
ANNEAL_EPS_FLOOR = G["ANNEAL_EPS_FLOOR"]
ANNEAL_EPS_MAX = G["ANNEAL_EPS_MAX"]
ANNEAL_STEP_U = G["ANNEAL_STEP_U"]
annual_oracle = T_WAVES * r_oracle

# prior width on lambda_1: single prior fit (no data), matches run_loop's prior fit
eta0, _ = refit_mcmc(
    np.zeros((T_WAVES, world["C"])), np.zeros((T_WAVES, world["C"])), 0,
    seed=1000, tune=200, draws=200,
)
lam0 = np.exp(eta0[..., 2])
prior_width = np.subtract(*np.quantile(lam0, [0.97, 0.03], axis=0))

# --- load the 20-seed full sweep ---
seed_files = sorted(
    glob.glob("/tmp/results/full/seed_*.pkl"),
    key=lambda p: int(p.split("_")[-1].split(".")[0]),
)
runs = [pickle.load(open(f, "rb")) for f in seed_files]
N_SEEDS = len(runs)
labels = list(runs[0].keys())
sweep_runs = {la: [r[la] for r in runs] for la in labels}

# ordering + styling (UCB appended as a first-class dash-dot line)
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
names = [
    "greedy", "thompson aggressive", "thompson matched", "ucb matched",
    "eps-greedy 0.10", "directed 0.10", "annealed directed", "spread",
]
names_v1 = ["greedy", "thompson aggressive", "eps-greedy 0.10", "directed 0.10", "spread"]
active_v1 = ["greedy", "thompson aggressive", "eps-greedy 0.10", "directed 0.10"]
active = [la for la in names if la != "spread"]  # six active policies

term_w = {la: np.array([r["ci_lambda"][-1, 0] for r in sweep_runs[la]]) for la in names}
term_regret = {la: np.array([r["cum_regret"][-1] for r in sweep_runs[la]]) for la in names}
term_regret_pct = {la: 100.0 * term_regret[la] / annual_oracle for la in names}

SHEET = []


def emit(s=""):
    print(s)
    SHEET.append(s)


emit(f"loaded {N_SEEDS} seeds; env=committed pixi.lock (pytensor 3.0.7 / arviz 1.2.0)")
emit(f"annual_oracle={annual_oracle:.1f}  prior_width_lambda1={prior_width[0]:.1f}")

# ================= TABLE (tbl-uncert): median + IQR [q25,q75] =================
emit("\n===== TABLE tbl-uncert: terminal 94% width on lambda_1, median [q25,q75] "
     "and regret % (blurriest -> sharpest) =====")
order = sorted(names, key=lambda la: -np.median(term_w[la]))
tbl = pl.DataFrame({
    "policy": order,
    "width_med": [round(float(np.median(term_w[la])), 1) for la in order],
    "width_q25": [round(float(np.quantile(term_w[la], 0.25)), 1) for la in order],
    "width_q75": [round(float(np.quantile(term_w[la], 0.75)), 1) for la in order],
    "regret_pct_med": [round(float(np.median(term_regret_pct[la])), 2) for la in order],
})
with pl.Config(tbl_rows=20, fmt_str_lengths=40):
    emit(str(tbl))

# ================= identification win-counts (cell 29) =================
w_stack_v1 = np.stack([term_w[la] for la in active_v1])
n_dir_tightest = int(np.sum(
    np.stack([term_w[la] for la in names_v1]).argmin(axis=0) == names_v1.index("directed 0.10")))
n_greedy_widest = int(np.sum(w_stack_v1.argmax(axis=0) == active_v1.index("greedy")))
n_dir_beats_eps = int(np.sum(term_w["directed 0.10"] < term_w["eps-greedy 0.10"]))
n_dir_tightest_active = int(np.sum(w_stack_v1.argmin(axis=0) == active_v1.index("directed 0.10")))
n_dir_beats_spread = int(np.sum(term_w["directed 0.10"] < term_w["spread"]))
n_dir_beats_greedy = int(np.sum(term_w["directed 0.10"] < term_w["greedy"]))
n_eps_beats_greedy = int(np.sum(term_w["eps-greedy 0.10"] < term_w["greedy"]))
n_ucb_beats_greedy = int(np.sum(term_w["ucb matched"] < term_w["greedy"]))
more_certain = 100 * (1 - term_w["directed 0.10"] / term_w["eps-greedy 0.10"])
dir_vs_greedy = 100 * (1 - term_w["directed 0.10"] / term_w["greedy"])

emit("\n===== identification win-counts (out of 20) =====")
emit(f"  [fig-policies/takeaway] directed tighter than eps-greedy (random shifts): {n_dir_beats_eps}")
emit(f"  [fig-policies] directed vs eps % tighter at median: {np.median(more_certain):.0f}%")
emit(f"  [tbl prose] directed tighter than greedy: {n_dir_beats_greedy}")
emit(f"  [tbl prose] eps-greedy tighter than greedy: {n_eps_beats_greedy}")
emit(f"  [tbl/UCB prose] UCB tighter than greedy: {n_ucb_beats_greedy}")
emit(f"  [intro '~30% less'] directed vs greedy % tighter at median: {np.median(dir_vs_greedy):.0f}%")
emit(f"  [takeaway] greedy widest of the four active: {n_greedy_widest}")
emit(f"  directed tightest of the four active: {n_dir_tightest_active}")
emit(f"  directed tightest of the five (with spread): {n_dir_tightest}")
emit(f"  directed tighter than spread reference: {n_dir_beats_spread}")

# matched Thompson vs directed (cell 29)
dir_vs_mat = 100 * (1 - term_w["directed 0.10"] / term_w["thompson matched"])
n_mat_beats_dir = int(np.sum(term_w["thompson matched"] < term_w["directed 0.10"]))
n_dir_beats_mat = N_SEEDS - n_mat_beats_dir
emit(f"\n  [fig-policies/puzzle/takeaway] directed tighter than matched Thompson: {n_dir_beats_mat}")
emit(f"  [fig-policies] directed vs matched % tighter at median: {np.median(dir_vs_mat):.0f}%")

# tightest among six active + directed-family
w_stack6 = np.stack([term_w[la] for la in active])
winners6 = w_stack6.argmin(axis=0)
tight_counts = {la: int(np.sum(winners6 == i)) for i, la in enumerate(active)}
dir_family_sharpest = int(np.sum(
    (np.array(active)[winners6] == "directed 0.10") | (np.array(active)[winners6] == "annealed directed")))
emit(f"\n  [takeaway] directed family (fixed or annealed) sharpest of six active: {dir_family_sharpest}")
emit("  tightest-of-six count per policy: " + ", ".join(f"{la}={n}" for la, n in tight_counts.items()))

# ================= earn ledger / cost (cell 29) =================
conceded_pct = {
    la: 100.0 * (term_regret[la] - term_regret["greedy"]) / annual_oracle
    for la in names if la != "greedy"
}
emit("\n===== cost / earn ledger: regret % of oracle (median) and conceded vs greedy (median points) =====")
for la in names:
    extra = "" if la == "greedy" else f" | conceded vs greedy {np.median(conceded_pct[la]):+.2f} pts"
    emit(f"  {la:22s} regret {np.median(term_regret_pct[la]):.2f}%{extra}")

n_tho_beats_eps_earn = int(np.sum(term_regret["thompson aggressive"] < term_regret["eps-greedy 0.10"]))
n_tho_beats_dir_earn = int(np.sum(term_regret["thompson aggressive"] < term_regret["directed 0.10"]))
n_mat_earns_more_than_dir = int(np.sum(term_regret["thompson matched"] < term_regret["directed 0.10"]))
n_mat_earns_more_than_agg = int(np.sum(term_regret["thompson matched"] < term_regret["thompson aggressive"]))
n_ucb_cheaper_greedy = int(np.sum(term_regret["ucb matched"] < term_regret["greedy"]))
emit(f"\n  [puzzle] aggressive Thompson out-earns eps-greedy: {n_tho_beats_eps_earn}; out-earns directed: {n_tho_beats_dir_earn}")
emit(f"  [puzzle] matched Thompson out-earns directed: {n_mat_earns_more_than_dir}; out-earns aggressive: {n_mat_earns_more_than_agg}")
emit(f"  [UCB prose] UCB cheaper (less regret) than greedy: {n_ucb_cheaper_greedy}")

# annealed schedule (cell 29 + cell 30)
n_ann_beats_dir = int(np.sum(term_w["annealed directed"] < term_w["directed 0.10"]))
n_ann_cheaper_dir = int(np.sum(term_regret["annealed directed"] < term_regret["directed 0.10"]))
ann_runs = sweep_runs["annealed directed"]
eps_mat = np.stack([r["eps_t"] for r in ann_runs])
u_mat = np.stack([r["u_t"] for r in ann_runs])
explored_mask = np.stack([r["explored"] for r in ann_runs])
realized_eps = eps_mat.mean(axis=1)
realized_rate = explored_mask.mean(axis=1)  # actual explore-week fraction
share_large_explored = 100.0 * float(np.mean(u_mat[explored_mask] >= ANNEAL_STEP_U))
emit("\n===== annealed schedule (fig-schedule) =====")
emit(f"  annealed tighter than fixed directed: {n_ann_beats_dir}; annealed cheaper: {n_ann_cheaper_dir}")
emit(f"  annealed median terminal width {np.median(term_w['annealed directed']):.1f} vs directed {np.median(term_w['directed 0.10']):.1f}")
emit(f"  annealed conceded vs greedy median {np.median(conceded_pct['annealed directed']):.2f} pts; directed {np.median(conceded_pct['directed 0.10']):.2f} pts")
emit(f"  realized mean eps_t median {np.median(realized_eps):.3f}; realized explore-week rate median {np.median(realized_rate):.3f}")
emit(f"  share of explore weeks fired at the large step: {share_large_explored:.0f}%")

# decision_ok (cell 29): the "98% of weeks within 5%" claim
ok_min_year6 = min(r["decision_ok"].mean() for la in active for r in sweep_runs[la])
emit(f"\n  [allocation claim] worst decision_ok share over six active policies & seeds: {100*ok_min_year6:.1f}% of weeks")

# ========================= FIGURES =========================
# ---- policy_comparison (8 lines, bands for greedy/directed/spread) ----
w_traj = {la: np.stack([r["ci_lambda"][:, 0] for r in sweep_runs[la]]) for la in policy_colors}
fig, ax = plt.subplots(figsize=(12, 7))
for la in ("greedy", "directed 0.10", "spread"):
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

# ---- regret_tradeoff (per-run dots + median diamonds, log-x) ----
fig, ax = plt.subplots(figsize=(11, 6.5))
for la in policy_colors:
    ax.scatter(term_regret[la], term_w[la], color=policy_colors[la], s=16,
               alpha=0.30, zorder=2)
    x = np.median(term_regret[la]); y = np.median(term_w[la])
    ax.scatter(x, y, color=policy_colors[la], marker="D", s=120,
               edgecolor="k", linewidth=0.6, zorder=4)
    ax.annotate(la, (x, y), textcoords="offset points", xytext=(9, 5), fontsize=9)
ax.set_xscale("log")
ax.set(xlabel="cumulative revenue regret vs. oracle at wave 52 (log scale, revenue units)",
       ylabel=r"terminal $94\%$ interval width on $\lambda_1$")
ax.set_title("The trade-off: identification bought per unit of regret (down-left is better)",
             fontsize=17, fontweight="bold")
fig.savefig(f"{FIG}/regret_tradeoff.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---- aimed_vs_unaimed (cell 28 verbatim, logged move[:,1] landings) ----
land = {}
for label in ["eps-greedy 0.10", "directed 0.10"]:
    moves, spends = [], []
    for r in sweep_runs[label]:
        moves.append(r["move"][r["explored"]])
        spends.append(r["spend"][r["explored"]])
    land[label] = (np.concatenate(moves), np.concatenate(spends))

fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
bar_w = 0.38
for off, label in [(-bar_w / 2, "eps-greedy 0.10"), (bar_w / 2, "directed 0.10")]:
    recips = land[label][0][:, 1].astype(int)
    share = 100.0 * np.bincount(recips, minlength=world["C"]) / len(recips)
    axes[0].bar(np.arange(world["C"]) + off, share, bar_w,
                color=policy_colors[label], label=label)
axes[0].set_xticks(np.arange(world["C"]), CHANNELS)
axes[0].set(xlabel="recipient channel",
            ylabel=r"share of explore weeks receiving the slice ($\%$)")
axes[0].set_title("who receives the moved slice")
axes[0].legend()
h_land = {}
for label in ["eps-greedy 0.10", "directed 0.10"]:
    m, sp = land[label]
    recips = m[:, 1].astype(int)
    s_land = sp[np.arange(len(recips)), recips]
    h_land[label] = hill(s_land, 1.0, world["alpha"][recips], world["lam"][recips])
    axes[1].hist(h_land[label], bins=np.linspace(0.0, 1.0, 26), density=True,
                 alpha=0.55, color=policy_colors[label], label=label)
axes[1].axvline(0.5, color="C2", ls=":", lw=2, label=r"the bend ($h = 0.5$)")
axes[1].set(xlabel=r"recipient's landing position on its curve, $h = r_c / \beta_c$",
            ylabel="density over explore weeks")
axes[1].set_title("where the recipient lands on its own curve")
axes[1].legend()
fig.suptitle(f"Where the exploration landed: aimed versus unaimed transfers "
             f"(pooled over {N_SEEDS} replications)", fontsize=18, fontweight="bold")
fig.savefig(f"{FIG}/aimed_vs_unaimed.png", dpi=160, bbox_inches="tight")
plt.close(fig)

emit("\n===== aimed_vs_unaimed (fig-aimed), from logged transfers move[:,1] =====")
for label in ["eps-greedy 0.10", "directed 0.10"]:
    recips = land[label][0][:, 1].astype(int)
    dark_share = 100.0 * np.mean(recips == 2)  # ch3 = index 2, the dark channel
    others = h_land[label][recips != 2]
    band_others = 100.0 * np.mean(np.abs(others - 0.5) <= 0.2)
    emit(f"  {label:16s} explore weeks {len(recips):4d} | into dark ch3: {dark_share:.0f}% "
         f"| non-ch3 landings in bend band [0.3,0.7]: {band_others:.0f}%")

# ---- move_size_annealing (cell 30: left static, right annealed schedule) ----
delta_grid = np.linspace(1.0, 169.0, 200)
b1, a1, l1 = world["beta"][0], world["alpha"][0], world["lam"][0]
b5, a5, l5 = world["beta"][4], world["alpha"][4], world["lam"][4]
s1_star, s5_star = float(s_oracle[0]), float(s_oracle[4])
info_delta = dr_dlam_pinned(s1_star - delta_grid, 0, s1_star)
info_delta = info_delta / info_delta.max()
cost_delta = (hill(s1_star, b1, a1, l1) - hill(s1_star - delta_grid, b1, a1, l1)) - (
    hill(s5_star + delta_grid, b5, a5, l5) - hill(s5_star, b5, a5, l5))
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
ax_l.plot(delta_grid, info_delta, color="C0",
          label=r"information signal about $\lambda_1$ (normalized)")
ax_cost = ax_l.twinx()
ax_cost.plot(delta_grid, cost_delta, color="C3", label="true weekly revenue cost of the transfer")
ax_cost.set_ylabel("weekly revenue cost (revenue units)", color="C3")
ax_cost.grid(None)
for step_mark in (0.10 * BUDGET, 0.25 * BUDGET):
    ax_l.axvline(step_mark, color="gray", ls=":")
    ax_l.annotate(f"menu step {step_mark:.0f}", (step_mark, 0.04), rotation=90,
                  fontsize=12, textcoords="offset points", xytext=(4, 0))
ax_l.set(xlabel=r"transfer size $\Delta$ (budget units, ch1 $\to$ ch5)",
         ylabel=r"information signal about $\lambda_1$ (normalized)")
ax_l.set_title("move size is a dial: signal rises, then cost catches up")
hl, ll = ax_l.get_legend_handles_labels()
hc, lc = ax_cost.get_legend_handles_labels()
ax_l.legend(hl + hc, ll + lc, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1)

waves_x = np.arange(1, T_WAVES + 1)
lo_e, hi_e = np.quantile(eps_mat, [0.25, 0.75], axis=0)
ax_r.fill_between(waves_x, lo_e, hi_e, color=policy_colors["annealed directed"], alpha=0.2)
ax_r.plot(waves_x, np.median(eps_mat, axis=0), color=policy_colors["annealed directed"],
          label=r"gate probability $\epsilon_t$ (median, middle-half band)")
ax_r.axhline(ANNEAL_EPS_FLOOR, color="gray", ls="--", label="permanent floor (drift insurance)")
ax_share = ax_r.twinx()
share_large_weekly = 100.0 * np.mean(u_mat >= ANNEAL_STEP_U, axis=0)
ax_share.plot(waves_x, share_large_weekly, color="C2", ls=":",
              label="share of replications in large-step mode")
ax_share.set_ylabel(r"large-step mode share ($\%$)", color="C2")
ax_share.set_ylim(-2, 102)
ax_share.grid(None)
ax_r.set(xlabel="wave (week of the closed loop)", ylabel=r"gate probability $\epsilon_t$",
         ylim=(0.0, ANNEAL_EPS_MAX * 1.1))
ax_r.set_title("the realized annealing schedule across the sweep")
hr, lr = ax_r.get_legend_handles_labels()
hs, ls_ = ax_share.get_legend_handles_labels()
ax_r.legend(hr + hs, lr + ls_, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=14)
fig.suptitle("Move size and the annealed schedule: the two exploration knobs",
             fontsize=18, fontweight="bold")
fig.savefig(f"{FIG}/move_size_annealing.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---- payback_curve (cell 33: greedy vs directed, prior_width baseline) ----
fig, ax = plt.subplots(figsize=(12, 7))
mark_weeks = [12, 25, 38, 51]
payback_terminal = {}
for label in ["greedy", "directed 0.10"]:
    xs = np.stack([100.0 * r["cum_regret"] / annual_oracle for r in sweep_runs[label]])
    ys = np.stack([100.0 * (1.0 - r["ci_lambda"][:, 0] / prior_width[0]) for r in sweep_runs[label]])
    x_med, y_med = np.median(xs, axis=0), np.median(ys, axis=0)
    payback_terminal[label] = (float(x_med[-1]), float(y_med[-1]))
    ax.plot(x_med, y_med, color=policy_colors[label], label=label)
    ax.scatter(x_med[mark_weeks], y_med[mark_weeks], color=policy_colors[label], s=45, zorder=3)
    for wk in mark_weeks:
        ax.annotate(f"w{wk + 1}", (x_med[wk], y_med[wk]), textcoords="offset points",
                    xytext=(6, -4), fontsize=15)
ax.set(xlabel=r"cumulative revenue conceded to date, $\%$ of annual oracle revenue",
       ylabel=r"identification bought: $\%$ of prior $\lambda_1$ width eliminated")
ax.set_title("The payback curve: identification bought per point of revenue conceded",
             fontsize=18, fontweight="bold")
ax.legend()
fig.savefig(f"{FIG}/payback_curve.png", dpi=160, bbox_inches="tight")
plt.close(fig)

emit("\n===== payback_curve (fig-payback), year-end medians =====")
for label, (x_end, y_end) in payback_terminal.items():
    emit(f"  {label:16s} conceded {x_end:.2f}% of annual oracle | eliminated {y_end:.0f}% of prior lambda_1 width")

# dollars anchors (easy regime, $50M)
emit("\n===== dollars (easy regime, $50M anchor) =====")
for la in ["greedy", "directed 0.10", "thompson matched", "spread"]:
    emit(f"  {la:16s} {np.median(term_regret_pct[la]):.2f}% -> ${np.median(term_regret_pct[la])/100*50:.2f}M/yr given up")
emit(f"  directed premium over greedy: {np.median(conceded_pct['directed 0.10']):.2f} pts "
     f"-> ${np.median(conceded_pct['directed 0.10'])/100*50:.3f}M/yr (${np.median(conceded_pct['directed 0.10'])/100*10*1000:.0f}k on $10M, "
     f"${np.median(conceded_pct['directed 0.10'])/100*200:.2f}M on $200M)")

# ---- dollars_payback (easy-regime $ view; medians recomputed at the lock) ----
REVENUE_ANCHOR = 50_000_000
elim = {la: np.median(100.0 * (1.0 - term_w[la] / prior_width[0])) / 100.0
        for la in ["greedy", "thompson matched", "directed 0.10"]}
REGRET = {
    "greedy": float(np.median(term_regret_pct["greedy"])) / 100.0,
    "thompson": float(np.median(term_regret_pct["thompson matched"])) / 100.0,
    "directed": float(np.median(term_regret_pct["directed 0.10"])) / 100.0,
    "rotation": float(np.median(term_regret_pct["spread"])) / 100.0,
}
UNC_REMOVED = {"greedy": elim["greedy"], "thompson": elim["thompson matched"],
               "directed": elim["directed 0.10"]}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
pols = ["greedy", "thompson", "directed"]
dnames = ["greedy\n(just optimize)", "matched Thompson\n(revenue-aimed)", "directed\nexploration"]
COL = {"greedy": "C7", "thompson": "C9", "directed": "C3"}
axd = axes[0]
xd = np.arange(len(pols))
dollars = [REGRET[p] * REVENUE_ANCHOR / 1000 for p in pols]
axd.bar(xd, dollars, 0.55, color=[COL[p] for p in pols])
for xi, p, d in zip(xd, pols, dollars):
    axd.text(xi, d + 8, f"${d:,.0f}k\n({REGRET[p]*100:.1f}%)", ha="center",
             va="bottom", fontsize=8.5, color=COL[p], fontweight="bold")
    axd.text(xi, 6, f"{int(round(UNC_REMOVED[p]*100))}% blur\nremoved", ha="center",
             va="bottom", fontsize=7.5, color="white")
axd.set_xticks(xd); axd.set_xticklabels(dnames, fontsize=8.5)
axd.set_ylabel("annual revenue given up ($k/yr)")
axd.set_ylim(0, max(dollars) * 1.35)
axd.set_title(f"What each loop costs on ${REVENUE_ANCHOR/1e6:.0f}M/yr\n"
              f"(constant rotation is off-scale: 17% = "
              f"${REGRET['rotation']*REVENUE_ANCHOR/1e6:.1f}M/yr \u2014 never run it)", fontsize=9)
axd.spines[["top", "right"]].set_visible(False)
axr = axes[1]
scales = [10_000_000, 50_000_000, 200_000_000]
premium_frac = REGRET["directed"] - REGRET["greedy"]
prem = [premium_frac * sc / 1000 for sc in scales]
xs = np.arange(len(scales))
axr.bar(xs, prem, 0.55, color="C3")
for xi, sc, pr in zip(xs, scales, prem):
    axr.text(xi, pr + max(prem) * 0.02, f"${pr:,.0f}k/yr", ha="center",
             va="bottom", fontsize=9, color="C3", fontweight="bold")
axr.set_xticks(xs); axr.set_xticklabels([f"${sc/1e6:.0f}M" for sc in scales])
axr.set_xlabel("annual revenue through the modeled channels")
axr.set_ylabel("extra cost of directed exploration ($k/yr)")
axr.set_ylim(0, max(prem) * 1.25)
axr.set_title(f"The premium to keep learning: {premium_frac*100:.1f} points of revenue\n"
              f"buys ~half the model's blur removed instead of about a quarter", fontsize=9)
axr.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{FIG}/dollars_payback.png", dpi=160)
plt.close(fig)
emit("\n===== dollars_payback figure inputs =====")
emit("  REGRET medians: " + ", ".join(f"{k}={v*100:.2f}%" for k, v in REGRET.items()))
emit(f"  blur removed: greedy {UNC_REMOVED['greedy']*100:.0f}%, matched {UNC_REMOVED['thompson']*100:.0f}%, directed {UNC_REMOVED['directed']*100:.0f}%")
emit(f"  premium {premium_frac*100:.2f} pts -> ${premium_frac*REVENUE_ANCHOR/1000:.0f}k on $50M "
     f"(${premium_frac*10_000_000/1000:.0f}k on $10M, ${premium_frac*200_000_000/1000:.0f}k on $200M)")

open(f"{FIG}/number_sheet.txt", "w").write("\n".join(SHEET))
print("\nWROTE:", sorted(os.listdir(FIG)))
