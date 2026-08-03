"""One generator for every number and every fleet figure in the white paper.

Reads the 8-policy fleet (3 worlds x 8 policies x 20 seeds, run from the
committed exp/policy_engine.py dispatch) and writes:

  * exp/results/fleet_numbers.json  -- every number the prose quotes
  * exp/results/fleet_numbers.txt   -- the same, human-readable
  * docs/white_paper/figures/*.png  -- every figure that comes from the fleet

Before this module the stationary figures came from exp/ucb/reduce_paper.py
(a different sweep, whose engine is not committed) while the gem and shock
figures came from exp/gen_harder_figs_fleet.py, so three of the eight policies
carried numbers from an engine the repo cannot reproduce, and UCB was labelled
"matched" in one half of the paper and "aggressive" in the other. Everything
now comes from the one fleet and the one canonical label set.

  reads : $MMM_FLEET_ROOT/{stationary,gem,shock}/seed_*.pkl  (default /tmp/results)
  writes: $MMM_FIGS_OUT (default docs/white_paper/figures), exp/results/

Dollar figures use one $50M annual-revenue anchor, as in the paper: a policy's
revenue given up is a fraction of that world's annual oracle revenue, and the
dollar gloss is that fraction times the anchor.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "0"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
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
os.makedirs(OUT, exist_ok=True)
os.makedirs(NUMDIR, exist_ok=True)

DOLLAR_ANCHOR = 50_000_000
GEM = 2  # the hidden-gem / dark channel index (ch3)
# The shock world switches the truth on a 0-based wave index: exp/shock_regime.py
# uses the pre-shock ceiling while t < T_SHOCK, so waves 0..25 are pre-shock and
# wave 26 is the first post-shock week. Figures here label weeks 1..T, i.e. wave t
# is week t+1, so the last pre-shock week is 26 and the first post-shock week is 27.
# The change therefore belongs on the boundary between them, not on week 26 itself.
T_SHOCK = int(os.environ.get("T_SHOCK", "26"))  # 0-based wave of the first post-shock week
SHOCK_EDGE = T_SHOCK + 0.5  # same instant in the 1-based week coordinates of the figures

# ---- ONE canonical label set, used by every figure, table and sentence -------
# The engine's bare keys are the two variants that need disambiguating:
#   'thompson' = aggressive, re-plans the whole budget from a posterior draw
#   'ucb'      = matched cadence, one capped slice about one week in ten
CANON = {"thompson": "thompson aggressive", "ucb": "ucb matched"}
NAMES = ["greedy", "thompson matched", "ucb matched", "eps-greedy 0.10",
         "thompson aggressive", "annealed directed", "directed 0.10", "spread"]
ACTIVE = [la for la in NAMES if la != "spread"]
COLORS = {"greedy": "C7", "thompson aggressive": "C0", "eps-greedy 0.10": "C1",
          "directed 0.10": "C3", "spread": "C2", "thompson matched": "C9",
          "annealed directed": "C4", "ucb matched": "C6"}
LS = {"thompson matched": "--", "annealed directed": "--", "ucb matched": "-."}
GLOSS = {  # the plain-language tag the paper attaches to each name
    "greedy": "no exploration", "spread": "measurement ceiling",
    "eps-greedy 0.10": "unaimed", "directed 0.10": "aimed at learning",
    "annealed directed": "aimed, annealed rate", "thompson matched": "aimed at revenue",
    "ucb matched": "aimed at revenue via optimism", "thompson aggressive": "uncapped",
}
ANNEAL_EPS_MAX, ANNEAL_EPS_FLOOR, LARGE_STEP_U = 0.14, 0.02, 0.25

SHEET = []


def emit(s=""):
    print(s)
    SHEET.append(s)


def sty(la, lw=2):
    return dict(color=COLORS[la], ls=LS.get(la, "-"), lw=lw, label=la)


def load(world):
    fs = sorted(glob.glob(f"{ROOT}/{world}/seed_*.pkl"),
                key=lambda p: int(p.split("_")[-1].split(".")[0]))
    if not fs:
        raise SystemExit(f"no seed_*.pkl under {ROOT}/{world}; set MMM_FLEET_ROOT")
    runs = [{CANON.get(k, k): v for k, v in pickle.load(open(f, "rb")).items()} for f in fs]
    for r in runs:
        assert set(r) == set(NAMES), sorted(r)
    return runs


WORLDS = {w: load(w) for w in ("stationary", "gem", "shock")}
N_SEEDS = len(WORLDS["stationary"])
T = int(np.asarray(WORLDS["stationary"][0]["greedy"]["revenue"]).shape[0])
waves = np.arange(1, T + 1)


def oracle_path(world):
    """Per-wave oracle revenue for a world, from that world's own run record."""
    runs = WORLDS[world]
    r0 = runs[0]["greedy"]
    if world == "shock":  # the oracle moves, so the worker logged its path
        return np.asarray(r0["oracle"], dtype=float)
    total = float(np.sum(r0["revenue"])) + float(np.asarray(r0["cum_regret"])[-1])
    return np.full(T, total / T)


ORACLE = {w: oracle_path(w) for w in WORLDS}
ANNUAL = {w: float(ORACLE[w].sum()) for w in WORLDS}


def term_width(world):
    return {la: np.array([r[la]["ci_lambda"][-1, 0] for r in WORLDS[world]]) for la in NAMES}


def term_regret(world):
    return {la: np.array([float(np.asarray(r[la]["cum_regret"])[-1]) for r in WORLDS[world]])
            for la in NAMES}


W = {w: term_width(w) for w in WORLDS}
R = {w: term_regret(w) for w in WORLDS}
RPCT = {w: {la: 100.0 * R[w][la] / ANNUAL[w] for la in NAMES} for w in WORLDS}
# paired per-seed dollars over greedy (all policies share a seed's world + noise)
EXTRA_M = {w: {la: (R[w]["greedy"] - R[w][la]) / ANNUAL[w] * DOLLAR_ANCHOR / 1e6
               for la in NAMES} for w in WORLDS}


# ============================ prior width on lambda_1 ========================
def prior_width_lambda1():
    """94% prior interval width on lambda_1, from the loop's own prior fit."""
    nb = json.load(open(os.path.join(_REPO, "notebooks/adaptive_budget_simulation.ipynb")))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    G = {}
    for idx in [0, 1, 2, 3, 4, 5, 15]:
        body = "\n".join(l for l in "".join(cells[idx]["source"]).splitlines()
                         if not l.lstrip().startswith("%"))
        exec(compile(body, "<cell>", "exec"), G)
    eta0, _ = G["refit_mcmc"](np.zeros((G["T_WAVES"], G["world"]["C"])),
                              np.zeros((G["T_WAVES"], G["world"]["C"])), 0,
                              seed=1000, tune=200, draws=200)
    lam0 = np.exp(eta0[..., 2])
    return float(np.subtract(*np.quantile(lam0, [0.97, 0.03], axis=0))[0]), G


PRIOR_W, G = prior_width_lambda1()
CHANNELS, world, hill = G["CHANNELS"], G["world"], G["hill"]
BUDGET = G["BUDGET"]
# arviz-darkgrid sizes axis labels for a full-width notebook figure. The paper's
# figures are roughly half that size, so a long label ends up taller than the
# axes and matplotlib clips it. One smaller label size for every figure here.
plt.rcParams.update({"axes.labelsize": 11, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 9})

emit(f"fleet: {N_SEEDS} seeds x 8 policies x 3 worlds, {T} waves, engine=exp/policy_engine.py")
emit(f"annual oracle: " + ", ".join(f"{w}={ANNUAL[w]:.1f}" for w in WORLDS))
emit(f"prior 94% width on lambda_1 = {PRIOR_W:.1f}")
emit(f"dollar anchor = ${DOLLAR_ANCHOR/1e6:.0f}M annual revenue")

# ============================ STATIONARY numbers =============================
emit("\n===== TABLE tbl-uncert (stationary): terminal 94% width on lambda_1 =====")
order = sorted(NAMES, key=lambda la: -np.median(W["stationary"][la]))
emit(f"{'policy':22s} {'med':>6s} {'q25':>6s} {'q75':>6s} {'regret%':>8s} {'$M/yr':>7s}")
for la in order:
    w_, rp = W["stationary"][la], RPCT["stationary"][la]
    emit(f"{la:22s} {np.median(w_):6.1f} {np.quantile(w_,.25):6.1f} {np.quantile(w_,.75):6.1f} "
         f"{np.median(rp):8.2f} {np.median(rp)/100*DOLLAR_ANCHOR/1e6:7.2f}")

sw, sr = W["stationary"], R["stationary"]


def cnt(a, b):
    return int(np.sum(a < b))


pct_tighter = lambda a, b: float(np.median(100 * (1 - sw[a] / sw[b])))
emit("\n===== stationary win-counts (of 20) =====")
counts = {
    "directed_tighter_than_eps": cnt(sw["directed 0.10"], sw["eps-greedy 0.10"]),
    "directed_tighter_than_greedy": cnt(sw["directed 0.10"], sw["greedy"]),
    "eps_tighter_than_greedy": cnt(sw["eps-greedy 0.10"], sw["greedy"]),
    "ucb_tighter_than_greedy": cnt(sw["ucb matched"], sw["greedy"]),
    "matched_tighter_than_greedy": cnt(sw["thompson matched"], sw["greedy"]),
    "annealed_tighter_than_greedy": cnt(sw["annealed directed"], sw["greedy"]),
    "directed_tighter_than_matched": cnt(sw["directed 0.10"], sw["thompson matched"]),
    "annealed_tighter_than_directed": cnt(sw["annealed directed"], sw["directed 0.10"]),
    "annealed_cheaper_than_directed": cnt(sr["annealed directed"], sr["directed 0.10"]),
    "ucb_cheaper_than_greedy": cnt(sr["ucb matched"], sr["greedy"]),
    "matched_earns_more_than_directed": cnt(sr["thompson matched"], sr["directed 0.10"]),
    "aggressive_earns_more_than_eps": cnt(sr["thompson aggressive"], sr["eps-greedy 0.10"]),
    "aggressive_earns_more_than_directed": cnt(sr["thompson aggressive"], sr["directed 0.10"]),
}
for k, v in counts.items():
    emit(f"  {k:38s} {v}")
pcts = {
    "directed_vs_eps_pct_tighter": pct_tighter("directed 0.10", "eps-greedy 0.10"),
    "directed_vs_greedy_pct_tighter": pct_tighter("directed 0.10", "greedy"),
    "directed_vs_matched_pct_tighter": pct_tighter("directed 0.10", "thompson matched"),
    "spread_vs_greedy_pct_tighter": pct_tighter("spread", "greedy"),
}
for k, v in pcts.items():
    emit(f"  {k:38s} {v:.0f}%")
w6 = np.stack([sw[la] for la in ACTIVE])
winners = np.array(ACTIVE)[w6.argmin(axis=0)]
counts["directed_family_sharpest_of_active"] = int(
    np.sum((winners == "directed 0.10") | (winners == "annealed directed")))
counts["greedy_blurriest_of_active"] = int(
    np.sum(np.array(ACTIVE)[w6.argmax(axis=0)] == "greedy"))
emit(f"  directed family sharpest of the 7 active: {counts['directed_family_sharpest_of_active']}")
emit(f"  greedy blurriest of the 7 active:         {counts['greedy_blurriest_of_active']}")

# ---- how each policy actually used the two-size menu and the gate -----------
emit("\n===== how each explorer used the dials (stationary, pooled over seeds) =====")
dials = {}
for la in NAMES:
    runs = WORLDS["stationary"]
    ex = np.stack([r[la]["explored"] for r in runs])
    u = np.stack([r[la]["u_t"] for r in runs])
    eps = np.stack([r[la]["eps_t"] for r in runs])
    if not ex.any():
        dials[la] = {"explore_rate": 0.0, "large_step_share": None, "eps_mean": 0.0}
        emit(f"  {la:22s} never perturbs the plan")
        continue
    large = 100.0 * float(np.mean(u[ex] >= LARGE_STEP_U))
    mid = ex.shape[1] // 2
    dials[la] = {"explore_rate": float(ex.mean()), "large_step_share": large,
                 "eps_mean": float(eps.mean()), "moves_total": int(ex.sum()),
                 "moves_first_half": int(ex[:, :mid].sum()),
                 "moves_second_half": int(ex[:, mid:].sum())}
    emit(f"  {la:22s} explore weeks {100*ex.mean():5.1f}% of the year | "
         f"large (25%) step on {large:3.0f}% of them | mean gate eps {eps.mean():.3f} | "
         f"{int(ex.sum()):3d} moves ({int(ex[:, :mid].sum())} in H1, "
         f"{int(ex[:, mid:].sum())} in H2)")

ann_eps = np.stack([r["annealed directed"]["eps_t"] for r in WORLDS["stationary"]])
ann_u = np.stack([r["annealed directed"]["u_t"] for r in WORLDS["stationary"]])
ann_ex = np.stack([r["annealed directed"]["explored"] for r in WORLDS["stationary"]])
emit(f"  annealed schedule: eps starts {ann_eps[:,0].mean():.3f} ends {ann_eps[:,-1].mean():.3f}, "
     f"mean {ann_eps.mean():.3f} (1 week in {1/ann_eps.mean():.0f}); "
     f"realized explore rate median {np.median(ann_ex.mean(axis=1)):.3f}")

# ---- payback + dollars ------------------------------------------------------
emit("\n===== payback (fig-payback), year-end medians =====")
payback = {}
for la in ("greedy", "directed 0.10"):
    xs = np.stack([100.0 * np.asarray(r[la]["cum_regret"]) / ANNUAL["stationary"]
                   for r in WORLDS["stationary"]])
    ys = np.stack([100.0 * (1.0 - r[la]["ci_lambda"][:, 0] / PRIOR_W)
                   for r in WORLDS["stationary"]])
    payback[la] = (np.median(xs, axis=0), np.median(ys, axis=0))
    emit(f"  {la:16s} conceded {payback[la][0][-1]:.2f}% of annual oracle "
         f"(${payback[la][0][-1]/100*DOLLAR_ANCHOR/1e3:.0f}k) | "
         f"blur removed {payback[la][1][-1]:.0f}%")
blur = {la: float(np.median(100.0 * (1.0 - sw[la] / PRIOR_W))) for la in NAMES}
premium_pts = float(np.median(RPCT["stationary"]["directed 0.10"])
                    - np.median(RPCT["stationary"]["greedy"]))
emit(f"  directed premium over greedy: {premium_pts:.2f} pts -> "
     f"${premium_pts/100*DOLLAR_ANCHOR/1e3:.0f}k on $50M "
     f"(${premium_pts/100*10e6/1e3:.0f}k on $10M, ${premium_pts/100*200e6/1e3:.0f}k on $200M)")
emit("  blur removed by policy: " + ", ".join(f"{la}={blur[la]:.0f}%" for la in NAMES))

ok_min = min(float(r[la]["decision_ok"].mean()) for la in ACTIVE
             if la != "thompson aggressive" for r in WORLDS["stationary"])
emit(f"  worst decision_ok share (capped explorers + greedy): {100*ok_min:.0f}% of weeks")

# ---- aimed vs unaimed -------------------------------------------------------
emit("\n===== aimed vs unaimed (fig-aimed) =====")
land = {}
for la in ("eps-greedy 0.10", "directed 0.10"):
    moves = np.concatenate([r[la]["move"][r[la]["explored"]] for r in WORLDS["stationary"]])
    spends = np.concatenate([r[la]["spend"][r[la]["explored"]] for r in WORLDS["stationary"]])
    recip = moves[:, 1].astype(int)
    s_land = spends[np.arange(len(recip)), recip]
    h = hill(s_land, 1.0, world["alpha"][recip], world["lam"][recip])
    land[la] = (recip, h)
    dark = 100.0 * float(np.mean(recip == GEM))
    band = 100.0 * float(np.mean(np.abs(h[recip != GEM] - 0.5) <= 0.2))
    emit(f"  {la:16s} {len(recip):4d} explore weeks | into the dark channel {dark:.0f}% | "
         f"other landings in the bend band {band:.0f}%")

# ============================ GEM / SHOCK numbers ============================
for w in ("gem", "shock"):
    emit(f"\n===== {w.upper()} =====")
    emit(f"{'policy':22s} {'regret%':>8s} {'$M vs greedy':>13s} {'beats/20':>9s} {'width':>7s}")
    for la in NAMES:
        emit(f"{la:22s} {np.median(RPCT[w][la]):8.2f} {np.median(EXTRA_M[w][la]):13.2f} "
             f"{cnt(R[w][la], R[w]['greedy']):9d} {np.median(W[w][la]):7.1f}")
    funds = {}
    for la in NAMES:
        sp = np.stack([np.asarray(r[la]["spend"])[:, GEM] for r in WORLDS[w]])
        funds[la] = int(np.sum(sp.mean(axis=1) > 0.02 * BUDGET))
    emit("  funds the gem (mean weekly spend > 2% of budget) in k/20 runs: "
         + ", ".join(f"{la}={funds[la]}" for la in NAMES))


def median_share(w):
    cum = np.cumsum(ORACLE[w])
    return {la: 100.0 * np.median(np.stack(
        [np.cumsum(np.asarray(r[la]["revenue"])) / cum for r in WORLDS[w]]), axis=0)
        for la in NAMES}


SHARE = {w: median_share(w) for w in ("gem", "shock")}
for w in ("gem", "shock"):
    emit(f"  {w} final cumulative revenue share of oracle: "
         + ", ".join(f"{la}={SHARE[w][la][-1]:.0f}%" for la in NAMES))

# ================================= FIGURES ===================================
DOLLAR_NOTE = f"dollar gloss: ${DOLLAR_ANCHOR/1e6:.0f}M/yr anchor"


def dollar_axis(ax, frac_of_annual=True, top=True):
    """Twin a %-of-annual-oracle axis with the same scale read in dollars."""
    sec = ax.secondary_xaxis("top", functions=(lambda p: p / 100 * DOLLAR_ANCHOR / 1e6,
                                               lambda d: d * 1e6 / DOLLAR_ANCHOR * 100))
    sec.set_xlabel(f"the same, in dollars on a \\${DOLLAR_ANCHOR/1e6:.0f}M business (\\$M/yr)")
    return sec


# ---- fig-policies: policy_comparison ---------------------------------------
traj = {la: np.stack([r[la]["ci_lambda"][:, 0] for r in WORLDS["stationary"]]) for la in NAMES}
fig, ax = plt.subplots(figsize=(12, 7))
for la in ("greedy", "directed 0.10", "spread"):
    q1, q3 = np.quantile(traj[la], [0.25, 0.75], axis=0)
    ax.fill_between(waves, q1, q3, color=COLORS[la], alpha=0.15)
for la in NAMES:
    ax.plot(waves, np.median(traj[la], axis=0), **sty(la))
ax.axhline(PRIOR_W, color="gray", ls=":", label="prior width (before any data)")
ax.set(xlabel="week of the closed loop",
       ylabel=r"$94\%$ interval width on $\lambda_1$ (half-saturation of ch1)")
fig.legend(loc="outside lower center", ncol=3)
ax.set_title(f"Identification of the flagship channel across {N_SEEDS} re-runs",
             fontsize=17, fontweight="bold")
save(fig, f"{OUT}/policy_comparison.png", dpi=160)

# ---- fig-aimed: aimed_vs_unaimed -------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
bw = 0.38
for off, la in ((-bw / 2, "eps-greedy 0.10"), (bw / 2, "directed 0.10")):
    recip = land[la][0]
    share = 100.0 * np.bincount(recip, minlength=world["C"]) / len(recip)
    axes[0].bar(np.arange(world["C"]) + off, share, bw, color=COLORS[la],
                label=f"{la} ({GLOSS[la]})")
axes[0].set_xticks(np.arange(world["C"]), CHANNELS)
axes[0].set(xlabel="recipient channel",
            ylabel=r"share of explore weeks receiving the slice ($\%$)")
axes[0].set_title("who receives the moved slice")
axes[0].legend()
for la in ("eps-greedy 0.10", "directed 0.10"):
    axes[1].hist(land[la][1], bins=np.linspace(0, 1, 26), density=True, alpha=0.55,
                 color=COLORS[la], label=f"{la} ({GLOSS[la]})")
axes[1].axvline(0.5, color="C2", ls=":", lw=2, label=r"the bend ($h=0.5$)")
axes[1].set(xlabel=r"recipient's landing position on its curve, $h = r_c/\beta_c$",
            ylabel="density over explore weeks")
axes[1].set_title("where the recipient lands on its own curve")
axes[1].legend()
fig.suptitle(f"Where the exploration landed: aimed versus unaimed transfers "
             f"(pooled over {N_SEEDS} re-runs)", fontsize=18, fontweight="bold")
save(fig, f"{OUT}/aimed_vs_unaimed.png", dpi=160)

# ---- fig-cost: regret_tradeoff, x in % of annual revenue + dollar axis ------
fig, ax = plt.subplots(figsize=(11, 6.8))
for la in NAMES:
    ax.scatter(RPCT["stationary"][la], sw[la], color=COLORS[la], s=16, alpha=0.30, zorder=2)
    x, y = np.median(RPCT["stationary"][la]), np.median(sw[la])
    ax.scatter(x, y, color=COLORS[la], marker="D", s=130, edgecolor="k", linewidth=0.6,
               zorder=4, label=f"{la} ({GLOSS[la]})")
ax.set_xscale("log")
ticks = [0.6, 0.8, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0]
ax.set_xticks(ticks)
ax.set_xticklabels([f"{t:g}%" for t in ticks])
ax.set(xlabel="revenue given up over the year (% of annual revenue, log scale)",
       ylabel=r"terminal $94\%$ interval width on $\lambda_1$ (lower = sharper)")
sec = ax.secondary_xaxis("top", functions=(lambda p: p / 100 * DOLLAR_ANCHOR / 1e6,
                                           lambda d: d * 1e6 / DOLLAR_ANCHOR * 100))
sec.set_xlabel(f"the same cost in dollars on a \\${DOLLAR_ANCHOR/1e6:.0f}M business (\\$M/yr)")
sec.set_xticks([0.3, 0.5, 0.75, 1, 2.5, 5, 8])
sec.set_xticklabels([r"\$0.3M", r"\$0.5M", r"\$0.75M", r"\$1M", r"\$2.5M", r"\$5M", r"\$8M"])
fig.legend(loc="outside lower center", ncol=3, fontsize=9)
ax.set_title("What each policy paid and what it learned (down-left is better)",
             fontsize=17, fontweight="bold")
save(fig, f"{OUT}/regret_tradeoff.png", dpi=160)

# ---- fig-payback: payback_curve, % ticks + dollar axis ----------------------
fig, ax = plt.subplots(figsize=(12, 7))
marks = [12, 25, 38, 51]
for la in ("greedy", "directed 0.10"):
    x, y = payback[la]
    ax.plot(x, y, color=COLORS[la], lw=2.2, label=f"{la} ({GLOSS[la]})")
    ax.scatter(x[marks], y[marks], color=COLORS[la], s=45, zorder=3)
    for wk in marks:
        ax.annotate(f"w{wk+1}", (x[wk], y[wk]), textcoords="offset points",
                    xytext=(6, -4), fontsize=13)
for la, (x, y) in payback.items():
    ax.annotate(f"${x[-1]/100*DOLLAR_ANCHOR/1e3:.0f}k/yr", (x[-1], y[-1]),
                textcoords="offset points", xytext=(-4, 10), fontsize=12,
                color=COLORS[la], fontweight="bold", ha="right")
xt = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
ax.set_xticks(xt)
ax.set_xticklabels([f"{t:g}%" for t in xt])
ax.set(xlabel="cumulative revenue given up to date (% of annual revenue)",
       ylabel=r"identification bought (% of the prior $\lambda_1$ width eliminated)")
sec = ax.secondary_xaxis("top", functions=(lambda p: p / 100 * DOLLAR_ANCHOR / 1e3,
                                           lambda d: d * 1e3 / DOLLAR_ANCHOR * 100))
sec.set_xlabel(f"the same, in dollars on a \\${DOLLAR_ANCHOR/1e6:.0f}M business (\\$k/yr)")
ax.legend(loc="lower right")
ax.set_title("The payback curve: identification bought per point of revenue given up",
             fontsize=17, fontweight="bold")
save(fig, f"{OUT}/payback_curve.png", dpi=160)

# ---- fig-dollars: dollars_payback ------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
pols = ["greedy", "thompson matched", "directed 0.10"]
dnames = ["greedy\n(just optimize)", "matched Thompson\n(aimed at revenue)",
          "directed\n(aimed at learning)"]
axd = axes[0]
dollars = [float(np.median(RPCT["stationary"][p])) / 100 * DOLLAR_ANCHOR / 1e3 for p in pols]
axd.bar(np.arange(3), dollars, 0.55, color=[COLORS[p] for p in pols])
for xi, p, d in zip(range(3), pols, dollars):
    axd.text(xi, d + 8, f"\\${d:,.0f}k\n({np.median(RPCT['stationary'][p]):.1f}%)", ha="center",
             va="bottom", fontsize=8.5, color=COLORS[p], fontweight="bold")
    axd.text(xi, 6, f"{blur[p]:.0f}% blur\nremoved", ha="center", va="bottom",
             fontsize=7.5, color="white")
axd.set_xticks(np.arange(3))
axd.set_xticklabels(dnames, fontsize=8.5)
axd.set_ylabel(r"annual revenue given up (\$k/yr)")
axd.set_ylim(0, max(dollars) * 1.35)
rot = float(np.median(RPCT["stationary"]["spread"]))
axd.set_title(f"What each loop costs on \\${DOLLAR_ANCHOR/1e6:.0f}M/yr\n"
              f"(constant rotation is off-scale: {rot:.0f}% = "
              f"\\${rot/100*DOLLAR_ANCHOR/1e6:.1f}M/yr, never run it)", fontsize=9)
axd.spines[["top", "right"]].set_visible(False)
axr = axes[1]
scales = [10_000_000, 50_000_000, 200_000_000]
prem = [premium_pts / 100 * sc / 1e3 for sc in scales]
axr.bar(np.arange(3), prem, 0.55, color=COLORS["directed 0.10"])
for xi, pr in zip(range(3), prem):
    axr.text(xi, pr + max(prem) * 0.02, f"\\${pr:,.0f}k/yr", ha="center", va="bottom",
             fontsize=9, color=COLORS["directed 0.10"], fontweight="bold")
axr.set_xticks(np.arange(3))
axr.set_xticklabels([f"\\${sc/1e6:.0f}M" for sc in scales])
axr.set_xlabel("business size: annual modeled revenue")
axr.set_ylabel(r"directed's extra cost (\$k/yr)")
axr.set_ylim(0, max(prem) * 1.25)
axr.set_title(f"The premium to keep learning: {premium_pts:.1f} points of revenue\n"
              f"buys about half the model's blur removed instead of a quarter", fontsize=9)
axr.spines[["top", "right"]].set_visible(False)
save(fig, f"{OUT}/dollars_payback.png", dpi=160)

# ---- fig-trap: gem_spend ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.8, 4.8))
for la in NAMES:
    med = np.median(np.stack([np.asarray(r[la]["spend"])[:, GEM] for r in WORLDS["gem"]]), axis=0)
    ax.plot(waves, med, **sty(la))
ax.axhline(150, color="k", ls="--", lw=1.2, label="oracle gem spend (a quarter of the budget)")
ax.set(xlabel="week of the closed loop",
       ylabel=f"weekly spend on the hidden gem (ch{GEM+1})")
ax.set_ylim(bottom=-5)
sec = ax.secondary_yaxis("right", functions=(lambda s: 100 * s / BUDGET,
                                             lambda p: p / 100 * BUDGET))
sec.set_ylabel("% of the weekly budget")
fig.legend(loc="outside lower center", ncol=3, fontsize=8)
save(fig, f"{OUT}/gem_spend.png", dpi=150)

# ---- fig-earn / fig-shock: cumulative share with a dollar axis --------------
for w, fname, vline in (("gem", "earn_curve.png", None),
                        ("shock", "shock_trajectory.png", SHOCK_EDGE)):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for la in NAMES:
        ax.plot(waves, SHARE[w][la], **sty(la))
    ax.axhline(100, color="gray", ls=":", lw=1.2,
               label="oracle" + (" (moving)" if w == "shock" else ""))
    if vline:
        ax.axvline(vline, color="k", lw=1.0, alpha=0.5)
        ax.text(vline + 0.4, ax.get_ylim()[0] + 3,
                f"mid-year shock (after wk {T_SHOCK})", fontsize=8,
                rotation=90, va="bottom")
    ax.set(xlabel="week of the closed loop",
           ylabel="cumulative revenue (% of oracle to date)")
    sec = ax.secondary_yaxis("right", functions=(lambda p: p / 100 * DOLLAR_ANCHOR / 1e6,
                                                 lambda d: d * 1e6 / DOLLAR_ANCHOR * 100))
    sec.set_ylabel(f"run-rate (\\$M/yr on \\${DOLLAR_ANCHOR/1e6:.0f}M)")
    fig.legend(loc="outside lower center", ncol=3, fontsize=8)
    save(fig, f"{OUT}/{fname}", dpi=150)

# ---- fig-dollars-hard: dollars_bar (gem) ------------------------------------
bars = [la for la in NAMES if la != "greedy"]
vals = [float(np.median(EXTRA_M["gem"][la])) for la in bars]
fig, ax = plt.subplots(figsize=(7.8, 4.6))
ax.bar(range(len(bars)), vals, color=[COLORS[la] for la in bars])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(bars)))
ax.set_xticklabels([f"{la}\n({GLOSS[la]})" for la in bars], rotation=30, ha="right", fontsize=7.5)
ax.set(ylabel=r"extra annual revenue vs greedy (\$M/yr)")
for i, v in enumerate(vals):
    ax.text(i, v + 0.2, f"\\${v:.1f}M", ha="center", fontsize=8)
save(fig, f"{OUT}/dollars_bar.png", dpi=150)

# ================================ write out ==================================
payload = {
    "meta": {"n_seeds": N_SEEDS, "waves": T, "dollar_anchor_usd": DOLLAR_ANCHOR,
             "prior_width_lambda1": round(PRIOR_W, 2),
             "annual_oracle": {w: round(ANNUAL[w], 1) for w in WORLDS},
             "canonical_names": NAMES,
             "provenance": "8-policy fleet from exp/policy_engine.py, 20 seeds x 3 worlds, "
                           "tune=draws=200; regenerate with exp/fleet_report.py"},
    "stationary": {
        "policies": {la: {
            "width_med": round(float(np.median(sw[la])), 1),
            "width_iqr": [round(float(np.quantile(sw[la], .25)), 1),
                          round(float(np.quantile(sw[la], .75)), 1)],
            "regret_pct_med": round(float(np.median(RPCT["stationary"][la])), 2),
            "dollars_given_up_M": round(float(np.median(RPCT["stationary"][la]))
                                        / 100 * DOLLAR_ANCHOR / 1e6, 3),
            "blur_removed_pct": round(blur[la], 0),
            "dials": dials[la],
        } for la in NAMES},
        "counts": counts, "pcts": {k: round(v, 0) for k, v in pcts.items()},
        "premium_pts_directed_vs_greedy": round(premium_pts, 2),
        "premium_usd_50M": round(premium_pts / 100 * DOLLAR_ANCHOR),
        "payback_year_end": {la: [round(float(payback[la][0][-1]), 2),
                                  round(float(payback[la][1][-1]), 0)] for la in payback},
        "decision_ok_worst_pct": round(100 * ok_min, 0),
        "aimed": {la: {"explore_weeks": int(len(land[la][0])),
                       "into_dark_pct": round(100 * float(np.mean(land[la][0] == GEM))),
                       "bend_band_pct": round(100 * float(np.mean(
                           np.abs(land[la][1][land[la][0] != GEM] - 0.5) <= 0.2)))}
                  for la in land},
    },
}
for w in ("gem", "shock"):
    payload[w] = {"policies": {la: {
        "regret_pct_med": round(float(np.median(RPCT[w][la])), 2),
        "extra_M_vs_greedy": round(float(np.median(EXTRA_M[w][la])), 2),
        "beats_greedy": cnt(R[w][la], R[w]["greedy"]),
        "width_med": round(float(np.median(W[w][la])), 1),
        "final_share_pct": round(float(SHARE[w][la][-1]), 1),
    } for la in NAMES}}

json.dump(payload, open(f"{NUMDIR}/fleet_numbers.json", "w"), indent=2)
open(f"{NUMDIR}/fleet_numbers.txt", "w").write("\n".join(SHEET))
print("\nWROTE", f"{NUMDIR}/fleet_numbers.json", "and figures to", OUT)
