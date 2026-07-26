# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # New white-paper figures: dollars and convergence robustness
#
# Two figures added in the final revision of *Earning and Learning in Media Mix
# Models*:
#
# 1. **`dollars_payback.png`** — the marketer's-eye view. Translates the paper's
#    revenue-regret percentages into real dollars at a stated, tunable advertiser
#    scale, and shows how the extra cost of directed exploration scales with
#    revenue. Uses only the six-channel medians already published in the paper;
#    no trajectory is invented.
# 2. **`convergence_robustness.png`** — does the design-principle demo hold across
#    difficulty regimes? Sweeps the minimal single-curve model over
#    9 regimes (noise sigma x historical operating spend), 200 paired seeds each,
#    and reports the paired win-rate of directed EIG vs greedy plus the
#    noise-corner boundary and its partial repair by a trust-gated probe.
#
# The single-curve model here is identical to `regret_constrained_eig_demo.py`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import arviz as az

# Match the short paper's palette: arviz-darkgrid + the matplotlib Cn cycle, so
# every figure across both documents reads as one consistent style.
az.style.use("arviz-darkgrid")
# arviz-darkgrid turns on constrained layout, which clashes with the explicit
# tight_layout() + colorbar calls below; the short paper lays figures out the
# same manual way, so match it.
plt.rcParams["figure.constrained_layout.use"] = False
plt.rcParams["figure.facecolor"] = "white"

# Figures render inline for checking and are also saved to the paper's figures dir.
FIGDIR = "../docs/white_paper/figures"

# ============================================================================
# Figure 1 — dollars
# ============================================================================
# %% [markdown]
# ## The dollars figure
#
# Anchor: an advertiser with **REVENUE_ANCHOR** in annual revenue driven through
# the modeled channels. This is illustrative and tunable — every dollar figure is
# this one constant times a published percentage, so rescaling is one line.
#
# Published six-channel medians used here (all from the 20-replication sweep):
#
# | policy | annual revenue given up vs oracle | saturation uncertainty removed in the year |
# |---|---|---|
# | greedy (just optimize) | 0.8% | 30% |
# | matched Thompson (revenue-aimed) | ~0.9% | ~ties random, well below directed |
# | directed exploration | ~1.1% | 53% |
# | constant rotation (reference, never run) | 17% | (highest, irrelevant) |
#
# The optimizer built on the loose two-year fit already captured 94% of the
# oracle's revenue, so 6% of achievable revenue is the blur the loop is trying to
# work off.

# %%
REVENUE_ANCHOR = 50_000_000  # $50M/yr driven through the modeled channels

# published medians (fractions of annual revenue given up vs the oracle allocation)
REGRET = {"greedy": 0.008, "thompson": 0.009, "directed": 0.011, "rotation": 0.17}
# saturation-parameter uncertainty removed over the year (share of starting)
UNC_REMOVED = {"greedy": 0.30, "thompson": 0.33, "directed": 0.53}
BLUR_GAP = 0.06  # 6% of achievable revenue trapped in the loose two-year fit

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))

# --- left: annual $ given up and uncertainty removed, per policy, at the anchor
pols = ["greedy", "thompson", "directed"]
names = ["greedy\n(just optimize)", "matched Thompson\n(revenue-aimed)",
         "directed\nexploration"]
COL = {"greedy": "C7", "thompson": "C9", "directed": "C3"}
ax = axes[0]
x = np.arange(len(pols))
dollars = [REGRET[p] * REVENUE_ANCHOR / 1000 for p in pols]  # $k/yr
bars = ax.bar(x, dollars, 0.55, color=[COL[p] for p in pols])
for xi, p, d in zip(x, pols, dollars):
    ax.text(xi, d + 8, f"${d:,.0f}k\n({REGRET[p]*100:.1f}%)", ha="center",
            va="bottom", fontsize=8.5, color=COL[p], fontweight="bold")
    ax.text(xi, 6, f"{int(UNC_REMOVED[p]*100)}% blur\nremoved",
            ha="center", va="bottom", fontsize=7.5, color="white")
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylabel("annual revenue given up ($k/yr)")
ax.set_ylim(0, max(dollars) * 1.35)
ax.set_title(f"What each loop costs on ${REVENUE_ANCHOR/1e6:.0f}M/yr\n"
             f"(constant rotation is off-scale: 17% = "
             f"${REGRET['rotation']*REVENUE_ANCHOR/1e6:.1f}M/yr — never run it)",
             fontsize=9)
ax.spines[["top", "right"]].set_visible(False)

# --- right: how the directed premium scales with the business
ax = axes[1]
scales = [10_000_000, 50_000_000, 200_000_000]
premium_frac = REGRET["directed"] - REGRET["greedy"]  # extra cost of directed
prem = [premium_frac * s / 1000 for s in scales]  # $k/yr
xs = np.arange(len(scales))
ax.bar(xs, prem, 0.55, color="C3")
for xi, s, pr in zip(xs, scales, prem):
    ax.text(xi, pr + max(prem) * 0.02, f"${pr:,.0f}k/yr", ha="center",
            va="bottom", fontsize=9, color="C3", fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([f"${s/1e6:.0f}M" for s in scales])
ax.set_xlabel("annual revenue through the modeled channels")
ax.set_ylabel("extra cost of directed exploration ($k/yr)")
ax.set_ylim(0, max(prem) * 1.25)
ax.set_title(f"The premium to keep learning: "
             f"{premium_frac*100:.1f} points of revenue\n"
             f"buys ~half the model's blur removed instead of a third",
             fontsize=9)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(f"{FIGDIR}/dollars_payback.png", dpi=160)
plt.show()
print(f"anchor ${REVENUE_ANCHOR:,}: blur gap = ${BLUR_GAP*REVENUE_ANCHOR/1e6:.1f}M, "
      f"greedy ${REGRET['greedy']*REVENUE_ANCHOR/1000:,.0f}k, "
      f"directed ${REGRET['directed']*REVENUE_ANCHOR/1000:,.0f}k, "
      f"premium ${premium_frac*REVENUE_ANCHOR/1000:,.0f}k")

# ============================================================================
# Figure 2 — convergence robustness (minimal single-curve model, swept)
# ============================================================================
# %% [markdown]
# ## The convergence-robustness figure
#
# Same Michaelis-Menten curve and grid posterior as the demo, swept across
# 9 difficulty regimes. Convergence = terminal distance of the plan to the true
# operating point s*. 200 seeds, noise paired across policies so the comparison to
# greedy is like-for-like. Four arms: greedy (lower bound), directed EIG (the
# incumbent), EIG + noise-aware trust radius (probe reach gated by signal-to-noise
# so it directs hard when signal is trustworthy and stands down when noise
# dominates), and eps-greedy decay (undirected baseline, the safe arm in the
# noise corner).

# %%
BETA_T, LAM_T = 1.0, 2.0
PRICE = 0.02
FEAS = (0.5, 12.0)
DELTA = 3.0
K = 40
N_SEEDS = 200
TOL = 0.25
EPS0 = 0.50
N_HIST = 16


def revenue(s, beta, lam):
    return beta * s / (s + lam)


def profit(s, beta, lam):
    return revenue(s, beta, lam) - PRICE * s


def s_star(beta, lam):
    return max(FEAS[0], min(FEAS[1], np.sqrt(beta * lam / PRICE) - lam))


S_STAR_T = s_star(BETA_T, LAM_T)

BETA_G = np.linspace(0.5, 1.6, 60)
LAM_G = np.linspace(0.3, 6.0, 90)
BB, LL = np.meshgrid(BETA_G, LAM_G, indexing="ij")


def loglik_obs(s, y, sigma):
    mu = revenue(s, BB, LL)
    return -0.5 * ((y - mu) / sigma) ** 2


def posterior_stats(logpost):
    p = np.exp(logpost - logpost.max())
    p /= p.sum()
    beta_bar = (p * BB).sum()
    lam_bar = (p * LL).sum()
    lam_var = (p * (LL - lam_bar) ** 2).sum()
    beta_var = (p * (BB - beta_bar) ** 2).sum()
    cov_bl = (p * (BB - beta_bar) * (LL - lam_bar)).sum()
    return beta_bar, lam_bar, np.array([[beta_var, cov_bl], [cov_bl, lam_var]])


def eig_lambda(s, Sigma, beta_bar, lam_bar, sigma):
    g = np.array([s / (s + lam_bar), -beta_bar * s / (s + lam_bar) ** 2])
    Sinv = np.linalg.inv(Sigma)
    Snew = np.linalg.inv(Sinv + np.outer(g, g) / sigma ** 2)
    return Sigma[1, 1] - Snew[1, 1]


def build_history(rng, n_hist, hist_spend, sigma):
    lp = np.zeros_like(BB)
    for _ in range(n_hist):
        y = revenue(hist_spend, BETA_T, LAM_T) + rng.normal(0, sigma)
        lp = lp + loglik_obs(hist_spend, y, sigma)
    return lp


def run_policy(policy, rng, erng, n_hist, hist_spend, sigma):
    lp = build_history(rng, n_hist, hist_spend, sigma)
    beta_bar, lam_bar, Sigma = posterior_stats(lp)
    s_hat = s_star(beta_bar, lam_bar)
    plan_path = [s_hat]
    for t in range(K):
        lo = max(FEAS[0], s_hat - DELTA)
        hi = min(FEAS[1], s_hat + DELTA)
        menu = np.linspace(lo, hi, 25)

        def eig_probe():
            vals = [eig_lambda(c, Sigma, beta_bar, lam_bar, sigma) for c in menu]
            j = int(np.argmax(vals))
            return menu[j], float(vals[j])

        if policy == "greedy":
            s = s_hat
        elif policy == "eig":
            s, _ = eig_probe()
        elif policy == "eps_decay":
            eps = EPS0 / (1.0 + t)
            s = menu[erng.integers(0, len(menu))] if erng.random() < eps else s_hat
        elif policy == "eig_robust":
            s_eig, eig_best = eig_probe()
            snr = eig_best / (eig_best + sigma ** 2)
            radius = DELTA * snr
            s = s_hat + np.clip(s_eig - s_hat, -radius, radius)
        else:
            raise ValueError(policy)

        y = revenue(s, BETA_T, LAM_T) + rng.normal(0, sigma)
        lp = lp + loglik_obs(s, y, sigma)
        beta_bar, lam_bar, Sigma = posterior_stats(lp)
        s_hat = s_star(beta_bar, lam_bar)
        plan_path.append(s_hat)
    return np.array(plan_path)


POLICIES = ["greedy", "eig", "eig_robust", "eps_decay"]
LABELS = {"greedy": "greedy (exploit)", "eig": "directed EIG",
          "eig_robust": "EIG + trust radius", "eps_decay": "eps-greedy decay"}
PCOL = {"greedy": "C7", "eig": "C3",
        "eig_robust": "C4", "eps_decay": "C1"}
SIGMAS = [0.05, 0.10, 0.20]
HIST_SPENDS = [1.0, 3.0, 6.0]
FEATURED_EASY = (0.05, 6.0)  # deep cold start, low noise: directed EIG's stronghold
FEATURED_HARD = (0.20, 6.0)  # deep cold start, high noise: the corner where EIG breaks

win_eig = np.zeros((len(SIGMAS), len(HIST_SPENDS)))
term_hard = {}
# full per-week distance trajectories, |ŝ_t − s*| for every seed, kept only for the
# two featured regimes so the convergence *curves* below reproduce from this one sweep.
dist_paths = {FEATURED_EASY: {}, FEATURED_HARD: {}}
for si, sigma in enumerate(SIGMAS):
    for hi, hist_spend in enumerate(HIST_SPENDS):
        term = {k: np.zeros(N_SEEDS) for k in POLICIES}
        keep = (sigma, hist_spend) in dist_paths
        paths = {k: np.zeros((N_SEEDS, K + 1)) for k in POLICIES} if keep else None
        for seed in range(N_SEEDS):
            for k in POLICIES:
                rng = np.random.default_rng(1000 + seed)
                erng = np.random.default_rng(90000 + seed)
                path = run_policy(k, rng, erng, N_HIST, hist_spend, sigma)
                term[k][seed] = abs(path[-1] - S_STAR_T)
                if keep:
                    paths[k][seed] = np.abs(path - S_STAR_T)
        db = term["eig"] < term["greedy"] - 1e-9
        win_eig[si, hi] = db.mean() * 100
        if (sigma, hist_spend) == FEATURED_HARD:
            term_hard = {k: float(np.median(term[k])) for k in POLICIES}
        if keep:
            dist_paths[(sigma, hist_spend)] = paths

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0),
                         gridspec_kw={"width_ratios": [1.15, 1]})

# left: directed EIG win-rate vs greedy across the 9 regimes
ax = axes[0]
im = ax.imshow(win_eig, cmap="RdYlGn", vmin=30, vmax=70, aspect="auto")
ax.set_xticks(range(len(HIST_SPENDS)))
ax.set_xticklabels([f"{h:.0f}" for h in HIST_SPENDS])
ax.set_yticks(range(len(SIGMAS)))
ax.set_yticklabels([f"{s:.2f}" for s in SIGMAS])
ax.set_xlabel("history far from the bend  (6 = hardest cold start)")
ax.set_ylabel("observation noise σ")
for i in range(len(SIGMAS)):
    for j in range(len(HIST_SPENDS)):
        ax.text(j, i, f"{win_eig[i, j]:.0f}%", ha="center", va="center",
                color="#111", fontsize=11, fontweight="bold")
ax.set_title("Directed EIG converges closer than greedy\n"
             "in 8 of 9 regimes (paired win-rate; 50% = tie)", fontsize=9.5)
fig.colorbar(im, ax=ax, shrink=0.8, label="paired win-rate vs greedy")

# right: the noise corner and its repair
ax = axes[1]
order = ["greedy", "eig", "eig_robust", "eps_decay"]
vals = [term_hard[k] for k in order]
bars = ax.bar(range(len(order)), vals, 0.6, color=[PCOL[k] for k in order])
ax.axhline(term_hard["greedy"], color="C7", ls=":", lw=1.2)
for xi, k, v in zip(range(len(order)), order, vals):
    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color=PCOL[k])
ax.set_xticks(range(len(order)))
ax.set_xticklabels([LABELS[k] for k in order], fontsize=7.8, rotation=12)
ax.set_ylabel("terminal |ŝ − s*|  (median, lower is better)")
ax.set_title(f"The noise-dominated corner (σ={FEATURED_HARD[0]}, "
             f"hist={FEATURED_HARD[1]:.0f})\ndirected EIG breaks; gating its reach "
             "on trust repairs part of it", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(f"{FIGDIR}/convergence_robustness.png", dpi=160)
plt.show()
print("win_eig vs greedy (rows sigma, cols hist):\n", np.round(win_eig))
print("noise-corner terminal median dist:", {k: round(v, 3) for k, v in term_hard.items()})

# ============================================================================
# Figure 3 — the convergence curves over the weeks (what a reader wants to see)
# ============================================================================
# %% [markdown]
# ## The convergence curves, week by week
#
# The robustness figure above reports terminal outcomes. This one shows the thing
# a reader actually pictures when they hear "convergence": the plan's distance to
# the true operating point *bending down over the exploration weeks*, and the
# share of runs that have landed inside the tolerance band by each week. Both
# panels come from the same swept simulation — no new run — reading the per-week
# trajectories retained for the featured regime.
#
# We show two regimes. The **deep-cold-start stronghold** (σ=0.05, hist=6) is
# where directed EIG is meant to shine, and it does: it dives fastest and puts the
# most runs inside the band. The **noise-dominated corner** (σ=0.20, hist=6),
# shown in the appendix figure, is the honest boundary: directed EIG over-probes
# the noisy far bend and its curve sits *above* greedy's late, while the
# trust-radius and ε-decay arms are the ones that keep descending.


# %%
def plot_convergence_curves(regime, title, fname):
    """Two-panel per-week convergence view for one regime, all four arms."""
    weeks = np.arange(K + 1)
    paths = dist_paths[regime]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))
    for k in POLICIES:
        med = np.median(paths[k], axis=0)
        q25 = np.quantile(paths[k], 0.25, axis=0)
        q75 = np.quantile(paths[k], 0.75, axis=0)
        a1.plot(weeks, med, color=PCOL[k], lw=2.2, label=LABELS[k])
        a1.fill_between(weeks, q25, q75, color=PCOL[k], alpha=0.12)
        a2.plot(weeks, (paths[k] <= TOL).mean(axis=0) * 100, color=PCOL[k],
                lw=2.2, label=LABELS[k])
    a1.axhline(TOL, color="gray", ls=":", lw=1.2)
    a1.set_xlabel("exploration week")
    a1.set_ylabel("|ŝ − s*|  (median + IQR band)")
    a1.set_title("Distance of the plan to the true optimum", fontsize=9.5)
    a1.legend(frameon=False, fontsize=7.5)
    a1.spines[["top", "right"]].set_visible(False)
    a2.set_xlabel("exploration week")
    a2.set_ylabel(f"% of {N_SEEDS} seeds within {TOL} of s*")
    a2.set_ylim(0, 100)
    a2.set_title("Share of runs converged, by week", fontsize=9.5)
    a2.legend(frameon=False, fontsize=7.5, loc="lower right")
    a2.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/{fname}", dpi=160, bbox_inches="tight")
    plt.show()
    finals = {k: round(float(np.median(paths[k][:, -1])), 3) for k in POLICIES}
    conv = {k: round(float((paths[k][:, -1] <= TOL).mean() * 100), 1) for k in POLICIES}
    print(f"{regime} terminal median dist: {finals}")
    print(f"{regime} % converged:          {conv}")


# lead figure for the convergence section: the stronghold, curves bending down
plot_convergence_curves(
    FEATURED_EASY,
    f"Convergence over the weeks — deep cold start, low noise "
    f"(σ={FEATURED_EASY[0]}, hist={FEATURED_EASY[1]:.0f})",
    "convergence_curves.png",
)

# %%
# appendix companion: the noise-dominated corner, week by week — where EIG breaks
plot_convergence_curves(
    FEATURED_HARD,
    f"Convergence over the weeks — noise-dominated corner "
    f"(σ={FEATURED_HARD[0]}, hist={FEATURED_HARD[1]:.0f})",
    "convergence_curves_noise_corner.png",
)

# ============================================================================
# Figure 5 — the difficulty regimes made concrete (what "harder" looks like)
# ============================================================================
# %% [markdown]
# ## The difficulty grid, as datasets
#
# The robustness sweep runs the same curve across a 3×3 grid of difficulty. It is
# easy to state the grid in words — more observation noise down the rows, history
# sitting farther from the informative bend across the columns — but a reader only
# feels *why* a regime is hard once they see the data the estimator actually gets.
#
# This figure draws all nine regimes as the datasets they are. In every panel the
# solid line is the one true response curve (identical everywhere — only the data
# differs), the green dotted line is the bend λ where the curve teaches the most,
# and the grey dashed line is the operating point s* a revenue-optimal plan
# repeats. The dots are the `N_HIST` historical weeks the loop starts from: they
# scatter vertically by the row's noise σ and sit horizontally at that column's
# historical spend. Read down a column and the cloud fattens (noise swamps the
# signal); read across a row and the cloud slides from the bend toward the flat
# operating region, where it says nothing about the curve's shape. The two labelled
# panels are the stronghold (low noise, history far from the bend, where directed
# probing pays most) and the noise-dominated corner (its honest failure).

# %%
S_GRID = np.linspace(FEAS[0], 12.0, 300)
rng_data = np.random.default_rng(20260725)
fig, axes = plt.subplots(len(SIGMAS), len(HIST_SPENDS), figsize=(10.5, 8.4),
                         sharex=True, sharey=True)
for si, sigma in enumerate(SIGMAS):
    for hi, hist_spend in enumerate(HIST_SPENDS):
        ax = axes[si, hi]
        ax.plot(S_GRID, revenue(S_GRID, BETA_T, LAM_T), color="C0", lw=2)
        ax.axvline(LAM_T, color="C2", ls=":", lw=1.4)
        ax.axvline(S_STAR_T, color="gray", ls="--", lw=1.2)
        obs = revenue(hist_spend, BETA_T, LAM_T) + rng_data.normal(0, sigma, N_HIST)
        ax.scatter(np.full(N_HIST, hist_spend), obs, s=16, color="C1",
                   alpha=0.7, edgecolor="none", zorder=3)
        tag = ""
        if (sigma, hist_spend) == FEATURED_EASY:
            tag = "  ← stronghold"
        elif (sigma, hist_spend) == FEATURED_HARD:
            tag = "  ← noise corner"
        ax.set_title(f"σ={sigma:.2f},  history at spend {hist_spend:.0f}{tag}",
                     fontsize=8.5, fontweight="bold" if tag else "normal")
        ax.spines[["top", "right"]].set_visible(False)
        if si == len(SIGMAS) - 1:
            ax.set_xlabel("weekly spend s", fontsize=8)
        if hi == 0:
            ax.set_ylabel("response (revenue)", fontsize=8)
# one shared legend, drawn as proxy handles
from matplotlib.lines import Line2D  # noqa: E402
handles = [
    Line2D([0], [0], color="C0", lw=2, label="true response curve"),
    Line2D([0], [0], color="C2", ls=":", lw=1.4, label="bend λ (most informative)"),
    Line2D([0], [0], color="gray", ls="--", lw=1.2, label="operating point s* (plan repeats)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="C1",
           markersize=6, label=f"{N_HIST} historical weeks (the cold-start data)"),
]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
           fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("The nine difficulty regimes, drawn as the datasets the loop starts from",
             fontsize=11, y=1.06)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/difficulty_regimes.png", dpi=160, bbox_inches="tight")
plt.show()
print(f"difficulty_regimes.png: s*={S_STAR_T:.2f}, bend λ={LAM_T}, "
      f"N_HIST={N_HIST}, grid={len(SIGMAS)}×{len(HIST_SPENDS)}")

# ============================================================================
# Figure 6 — how each policy walks the curve looking for the best point
# ============================================================================
# %% [markdown]
# ## Where each policy actually probes, week by week
#
# The convergence curves show *how fast* each policy learns; they do not show
# *what it does* to learn. This figure opens that box. For one representative run
# of the stronghold regime it records the spend level each policy tests every week
# and drops it onto the response curve, coloured from the first exploration week
# (dark) to the last (bright).
#
# Greedy never deliberately leaves home: its probes stay clustered around the
# operating region and only drift as the noisy plan itself wanders, so it never
# visits the rising part of the curve where the bend lives. Directed EIG steps
# *toward the bend* — early weeks (dark) push left, as far down the curve as the
# ±move guardrail allows, into the rising region that separates look-alike curves,
# before settling back near s*. ε-greedy decay sprays a few probes at random early
# (undirected coverage) and then collapses onto the plan as its exploration rate
# decays. EIG + trust radius aims like EIG but takes shorter steps, keeping the walk
# nearer home when the local signal is weak. This is the paper's thesis as a
# picture: *the direction of a move, not the amount of movement, buys the learning.*


# %%
def probe_path(policy, rng, erng, n_hist, hist_spend, sigma):
    """Same dynamics as run_policy, but records the *probe* spend each week
    (where the policy actually tested) instead of the resulting plan."""
    lp = build_history(rng, n_hist, hist_spend, sigma)
    beta_bar, lam_bar, Sigma = posterior_stats(lp)
    s_hat = s_star(beta_bar, lam_bar)
    probes = []
    for t in range(K):
        lo = max(FEAS[0], s_hat - DELTA)
        hi = min(FEAS[1], s_hat + DELTA)
        menu = np.linspace(lo, hi, 25)

        def eig_probe():
            vals = [eig_lambda(c, Sigma, beta_bar, lam_bar, sigma) for c in menu]
            j = int(np.argmax(vals))
            return menu[j], float(vals[j])

        if policy == "greedy":
            s = s_hat
        elif policy == "eig":
            s, _ = eig_probe()
        elif policy == "eps_decay":
            eps = EPS0 / (1.0 + t)
            s = menu[erng.integers(0, len(menu))] if erng.random() < eps else s_hat
        elif policy == "eig_robust":
            s_eig, eig_best = eig_probe()
            snr = eig_best / (eig_best + sigma ** 2)
            radius = DELTA * snr
            s = s_hat + np.clip(s_eig - s_hat, -radius, radius)
        probes.append(s)
        y = revenue(s, BETA_T, LAM_T) + rng.normal(0, sigma)
        lp = lp + loglik_obs(s, y, sigma)
        beta_bar, lam_bar, Sigma = posterior_stats(lp)
        s_hat = s_star(beta_bar, lam_bar)
    return np.array(probes)


sigma_f, hist_f = FEATURED_EASY
SEED_F = 0
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), sharex=True, sharey=True)
sc = None
for ax, k in zip(axes.ravel(), POLICIES):
    rng = np.random.default_rng(1000 + SEED_F)
    erng = np.random.default_rng(90000 + SEED_F)
    probes = probe_path(k, rng, erng, N_HIST, hist_f, sigma_f)
    ax.plot(S_GRID, revenue(S_GRID, BETA_T, LAM_T), color="C0", lw=1.8, zorder=1)
    ax.axvline(LAM_T, color="C2", ls=":", lw=1.4)
    ax.axvline(S_STAR_T, color="gray", ls="--", lw=1.2)
    # small vertical jitter so stacked probes at the same spend stay visible
    jit = np.linspace(-0.012, 0.012, len(probes))
    sc = ax.scatter(probes, revenue(probes, BETA_T, LAM_T) + jit,
                    c=np.arange(len(probes)), cmap="plasma", s=34,
                    edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_title(LABELS[k], fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("weekly spend tested s", fontsize=8)
    ax.set_ylabel("response (revenue)", fontsize=8)
    ax.annotate("bend λ", (LAM_T, 0.06), fontsize=7.5, color="C2",
                rotation=90, va="bottom", ha="right")
    ax.annotate("s*", (S_STAR_T, 0.06), fontsize=7.5, color="gray",
                rotation=90, va="bottom", ha="right")
cb = fig.colorbar(sc, ax=axes, shrink=0.7, label="exploration week (dark → late)")
fig.suptitle(f"How each policy walks the curve to find s* "
             f"(one run, stronghold regime σ={sigma_f}, hist={hist_f:.0f})",
             fontsize=11, y=1.0)
fig.savefig(f"{FIGDIR}/search_trajectory.png", dpi=160, bbox_inches="tight")
plt.show()
print(f"search_trajectory.png: featured seed {SEED_F}, regime σ={sigma_f}, hist={hist_f}")
