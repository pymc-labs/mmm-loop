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
# # A design principle: spend information where it is cheapest
#
# **Regret-constrained expected-information-gain (EIG) exploration of a saturation
# curve.**
#
# This is the companion demo for the white paper's section *"A design principle:
# spend information where it is cheapest."* It is a small, self-contained
# active-learning illustration, **not** a rerun of the six-channel PyMC loop in
# `adaptive_budget_simulation.ipynb`.
#
# **Scope, stated plainly.** One Michaelis-Menten curve
# $R(s) = \beta\,s/(s+\lambda)$ with an exact grid posterior. It isolates the
# mechanism so the proposed policy can be read off directly. The full claim would
# need this same policy dropped into the notebook's six-channel loop as an eighth
# policy; that port is flagged in the paper and in the closing note here.
#
# **What it shows.** Every exploring policy draws from the *same* guardrailed menu
# of moves; only the *aim* differs. Aiming at expected information gain about the
# half-saturation $\lambda$ removes far more uncertainty per unit revenue given up
# than aiming at revenue, and a regret cap turns the idea into a working dial:
# most of the learning of full EIG at a fraction of its cost.

# %%
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arviz as az

# Match the short paper's palette: arviz-darkgrid + the matplotlib Cn cycle.
az.style.use("arviz-darkgrid")
plt.rcParams["figure.constrained_layout.use"] = False
plt.rcParams["figure.facecolor"] = "white"

# %% [markdown]
# ## Ground truth and economics
#
# A price on spend makes profit $\pi(s) = R(s) - \text{price}\cdot s$ peak at an
# interior operating point $s^*$ on the flat part of the curve. Two years of
# weekly history sit at $s^*$, so the curve's *height* is pinned but the
# half-saturation $\lambda$ (the bend) is left loose: exactly the paper's tension,
# in miniature.

# %%
BETA_T, LAM_T = 1.0, 2.0
PRICE = 0.02
SIGMA = 0.05  # obs noise on revenue
FEAS = (0.5, 12.0)  # feasible weekly spend
DELTA = 3.0  # guardrail: probes capped to s_hat +/- DELTA
REGRET_BUDGET = 0.20  # cumulative-regret cap for the constrained policy
N_HIST = 104  # 2 years of weekly history at s*
K = 20  # exploration weeks
N_SEEDS = 40


def revenue(s, beta, lam):
    return beta * s / (s + lam)


def profit(s, beta, lam):
    return revenue(s, beta, lam) - PRICE * s


def s_star(beta, lam):
    # argmax profit: R'(s) = price  ->  sqrt(beta*lam/price) - lam
    return max(FEAS[0], min(FEAS[1], np.sqrt(beta * lam / PRICE) - lam))


S_STAR_T = s_star(BETA_T, LAM_T)  # true operating point
PROFIT_STAR_T = profit(S_STAR_T, BETA_T, LAM_T)

# %% [markdown]
# ## An exact grid posterior over $(\beta, \lambda)$
#
# Small enough to compute the posterior on a grid, so there is no inference noise
# to argue about: the acquisition scores are exact.

# %%
BETA_G = np.linspace(0.5, 1.6, 60)
LAM_G = np.linspace(0.3, 6.0, 90)
BB, LL = np.meshgrid(BETA_G, LAM_G, indexing="ij")  # (nb, nl)


def loglik_obs(s, y):
    mu = revenue(s, BB, LL)
    return -0.5 * ((y - mu) / SIGMA) ** 2


def posterior_stats(logpost):
    p = np.exp(logpost - logpost.max())
    p /= p.sum()
    beta_bar = (p * BB).sum()
    lam_bar = (p * LL).sum()
    lam_var = (p * (LL - lam_bar) ** 2).sum()
    beta_var = (p * (BB - beta_bar) ** 2).sum()
    cov_bl = (p * (BB - beta_bar) * (LL - lam_bar)).sum()
    return (
        beta_bar,
        lam_bar,
        np.sqrt(lam_var),
        p,
        np.array([[beta_var, cov_bl], [cov_bl, lam_var]]),
    )


def eig_lambda(s, Sigma, beta_bar, lam_bar):
    # local-linear (Fisher) A-optimal EIG about lam from one obs at s
    g = np.array(
        [s / (s + lam_bar), -beta_bar * s / (s + lam_bar) ** 2]
    )  # dR/d(beta,lam)
    Sinv = np.linalg.inv(Sigma)
    Snew = np.linalg.inv(Sinv + np.outer(g, g) / SIGMA**2)
    return Sigma[1, 1] - Snew[1, 1]


CAND = np.linspace(FEAS[0], FEAS[1], 60)


def build_history(rng):
    lp = np.zeros_like(BB)
    for _ in range(N_HIST):
        y = revenue(S_STAR_T, BETA_T, LAM_T) + rng.normal(0, SIGMA)
        lp = lp + loglik_obs(S_STAR_T, y)
    return lp


# %% [markdown]
# ## The five policies
#
# All five share the *same* guardrailed menu each week (centred on the current
# plan, capped at $\pm\Delta$). Only the aim differs.
#
# - **greedy** stays at the plan $s^*$ (revenue-optimal, ~0 info on $\lambda$).
# - **revenue-aimed (matched Thompson)** draws one posterior sample and takes the
#   best *revenue* move in the menu (clusters near $s^*$, so little $\lambda$ info).
# - **random** picks uniformly from the menu.
# - **directed EIG** picks the menu point that most reduces posterior
#   $\mathrm{Var}[\lambda]$ (A-optimal Bayesian experimental design).
# - **regret-capped EIG (proposed)** takes the EIG move only while an estimated
#   cumulative-regret budget allows; otherwise it sits at the plan.


# %%
def run_policy(policy, rng):
    lp = build_history(rng)
    beta_bar, lam_bar, lam_sd, p, Sigma = posterior_stats(lp)
    sd_path = [lam_sd]
    regret_path = [0.0]
    cum_regret = 0.0
    for _ in range(K):
        s_hat = s_star(beta_bar, lam_bar)
        lo = max(FEAS[0], s_hat - DELTA)
        hi = min(FEAS[1], s_hat + DELTA)
        menu = np.linspace(lo, hi, 25)
        if policy == "greedy":
            s = s_hat
        elif policy == "revenue":
            idx = rng.choice(p.size, p=p.ravel())
            b_d, l_d = BB.ravel()[idx], LL.ravel()[idx]
            s = menu[int(np.argmax([profit(c, b_d, l_d) for c in menu]))]
        elif policy == "random":
            s = rng.choice(menu)
        elif policy == "eig":
            s = menu[
                int(np.argmax([eig_lambda(c, Sigma, beta_bar, lam_bar) for c in menu]))
            ]
        elif policy == "eig_capped":
            cand = menu[
                int(np.argmax([eig_lambda(c, Sigma, beta_bar, lam_bar) for c in menu]))
            ]
            est_reg = profit(s_hat, beta_bar, lam_bar) - profit(cand, beta_bar, lam_bar)
            s = cand if (cum_regret + est_reg) <= REGRET_BUDGET else s_hat
        else:
            raise ValueError(policy)
        y = revenue(s, BETA_T, LAM_T) + rng.normal(0, SIGMA)
        lp = lp + loglik_obs(s, y)
        beta_bar, lam_bar, lam_sd, p, Sigma = posterior_stats(lp)
        cum_regret += PROFIT_STAR_T - profit(s, BETA_T, LAM_T)
        sd_path.append(lam_sd)
        regret_path.append(cum_regret)
    return np.array(sd_path), np.array(regret_path)


POLICIES = ["greedy", "revenue", "random", "eig", "eig_capped"]
LABELS = {
    "greedy": "greedy",
    "revenue": "revenue-aimed (matched Thompson)",
    "random": "random",
    "eig": "directed EIG",
    "eig_capped": "regret-capped EIG (proposed)",
}
COL = {
    "greedy": "C7",
    "revenue": "C9",
    "random": "C1",
    "eig": "C3",
    "eig_capped": "C4",
}

# %% [markdown]
# ## Run all policies over 40 seeds
#
# Each seed shares one noise stream across policies, so differences are aim, not
# luck.

# %%
sd_runs = {k: [] for k in POLICIES}
rg_runs = {k: [] for k in POLICIES}
for seed in range(N_SEEDS):
    for k in POLICIES:
        rng = np.random.default_rng(1000 + seed)
        sd, rg = run_policy(k, rng)
        sd_runs[k].append(sd)
        rg_runs[k].append(rg)

sd_med = {k: np.median(np.array(sd_runs[k]), axis=0) for k in POLICIES}
rg_med = {k: np.median(np.array(rg_runs[k]), axis=0) for k in POLICIES}

# %% [markdown]
# ## Figure 1: where one more week teaches most
#
# The acquisition curve, recomputed from scratch. Information about $\lambda$
# peaks at the bend and is essentially zero at the operating point $s^*$: the same
# shape the six-channel appendix reports.

# %%
rng = np.random.default_rng(7)
lp0 = build_history(rng)
b0, l0, sd0, p0, Sig0 = posterior_stats(lp0)
acq = np.array([eig_lambda(c, Sig0, b0, l0) for c in CAND])
fig, ax = plt.subplots(figsize=(6.0, 3.3))
ax.plot(CAND, acq / acq.max(), color="C0", lw=2.2)
ax.axvspan(
    max(FEAS[0], S_STAR_T - DELTA),
    min(FEAS[1], S_STAR_T + DELTA),
    color="C2",
    alpha=0.15,
)
ax.text(S_STAR_T - DELTA + 0.1, 0.05, "guardrail window", color="C2", fontsize=7.5)
ax.axvline(S_STAR_T, color="gray", ls="--", lw=1.4)
ax.axvline(LAM_T, color="C2", ls=":", lw=1.6)
ax.text(S_STAR_T + 0.15, 0.9, "operating point s*", color="gray", fontsize=8.5)
ax.text(
    LAM_T + 0.15, 0.55, "half-saturation λ\n(the bend)", color="C2", fontsize=8.5
)
ax.set_xlabel("weekly spend s")
ax.set_ylabel("EIG about λ (normalised)")
ax.set_title(
    "Where one more week teaches most: peak at the bend, ~0 at s*", fontsize=9.5
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("../docs/white_paper/figures/nov_acq.png", dpi=160)
plt.show()

# %% [markdown]
# ## Figure 2: uncertainty about the bend, week by week
#
# EIG collapses it; revenue-aiming barely moves it and ties with random.

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.3))
weeks = np.arange(K + 1)
for k in POLICIES:
    ax.plot(weeks, sd_med[k], color=COL[k], lw=2.0, label=LABELS[k])
ax.set_xlabel("exploration week")
ax.set_ylabel("posterior SD of λ")
ax.set_title(
    "Uncertainty about the bend: EIG collapses it, revenue-aim barely moves",
    fontsize=9.5,
)
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("../docs/white_paper/figures/nov_traj.png", dpi=160)
plt.show()

# %% [markdown]
# ## Figure 3: cost against learning
#
# Down-right is better. The regret-capped policy buys most of directed EIG's
# learning while holding its cost near the random explorer's.

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.3))
for k in POLICIES:
    x = rg_med[k][-1]
    y = (sd_med[k][0] - sd_med[k][-1]) / sd_med[k][0] * 100
    ax.scatter(x, y, s=120, color=COL[k], edgecolors="white", linewidths=1.5, zorder=3)
    ax.annotate(
        LABELS[k],
        (x, y),
        fontsize=8,
        color=COL[k],
        xytext=(6, 4),
        textcoords="offset points",
    )
ax.set_xlabel("cumulative revenue given up over K weeks")
ax.set_ylabel("% of λ-uncertainty removed")
ax.set_title(
    "Down-right is better: most learning per unit revenue given up", fontsize=9.5
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("../docs/white_paper/figures/nov_tradeoff.png", dpi=160)
plt.show()

# %% [markdown]
# ## Summary table (medians over 40 seeds)

# %%
print(
    f"true s* = {S_STAR_T:.2f}, profit* = {PROFIT_STAR_T:.4f}, "
    f"post-history lam SD = {sd0:.3f}\n"
)
print(f"{'policy':<34}{'final lam SD':>14}{'% removed':>12}{'cum regret':>13}")
for k in POLICIES:
    final = sd_med[k][-1]
    pct = (sd_med[k][0] - final) / sd_med[k][0] * 100
    reg = rg_med[k][-1]
    print(f"{LABELS[k]:<34}{final:>14.3f}{pct:>11.0f}%{reg:>13.3f}")

# %% [markdown]
# ## What this shows, and what it does not
#
# - **Aim beats magnitude, cleanly.** At the identical capped move size, directed
#   EIG removes ~73% of the $\lambda$-uncertainty against revenue-aiming's ~54%:
#   the paper's central claim, reproduced in a model small enough to check by hand.
# - **The regret cap is a working dial.** Regret-capped EIG lands between greedy
#   and full EIG, learning ~58% while holding cost near its budget. That is the
#   concrete meaning of "regret-constrained active learning."
# - **Revenue-aiming teaches least, for the paper's reason.** Revenue-aimed ties
#   random, both far below EIG: moves aimed at revenue go where they cost least,
#   which is where they teach least.
#
# **Not shown:** anything about the six-channel market, carryover, seasonality, or
# a real posterior. The honest next step is to port `eig_capped` into
# `adaptive_budget_simulation.ipynb` as an eighth policy and report it on the same
# market as every other result.
