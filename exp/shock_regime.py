"""Shock regime for mmm-loop: the three-act trajectory story.

Same closed loop as harder_regime.py (real PyMC-Marketing MCMC refit per wave),
same hidden-gem / trapped-greedy prior (greedy never funds ch3, so it never
observes it and never corrects). The ONE change: the gem's TRUE strength is
non-stationary. It is only a MODEST prize before a mid-year shock and SURGES
after it.

That produces the trajectory Rocco asked for, read off cumulative revenue as a
share of the (moving) oracle:

  Act 1 (early): greedy leads. Explorers divert budget to probe the gem, paying
                 the opportunity cost immediately while the gem's adstock
                 carryover + Hill saturation take ~l_max weeks to build. Greedy
                 exploits the (correct-elsewhere) belief and is ahead.
  Act 2 (mid):   crossover. The modest gem's carryover has built; explorers who
                 found it now out-earn greedy, who is permanently parked off it.
  Act 3 (shock @ T_SHOCK): the gem's true ceiling surges. The oracle jumps.
                 Greedy never funds the gem so it cannot capture the surge and
                 cannot even see it -> its regret jumps and stays high ("even
                 worse"). Explorers are already on the gem; they dip briefly
                 (the oracle jumped faster than they reallocate) then recover
                 fast and pull away ("recover and earn even more").

Truth is epoch-based (pre/post shock), so the oracle is computed per epoch and
regret is measured against the moving target. Everything else (world builder,
SLSQP allocator, Hill refit model, run_loop) is reused verbatim in structure.
"""
import json
import os
import time
from typing import Any, cast

import arviz as az  # noqa: F401
import matplotlib
import numpy as np
import nutpie
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytensor.xtensor as ptx
from pymc_marketing.mmm import GeometricAdstock, HillSaturation
from pytensor.graph import rewrite_graph
from scipy.optimize import minimize

matplotlib.use("Agg")

# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------
FAST = os.environ.get("MMM_LOOP_FAST", "0") == "1"
N_SEEDS = int(os.environ.get("N_SEEDS", "0"))  # 0 = featured run only
RESULT_DIR = os.environ.get("RESULT_DIR", "/home/appuser/results_shock")
os.makedirs(RESULT_DIR, exist_ok=True)

# --- shock knobs (tunable so the three-act shape can be dialed in fast) ---
T_SHOCK = int(os.environ.get("T_SHOCK", "26"))
GEM_PRE_MULT = float(os.environ.get("GEM_PRE_MULT", "0.45"))   # modest gem early
GEM_POST_MULT = float(os.environ.get("GEM_POST_MULT", "1.7"))  # gem surges at shock

Z94 = 1.8808
MASTER_SEED = 42
BUDGET = 600.0
SIGMA_OBS = 25.0
T_WAVES = 52
L_ADSTOCK = 6
ANNUAL_REVENUE_USD = 50_000_000.0

SATURATION = HillSaturation()
ADSTOCK = GeometricAdstock(l_max=L_ADSTOCK + 1)

LOOP_CHAINS = 2 if FAST else 4
LOOP_TUNE = 200 if FAST else 500
LOOP_DRAWS = 200 if FAST else 500
SIGMA_MASKED = 1e6
MULTI_START_WAVES = frozenset({0, 13, 26, 39})
TRANSFER_STEP_FRACS = (0.10, 0.25)
S_MIN_FRAC = 1e-6
SPREAD_HOLD = 4
PRIOR_SD = np.array([0.5, 0.3, 0.5])


# ----------------------------------------------------------------------------
# world functions (harder_regime.py, verbatim)
# ----------------------------------------------------------------------------
def _compile_world_functions():
    s, beta, alpha, lam = (pt.dvector(n) for n in ("s", "beta", "alpha", "lam"))
    r: Any = SATURATION.function(
        ptx.as_xtensor(s, dims=("i",)),
        slope=ptx.as_xtensor(alpha, dims=("i",)),
        kappa=ptx.as_xtensor(lam, dims=("i",)),
        beta=ptx.as_xtensor(beta, dims=("i",)),
    ).values
    r = cast(pt.TensorVariable, rewrite_graph(r, include=("lower_xtensor",)))
    grad = cast(pt.TensorVariable, pt.grad(r.sum(), s))
    f_hill = pytensor.function([s, beta, alpha, lam], r)
    f_hill_grad = pytensor.function([s, beta, alpha, lam], [r, grad])
    hist = pt.dmatrix("history")
    delta = pt.dvector("delta")
    x_now = (
        ADSTOCK.function(
            ptx.as_xtensor(hist, dims=("date", "channel")),
            ptx.as_xtensor(delta, dims=("channel",)),
            dim="date",
        )
        .transpose("date", "channel")
        .values[-1]
    )
    f_adstock_now = pytensor.function([hist, delta], x_now)
    return f_hill, f_hill_grad, f_adstock_now


_hill_flat, _hill_grad_flat, adstock_now = _compile_world_functions()


def hill(x, beta, alpha, lam):
    x, beta, alpha, lam = np.broadcast_arrays(np.asarray(x, dtype=float), beta, alpha, lam)
    r = _hill_flat(x.ravel(), beta.ravel(), alpha.ravel(), lam.ravel())
    return r.reshape(x.shape)


def hill_and_marginal(s, beta, alpha, lam):
    s, beta, alpha, lam = np.broadcast_arrays(np.asarray(s, dtype=float), beta, alpha, lam)
    r, grad = _hill_grad_flat(s.ravel(), beta.ravel(), alpha.ravel(), lam.ravel())
    return r.reshape(s.shape), grad.reshape(s.shape)


def build_world(targets, alphas, lambdas, deltas, betas_direct, mu_star, budget, sigma):
    targets, alphas, lambdas, deltas, betas_direct = (
        np.asarray(v, dtype=float)
        for v in (targets, alphas, lambdas, deltas, betas_direct)
    )
    funded = targets > 0
    s_eval = np.where(funded, targets, 1.0)
    with pm.Model(coords={"channel": np.arange(len(targets))}) as world_builder:
        s = pm.Data("s_star", s_eval, dims="channel")
        a = pm.Data("alpha", alphas, dims="channel")
        lam = pm.Data("lam", lambdas, dims="channel")
        pm.Deterministic(
            "h_unit",
            SATURATION.function(
                ptx.as_xtensor(s, dims=("channel",)),
                slope=ptx.as_xtensor(a, dims=("channel",)),
                kappa=ptx.as_xtensor(lam, dims=("channel",)),
                beta=ptx.as_xtensor(pt.ones_like(a), dims=("channel",)),
            ).values,
            dims="channel",
        )
    h = cast(np.ndarray, pm.draw(world_builder["h_unit"]))
    betas = np.where(funded, mu_star * targets / (alphas * h * (1.0 - h)), betas_direct)
    return {
        "C": len(targets), "beta": betas, "alpha": alphas, "lam": lambdas,
        "delta": deltas, "targets": targets, "mu_star": mu_star,
        "budget": budget, "sigma": sigma,
        "eta_true": np.stack([np.log(betas), np.log(alphas), np.log(lambdas)], axis=-1),
    }


# ----------------------------------------------------------------------------
# the gem world + misspecified prior (harder_regime.py) + non-stationary truth
# ----------------------------------------------------------------------------
GEM = 2  # ch3: never-probed channel, secretly efficient; its true beta shifts.

world = build_world(
    targets=[140.0, 180.0, 150.0, 50.0, 40.0, 40.0],
    alphas=[0.8, 3.0, 0.7, 0.9, 0.7, 2.0],
    lambdas=[40.0, 160.0, 50.0, 80.0, 120.0, 60.0],
    deltas=[0.6, 0.4, 0.5, 0.3, 0.5, 0.2],
    betas_direct=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    mu_star=0.5, budget=BUDGET, sigma=SIGMA_OBS,
)
CHANNELS = [f"ch{c + 1}" for c in range(world["C"])]

# Non-stationary truth: the gem's ceiling is modest early, surges at T_SHOCK.
_GEM_BETA_BASE = float(world["beta"][GEM])
BETA_PRE = world["beta"].copy()
BETA_POST = world["beta"].copy()
BETA_PRE[GEM] = _GEM_BETA_BASE * GEM_PRE_MULT
BETA_POST[GEM] = _GEM_BETA_BASE * GEM_POST_MULT
ETA_TRUE_PRE = np.stack([np.log(BETA_PRE), np.log(world["alpha"]), np.log(world["lam"])], -1)
ETA_TRUE_POST = np.stack([np.log(BETA_POST), np.log(world["alpha"]), np.log(world["lam"])], -1)


def beta_at(t):
    return BETA_PRE if t < T_SHOCK else BETA_POST


def misspecified_prior(world_dict):
    """Confidently-WRONG weak belief for the gem: low ceiling, ~linear, huge
    half-saturation, so greedy parks it at zero and never observes it -> it stays
    blind to both the modest early gem and the post-shock surge."""
    m0 = world_dict["eta_true"] + np.array([np.log(0.7), 0.0, np.log(1.3)])
    m0[:, 1] = 0.7 * world_dict["eta_true"][:, 1]
    m0[GEM, 0] = np.log(120.0)
    m0[GEM, 1] = np.log(1.0)
    m0[GEM, 2] = np.log(2000.0)
    return m0


m0_prior = misspecified_prior(world)
PRIOR_SD_MAT = np.tile(PRIOR_SD, (world["C"], 1))
PRIOR_SD_MAT[GEM] = np.array([1.5, 0.4, 1.8])


# ----------------------------------------------------------------------------
# one-shot allocator (harder_regime.py, verbatim)
# ----------------------------------------------------------------------------
def _neg_objective_and_jac(s, beta, alpha, lam):
    value, grad = hill_and_marginal(s, beta, alpha, lam)
    return -value.sum(), -grad


def slsqp_allocate(eta_mean, budget, warm=None, multi_start=False, maxiter=50):
    beta, alpha, lam = np.exp(eta_mean.T)
    n = len(beta)
    s_min = S_MIN_FRAC * budget
    bounds = [(s_min, budget)] * n
    constraints = [{"type": "eq", "fun": lambda s: np.sum(s) - budget,
                    "jac": lambda s: np.ones_like(s)}]
    starts = []
    if warm is not None:
        starts.append(np.clip(warm, s_min, budget))
    if multi_start or warm is None:
        starts.append(np.full(n, budget / n))
        s_curve = alpha > 1.0
        if s_curve.any():
            low = np.where(s_curve, s_min, 0.0)
            low = low + (budget - low.sum()) * np.where(s_curve, 0.0, 1.0 / max(1, (~s_curve).sum()))
            starts.append(np.clip(low, s_min, budget))
            high = np.where(s_curve, 1.2 * lam, 0.0)
            rest = budget - high.sum()
            if rest > 0:
                high = high + rest * np.where(s_curve, 0.0, 1.0 / max(1, (~s_curve).sum()))
                starts.append(np.clip(high, s_min, budget))
    best_s, best_val = None, np.inf
    for x0 in starts:
        x0 = x0 * (budget / x0.sum())
        r = minimize(_neg_objective_and_jac, x0=np.clip(x0, s_min, budget),
                     args=(beta, alpha, lam), jac=True, method="SLSQP",
                     bounds=bounds, constraints=constraints,
                     options={"maxiter": maxiter, "ftol": 1e-9})
        if r.fun < best_val:
            best_val, best_s = r.fun, r.x
    return best_s, -best_val


def oracle_for(eta_true):
    return slsqp_allocate(eta_true, BUDGET, multi_start=True, maxiter=200)


s_oracle_pre, r_oracle_pre = oracle_for(ETA_TRUE_PRE)
s_oracle_post, r_oracle_post = oracle_for(ETA_TRUE_POST)


def r_oracle_at(t):
    return r_oracle_pre if t < T_SHOCK else r_oracle_post


def s_oracle_at(t):
    return s_oracle_pre if t < T_SHOCK else s_oracle_post


# annual oracle units over the moving target -> the $ anchor
ANNUAL_ORACLE_UNITS = T_SHOCK * r_oracle_pre + (T_WAVES - T_SHOCK) * r_oracle_post
USD_PER_UNIT = ANNUAL_REVENUE_USD / ANNUAL_ORACLE_UNITS

# what greedy does at wave 0 (parks the gem)
s_prior_mean, _ = slsqp_allocate(m0_prior, BUDGET, multi_start=True, maxiter=200)

print(f"[calib] SHOCK regime  T_SHOCK={T_SHOCK} pre_mult={GEM_PRE_MULT} post_mult={GEM_POST_MULT}")
print(f"[calib] gem true beta : pre {BETA_PRE[GEM]:.1f}  post {BETA_POST[GEM]:.1f}  (base {_GEM_BETA_BASE:.1f})")
print(f"[calib] oracle pre    : {np.round(s_oracle_pre, 1)}  rev {r_oracle_pre:.1f}")
print(f"[calib] oracle post   : {np.round(s_oracle_post, 1)}  rev {r_oracle_post:.1f}")
print(f"[calib] gem oracle spend pre {s_oracle_pre[GEM]:.1f} post {s_oracle_post[GEM]:.1f} | prior {s_prior_mean[GEM]:.2f}")
print(f"[calib] annual oracle units {ANNUAL_ORACLE_UNITS:.0f} | usd/unit {USD_PER_UNIT:.1f}")
assert s_prior_mean[GEM] < 0.05 * BUDGET, f"prior does not park the gem: {s_prior_mean[GEM]}"
assert s_oracle_post[GEM] > 0.15 * BUDGET, f"gem not funded at post-shock oracle: {s_oracle_post[GEM]}"


# ----------------------------------------------------------------------------
# Hill refit model + MCMC (harder_regime.py, verbatim)
# ----------------------------------------------------------------------------
def make_refit_model(n_waves, n_channels):
    coords = {"channel": CHANNELS, "obs": np.arange(n_waves)}
    with pm.Model(coords=coords) as model:
        x = pm.Data("x_obs", np.ones((n_waves, n_channels)), dims=("obs", "channel"))
        y = pm.Data("y_obs", np.zeros((n_waves, n_channels)), dims=("obs", "channel"))
        sigma_vec = pm.Data("sigma_vec", np.full(n_waves, SIGMA_MASKED), dims="obs")
        log_beta = pm.Normal("log_beta", mu=m0_prior[:, 0], sigma=PRIOR_SD_MAT[:, 0], dims="channel")
        log_alpha = pm.Normal("log_alpha", mu=m0_prior[:, 1], sigma=PRIOR_SD_MAT[:, 1], dims="channel")
        log_lambda = pm.Normal("log_lambda", mu=m0_prior[:, 2], sigma=PRIOR_SD_MAT[:, 2], dims="channel")
        saturation = SATURATION.function(
            ptx.as_xtensor(x, dims=("obs", "channel")),
            slope=ptx.as_xtensor(pt.exp(log_alpha), dims=("channel",)),
            kappa=ptx.as_xtensor(pt.exp(log_lambda), dims=("channel",)),
            beta=ptx.as_xtensor(pt.exp(log_beta), dims=("channel",)),
        )
        mu = saturation.transpose("obs", "channel").values
        pm.Normal("y", mu=mu, sigma=sigma_vec[:, None], observed=y, dims=("obs", "channel"))
    return model


compiled_refit = nutpie.compile_pymc_model(make_refit_model(T_WAVES, world["C"]))


def refit_mcmc(x_hist, y_hist, n_obs, seed, tune=LOOP_TUNE, draws=LOOP_DRAWS):
    x_pad = np.ones((T_WAVES, world["C"]))
    y_pad = np.zeros((T_WAVES, world["C"]))
    x_pad[:n_obs] = x_hist[:n_obs]
    y_pad[:n_obs] = y_hist[:n_obs]
    sigma_vec = np.full(T_WAVES, SIGMA_MASKED)
    sigma_vec[:n_obs] = SIGMA_OBS
    trace = nutpie.sample(
        compiled_refit.with_data(x_obs=x_pad, y_obs=y_pad, sigma_vec=sigma_vec),
        chains=LOOP_CHAINS, tune=tune, draws=draws, target_accept=0.9,
        seed=seed, progress_bar=False,
    )
    n_ch = world["C"]
    eta_draws = np.stack([
        trace.posterior["log_beta"].to_numpy().reshape(-1, n_ch),
        trace.posterior["log_alpha"].to_numpy().reshape(-1, n_ch),
        trace.posterior["log_lambda"].to_numpy().reshape(-1, n_ch),
    ], axis=-1)
    n_div = int(trace.sample_stats["diverging"].sum().item())
    return eta_draws, n_div


def transfer_menu(n_channels):
    return [(i, j) for i in range(n_channels) for j in range(n_channels) if i != j]


def spread_design_spend(t, n_channels, budget):
    raw = np.linspace(0.02, 0.31, n_channels)
    fractions = raw / raw.sum()
    idx = (np.arange(n_channels) + t // SPREAD_HOLD) % n_channels
    return fractions[idx] * budget


# ----------------------------------------------------------------------------
# closed loop (harder_regime.py run_loop) with non-stationary truth + oracle
# ----------------------------------------------------------------------------
def run_loop(policy, eps=0.10, seed_base=1_000, noise_seed=MASTER_SEED + 11,
             act_seed=MASTER_SEED + 23, mcmc_tune=LOOP_TUNE, mcmc_draws=LOOP_DRAWS):
    n_ch = world["C"]
    rng_noise = np.random.default_rng(noise_seed)
    rng_act = np.random.default_rng(act_seed)
    steps = [frac * BUDGET for frac in TRANSFER_STEP_FRACS]
    pairs = transfer_menu(n_ch)
    history = np.tile(s_prior_mean, (L_ADSTOCK + 1, 1))
    x_log = np.zeros((T_WAVES, n_ch))
    y_log = np.zeros((T_WAVES, n_ch))
    warm = np.full(n_ch, BUDGET / n_ch)
    cum_regret = 0.0
    out = {k: np.zeros((T_WAVES, n_ch)) for k in ("spend", "ci_lambda")}
    out.update({k: np.zeros(T_WAVES) for k in ("revenue", "regret", "cum_regret", "oracle")})
    out["decision_ok"] = np.zeros(T_WAVES, dtype=bool)
    out["divergences"] = 0
    eta_draws, n_div = refit_mcmc(x_log, y_log, 0, seed=seed_base, tune=mcmc_tune, draws=mcmc_draws)
    out["divergences"] += n_div
    for t in range(T_WAVES):
        beta_t = beta_at(t)
        r_oracle_t = r_oracle_at(t)
        s_report, _ = slsqp_allocate(eta_draws.mean(axis=0), BUDGET, warm=warm,
                                     multi_start=t in MULTI_START_WAVES)
        warm = s_report
        s_act = s_report.copy()
        if policy == "spread":
            s_act = spread_design_spend(t, n_ch, BUDGET)
        elif policy == "thompson":
            draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
            s_act, _ = slsqp_allocate(draw, BUDGET, warm=s_report)
        elif policy in ("eps_greedy", "directed") and rng_act.random() < eps:
            feasible = [(i, j, step) for (i, j) in pairs for step in steps
                        if s_report[i] - step >= 0.0 and s_report[j] + step <= BUDGET]
            if feasible:
                if policy == "eps_greedy":
                    pick = feasible[rng_act.integers(len(feasible))]
                else:
                    cand = np.tile(s_report, (len(feasible), 1))
                    for k, (i, j, step) in enumerate(feasible):
                        cand[k, i] -= step
                        cand[k, j] += step
                    r_cand = hill(
                        np.clip(cand, 1e-3, None)[:, None, :],
                        np.exp(eta_draws[None, :, :, 0]),
                        np.exp(eta_draws[None, :, :, 1]),
                        np.exp(eta_draws[None, :, :, 2]),
                    )
                    gain = np.log1p(r_cand.var(axis=1) / SIGMA_OBS**2).sum(axis=1)
                    pick = feasible[int(np.argmax(gain))]
                s_act[pick[0]] -= pick[2]
                s_act[pick[1]] += pick[2]
        history = np.vstack([history[1:], s_act[None, :]])
        x_t = adstock_now(history, world["delta"])
        r_true = hill(x_t, beta_t, world["alpha"], world["lam"])
        y_t = r_true + rng_noise.normal(0.0, SIGMA_OBS, n_ch)
        x_log[t] = x_t
        y_log[t] = y_t
        eta_draws, n_div = refit_mcmc(x_log, y_log, t + 1, seed=seed_base + t + 1,
                                      tune=mcmc_tune, draws=mcmc_draws)
        out["divergences"] += n_div
        lam_draws = np.exp(eta_draws[..., 2])
        q_lo, q_hi = np.quantile(lam_draws, [0.03, 0.97], axis=0)
        rev_true = r_true.sum()
        regret_t = r_oracle_t - rev_true
        cum_regret += regret_t
        rev_plan = hill(s_report, beta_t, world["alpha"], world["lam"]).sum()
        out["spend"][t] = s_act
        out["ci_lambda"][t] = q_hi - q_lo
        out["revenue"][t] = rev_true
        out["regret"][t] = regret_t
        out["cum_regret"][t] = cum_regret
        out["oracle"][t] = r_oracle_t
        out["decision_ok"][t] = rev_plan >= 0.95 * r_oracle_t
    out["x_log"] = x_log
    out["y_log"] = y_log
    return out


POLICY_MENU = {
    "greedy": ("greedy", 0.0),
    "spread": ("spread", 0.0),
    "eps-greedy 0.10": ("eps_greedy", 0.10),
    "directed 0.10": ("directed", 0.10),
    "thompson": ("thompson", 0.0),
}
ACTIVE = ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10"]
CUM_ORACLE = np.cumsum([r_oracle_at(t) for t in range(T_WAVES)])
GEM_DISCOVERED = 0.10 * BUDGET


def dollars_ledger(res_map):
    g = res_map["greedy"]["cum_regret"][-1]
    rows = {}
    for label in res_map:
        cr = float(res_map[label]["cum_regret"][-1])
        rows[label] = {
            "cum_regret_units": cr,
            "regret_pct_of_oracle": 100.0 * cr / ANNUAL_ORACLE_UNITS,
            "regret_usd": cr * USD_PER_UNIT,
            "earned_usd": ANNUAL_REVENUE_USD - cr * USD_PER_UNIT,
            "extra_vs_greedy_usd": (g - cr) * USD_PER_UNIT,
            "gem_terminal_spend": float(res_map[label]["spend"][-1, GEM]),
        }
    return rows


def main():
    print(f"=== RUN featured SHOCK FAST={FAST} chains={LOOP_CHAINS} "
          f"tune={LOOP_TUNE} draws={LOOP_DRAWS} T_SHOCK={T_SHOCK} ===", flush=True)
    res = {}
    for k, (label, (policy, eps)) in enumerate(POLICY_MENU.items()):
        t0 = time.perf_counter()
        res[label] = run_loop(policy, eps=eps, seed_base=1_000 * (k + 1))
        share = 100.0 * (1.0 - res[label]["cum_regret"][-1] / CUM_ORACLE[-1])
        print(f"{label:16s} {time.perf_counter() - t0:6.1f}s | "
              f"div={res[label]['divergences']} | gem spend "
              f"{res[label]['spend'][-1, GEM]:6.1f} | year share {share:5.2f}% oracle",
              flush=True)

    ledger = dollars_ledger(res)
    summary = {
        "regime": "shock", "master_seed": MASTER_SEED, "fast": FAST,
        "T_shock": T_SHOCK, "gem_pre_mult": GEM_PRE_MULT, "gem_post_mult": GEM_POST_MULT,
        "annual_revenue_usd": ANNUAL_REVENUE_USD, "usd_per_unit": USD_PER_UNIT,
        "annual_oracle_units": float(ANNUAL_ORACLE_UNITS),
        "r_oracle_pre": float(r_oracle_pre), "r_oracle_post": float(r_oracle_post),
        "budget": BUDGET, "T_waves": T_WAVES, "gem_channel": CHANNELS[GEM],
        "gem_true_beta_pre": float(BETA_PRE[GEM]), "gem_true_beta_post": float(BETA_POST[GEM]),
        "s_oracle_pre": s_oracle_pre.tolist(), "s_oracle_post": s_oracle_post.tolist(),
        "ledger": ledger,
    }
    with open(f"{RESULT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        f"{RESULT_DIR}/featured.npz",
        cum_oracle=CUM_ORACLE,
        **{f"{lbl}__{k}": np.asarray(res[lbl][k])
           for lbl in res for k in ("spend", "ci_lambda", "revenue", "regret",
                                    "cum_regret", "oracle", "decision_ok")},
    )
    make_figures(res, ledger)
    print(f"\nsaved -> {RESULT_DIR}/ (summary.json, featured.npz, *.png)")


def make_figures(res, ledger):
    import matplotlib.pyplot as plt
    colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",
              "directed 0.10": "C3", "spread": "C2"}
    waves = np.arange(1, T_WAVES + 1)

    # 1) THE three-act trajectory: cumulative revenue as % of oracle-to-date
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        share = 100.0 * (1.0 - res[lbl]["cum_regret"] / CUM_ORACLE)
        ax.plot(waves, share, color=colors[lbl], label=lbl, lw=2)
    ax.axhline(100, color="gray", ls=":", label="oracle")
    ax.axvline(T_SHOCK, color="k", ls="--", lw=1.2)
    ax.text(T_SHOCK + 0.4, ax.get_ylim()[0] + 1, "shock: gem surges", fontsize=10)
    ax.set(xlabel="wave (week of the closed loop)",
           ylabel="cumulative revenue, % of oracle to date")
    ax.set_title("Three acts: greedy leads, explorers overtake, shock, greedy collapses",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(f"{RESULT_DIR}/trajectory.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2) cumulative extra $ vs greedy over time (crossover through zero)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    g_cr = res["greedy"]["cum_regret"]
    for lbl in ACTIVE:
        if lbl == "greedy":
            continue
        extra = (g_cr - res[lbl]["cum_regret"]) * USD_PER_UNIT / 1e6
        ax.plot(waves, extra, color=colors[lbl], label=lbl, lw=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(T_SHOCK, color="k", ls="--", lw=1.2)
    ax.text(T_SHOCK + 0.4, 0, "shock", fontsize=10)
    ax.set(xlabel="wave", ylabel="cumulative extra revenue vs greedy, $M")
    ax.set_title("Exploration pays a premium early, then earns it back after the shock",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    fig.savefig(f"{RESULT_DIR}/extra_vs_greedy.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3) gem spend per wave with the shock marker
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        ax.plot(waves, res[lbl]["spend"][:, GEM], color=colors[lbl], label=lbl, lw=2)
    ax.axvline(T_SHOCK, color="k", ls="--", lw=1.2)
    ax.set(xlabel="wave", ylabel=f"weekly spend on the gem ({CHANNELS[GEM]})")
    ax.set_title("Greedy never funds the gem; explorers ramp in and hold through the shock",
                 fontsize=14, fontweight="bold")
    ax.legend()
    fig.savefig(f"{RESULT_DIR}/gem_spend.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# multi-seed sweep with per-wave trajectory bands
# ----------------------------------------------------------------------------
SWEEP_TUNE = 200
SWEEP_DRAWS = 200


def run_sweep(n_seeds):
    print(f"\n=== SWEEP n_seeds={n_seeds} (tune={SWEEP_TUNE} draws={SWEEP_DRAWS}) ===", flush=True)
    labels = list(POLICY_MENU)
    term_regret = {lbl: [] for lbl in labels}
    term_gem = {lbl: [] for lbl in labels}
    traj = {lbl: [] for lbl in labels}  # per-seed cum_regret trajectories
    t0_all = time.perf_counter()
    for s in range(n_seeds):
        t0 = time.perf_counter()
        for k, (lbl, (pol, ep)) in enumerate(POLICY_MENU.items()):
            r = run_loop(pol, eps=ep, seed_base=1_000 * (k + 1) + 100_000 * s,
                         noise_seed=MASTER_SEED + 11 + 1_000 * s,
                         act_seed=MASTER_SEED + 23 + 1_000 * s,
                         mcmc_tune=SWEEP_TUNE, mcmc_draws=SWEEP_DRAWS)
            term_regret[lbl].append(float(r["cum_regret"][-1]))
            term_gem[lbl].append(float(r["spend"][-1, GEM]))
            traj[lbl].append(r["cum_regret"].tolist())
        print(f"  rep {s + 1:2d}/{n_seeds} {time.perf_counter() - t0:6.1f}s | "
              f"greedy {100 * term_regret['greedy'][-1] / ANNUAL_ORACLE_UNITS:5.2f}% "
              f"directed {100 * term_regret['directed 0.10'][-1] / ANNUAL_ORACLE_UNITS:5.2f}%",
              flush=True)
    g = np.array(term_regret["greedy"])
    agg = {}
    for lbl in labels:
        cr = np.array(term_regret[lbl])
        extra = (g - cr) * USD_PER_UNIT
        agg[lbl] = {
            "median_regret_pct": float(np.median(100.0 * cr / ANNUAL_ORACLE_UNITS)),
            "median_earned_usd": float(ANNUAL_REVENUE_USD - np.median(cr) * USD_PER_UNIT),
            "median_extra_vs_greedy_usd": float(np.median(extra)),
            "iqr_extra_vs_greedy_usd": [float(np.quantile(extra, 0.25)),
                                        float(np.quantile(extra, 0.75))],
            "n_beats_greedy_earn": int((cr < g).sum()),
            "n_gem_found": int((np.array(term_gem[lbl]) > GEM_DISCOVERED).sum()),
            "median_gem_terminal_spend": float(np.median(term_gem[lbl])),
        }
    # per-wave median trajectory (share of oracle-to-date) for the band figure
    traj_median = {}
    for lbl in labels:
        arr = np.array(traj[lbl])  # (n_seeds, T_WAVES) cum_regret
        share = 100.0 * (1.0 - arr / CUM_ORACLE[None, :])
        traj_median[lbl] = {
            "share_median": np.median(share, axis=0).tolist(),
            "share_q25": np.quantile(share, 0.25, axis=0).tolist(),
            "share_q75": np.quantile(share, 0.75, axis=0).tolist(),
        }
    out = {"n_seeds": n_seeds, "regime": "shock", "usd_per_unit": USD_PER_UNIT,
           "annual_revenue_usd": ANNUAL_REVENUE_USD, "T_shock": T_SHOCK,
           "annual_oracle_units": float(ANNUAL_ORACLE_UNITS),
           "agg": agg, "traj_median": traj_median,
           "term_regret_units": term_regret, "term_gem_spend": term_gem}
    with open(f"{RESULT_DIR}/sweep_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    _sweep_trajectory_figure(traj_median)
    print(f"\n=== SWEEP LEDGER (median across {n_seeds} seeds) ===")
    print(f"{'policy':16s} {'regret%':>8s} {'extra vs greedy':>18s} {'beats':>7s} {'gem found':>10s}")
    for lbl in ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10", "spread"]:
        a = agg[lbl]
        print(f"{lbl:16s} {a['median_regret_pct']:7.2f}% "
              f"${a['median_extra_vs_greedy_usd'] / 1e6:+15.3f}M "
              f"{a['n_beats_greedy_earn']:3d}/{n_seeds:<3d} "
              f"{a['n_gem_found']:3d}/{n_seeds:<3d}")
    print(f"sweep total {(time.perf_counter() - t0_all) / 60:.1f} min")
    return out


def _sweep_trajectory_figure(traj_median):
    import matplotlib.pyplot as plt
    colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",
              "directed 0.10": "C3", "spread": "C2"}
    waves = np.arange(1, T_WAVES + 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        m = np.array(traj_median[lbl]["share_median"])
        lo = np.array(traj_median[lbl]["share_q25"])
        hi = np.array(traj_median[lbl]["share_q75"])
        ax.plot(waves, m, color=colors[lbl], label=lbl, lw=2)
        ax.fill_between(waves, lo, hi, color=colors[lbl], alpha=0.15)
    ax.axhline(100, color="gray", ls=":")
    ax.axvline(T_SHOCK, color="k", ls="--", lw=1.2)
    ax.text(T_SHOCK + 0.4, ax.get_ylim()[0] + 1, "shock: gem surges", fontsize=10)
    ax.set(xlabel="wave", ylabel="cumulative revenue, % of oracle to date")
    ax.set_title("Three-act trajectory, median across seeds (IQR band)",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(f"{RESULT_DIR}/trajectory_sweep.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
    if N_SEEDS > 0:
        run_sweep(N_SEEDS)
