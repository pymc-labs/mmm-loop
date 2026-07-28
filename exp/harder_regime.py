"""Harder-regime experiment for mmm-loop: does exploration ever EARN more?

The hidden-gem / trapped-greedy world, same closed loop (real PyMC-Marketing
MCMC refit per wave) as the white-paper notebook:

  regime="gem"   a hidden-gem / trapped-greedy world. One channel is truly the
                 most efficient (concave, low half-saturation, high ceiling,
                 heavily funded at the oracle) but the model's starting prior is
                 confidently WRONG about it (believes it weak and expensive).
                 Greedy never funds it -> never observes it -> belief never
                 corrects -> permanent misallocation. Explorers probe it, learn
                 it, and reallocate -> they out-EARN greedy.

The non-stationary "drift" world lives in its own drivers (exp/drift_regime.py
and exp/drift_regime_param.py), which carry the drift hook that updates the
truth over waves. This script is gem-only; it does not implement drift.

Reuses the notebook's world functions, SLSQP allocator, Hill refit model, and
run_loop verbatim in structure; only the world + prior change. Saves per-policy
trajectories and a dollars ledger to RESULT_DIR.
"""
import json
import os
import time
from typing import Any, cast

import arviz as az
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
REGIME = os.environ.get("REGIME", "gem")
FAST = os.environ.get("MMM_LOOP_FAST", "0") == "1"
N_SEEDS = int(os.environ.get("N_SEEDS", "0"))  # 0 = featured run only
RESULT_DIR = os.environ.get("RESULT_DIR", f"/home/appuser/app/results_{REGIME}")
os.makedirs(RESULT_DIR, exist_ok=True)

Z94 = 1.8808
MASTER_SEED = 42
BUDGET = 600.0
SIGMA_OBS = 25.0
T_WAVES = 52
L_ADSTOCK = 6
ANNUAL_REVENUE_USD = 50_000_000.0  # anchor: paper's implied scale (1% ~ $500k/yr)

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
# world functions (notebook cell 7, verbatim)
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


def marginal_roas(s, beta, alpha, lam):
    return hill_and_marginal(s, beta, alpha, lam)[1]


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
# the harder-regime world + misspecified prior
# ----------------------------------------------------------------------------
GEM = 2  # ch3: the "never-probed" channel, here secretly the most efficient

if REGIME == "gem":
    world = build_world(
        targets=[140.0, 180.0, 150.0, 50.0, 40.0, 40.0],
        alphas=[0.8, 3.0, 0.7, 0.9, 0.7, 2.0],
        lambdas=[40.0, 160.0, 50.0, 80.0, 120.0, 60.0],
        deltas=[0.6, 0.4, 0.5, 0.3, 0.5, 0.2],
        betas_direct=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        mu_star=0.5, budget=BUDGET, sigma=SIGMA_OBS,
    )
else:
    raise SystemExit(
        f"unknown REGIME={REGIME}; this script is gem-only "
        "(use exp/drift_regime.py or exp/drift_regime_param.py for drift)"
    )
CHANNELS = [f"ch{c + 1}" for c in range(world["C"])]


def misspecified_prior(world_dict):
    """Mildly-offset belief for every channel, but a confidently-WRONG weak
    belief for the gem: low ceiling, ~linear shape, huge half-saturation, so the
    posterior mean parks it at zero and greedy never probes it."""
    m0 = world_dict["eta_true"] + np.array([np.log(0.7), 0.0, np.log(1.3)])
    m0[:, 1] = 0.7 * world_dict["eta_true"][:, 1]
    # the gem, believed weak and expensive (decoupled from its strong truth)
    m0[GEM, 0] = np.log(120.0)    # believed ceiling 120 vs true ~495
    m0[GEM, 1] = np.log(1.0)      # believed ~linear (true alpha 0.7)
    m0[GEM, 2] = np.log(2000.0)   # believed half-sat 2000 vs true 50 (looks inefficient)
    return m0


m0_prior = misspecified_prior(world)

# Per-channel prior width. The gem is the channel the team has barely funded, so
# its belief is not just wrong-centered but WIDE: greedy plays the (weak) mean and
# never touches it, while a directed explorer is drawn to exactly that uncertainty.
PRIOR_SD_MAT = np.tile(PRIOR_SD, (world["C"], 1))
PRIOR_SD_MAT[GEM] = np.array([1.5, 0.4, 1.8])


# ----------------------------------------------------------------------------
# one-shot allocator (notebook cell 11, verbatim)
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


def oracle_allocation(world_dict):
    return slsqp_allocate(world_dict["eta_true"], world_dict["budget"],
                          multi_start=True, maxiter=200)


s_oracle, r_oracle = oracle_allocation(world)

# --- calibration: gem is truly funded, but the prior parks it at ~0 ---
s_prior_mean, _ = slsqp_allocate(m0_prior, BUDGET, multi_start=True, maxiter=200)
print(f"[calib] REGIME={REGIME}")
print(f"[calib] oracle spend      : {np.round(s_oracle, 1)}")
print(f"[calib] targets           : {np.round(world['targets'], 1)}")
print(f"[calib] prior-mean spend  : {np.round(s_prior_mean, 1)}  (what greedy does at wave 0)")
print(f"[calib] true gem beta     : {world['beta'][GEM]:.1f}  "
      f"(believed {np.exp(m0_prior[GEM, 0]):.0f})")
print(f"[calib] oracle wave rev   : {r_oracle:.1f}")
print(f"[calib] gem oracle spend  : {s_oracle[GEM]:.1f} | gem prior spend {s_prior_mean[GEM]:.2f}")
assert s_oracle[GEM] > 0.15 * BUDGET, f"gem not funded at oracle: {s_oracle[GEM]}"
assert s_prior_mean[GEM] < 0.05 * BUDGET, f"prior does not park the gem: {s_prior_mean[GEM]}"
print("[calib] OK: gem is strong in truth (oracle funds %.0f), parked by the prior "
      "(%.1f) -> greedy trap set" % (s_oracle[GEM], s_prior_mean[GEM]))


# ----------------------------------------------------------------------------
# Hill refit model + MCMC (notebook cell 32, verbatim)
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
# closed loop (notebook cell 32 run_loop, verbatim)
# ----------------------------------------------------------------------------
def run_loop(policy, eps=0.10, seed_base=1_000, noise_seed=MASTER_SEED + 11,
             act_seed=MASTER_SEED + 23, mcmc_tune=LOOP_TUNE, mcmc_draws=LOOP_DRAWS):
    n_ch = world["C"]
    rng_noise = np.random.default_rng(noise_seed)
    rng_act = np.random.default_rng(act_seed)
    steps = [frac * BUDGET for frac in TRANSFER_STEP_FRACS]
    pairs = transfer_menu(n_ch)
    # Burn-in adstock reflects business-as-usual before the experiment, which
    # parked the gem (the team barely funded it). Seeding at the prior-mean
    # allocation keeps the gem dark, so greedy stays trapped unless it probes;
    # seeding at fair share would leak gem carryover and reveal it for free.
    history = np.tile(s_prior_mean, (L_ADSTOCK + 1, 1))
    x_log = np.zeros((T_WAVES, n_ch))
    y_log = np.zeros((T_WAVES, n_ch))
    warm = np.full(n_ch, BUDGET / n_ch)
    cum_regret = 0.0
    out = {k: np.zeros((T_WAVES, n_ch)) for k in ("spend", "ci_lambda")}
    out.update({k: np.zeros(T_WAVES) for k in ("revenue", "regret", "cum_regret")})
    out["decision_ok"] = np.zeros(T_WAVES, dtype=bool)
    out["divergences"] = 0
    eta_draws, n_div = refit_mcmc(x_log, y_log, 0, seed=seed_base, tune=mcmc_tune, draws=mcmc_draws)
    out["divergences"] += n_div
    for t in range(T_WAVES):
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
        r_true = hill(x_t, world["beta"], world["alpha"], world["lam"])
        y_t = r_true + rng_noise.normal(0.0, SIGMA_OBS, n_ch)
        x_log[t] = x_t
        y_log[t] = y_t
        eta_draws, n_div = refit_mcmc(x_log, y_log, t + 1, seed=seed_base + t + 1,
                                      tune=mcmc_tune, draws=mcmc_draws)
        out["divergences"] += n_div
        lam_draws = np.exp(eta_draws[..., 2])
        q_lo, q_hi = np.quantile(lam_draws, [0.03, 0.97], axis=0)
        rev_true = r_true.sum()
        regret_t = r_oracle - rev_true
        cum_regret += regret_t
        rev_plan = hill(s_report, world["beta"], world["alpha"], world["lam"]).sum()
        out["spend"][t] = s_act
        out["ci_lambda"][t] = q_hi - q_lo
        out["revenue"][t] = rev_true
        out["regret"][t] = regret_t
        out["cum_regret"][t] = cum_regret
        out["decision_ok"][t] = rev_plan >= 0.95 * r_oracle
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
USD_PER_UNIT = ANNUAL_REVENUE_USD / (T_WAVES * r_oracle)


def dollars_ledger(res_map):
    """Per-policy annual regret and $ earned vs greedy, from cum_regret."""
    g = res_map["greedy"]["cum_regret"][-1]
    rows = {}
    for label in res_map:
        cr = float(res_map[label]["cum_regret"][-1])
        rows[label] = {
            "cum_regret_units": cr,
            "regret_pct_of_oracle": 100.0 * cr / (T_WAVES * r_oracle),
            "regret_usd": cr * USD_PER_UNIT,
            "earned_usd": ANNUAL_REVENUE_USD - cr * USD_PER_UNIT,
            "extra_vs_greedy_usd": (g - cr) * USD_PER_UNIT,
            "gem_terminal_spend": float(res_map[label]["spend"][-1, GEM]),
        }
    return rows


def main():
    print(f"=== RUN featured REGIME={REGIME} FAST={FAST} chains={LOOP_CHAINS} "
          f"tune={LOOP_TUNE} draws={LOOP_DRAWS} ===", flush=True)
    res = {}
    for k, (label, (policy, eps)) in enumerate(POLICY_MENU.items()):
        (lbl, (pol, ep)) = (label, (policy, eps))
        t0 = time.perf_counter()
        res[lbl] = run_loop(pol, eps=ep, seed_base=1_000 * (k + 1))
        print(f"{lbl:16s} {time.perf_counter() - t0:6.1f}s | "
              f"div={res[lbl]['divergences']} | final gem spend "
              f"{res[lbl]['spend'][-1, GEM]:6.1f} | regret "
              f"{100 * res[lbl]['cum_regret'][-1] / (T_WAVES * r_oracle):5.2f}% oracle",
              flush=True)

    ledger = dollars_ledger(res)
    summary = {
        "regime": REGIME, "master_seed": MASTER_SEED, "fast": FAST,
        "annual_revenue_usd": ANNUAL_REVENUE_USD, "usd_per_unit": USD_PER_UNIT,
        "r_oracle": float(r_oracle), "budget": BUDGET, "T_waves": T_WAVES,
        "gem_channel": CHANNELS[GEM],
        "true_gem_params": {"beta": float(world["beta"][GEM]),
                            "alpha": float(world["alpha"][GEM]),
                            "lam": float(world["lam"][GEM])},
        "believed_gem_params": {"beta": float(np.exp(m0_prior[GEM, 0])),
                                "alpha": float(np.exp(m0_prior[GEM, 1])),
                                "lam": float(np.exp(m0_prior[GEM, 2]))},
        "s_oracle": s_oracle.tolist(),
        "ledger": ledger,
    }
    with open(f"{RESULT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        f"{RESULT_DIR}/featured.npz",
        **{f"{lbl}__{k}": np.asarray(res[lbl][k])
           for lbl in res for k in ("spend", "ci_lambda", "revenue", "regret",
                                    "cum_regret", "decision_ok")},
    )

    print("\n=== DOLLARS LEDGER (annual, anchored at $%.0fM/yr oracle) ==="
          % (ANNUAL_REVENUE_USD / 1e6))
    print(f"{'policy':16s} {'regret%':>8s} {'earned $/yr':>14s} "
          f"{'extra vs greedy':>18s} {'gem spend':>10s}")
    for lbl in ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10", "spread"]:
        r = ledger[lbl]
        print(f"{lbl:16s} {r['regret_pct_of_oracle']:7.2f}% "
              f"${r['earned_usd'] / 1e6:12.3f}M "
              f"${r['extra_vs_greedy_usd'] / 1e6:+15.3f}M "
              f"{r['gem_terminal_spend']:10.1f}")

    make_figures(res, ledger)
    print(f"\nsaved -> {RESULT_DIR}/ (summary.json, featured.npz, *.png)")


def make_figures(res, ledger):
    import matplotlib.pyplot as plt
    colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",
              "directed 0.10": "C3", "spread": "C2"}
    waves = np.arange(1, T_WAVES + 1)

    # 1) cumulative revenue, % of oracle to date (the earn side)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        share = 100.0 * (1.0 - res[lbl]["cum_regret"] / (waves * r_oracle))
        ax.plot(waves, share, color=colors[lbl], label=lbl, lw=2)
    ax.axhline(100, color="gray", ls=":", label="oracle")
    ax.set(xlabel="wave (week of the closed loop)",
           ylabel="cumulative revenue, % of oracle to date")
    ax.set_title("The earn side (harder regime): exploration out-earns greedy",
                 fontsize=15, fontweight="bold")
    ax.legend()
    fig.savefig(f"{RESULT_DIR}/earn_curve.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2) gem spend per wave: greedy stuck at zero, explorers ramp up
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        ax.plot(waves, res[lbl]["spend"][:, GEM], color=colors[lbl], label=lbl, lw=2)
    ax.axhline(s_oracle[GEM], color="k", ls="--", label=f"oracle gem spend ({s_oracle[GEM]:.0f})")
    ax.set(xlabel="wave", ylabel=f"weekly spend on the gem ({CHANNELS[GEM]}), budget units")
    ax.set_title("The trap: greedy never funds the gem; explorers discover it",
                 fontsize=15, fontweight="bold")
    ax.legend()
    fig.savefig(f"{RESULT_DIR}/gem_spend.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3) dollars bar: extra $/yr earned vs greedy
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = ["thompson", "eps-greedy 0.10", "directed 0.10"]
    vals = [ledger[l]["extra_vs_greedy_usd"] / 1e6 for l in labels]
    ax.bar(labels, vals, color=[colors[l] for l in labels])
    for i, v in enumerate(vals):
        ax.text(i, v, f"${v:+.2f}M", ha="center", va="bottom", fontweight="bold")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("extra revenue vs greedy, $M/yr")
    ax.set_title("Dollars: what exploration earns over greedy in the trapped regime",
                 fontsize=14, fontweight="bold")
    fig.savefig(f"{RESULT_DIR}/dollars_bar.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


SWEEP_TUNE = 200
SWEEP_DRAWS = 200
GEM_DISCOVERED = 0.10 * BUDGET  # terminal gem spend above this = "found it"


def run_sweep(n_seeds):
    """Replicate the year n_seeds times with fresh noise/exploration and
    aggregate the dollars ledger: medians and per-seed win counts."""
    print(f"\n=== SWEEP n_seeds={n_seeds} (tune={SWEEP_TUNE} draws={SWEEP_DRAWS}) ===",
          flush=True)
    labels = list(POLICY_MENU)
    term_regret = {lbl: [] for lbl in labels}
    term_gem = {lbl: [] for lbl in labels}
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
        print(f"  rep {s + 1:2d}/{n_seeds} {time.perf_counter() - t0:6.1f}s | "
              f"greedy {100 * term_regret['greedy'][-1] / (T_WAVES * r_oracle):5.2f}% "
              f"directed {100 * term_regret['directed 0.10'][-1] / (T_WAVES * r_oracle):5.2f}%",
              flush=True)
    annual = T_WAVES * r_oracle
    g = np.array(term_regret["greedy"])
    agg = {}
    for lbl in labels:
        cr = np.array(term_regret[lbl])
        extra = (g - cr) * USD_PER_UNIT
        agg[lbl] = {
            "median_regret_pct": float(np.median(100.0 * cr / annual)),
            "median_earned_usd": float(ANNUAL_REVENUE_USD - np.median(cr) * USD_PER_UNIT),
            "median_extra_vs_greedy_usd": float(np.median(extra)),
            "iqr_extra_vs_greedy_usd": [float(np.quantile(extra, 0.25)),
                                        float(np.quantile(extra, 0.75))],
            "n_beats_greedy_earn": int((cr < g).sum()),
            "n_gem_found": int((np.array(term_gem[lbl]) > GEM_DISCOVERED).sum()),
            "median_gem_terminal_spend": float(np.median(term_gem[lbl])),
        }
    out = {"n_seeds": n_seeds, "regime": REGIME, "usd_per_unit": USD_PER_UNIT,
           "annual_revenue_usd": ANNUAL_REVENUE_USD, "r_oracle": float(r_oracle),
           "agg": agg,
           "term_regret_units": term_regret, "term_gem_spend": term_gem}
    with open(f"{RESULT_DIR}/sweep_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== SWEEP LEDGER (median across {n_seeds} seeds) ===")
    print(f"{'policy':16s} {'regret%':>8s} {'extra vs greedy':>18s} "
          f"{'beats greedy':>13s} {'gem found':>10s}")
    for lbl in ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10", "spread"]:
        a = agg[lbl]
        print(f"{lbl:16s} {a['median_regret_pct']:7.2f}% "
              f"${a['median_extra_vs_greedy_usd'] / 1e6:+15.3f}M "
              f"{a['n_beats_greedy_earn']:8d}/{n_seeds:<3d} "
              f"{a['n_gem_found']:6d}/{n_seeds:<3d}")
    print(f"sweep total {(time.perf_counter() - t0_all) / 60:.1f} min")
    return out


if __name__ == "__main__":
    main()
    if N_SEEDS > 0:
        run_sweep(N_SEEDS)
