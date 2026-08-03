"""Drift regime for mmm-loop: Juan's time-varying-truth / static-fit story.

Same closed loop as shock_regime.py (real PyMC-Marketing MCMC refit per wave,
SLSQP allocator, Hill model). The change vs the shock regime: instead of one
sharp step change, the TRUE saturation curves of N_DRIFT channel(s) drift
SMOOTHLY over the 52-week horizon (a slow logistic ramp: noticeable within a
year, not within two weeks), while the fitted MMM stays static (a plain Hill
model, no time-varying coefficients). That drifting-truth / static-fit mismatch
is Juan's whole point, and it is what happens in ~85% of real MMM deployments.

The drifting channel(s) start WEAK, so a greedy static fit starves them and
never observes their rise; explorers keep probing, sense the drift sooner and
track the moving oracle. Read off cumulative revenue as a share of the (moving)
oracle you get the honest three phases without an artificial cliff:

  Act 1 (early): greedy leads. Explorers divert budget to probe the weak
                 drifting channel(s), paying the opportunity cost up front.
  Act 2 (mid):   crossover. As the true ceilings rise, explorers who kept
                 probing are already funding the emerging channel(s) and
                 out-earn greedy, who is anchored to a stale static fit.
  Act 3 (late):  greedy falls further behind (it never funded the risers, so it
                 is blind to them); explorers keep tracking the moving oracle.

N_DRIFT in {1, 2, 3} selects how many channels drift, so we can compare the
story across widths. Truth is time-varying, so the oracle is recomputed per
wave and regret is measured against the moving target.

Per-seed checkpointing: each sweep seed writes RESULT_DIR/seeds/seed_<s>.json as
soon as it finishes, and a restart skips seeds already on disk. So a sandbox
drop or an interrupted sweep resumes from what was already computed.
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
N_DRIFT = int(os.environ.get("N_DRIFT", "1"))  # how many channels drift: 1, 2 or 3
RESULT_DIR = os.environ.get("RESULT_DIR", "/home/appuser/results_drift")
os.makedirs(RESULT_DIR, exist_ok=True)

# --- drift knobs (a slow, smooth logistic ramp of the true ceiling) ---
DRIFT_CENTER = float(os.environ.get("DRIFT_CENTER", "26"))  # ramp midpoint (week)
DRIFT_WIDTH = float(os.environ.get("DRIFT_WIDTH", "8"))     # ramp width; larger = slower
DRIFT_LO_MULT = float(os.environ.get("DRIFT_LO_MULT", "0.35"))  # weak early
DRIFT_HI_MULT = float(os.environ.get("DRIFT_HI_MULT", "2.2"))   # strong late
# refit cadence: 1=weekly (greedy tracks), 13=quarterly stale fit, T_WAVES=fit-once
REFIT_EVERY = int(os.environ.get("REFIT_EVERY", "13"))
# what drifts: beta (strength), lam (saturation/kappa), or both
DRIFT_MODE = os.environ.get("DRIFT_MODE", "both")
# kappa drift multipliers. HI>1 => de-saturates (headroom opens); HI<1 => saturates
DRIFT_LAM_LO = float(os.environ.get("DRIFT_LAM_LO", "1.0"))
DRIFT_LAM_HI = float(os.environ.get("DRIFT_LAM_HI", "2.2"))
# UCB optimism width (posterior sd of log-beta added to the mean)
UCB_KAPPA = float(os.environ.get("UCB_KAPPA", "1.5"))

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
# the world + smooth time-varying truth (Juan's drift) + static fit prior
# ----------------------------------------------------------------------------
_BASE_TARGETS = [140.0, 180.0, 150.0, 50.0, 40.0, 40.0]
_BASE_ALPHAS = [0.8, 3.0, 0.7, 0.9, 0.7, 2.0]
_BASE_LAMBDAS = [40.0, 160.0, 50.0, 80.0, 120.0, 60.0]
_BASE_DELTAS = [0.6, 0.4, 0.5, 0.3, 0.5, 0.2]
# N_CHANNELS>6 appends under-funded "emerging" channels (targets x0.25) so
# greedy concentrates budget on the original large channels and starves the tail.
N_CHANNELS = int(os.environ.get("N_CHANNELS", "6"))
_tgt, _alp, _lam, _dlt = (list(_BASE_TARGETS), list(_BASE_ALPHAS),
                          list(_BASE_LAMBDAS), list(_BASE_DELTAS))
for _k in range(max(0, N_CHANNELS - 6)):
    _j = _k % 6
    _tgt.append(_BASE_TARGETS[_j] * 0.25)
    _alp.append(_BASE_ALPHAS[_j])
    _lam.append(_BASE_LAMBDAS[_j])
    _dlt.append(_BASE_DELTAS[_j])
world = build_world(
    targets=_tgt, alphas=_alp, lambdas=_lam, deltas=_dlt,
    betas_direct=[0.0] * len(_tgt),
    mu_star=0.5, budget=BUDGET, sigma=SIGMA_OBS,
)
CHANNELS = [f"ch{c + 1}" for c in range(world["C"])]

# Which channels drift: emerging channels the greedy static fit tends to starve.
# DRIFT_CH_IDX overrides the default (used to drift a weak tail channel).
_dch_env = os.environ.get("DRIFT_CH_IDX", "")
if _dch_env:
    DRIFT_CHANNELS = [int(i) for i in _dch_env.split(",")][:N_DRIFT]
else:
    DRIFT_CHANNELS = [2, 4, 5][:N_DRIFT]  # ch3, ch5, ch6
GEM = DRIFT_CHANNELS[0]  # primary drifting channel (for the per-channel figure)
_BASE_BETA = world["beta"].copy()
_BASE_LAM = world["lam"].copy()


def drift_frac(t):
    """Slow, smooth logistic ramp in [0,1]: ~flat over two weeks, clear over a year."""
    return 1.0 / (1.0 + np.exp(-(t - DRIFT_CENTER) / DRIFT_WIDTH))


def beta_at(t):
    """True beta at wave t: drifting channels ramp LO_MULT -> HI_MULT of base."""
    b = _BASE_BETA.copy()
    if DRIFT_MODE in ("beta", "both"):
        mult = DRIFT_LO_MULT + (DRIFT_HI_MULT - DRIFT_LO_MULT) * drift_frac(t)
        for c in DRIFT_CHANNELS:
            b[c] = _BASE_BETA[c] * mult
    return b


def lam_at(t):
    """True kappa at wave t. In lam/both mode the drifting channels' half-
    saturation ramps LAM_LO -> LAM_HI of base: HI>1 de-saturates (headroom
    opens above the operating point), HI<1 saturates faster."""
    lam = _BASE_LAM.copy()
    if DRIFT_MODE in ("lam", "both"):
        mult = DRIFT_LAM_LO + (DRIFT_LAM_HI - DRIFT_LAM_LO) * drift_frac(t)
        for c in DRIFT_CHANNELS:
            lam[c] = _BASE_LAM[c] * mult
    return lam


def eta_true_at(t):
    return np.stack([np.log(beta_at(t)), np.log(world["alpha"]), np.log(lam_at(t))], -1)


# Static MMM fit: a plausible, mildly-misspecified belief anchored at the START
# of the horizon. It is roughly right at t=0 and goes stale as the truth drifts.
def static_prior(eta0):
    m0 = eta0 + np.array([np.log(0.7), 0.0, np.log(1.3)])
    m0[:, 1] = 0.7 * eta0[:, 1]
    return m0


ETA_TRUE_0 = eta_true_at(0)
m0_prior = static_prior(ETA_TRUE_0)
PRIOR_SD_MAT = np.tile(PRIOR_SD, (world["C"], 1))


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


# per-wave moving oracle (truth is time-varying)
_oracle_cache: dict[int, tuple[np.ndarray, float]] = {}


def _oracle_t(t):
    if t not in _oracle_cache:
        _oracle_cache[t] = oracle_for(eta_true_at(t))
    return _oracle_cache[t]


def r_oracle_at(t):
    return _oracle_t(t)[1]


def s_oracle_at(t):
    return _oracle_t(t)[0]


ANNUAL_ORACLE_UNITS = float(sum(r_oracle_at(t) for t in range(T_WAVES)))
USD_PER_UNIT = ANNUAL_REVENUE_USD / ANNUAL_ORACLE_UNITS

# what greedy does at wave 0 (its static belief)
s_prior_mean, _ = slsqp_allocate(m0_prior, BUDGET, multi_start=True, maxiter=200)

print(f"[calib] DRIFT regime  N_DRIFT={N_DRIFT} channels={[CHANNELS[c] for c in DRIFT_CHANNELS]}")
print(f"[calib] mode={DRIFT_MODE} refit_every={REFIT_EVERY} ramp center={DRIFT_CENTER} width={DRIFT_WIDTH}")
print(f"[calib] beta mult {DRIFT_LO_MULT}->{DRIFT_HI_MULT} | lam mult {DRIFT_LAM_LO}->{DRIFT_LAM_HI}")
for c in DRIFT_CHANNELS:
    print(f"[calib] {CHANNELS[c]} true beta: t=0 {beta_at(0)[c]:.1f} -> t=T {beta_at(T_WAVES - 1)[c]:.1f} "
          f"(base {_BASE_BETA[c]:.1f}) | oracle spend t=0 {s_oracle_at(0)[c]:.1f} -> t=T {s_oracle_at(T_WAVES - 1)[c]:.1f} "
          f"| greedy prior spend {s_prior_mean[c]:.1f}")
print(f"[calib] annual oracle units {ANNUAL_ORACLE_UNITS:.0f} | usd/unit {USD_PER_UNIT:.1f}")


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
# closed loop (harder_regime.py run_loop) with moving truth + moving oracle
# ----------------------------------------------------------------------------
def run_loop(policy, eps=0.10, seed_base=1_000, noise_seed=MASTER_SEED + 11,
             act_seed=MASTER_SEED + 23, mcmc_tune=LOOP_TUNE, mcmc_draws=LOOP_DRAWS, ucb_kappa=None):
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
        lam_t = lam_at(t)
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
        elif policy == "ucb":
            eta_opt = eta_draws.mean(axis=0).copy()
            beta_sd = eta_draws[..., 0].std(axis=0)
            _uk = UCB_KAPPA if ucb_kappa is None else ucb_kappa
            eta_opt[:, 0] = eta_opt[:, 0] + _uk * beta_sd
            s_act, _ = slsqp_allocate(eta_opt, BUDGET, warm=s_report)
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
        r_true = hill(x_t, beta_t, world["alpha"], lam_t)
        y_t = r_true + rng_noise.normal(0.0, SIGMA_OBS, n_ch)
        x_log[t] = x_t
        y_log[t] = y_t
        if REFIT_EVERY <= 1 or (t + 1) % REFIT_EVERY == 0:
            eta_draws, n_div = refit_mcmc(x_log, y_log, t + 1, seed=seed_base + t + 1,
                                          tune=mcmc_tune, draws=mcmc_draws)
            out["divergences"] += n_div
        lam_draws = np.exp(eta_draws[..., 2])
        q_lo, q_hi = np.quantile(lam_draws, [0.03, 0.97], axis=0)
        rev_true = r_true.sum()
        regret_t = r_oracle_t - rev_true
        cum_regret += regret_t
        rev_plan = hill(s_report, beta_t, world["alpha"], lam_t).sum()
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
    "greedy": ("greedy", 0.0, 0.0),
    "eps-greedy 0.10": ("eps_greedy", 0.10, 0.0),
    "eps-greedy 0.20": ("eps_greedy", 0.20, 0.0),
    "eps-greedy 0.40": ("eps_greedy", 0.40, 0.0),
    "directed 0.10": ("directed", 0.10, 0.0),
    "directed 0.20": ("directed", 0.20, 0.0),
    "directed 0.40": ("directed", 0.40, 0.0),
    "ucb k1.5": ("ucb", 0.0, 1.5),
    "ucb k3.0": ("ucb", 0.0, 3.0),
}
_menu_env = os.environ.get("POLICY_MENU_JSON", "")
if _menu_env:
    POLICY_MENU = {k: tuple(v) for k, v in json.loads(_menu_env).items()}
ACTIVE = ["greedy", "eps-greedy 0.10", "directed 0.10", "ucb k1.5", "ucb k3.0"]

# One colour per intensity variant, so no two plotted policies share a line
# colour. Keyed on the POLICY_MENU labels (not the bare family names) because
# the figures plot label-by-label.
POLICY_COLORS = {
    "greedy": "C7",
    "eps-greedy 0.10": "C1",
    "eps-greedy 0.20": "C8",
    "eps-greedy 0.40": "C5",
    "directed 0.10": "C3",
    "directed 0.20": "C9",
    "directed 0.40": "C4",
    "ucb k1.5": "C0",
    "ucb k3.0": "C6",
    "spread": "C2",
}
_FALLBACK_CYCLE = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]


def policy_color(label):
    """Stable colour for a policy label, distinct for labels not in the table.

    POLICY_MENU can be overridden via POLICY_MENU_JSON, so unknown labels are
    assigned deterministically off the label's menu position rather than all
    collapsing onto one shared fallback colour.
    """
    if label in POLICY_COLORS:
        return POLICY_COLORS[label]
    unknown = [k for k in POLICY_MENU if k not in POLICY_COLORS]
    idx = unknown.index(label) if label in unknown else len(unknown)
    return _FALLBACK_CYCLE[idx % len(_FALLBACK_CYCLE)]


CUM_ORACLE = np.cumsum([r_oracle_at(t) for t in range(T_WAVES)])
GEM_DISCOVERED = 0.10 * BUDGET
DRIFT_BAND = (max(0, DRIFT_CENTER - DRIFT_WIDTH), min(T_WAVES, DRIFT_CENTER + DRIFT_WIDTH))


def drift_terminal_spend(res):
    return float(sum(res["spend"][-1, c] for c in DRIFT_CHANNELS))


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
            "drift_terminal_spend": drift_terminal_spend(res_map[label]),
            "gem_terminal_spend": float(res_map[label]["spend"][-1, GEM]),
        }
    return rows


def main():
    print(f"=== RUN featured DRIFT FAST={FAST} chains={LOOP_CHAINS} "
          f"tune={LOOP_TUNE} draws={LOOP_DRAWS} N_DRIFT={N_DRIFT} ===", flush=True)
    res = {}
    for k, (label, (policy, eps, ukappa)) in enumerate(POLICY_MENU.items()):
        t0 = time.perf_counter()
        res[label] = run_loop(policy, eps=eps, ucb_kappa=ukappa, seed_base=1_000 * (k + 1))
        share = 100.0 * (1.0 - res[label]["cum_regret"][-1] / CUM_ORACLE[-1])
        print(f"{label:16s} {time.perf_counter() - t0:6.1f}s | "
              f"div={res[label]['divergences']} | drift spend "
              f"{drift_terminal_spend(res[label]):6.1f} | year share {share:5.2f}% oracle",
              flush=True)

    ledger = dollars_ledger(res)
    summary = {
        "regime": "drift", "master_seed": MASTER_SEED, "fast": FAST,
        "n_drift": N_DRIFT, "drift_channels": [CHANNELS[c] for c in DRIFT_CHANNELS],
        "drift_center": DRIFT_CENTER, "drift_width": DRIFT_WIDTH,
        "drift_lo_mult": DRIFT_LO_MULT, "drift_hi_mult": DRIFT_HI_MULT,
        "refit_every": REFIT_EVERY, "drift_mode": DRIFT_MODE,
        "drift_lam_lo": DRIFT_LAM_LO, "drift_lam_hi": DRIFT_LAM_HI,
        "lam_t0": lam_at(0).tolist(), "lam_tT": lam_at(T_WAVES - 1).tolist(),
        "annual_revenue_usd": ANNUAL_REVENUE_USD, "usd_per_unit": USD_PER_UNIT,
        "annual_oracle_units": ANNUAL_ORACLE_UNITS,
        "budget": BUDGET, "T_waves": T_WAVES,
        "beta_t0": beta_at(0).tolist(), "beta_tT": beta_at(T_WAVES - 1).tolist(),
        "s_oracle_t0": s_oracle_at(0).tolist(), "s_oracle_tT": s_oracle_at(T_WAVES - 1).tolist(),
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


def _shade_drift(ax):
    """The ramp is evaluated at the 0-based wave index t, while the figures label
    weeks 1..T_WAVES (wave t is week t+1), so the band and its midpoint sit one
    week later in figure coordinates than in DRIFT_CENTER's own units."""
    ax.axvspan(DRIFT_BAND[0] + 1, DRIFT_BAND[1] + 1, color="k", alpha=0.05)
    ax.axvline(DRIFT_CENTER + 1, color="k", ls="--", lw=1.0)
    ax.text(DRIFT_CENTER + 1.4, ax.get_ylim()[0], "truth drifting", fontsize=9)


def make_figures(res, ledger):
    import matplotlib.pyplot as plt
    waves = np.arange(1, T_WAVES + 1)

    # 1) three-act trajectory: cumulative revenue as % of oracle-to-date
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        share = 100.0 * (1.0 - res[lbl]["cum_regret"] / CUM_ORACLE)
        ax.plot(waves, share, color=policy_color(lbl), label=lbl, lw=2)
    ax.axhline(100, color="gray", ls=":", label="oracle")
    ax.set(xlabel="wave (week of the closed loop)",
           ylabel="cumulative revenue, % of oracle to date")
    ax.set_title(f"Smooth drift ({N_DRIFT} channel{'s' if N_DRIFT > 1 else ''}): "
                 "greedy leads, then the static fit goes stale",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    _shade_drift(ax)
    fig.savefig(f"{RESULT_DIR}/trajectory.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2) cumulative extra $ vs greedy over time (crossover through zero)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    g_cr = res["greedy"]["cum_regret"]
    for lbl in ACTIVE:
        if lbl == "greedy":
            continue
        extra = (g_cr - res[lbl]["cum_regret"]) * USD_PER_UNIT / 1e6
        ax.plot(waves, extra, color=policy_color(lbl), label=lbl, lw=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="wave", ylabel="cumulative extra revenue vs greedy, $M")
    ax.set_title("Exploration pays a premium early, then earns it back as the truth drifts",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")
    _shade_drift(ax)
    fig.savefig(f"{RESULT_DIR}/extra_vs_greedy.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3) drift-channel spend per wave
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in ACTIVE:
        drift_spend = res[lbl]["spend"][:, DRIFT_CHANNELS].sum(axis=1)
        ax.plot(waves, drift_spend, color=policy_color(lbl), label=lbl, lw=2)
    ax.set(xlabel="wave", ylabel=f"weekly spend on drifting channels {[CHANNELS[c] for c in DRIFT_CHANNELS]}")
    ax.set_title("Greedy starves the emerging channels; explorers ramp in as they rise",
                 fontsize=13, fontweight="bold")
    ax.legend()
    _shade_drift(ax)
    fig.savefig(f"{RESULT_DIR}/gem_spend.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# multi-seed sweep with per-seed checkpointing (resume-safe)
# ----------------------------------------------------------------------------
SWEEP_TUNE = 200
SWEEP_DRAWS = 200
SEED_DIR = f"{RESULT_DIR}/seeds"


def _seed_path(s):
    return f"{SEED_DIR}/seed_{s}.json"


def run_one_seed(s):
    """Run all policies for one seed; return a compact, JSON-serializable dict."""
    res = {}
    for k, (lbl, (pol, ep, uk)) in enumerate(POLICY_MENU.items()):
        r = run_loop(pol, eps=ep, ucb_kappa=uk, seed_base=1_000 * (k + 1) + 100_000 * s,
                     noise_seed=MASTER_SEED + 11 + 1_000 * s,
                     act_seed=MASTER_SEED + 23 + 1_000 * s,
                     mcmc_tune=SWEEP_TUNE, mcmc_draws=SWEEP_DRAWS)
        res[lbl] = {
            "cum_regret": r["cum_regret"].tolist(),
            "term_gem_spend": float(r["spend"][-1, GEM]),
            "term_drift_spend": drift_terminal_spend(r),
            "gem_spend_traj": r["spend"][:, GEM].tolist(),
        }
    return res


def run_sweep(n_seeds):
    print(f"\n=== SWEEP n_seeds={n_seeds} N_DRIFT={N_DRIFT} (tune={SWEEP_TUNE} draws={SWEEP_DRAWS}) ===",
          flush=True)
    os.makedirs(SEED_DIR, exist_ok=True)
    labels = list(POLICY_MENU)
    t0_all = time.perf_counter()
    for s in range(n_seeds):
        if os.path.exists(_seed_path(s)):
            print(f"  rep {s + 1:2d}/{n_seeds} cached, skip", flush=True)
            continue
        t0 = time.perf_counter()
        seed_res = run_one_seed(s)
        with open(_seed_path(s), "w") as f:
            json.dump(seed_res, f)
        gr = 100 * seed_res["greedy"]["cum_regret"][-1] / ANNUAL_ORACLE_UNITS
        print(f"  rep {s + 1:2d}/{n_seeds} {time.perf_counter() - t0:6.1f}s | "
              f"greedy {gr:5.2f}%  [saved {_seed_path(s)}]", flush=True)

    # aggregate from all seed files on disk (resume-safe)
    term_regret = {lbl: [] for lbl in labels}
    term_gem = {lbl: [] for lbl in labels}
    traj = {lbl: [] for lbl in labels}
    n_have = 0
    for s in range(n_seeds):
        if not os.path.exists(_seed_path(s)):
            continue
        with open(_seed_path(s)) as f:
            sr = json.load(f)
        n_have += 1
        for lbl in labels:
            term_regret[lbl].append(sr[lbl]["cum_regret"][-1])
            term_gem[lbl].append(sr[lbl]["term_gem_spend"])
            traj[lbl].append(sr[lbl]["cum_regret"])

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
    traj_median = {}
    for lbl in labels:
        arr = np.array(traj[lbl])  # (n_have, T_WAVES) cum_regret
        share = 100.0 * (1.0 - arr / CUM_ORACLE[None, :])
        traj_median[lbl] = {
            "share_median": np.median(share, axis=0).tolist(),
            "share_q25": np.quantile(share, 0.25, axis=0).tolist(),
            "share_q75": np.quantile(share, 0.75, axis=0).tolist(),
        }
    out = {"n_seeds": n_have, "regime": "drift", "n_drift": N_DRIFT,
           "budget": float(BUDGET), "gem_discovered": float(GEM_DISCOVERED),
           "drift_channels": [CHANNELS[c] for c in DRIFT_CHANNELS],
           "usd_per_unit": USD_PER_UNIT, "annual_revenue_usd": ANNUAL_REVENUE_USD,
           "annual_oracle_units": ANNUAL_ORACLE_UNITS,
           "agg": agg, "traj_median": traj_median,
           "term_regret_units": term_regret, "term_gem_spend": term_gem}
    with open(f"{RESULT_DIR}/sweep_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    _sweep_trajectory_figure(traj_median)
    print(f"\n=== SWEEP LEDGER (median across {n_have} seeds) ===")
    print(f"{'policy':16s} {'regret%':>8s} {'extra vs greedy':>18s} {'beats':>7s} {'drift found':>12s}")
    for lbl in POLICY_MENU:
        a = agg[lbl]
        print(f"{lbl:16s} {a['median_regret_pct']:7.2f}% "
              f"${a['median_extra_vs_greedy_usd'] / 1e6:+15.3f}M "
              f"{a['n_beats_greedy_earn']:3d}/{n_have:<3d} "
              f"{a['n_gem_found']:3d}/{n_have:<3d}")
    print(f"sweep total {(time.perf_counter() - t0_all) / 60:.1f} min")
    return out


def _sweep_trajectory_figure(traj_median):
    import matplotlib.pyplot as plt
    waves = np.arange(1, T_WAVES + 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lbl in traj_median:
        m = np.array(traj_median[lbl]["share_median"])
        lo = np.array(traj_median[lbl]["share_q25"])
        hi = np.array(traj_median[lbl]["share_q75"])
        ax.plot(waves, m, color=policy_color(lbl), label=lbl, lw=2)
        ax.fill_between(waves, lo, hi, color=policy_color(lbl), alpha=0.15)
    ax.axhline(100, color="gray", ls=":")
    ax.set(xlabel="wave", ylabel="cumulative revenue, % of oracle to date")
    ax.set_title(f"Smooth-drift trajectory, {N_DRIFT}-channel, median across seeds (IQR band)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    _shade_drift(ax)
    fig.savefig(f"{RESULT_DIR}/trajectory_sweep.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if N_SEEDS > 0:
        run_sweep(N_SEEDS)
    else:
        main()
