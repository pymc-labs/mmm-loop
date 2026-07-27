"""Patch drift_regime.py: add stale-fit cadence, saturation (kappa) drift, UCB.

Faithful to the design agreed with Rocco:
  - REFIT_EVERY: refit cadence knob (1=weekly, 13=quarterly, T=fit-once). The
    stale static fit is Juan's actual premise and the lever that makes greedy
    lose under smooth drift.
  - DRIFT_MODE beta|lam|both + DRIFT_LAM_*: the true kappa (half-saturation) of
    the drifting channels can also drift. LAM_HI>1 => de-saturation (headroom
    opens above greedy's operating point); LAM_HI<1 => the channel saturates.
  - UCB policy: optimism-under-uncertainty on the reward coefficient, so
    under-sampled channels get probed. Rounds out the explorer set.
"""
import io
import re
import sys

PATH = "/home/appuser/mmm-loop/exp/drift_regime.py"
src = io.open(PATH, encoding="utf-8").read()
orig = src


def sub(old, new, why):
    global src
    n = src.count(old)
    if n != 1:
        print(f"!! ANCHOR NOT UNIQUE ({n}x) for: {why}")
        sys.exit(1)
    src = src.replace(old, new)
    print(f"ok: {why}")


# 1) new config knobs
sub(
    'DRIFT_HI_MULT = float(os.environ.get("DRIFT_HI_MULT", "2.2"))   # strong late\n',
    'DRIFT_HI_MULT = float(os.environ.get("DRIFT_HI_MULT", "2.2"))   # strong late\n'
    '# refit cadence: 1=weekly (greedy tracks), 13=quarterly stale fit, T_WAVES=fit-once\n'
    'REFIT_EVERY = int(os.environ.get("REFIT_EVERY", "13"))\n'
    '# what drifts: beta (strength), lam (saturation/kappa), or both\n'
    'DRIFT_MODE = os.environ.get("DRIFT_MODE", "both")\n'
    '# kappa drift multipliers. HI>1 => de-saturates (headroom opens); HI<1 => saturates\n'
    'DRIFT_LAM_LO = float(os.environ.get("DRIFT_LAM_LO", "1.0"))\n'
    'DRIFT_LAM_HI = float(os.environ.get("DRIFT_LAM_HI", "2.2"))\n'
    '# UCB optimism width (posterior sd of log-beta added to the mean)\n'
    'UCB_KAPPA = float(os.environ.get("UCB_KAPPA", "1.5"))\n',
    "config knobs",
)

# 2) base lam snapshot
sub(
    '_BASE_BETA = world["beta"].copy()\n',
    '_BASE_BETA = world["beta"].copy()\n_BASE_LAM = world["lam"].copy()\n',
    "base lam snapshot",
)

# 3) beta_at gated by DRIFT_MODE
sub(
    "    b = _BASE_BETA.copy()\n"
    "    mult = DRIFT_LO_MULT + (DRIFT_HI_MULT - DRIFT_LO_MULT) * drift_frac(t)\n"
    "    for c in DRIFT_CHANNELS:\n"
    "        b[c] = _BASE_BETA[c] * mult\n"
    "    return b\n",
    "    b = _BASE_BETA.copy()\n"
    '    if DRIFT_MODE in ("beta", "both"):\n'
    "        mult = DRIFT_LO_MULT + (DRIFT_HI_MULT - DRIFT_LO_MULT) * drift_frac(t)\n"
    "        for c in DRIFT_CHANNELS:\n"
    "            b[c] = _BASE_BETA[c] * mult\n"
    "    return b\n",
    "beta_at gated by mode",
)

# 4) lam_at + eta_true_at uses moving lam
sub(
    'def eta_true_at(t):\n'
    '    return np.stack([np.log(beta_at(t)), np.log(world["alpha"]), np.log(world["lam"])], -1)\n',
    'def lam_at(t):\n'
    '    """True kappa at wave t. In lam/both mode the drifting channels\' half-\n'
    '    saturation ramps LAM_LO -> LAM_HI of base: HI>1 de-saturates (headroom\n'
    '    opens above the operating point), HI<1 saturates faster."""\n'
    '    lam = _BASE_LAM.copy()\n'
    '    if DRIFT_MODE in ("lam", "both"):\n'
    '        mult = DRIFT_LAM_LO + (DRIFT_LAM_HI - DRIFT_LAM_LO) * drift_frac(t)\n'
    '        for c in DRIFT_CHANNELS:\n'
    '            lam[c] = _BASE_LAM[c] * mult\n'
    '    return lam\n'
    '\n'
    '\n'
    'def eta_true_at(t):\n'
    '    return np.stack([np.log(beta_at(t)), np.log(world["alpha"]), np.log(lam_at(t))], -1)\n',
    "lam_at + moving-lam eta_true",
)

# 5) run_loop: moving lam in truth
sub(
    "        beta_t = beta_at(t)\n        r_oracle_t = r_oracle_at(t)\n",
    "        beta_t = beta_at(t)\n        lam_t = lam_at(t)\n        r_oracle_t = r_oracle_at(t)\n",
    "moving lam_t in loop",
)
sub(
    '        r_true = hill(x_t, beta_t, world["alpha"], world["lam"])\n',
    '        r_true = hill(x_t, beta_t, world["alpha"], lam_t)\n',
    "r_true uses lam_t",
)
sub(
    '        rev_plan = hill(s_report, beta_t, world["alpha"], world["lam"]).sum()\n',
    '        rev_plan = hill(s_report, beta_t, world["alpha"], lam_t).sum()\n',
    "rev_plan uses lam_t",
)

# 6) periodic (stale) refit
sub(
    "        eta_draws, n_div = refit_mcmc(x_log, y_log, t + 1, seed=seed_base + t + 1,\n"
    "                                      tune=mcmc_tune, draws=mcmc_draws)\n"
    '        out["divergences"] += n_div\n'
    "        lam_draws = np.exp(eta_draws[..., 2])\n",
    "        if REFIT_EVERY <= 1 or (t + 1) % REFIT_EVERY == 0:\n"
    "            eta_draws, n_div = refit_mcmc(x_log, y_log, t + 1, seed=seed_base + t + 1,\n"
    "                                          tune=mcmc_tune, draws=mcmc_draws)\n"
    '            out["divergences"] += n_div\n'
    "        lam_draws = np.exp(eta_draws[..., 2])\n",
    "periodic stale refit",
)

# 7) UCB policy branch
sub(
    '        elif policy == "thompson":\n'
    "            draw = eta_draws[rng_act.integers(eta_draws.shape[0])]\n"
    "            s_act, _ = slsqp_allocate(draw, BUDGET, warm=s_report)\n",
    '        elif policy == "thompson":\n'
    "            draw = eta_draws[rng_act.integers(eta_draws.shape[0])]\n"
    "            s_act, _ = slsqp_allocate(draw, BUDGET, warm=s_report)\n"
    '        elif policy == "ucb":\n'
    "            eta_opt = eta_draws.mean(axis=0).copy()\n"
    "            beta_sd = eta_draws[..., 0].std(axis=0)\n"
    "            eta_opt[:, 0] = eta_opt[:, 0] + UCB_KAPPA * beta_sd\n"
    "            s_act, _ = slsqp_allocate(eta_opt, BUDGET, warm=s_report)\n",
    "ucb policy branch",
)

# 8) policy menu + active
sub(
    '    "thompson": ("thompson", 0.0),\n}\n'
    'ACTIVE = ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10"]\n',
    '    "thompson": ("thompson", 0.0),\n    "ucb": ("ucb", 0.0),\n}\n'
    'ACTIVE = ["greedy", "thompson", "ucb", "directed 0.10", "eps-greedy 0.10"]\n',
    "policy menu + active",
)

# 9) colors (two occurrences)
n_colors = src.count(
    '    colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",\n'
    '              "directed 0.10": "C3", "spread": "C2"}\n'
)
src = src.replace(
    '    colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",\n'
    '              "directed 0.10": "C3", "spread": "C2"}\n',
    '    colors = {"greedy": "C7", "thompson": "C0", "eps-greedy 0.10": "C1",\n'
    '              "directed 0.10": "C3", "spread": "C2", "ucb": "C4"}\n',
)
print(f"ok: colors ({n_colors}x)")

# 10) summary knobs
sub(
    '        "drift_lo_mult": DRIFT_LO_MULT, "drift_hi_mult": DRIFT_HI_MULT,\n',
    '        "drift_lo_mult": DRIFT_LO_MULT, "drift_hi_mult": DRIFT_HI_MULT,\n'
    '        "refit_every": REFIT_EVERY, "drift_mode": DRIFT_MODE,\n'
    '        "drift_lam_lo": DRIFT_LAM_LO, "drift_lam_hi": DRIFT_LAM_HI,\n'
    '        "lam_t0": lam_at(0).tolist(), "lam_tT": lam_at(T_WAVES - 1).tolist(),\n',
    "summary knobs",
)

# 11) sweep ledger print list add ucb
sub(
    '    for lbl in ["greedy", "thompson", "eps-greedy 0.10", "directed 0.10", "spread"]:\n',
    '    for lbl in ["greedy", "thompson", "ucb", "directed 0.10", "eps-greedy 0.10", "spread"]:\n',
    "sweep ledger list",
)

# 12) calib print: also show kappa drift + refit cadence
sub(
    'print(f"[calib] ramp center={DRIFT_CENTER} width={DRIFT_WIDTH} lo={DRIFT_LO_MULT} hi={DRIFT_HI_MULT}")\n',
    'print(f"[calib] mode={DRIFT_MODE} refit_every={REFIT_EVERY} ramp center={DRIFT_CENTER} width={DRIFT_WIDTH}")\n'
    'print(f"[calib] beta mult {DRIFT_LO_MULT}->{DRIFT_HI_MULT} | lam mult {DRIFT_LAM_LO}->{DRIFT_LAM_HI}")\n',
    "calib print",
)

if src == orig:
    print("!! no change")
    sys.exit(1)
io.open(PATH, "w", encoding="utf-8").write(src)
print("PATCH WRITTEN")
