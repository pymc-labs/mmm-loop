"""Build an ISOLATED param-sweep copy of exp/drift_regime.py.

The live extra-sweep shells out to exp/drift_regime.py, so we do NOT touch it.
This writes exp/drift_regime_param.py with:
  - run_loop(..., ucb_kappa=None): per-policy UCB optimism width (was global env only)
  - POLICY_MENU values are 3-tuples (policy, eps, ucb_kappa), overridable via
    POLICY_MENU_JSON env -> one process can sweep eps AND ucb kappa in a single
    menu, so greedy (the vs-greedy reference) is computed once and the per-seed
    cache stays valid.
  - per-seed dumps gain gem_spend_traj (per-week spend on the drift channel) so
    we can measure weeks-to-capture, and the summary gains budget.
  - sweep-only __main__ (skip the featured single-seed run: pure waste here).
  - tolerant color lookups + menu-driven print loops (custom labels won't KeyError).

Every replacement asserts its match count so a drift in the source fails loudly.
"""
import io

SRC = "/home/appuser/mmm-loop/exp/drift_regime.py"
DST = "/home/appuser/mmm-loop/exp/drift_regime_param.py"

with io.open(SRC, "r") as f:
    t = f.read()


def sub(old, new, n=1):
    global t
    c = t.count(old)
    assert c == n, f"expected {n} match(es), found {c} for:\n{old[:200]}"
    t = t.replace(old, new)


# R1: run_loop signature gains ucb_kappa
sub(
    "             act_seed=MASTER_SEED + 23, mcmc_tune=LOOP_TUNE, mcmc_draws=LOOP_DRAWS):",
    "             act_seed=MASTER_SEED + 23, mcmc_tune=LOOP_TUNE, mcmc_draws=LOOP_DRAWS, ucb_kappa=None):",
)

# R2: UCB branch honours per-policy kappa (falls back to global env default)
sub(
    "            beta_sd = eta_draws[..., 0].std(axis=0)\n"
    "            eta_opt[:, 0] = eta_opt[:, 0] + UCB_KAPPA * beta_sd",
    "            beta_sd = eta_draws[..., 0].std(axis=0)\n"
    "            _uk = UCB_KAPPA if ucb_kappa is None else ucb_kappa\n"
    "            eta_opt[:, 0] = eta_opt[:, 0] + _uk * beta_sd",
)

# R3: parameterised menu (3-tuples) + env override
sub(
    'POLICY_MENU = {\n'
    '    "greedy": ("greedy", 0.0),\n'
    '    "spread": ("spread", 0.0),\n'
    '    "eps-greedy 0.10": ("eps_greedy", 0.10),\n'
    '    "directed 0.10": ("directed", 0.10),\n'
    '    "thompson": ("thompson", 0.0),\n'
    '    "ucb": ("ucb", 0.0),\n'
    '}',
    'POLICY_MENU = {\n'
    '    "greedy": ("greedy", 0.0, 0.0),\n'
    '    "eps-greedy 0.10": ("eps_greedy", 0.10, 0.0),\n'
    '    "eps-greedy 0.20": ("eps_greedy", 0.20, 0.0),\n'
    '    "eps-greedy 0.40": ("eps_greedy", 0.40, 0.0),\n'
    '    "directed 0.10": ("directed", 0.10, 0.0),\n'
    '    "directed 0.20": ("directed", 0.20, 0.0),\n'
    '    "directed 0.40": ("directed", 0.40, 0.0),\n'
    '    "ucb k1.5": ("ucb", 0.0, 1.5),\n'
    '    "ucb k3.0": ("ucb", 0.0, 3.0),\n'
    '}\n'
    '_menu_env = os.environ.get("POLICY_MENU_JSON", "")\n'
    'if _menu_env:\n'
    '    POLICY_MENU = {k: tuple(v) for k, v in json.loads(_menu_env).items()}',
)

# R4: featured-main unpack (kept correct even though we skip featured in sweeps)
sub(
    "    for k, (label, (policy, eps)) in enumerate(POLICY_MENU.items()):\n"
    "        t0 = time.perf_counter()\n"
    "        res[label] = run_loop(policy, eps=eps, seed_base=1_000 * (k + 1))",
    "    for k, (label, (policy, eps, ukappa)) in enumerate(POLICY_MENU.items()):\n"
    "        t0 = time.perf_counter()\n"
    "        res[label] = run_loop(policy, eps=eps, ucb_kappa=ukappa, seed_base=1_000 * (k + 1))",
)

# R5: sweep unpack + ucb_kappa + per-week drift-channel spend trace
sub(
    "    for k, (lbl, (pol, ep)) in enumerate(POLICY_MENU.items()):\n"
    "        r = run_loop(pol, eps=ep, seed_base=1_000 * (k + 1) + 100_000 * s,\n"
    "                     noise_seed=MASTER_SEED + 11 + 1_000 * s,\n"
    "                     act_seed=MASTER_SEED + 23 + 1_000 * s,\n"
    "                     mcmc_tune=SWEEP_TUNE, mcmc_draws=SWEEP_DRAWS)\n"
    "        res[lbl] = {\n"
    '            "cum_regret": r["cum_regret"].tolist(),\n'
    '            "term_gem_spend": float(r["spend"][-1, GEM]),\n'
    '            "term_drift_spend": drift_terminal_spend(r),\n'
    "        }",
    "    for k, (lbl, (pol, ep, uk)) in enumerate(POLICY_MENU.items()):\n"
    "        r = run_loop(pol, eps=ep, ucb_kappa=uk, seed_base=1_000 * (k + 1) + 100_000 * s,\n"
    "                     noise_seed=MASTER_SEED + 11 + 1_000 * s,\n"
    "                     act_seed=MASTER_SEED + 23 + 1_000 * s,\n"
    "                     mcmc_tune=SWEEP_TUNE, mcmc_draws=SWEEP_DRAWS)\n"
    "        res[lbl] = {\n"
    '            "cum_regret": r["cum_regret"].tolist(),\n'
    '            "term_gem_spend": float(r["spend"][-1, GEM]),\n'
    '            "term_drift_spend": drift_terminal_spend(r),\n'
    '            "gem_spend_traj": r["spend"][:, GEM].tolist(),\n'
    "        }",
)

# R6: per-seed progress print references only greedy (custom menus lack "directed 0.10")
sub(
    '        gr = 100 * seed_res["greedy"]["cum_regret"][-1] / ANNUAL_ORACLE_UNITS\n'
    '        di = 100 * seed_res["directed 0.10"]["cum_regret"][-1] / ANNUAL_ORACLE_UNITS\n'
    '        print(f"  rep {s + 1:2d}/{n_seeds} {time.perf_counter() - t0:6.1f}s | "\n'
    '              f"greedy {gr:5.2f}% directed {di:5.2f}%  [saved {_seed_path(s)}]", flush=True)',
    '        gr = 100 * seed_res["greedy"]["cum_regret"][-1] / ANNUAL_ORACLE_UNITS\n'
    '        print(f"  rep {s + 1:2d}/{n_seeds} {time.perf_counter() - t0:6.1f}s | "\n'
    '              f"greedy {gr:5.2f}%  [saved {_seed_path(s)}]", flush=True)',
)

# R7: final ledger print iterates the actual menu
sub(
    '    for lbl in ["greedy", "thompson", "ucb", "directed 0.10", "eps-greedy 0.10", "spread"]:',
    '    for lbl in POLICY_MENU:',
)

# R8: summary carries budget (for weeks-to-capture threshold in the driver)
sub(
    '    out = {"n_seeds": n_have, "regime": "drift", "n_drift": N_DRIFT,',
    '    out = {"n_seeds": n_have, "regime": "drift", "n_drift": N_DRIFT,\n'
    '           "budget": float(BUDGET), "gem_discovered": float(GEM_DISCOVERED),',
)

# R9: tolerant color lookups (custom labels default to a neutral colour)
sub("color=colors[lbl]", 'color=colors.get(lbl, "C8")', n=5)

# R10: sweep-only entrypoint (skip the featured single-seed run when sweeping)
sub(
    'if __name__ == "__main__":\n'
    "    main()\n"
    "    if N_SEEDS > 0:\n"
    "        run_sweep(N_SEEDS)",
    'if __name__ == "__main__":\n'
    "    if N_SEEDS > 0:\n"
    "        run_sweep(N_SEEDS)\n"
    "    else:\n"
    "        main()",
)

with io.open(DST, "w") as f:
    f.write(t)
print(f"wrote {DST} ({len(t)} bytes)")
