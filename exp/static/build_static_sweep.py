"""Assemble the no-drift ('easy regime') sweep engine from the notebook and
inject the UCB policy (appended LAST so the existing five policies keep their
menu index k and thus reproduce their published seed-deterministic numbers)."""
import json

NB = "/home/appuser/mmm-loop/notebooks/adaptive_budget_simulation.ipynb"
nb = json.load(open(NB))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
def _nomagic(src):
    return "\n".join(l for l in src.splitlines()
                     if not l.lstrip().startswith(("%", "!", "get_ipython")))
code = [_nomagic(x) for x in code]

# engine = every code cell up to (not incl.) the featured-run cell that first
# defines `policy_menu = {` -- that gives world, model, allocator, refit,
# run_loop, and nothing that runs a sweep/figure.
eng = []
for src in code:
    if "policy_menu = {" in src:
        break
    eng.append(src)
engine = "\n\n".join(eng)

# --- inject the UCB branch into run_loop (identical semantics to drift_regime.py) ---
target = '        elif policy in ("eps_greedy", "directed") and rng_act.random() < eps:'
assert engine.count(target) == 1, f"target count={engine.count(target)}"
ucb_branch = (
    '        elif policy == "ucb":\n'
    "            eta_opt = eta_draws.mean(axis=0).copy()\n"
    "            beta_sd = eta_draws[..., 0].std(axis=0)\n"
    "            eta_opt[:, 0] = eta_opt[:, 0] + UCB_KAPPA * beta_sd\n"
    "            s_act, _ = slsqp_allocate(eta_opt, BUDGET, warm=s_report)\n"
)
engine = engine.replace(target, ucb_branch + target)
engine = "UCB_KAPPA = 1.5\n\n" + engine

driver = r'''
# ============================ no-drift UCB sweep ============================
import os, json, time
RESULT_DIR = os.environ.get("RESULT_DIR", "/home/appuser/results_nodrift")
os.makedirs(RESULT_DIR, exist_ok=True)
N_SEEDS = int(os.environ.get("N_SEEDS", "20"))
SWEEP_TUNE = SWEEP_DRAWS = 200          # matches the published no-drift sweep
S0 = int(os.environ.get("SEED_START", "0"))
S1 = int(os.environ.get("SEED_STOP", str(N_SEEDS)))
# order MUST match the original menu (k index feeds seed_base); ucb appended last
menu = {
    "greedy": ("greedy", 0.0),
    "spread": ("spread", 0.0),
    "eps-greedy 0.10": ("eps_greedy", 0.10),
    "directed 0.10": ("directed", 0.10),
    "thompson": ("thompson", 0.0),
    "ucb": ("ucb", 0.0),
}
print(f"[sweep] seeds {S0}..{S1-1}  policies={list(menu)}  settings=200/200x{LOOP_CHAINS}", flush=True)
for s in range(S0, S1):
    path = f"{RESULT_DIR}/seed_{s}.json"
    if os.path.exists(path):
        print(f"[sweep] seed {s} already done, skipping", flush=True); continue
    t0 = time.perf_counter(); rec = {}
    for k, (label, (policy, eps)) in enumerate(menu.items()):
        out = run_loop(
            policy, eps=eps,
            seed_base=1_000 * (k + 1) + 100_000 * s,
            noise_seed=MASTER_SEED + 11 + 1_000 * s,
            act_seed=MASTER_SEED + 23 + 1_000 * s,
            mcmc_tune=SWEEP_TUNE, mcmc_draws=SWEEP_DRAWS,
        )
        rec[label] = {
            "ci_lambda_ch0": [float(x) for x in out["ci_lambda"][:, 0]],
            "ci_lambda_term": [float(x) for x in out["ci_lambda"][-1, :]],
            "cum_regret": [float(x) for x in out["cum_regret"]],
            "revenue": [float(x) for x in out["revenue"]],
            "decision_ok": [bool(x) for x in out["decision_ok"]],
            "divergences": int(out["divergences"]),
        }
    json.dump(rec, open(path, "w"))
    print(f"[sweep] seed {s} done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
print("[sweep] ALL DONE", flush=True)
open(f"{RESULT_DIR}/DONE", "w").write("ok")
'''

open("/home/appuser/static_sweep_ucb.py", "w").write(engine + "\n" + driver)
print("wrote /home/appuser/static_sweep_ucb.py")
print("engine chars:", len(engine), "| ucb injected:", "policy == \"ucb\"" in engine)
