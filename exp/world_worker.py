"""Unified per-seed sweep worker for all three worlds (Option A).

Runs the full canonical 8-policy roster for one replication `s` in one world and
persists {label: run_result} to /tmp/results/<world>/seed_<s>.pkl -- the same
artifact shape the stationary reducer already consumes -- so a single reducer
can regenerate every figure/number across stationary, gem, and shock from
committed code at one consistent scale.

    world = stationary  -> the notebook engine (exec cells 0..5, 15)
    world = gem         -> exp.harder_regime (hidden-gem / trapped-greedy)
    world = shock       -> exp.shock_regime  (mid-year gem surge)

Seeds match the committed sweep exactly and are shared across policies within a
replication so any difference is the policy, not the RNG:
    seed_base  = 1000*(k+1) + 100000*s      (k = policy index in POLICY_MENU)
    noise_seed = MASTER_SEED + 11 + 1000*s
    act_seed   = MASTER_SEED + 23 + 1000*s

Usage:  python exp/world_worker.py <world> <seed_index>
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "0"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTENSOR_FLAGS", "compiledir=/home/appuser/app/.pytensor")

import sys
import json
import time
import pickle
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

SWEEP_TUNE = 200
SWEEP_DRAWS = 200


def load_stationary():
    from exp.policy_engine import POLICY_MENU
    nb = json.load(open("notebooks/adaptive_budget_simulation.ipynb"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    G = {}

    def run_cell(src):
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
        exec(compile(body, "<cell>", "exec"), G)

    for idx in [0, 1, 2, 3, 4, 5, 15]:
        run_cell("".join(cells[idx]["source"]))
    return G["run_loop"], dict(POLICY_MENU), G["MASTER_SEED"]


def load_regime(module_name):
    import importlib
    W = importlib.import_module(module_name)
    return W.run_loop, dict(W.POLICY_MENU), W.MASTER_SEED


LOADERS = {
    "stationary": lambda: load_stationary(),
    "gem": lambda: load_regime("exp.harder_regime"),
    "shock": lambda: load_regime("exp.shock_regime"),
}

if __name__ == "__main__":
    world = sys.argv[1]
    s = int(sys.argv[2])
    assert world in LOADERS, f"unknown world {world!r}"

    run_loop, policy_menu, master_seed = LOADERS[world]()
    assert list(policy_menu) == [
        "greedy", "spread", "eps-greedy 0.10", "directed 0.10",
        "thompson", "ucb", "annealed directed", "thompson matched",
    ], list(policy_menu)

    out = {}
    t0 = time.perf_counter()
    for k, (label, (policy, eps)) in enumerate(policy_menu.items()):
        tp = time.perf_counter()
        out[label] = run_loop(
            policy, eps=eps,
            seed_base=1_000 * (k + 1) + 100_000 * s,
            noise_seed=master_seed + 11 + 1_000 * s,
            act_seed=master_seed + 23 + 1_000 * s,
            mcmc_tune=SWEEP_TUNE, mcmc_draws=SWEEP_DRAWS,
        )
        print(f"{world} seed {s:2d} | {label:20s} done | {time.perf_counter()-tp:6.1f}s | "
              f"div={out[label]['divergences']} | term_w={out[label]['ci_lambda'][-1,0]:.2f}",
              flush=True)

    result_dir = pathlib.Path(f"/tmp/results/{world}")
    result_dir.mkdir(parents=True, exist_ok=True)
    tmp = result_dir / f"seed_{s}.pkl.tmp"
    final = result_dir / f"seed_{s}.pkl"
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, final)
    print(f"{world.upper()} SEED {s} COMPLETE | {(time.perf_counter()-t0)/60:.1f} min | -> {final}",
          flush=True)
