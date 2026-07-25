"""Per-seed sweep worker: reproduces one replication `s` of the notebook's
adaptive-budget sweep (cell 26) EXACTLY, then pickles {label: run_result}.

Every seed is deterministic in (k, s) via the same seed_base / noise_seed /
act_seed formulas as cell 26, so running 20 of these in parallel is bit-for-bit
identical to the serial `for s in range(20)` loop, just 4x faster.

Usage:  python sweep_worker.py <seed_index>
Writes: /tmp/results/seeds/seed_<s>.pkl
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "0"  # full 4-chain, 200/200 sweep sampler budget
# Keep BLAS single-threaded so the only cross-worker parallelism is nutpie's
# chains; prevents numpy from spawning 16 threads per worker under -P 4.
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import sys
import json
import time
import pickle

import matplotlib
matplotlib.use("Agg")

s = int(sys.argv[1])

NB = "notebooks/adaptive_budget_simulation.ipynb"
nb = json.load(open(NB))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

G: dict = {}


def run_cell(src: str) -> None:
    # strip IPython line magics (%config ...) that plain python cannot exec
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    exec(compile(body, "<cell>", "exec"), G)


# Setup: imports (0), constants (1), world + helpers (2), prior (3), oracle +
# slsqp (4), calibration asserts (5), loop engine + compiled_refit + run_loop
# (16). Cells 8-15 (BAU data + MMM fit + BudgetOptimizer) are NOT needed by
# run_loop and are skipped. The featured `res` loop in cell 17 is stripped;
# only its policy_menu dict is kept.
for idx in [0, 1, 2, 3, 4, 5, 16]:
    run_cell("".join(cells[idx]["source"]))

src17 = "".join(cells[17]["source"]).split("res = {}")[0]
run_cell(src17)

run_loop = G["run_loop"]
policy_menu = G["policy_menu"]
MASTER_SEED = G["MASTER_SEED"]
T_WAVES = G["T_WAVES"]

SWEEP_TUNE = 200
SWEEP_DRAWS = 200

out = {}
t0 = time.perf_counter()
for k, (label, (policy, eps)) in enumerate(policy_menu.items()):
    tp = time.perf_counter()
    out[label] = run_loop(
        policy,
        eps=eps,
        seed_base=1_000 * (k + 1) + 100_000 * s,
        noise_seed=MASTER_SEED + 11 + 1_000 * s,
        act_seed=MASTER_SEED + 23 + 1_000 * s,
        mcmc_tune=SWEEP_TUNE,
        mcmc_draws=SWEEP_DRAWS,
    )
    print(
        f"seed {s:2d} | {label:20s} done | "
        f"{time.perf_counter() - tp:6.1f}s | div={out[label]['divergences']}",
        flush=True,
    )

os.makedirs("/tmp/results/seeds", exist_ok=True)
tmp = f"/tmp/results/seeds/seed_{s}.pkl.tmp"
final = f"/tmp/results/seeds/seed_{s}.pkl"
with open(tmp, "wb") as f:
    pickle.dump(out, f)
os.replace(tmp, final)  # atomic: a seed_*.pkl only appears when complete
print(f"SEED {s} COMPLETE | {(time.perf_counter() - t0) / 60:.1f} min | -> {final}",
      flush=True)
