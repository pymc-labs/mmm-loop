"""20-seed confirmation sweep over the same 5 drift configs as grid_run.py.

Each config runs drift_regime.py with N_SEEDS=20 (resume-safe per-seed
checkpointing already built into the sim). We then read each config's
sweep_summary.json and assemble one combined table with, per policy:
median regret %, median extra-$ vs greedy, IQR of that extra, win count
(seeds where the policy beats greedy on earnings), and drift-channel
discovery count. This is the multi-seed version of the single-seed grid.
"""
import json
import os
import subprocess
import sys
import time

BASE = "/home/appuser/mmm-loop"
OUT = "/home/appuser/sweep20"
os.makedirs(OUT, exist_ok=True)

# Exact same 5 configs as the single-seed grid, so the 20-seed numbers are
# directly comparable to what already went in the writeup.
CONFIGS = {
    "q13_lo35_both": dict(REFIT_EVERY="13", DRIFT_MODE="both", DRIFT_LO_MULT="0.35", DRIFT_HI_MULT="2.2"),
    "fit1_lo35_both": dict(REFIT_EVERY="52", DRIFT_MODE="both", DRIFT_LO_MULT="0.35", DRIFT_HI_MULT="2.2"),
    "q13_lo05_both": dict(REFIT_EVERY="13", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="2.2"),
    "fit1_lo05_both": dict(REFIT_EVERY="52", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="2.2"),
    "fit1_desat_lam": dict(REFIT_EVERY="52", DRIFT_MODE="lam", DRIFT_LAM_LO="1.0", DRIFT_LAM_HI="3.0"),
}
COMMON = dict(MMM_LOOP_FAST="1", N_SEEDS="20", N_DRIFT="1")
POL = ["greedy", "ucb", "thompson", "directed 0.10", "eps-greedy 0.10", "spread"]

t_all = time.perf_counter()
rows = {}
for name, cfg in CONFIGS.items():
    env = dict(os.environ)
    env.update(COMMON)
    env.update(cfg)
    env["RESULT_DIR"] = f"{OUT}/{name}"
    print(f"\n######## SWEEP {name}: {cfg}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "exp/drift_regime.py"], cwd=BASE, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  FAILED rc={r.returncode}\n{r.stderr[-1500:]}", flush=True)
        continue
    with open(f"{OUT}/{name}/sweep_summary.json") as f:
        s = json.load(f)
    rows[name] = s
    print(f"  done {name} in {(time.perf_counter() - t0) / 60:.1f} min "
          f"(n_seeds={s['n_seeds']})", flush=True)
    # write the combined table after every config so partial results survive
    with open(f"{OUT}/combined_sweep20.json", "w") as f:
        json.dump(rows, f, indent=2)

print("\n\n==== 20-SEED SWEEP: median regret % of oracle (lower=better) ====", flush=True)
print("config".ljust(18) + "".join(p[:10].rjust(12) for p in POL))
for name, s in rows.items():
    agg = s["agg"]
    print(name.ljust(18) + "".join(f"{agg[p]['median_regret_pct']:11.2f}%" for p in POL))

print("\n==== median extra $M vs greedy (positive = beats greedy) ====", flush=True)
print("config".ljust(18) + "".join(p[:10].rjust(12) for p in POL))
for name, s in rows.items():
    agg = s["agg"]
    print(name.ljust(18) + "".join(f"{agg[p]['median_extra_vs_greedy_usd'] / 1e6:+11.2f} " for p in POL))

print("\n==== win count: seeds (of n) where policy beats greedy on earnings ====", flush=True)
print("config".ljust(18) + "".join(p[:10].rjust(12) for p in POL))
for name, s in rows.items():
    agg = s["agg"]
    n = s["n_seeds"]
    print(name.ljust(18) + "".join(f"{agg[p]['n_beats_greedy_earn']:8d}/{n:<3d}" for p in POL))

print("\n==== greedy median terminal spend on drift channel (of 600; low=blind) ====", flush=True)
for name, s in rows.items():
    print(name.ljust(18), f"{s['agg']['greedy']['median_gem_terminal_spend']:6.1f}")

with open(f"{OUT}/combined_sweep20.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"\nsaved -> {OUT}/combined_sweep20.json", flush=True)
print(f"TOTAL {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
