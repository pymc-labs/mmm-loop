"""Fast grid over the two levers that (should) create greedy blindness under
Juan's drift: refit cadence (quarterly vs fit-once) and early strength of the
drifting channel (moderate 0.35x vs genuine weak-early 0.05x gem). Plus a
saturation-only de-saturation case (beta fixed, kappa ramps up so headroom
opens above greedy's operating point). All six policies, FAST featured runs."""
import json
import os
import subprocess
import sys

BASE = "/home/appuser/mmm-loop"
OUT = "/home/appuser/grid"
os.makedirs(OUT, exist_ok=True)

CONFIGS = {
    # cadence x early-strength, both beta+kappa drift
    "q13_lo35_both": dict(REFIT_EVERY="13", DRIFT_MODE="both", DRIFT_LO_MULT="0.35", DRIFT_HI_MULT="2.2"),
    "fit1_lo35_both": dict(REFIT_EVERY="52", DRIFT_MODE="both", DRIFT_LO_MULT="0.35", DRIFT_HI_MULT="2.2"),
    "q13_lo05_both": dict(REFIT_EVERY="13", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="2.2"),
    "fit1_lo05_both": dict(REFIT_EVERY="52", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="2.2"),
    # saturation-only: strong-beta channel de-saturates (kappa 1x -> 3x), fit-once
    "fit1_desat_lam": dict(REFIT_EVERY="52", DRIFT_MODE="lam", DRIFT_LAM_LO="1.0", DRIFT_LAM_HI="3.0"),
}
COMMON = dict(MMM_LOOP_FAST="1", N_SEEDS="0", N_DRIFT="1")

rows = {}
for name, cfg in CONFIGS.items():
    env = dict(os.environ)
    env.update(COMMON)
    env.update(cfg)
    env["RESULT_DIR"] = f"{OUT}/{name}"
    print(f"### running {name}: {cfg}", flush=True)
    r = subprocess.run([sys.executable, "exp/drift_regime.py"], cwd=BASE, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  FAILED rc={r.returncode}\n{r.stderr[-1000:]}", flush=True)
        continue
    with open(f"{OUT}/{name}/summary.json") as f:
        rows[name] = json.load(f)["ledger"]

POL = ["greedy", "ucb", "thompson", "directed 0.10", "eps-greedy 0.10", "spread"]

print("\n==== GRID: regret % of oracle (lower is better) ====", flush=True)
print("config".ljust(18) + "".join(p[:10].rjust(11) for p in POL))
for name, led in rows.items():
    print(name.ljust(18) + "".join(f"{led[p]['regret_pct_of_oracle']:10.2f}%" for p in POL))

print("\n==== extra $M vs greedy (positive = beats greedy) ====", flush=True)
print("config".ljust(18) + "".join(p[:10].rjust(11) for p in POL))
for name, led in rows.items():
    print(name.ljust(18) + "".join(f"{led[p]['extra_vs_greedy_usd'] / 1e6:+10.2f} " for p in POL))

print("\n==== greedy terminal spend on the drift channel (of 600 budget) ====", flush=True)
for name, led in rows.items():
    print(name.ljust(18), f"{led['greedy']['drift_terminal_spend']:6.1f}   "
          f"(blind if low: greedy never funded the riser)")

with open(f"{OUT}/grid_table.json", "w") as f:
    json.dump(rows, f, indent=2)
print("\nsaved -> /home/appuser/grid/grid_table.json", flush=True)
