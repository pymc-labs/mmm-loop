"""Extra 20-seed sweep: the two directions drawn from the bandits-on-MMM papers,
to test whether exploration gains an advantage where the smooth-drift grid hid it.

  cp_weekly_lo05 : CHANGE-POINT (Gangopadhyay et al.). A genuinely weak-early
                   channel (0.05x floor, greedy abandons it) jumps abruptly at
                   wk18 (drift_frac 0.03->0.97 over ~4 wks) to become the
                   strongest channel, with de-saturation headroom. WEEKLY refit
                   keeps the learning loop live for everyone -> the clean test of
                   "greedy blind by its own allocation while the loop stays live".
  cp_q13_lo05    : same change-point under QUARTERLY refit (realistic cadence).
  many12_q13_lo05: 12 channels (Ge et al. many-arm regime). 6 extra under-funded
                   emerging channels; a weak tail channel (ch9) drifts up under
                   the standard smooth "both" ramp + quarterly refit. Directly
                   comparable to q13_lo05_both, changing only the channel count.

Same aggregation and table as sweep20_run.py; resume-safe per-seed checkpointing.
"""
import json
import os
import subprocess
import sys
import time

BASE = "/home/appuser/mmm-loop"
OUT = "/home/appuser/sweep_extra"
os.makedirs(OUT, exist_ok=True)

CONFIGS = {
    "cp_weekly_lo05": dict(
        REFIT_EVERY="1", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="3.0",
        DRIFT_LAM_LO="1.0", DRIFT_LAM_HI="3.0", DRIFT_CENTER="18", DRIFT_WIDTH="0.6"),
    "cp_q13_lo05": dict(
        REFIT_EVERY="13", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="3.0",
        DRIFT_LAM_LO="1.0", DRIFT_LAM_HI="3.0", DRIFT_CENTER="18", DRIFT_WIDTH="0.6"),
    "many12_q13_lo05": dict(
        N_CHANNELS="12", DRIFT_CH_IDX="8", REFIT_EVERY="13", DRIFT_MODE="both",
        DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="2.2", DRIFT_LAM_LO="1.0", DRIFT_LAM_HI="2.2",
        DRIFT_CENTER="26", DRIFT_WIDTH="8"),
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
        print(f"  FAILED rc={r.returncode}\n{r.stderr[-2000:]}", flush=True)
        continue
    with open(f"{OUT}/{name}/sweep_summary.json") as f:
        s = json.load(f)
    rows[name] = s
    print(f"  done {name} in {(time.perf_counter() - t0) / 60:.1f} min "
          f"(n_seeds={s['n_seeds']})", flush=True)
    with open(f"{OUT}/combined_sweep_extra.json", "w") as f:
        json.dump(rows, f, indent=2)

print("\n\n==== EXTRA SWEEP: median regret % of oracle (lower=better) ====", flush=True)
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

with open(f"{OUT}/combined_sweep_extra.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"\nsaved -> {OUT}/combined_sweep_extra.json", flush=True)
print(f"TOTAL {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
