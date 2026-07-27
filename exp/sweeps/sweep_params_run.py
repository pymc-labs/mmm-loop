"""Policy-parameter sweep (Rocco): does more aggressive exploration capture the
change faster, and at what cost? Honest version = a detection-speed vs
total-regret tradeoff curve, not a hunt for the winning eps.

Grid (one menu, so greedy -- the vs-greedy reference -- is computed once):
  eps-greedy at eps 0.10 / 0.20 / 0.40   (blunt random exploration)
  directed   at rate 0.10 / 0.20 / 0.40  (info-gain-aimed exploration)
  ucb        at kappa 1.5 / 3.0          (optimism width)
  greedy                                  (reference)

Two configs, on purpose, so the tradeoff is reported where it helps AND where it taxes:
  cp_weekly_lo05 : weekly-refit change-point (greedy blind, loop live) -> where
                   faster capture can pay.
  q13_lo05_both  : the smooth-drift regime where exploration already wins on a
                   knife-edge; a long-ish stationary run where more probing
                   mostly bleeds -> the tax side of the curve.

Metrics per policy per config: median regret %, median extra $ vs greedy (+IQR),
win count vs greedy, and weeks-to-capture (first week drift-channel spend crosses
the gem-discovered threshold; censored at horizon). Resume-safe per-seed cache.
"""
import json
import os
import subprocess
import sys
import time

BASE = "/home/appuser/mmm-loop"
SIM = "exp/drift_regime_param.py"
OUT = "/home/appuser/sweep_params"
os.makedirs(OUT, exist_ok=True)

MENU = {
    "greedy": ["greedy", 0.0, 0.0],
    "eps-greedy 0.10": ["eps_greedy", 0.10, 0.0],
    "eps-greedy 0.20": ["eps_greedy", 0.20, 0.0],
    "eps-greedy 0.40": ["eps_greedy", 0.40, 0.0],
    "directed 0.10": ["directed", 0.10, 0.0],
    "directed 0.20": ["directed", 0.20, 0.0],
    "directed 0.40": ["directed", 0.40, 0.0],
    "ucb k1.5": ["ucb", 0.0, 1.5],
    "ucb k3.0": ["ucb", 0.0, 3.0],
}
LABELS = list(MENU)

CONFIGS = {
    "cp_weekly_lo05": dict(
        REFIT_EVERY="1", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="3.0",
        DRIFT_LAM_LO="1.0", DRIFT_LAM_HI="3.0", DRIFT_CENTER="18", DRIFT_WIDTH="0.6"),
    "q13_lo05_both": dict(
        REFIT_EVERY="13", DRIFT_MODE="both", DRIFT_LO_MULT="0.05", DRIFT_HI_MULT="2.2"),
}
COMMON = dict(MMM_LOOP_FAST="1", N_SEEDS="20", N_DRIFT="1",
              POLICY_MENU_JSON=json.dumps(MENU))


def weeks_to_capture(result_dir, budget, gem_discovered):
    """Median first-week drift-channel spend crosses the gem-discovered threshold,
    per policy. Censored at horizon (never captured -> horizon length)."""
    seed_dir = f"{result_dir}/seeds"
    per = {lbl: [] for lbl in LABELS}
    for fn in sorted(os.listdir(seed_dir)):
        if not fn.startswith("seed_"):
            continue
        with open(f"{seed_dir}/{fn}") as f:
            sr = json.load(f)
        for lbl in LABELS:
            traj = sr[lbl].get("gem_spend_traj")
            if traj is None:
                continue
            hit = [t for t, v in enumerate(traj) if v > gem_discovered]
            per[lbl].append(hit[0] if hit else len(traj))
    import statistics
    return {lbl: (statistics.median(v) if v else float("nan")) for lbl, v in per.items()}


t_all = time.perf_counter()
rows = {}
for name, cfg in CONFIGS.items():
    env = dict(os.environ)
    env.update(COMMON)
    env.update(cfg)
    rdir = f"{OUT}/{name}"
    env["RESULT_DIR"] = rdir
    print(f"\n######## PARAM SWEEP {name}: {cfg}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, SIM], cwd=BASE, env=env,
                       capture_output=True, text=True)
    summ_path = f"{rdir}/sweep_summary.json"
    if not os.path.exists(summ_path):
        print(f"  FAILED {name} rc={r.returncode} (no summary)\n{r.stderr[-2500:]}", flush=True)
        continue
    if r.returncode != 0:
        print(f"  note {name}: rc={r.returncode} but summary present (post-save step);"
              f" tail:\n{r.stderr[-600:]}", flush=True)
    with open(summ_path) as f:
        s = json.load(f)
    s["weeks_to_capture"] = weeks_to_capture(rdir, s.get("budget"), s.get("gem_discovered"))
    rows[name] = s
    print(f"  done {name} in {(time.perf_counter() - t0) / 60:.1f} min (n_seeds={s['n_seeds']})",
          flush=True)
    with open(f"{OUT}/combined_params.json", "w") as f:
        json.dump(rows, f, indent=2)


def col(lbls):
    return "".join(l[:11].rjust(13) for l in lbls)


print("\n\n==== PARAM SWEEP: median regret % of oracle (lower=better) ====", flush=True)
print("config".ljust(16) + col(LABELS))
for name, s in rows.items():
    a = s["agg"]
    print(name.ljust(16) + "".join(f"{a[l]['median_regret_pct']:12.2f}%" for l in LABELS))

print("\n==== median extra $M vs greedy (positive = beats greedy) ====", flush=True)
print("config".ljust(16) + col(LABELS))
for name, s in rows.items():
    a = s["agg"]
    print(name.ljust(16) + "".join(f"{a[l]['median_extra_vs_greedy_usd'] / 1e6:+12.2f} " for l in LABELS))

print("\n==== win count: seeds (of n) beating greedy on earnings ====", flush=True)
print("config".ljust(16) + col(LABELS))
for name, s in rows.items():
    a = s["agg"]
    n = s["n_seeds"]
    print(name.ljust(16) + "".join(f"{a[l]['n_beats_greedy_earn']:9d}/{n:<3d}" for l in LABELS))

print("\n==== weeks-to-capture (median first week drift channel is funded; lower=faster) ====", flush=True)
print("config".ljust(16) + col(LABELS))
for name, s in rows.items():
    w = s["weeks_to_capture"]
    print(name.ljust(16) + "".join(f"{w[l]:12.1f} " for l in LABELS))

with open(f"{OUT}/combined_params.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"\nsaved -> {OUT}/combined_params.json", flush=True)
print(f"TOTAL {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
