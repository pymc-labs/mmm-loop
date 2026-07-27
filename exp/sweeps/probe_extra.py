"""Cheap config probe: import drift_regime with env set, print the true-curve
diagnostics for the new configs WITHOUT running the MCMC loop. Confirms greedy's
starved channel and the change-point shape before we spend 20-seed compute."""
import importlib
import os
import sys

os.environ["MMM_LOOP_FAST"] = "1"
os.environ["N_SEEDS"] = "0"  # featured-only import; __main__ loop is guarded

cfg = dict(a.split("=", 1) for a in sys.argv[1:])
os.environ.update(cfg)

sys.path.insert(0, "/home/appuser/mmm-loop")
os.chdir("/home/appuser/mmm-loop")
dr = importlib.import_module("exp.drift_regime")

print("\n==== PROBE", cfg.get("TAG", "?"), "====")
print("channels:", dr.CHANNELS)
print("drift channels:", [dr.CHANNELS[c] for c in dr.DRIFT_CHANNELS])
print("budget:", dr.BUDGET, "T_WAVES:", dr.T_WAVES)
for c in dr.DRIFT_CHANNELS:
    b0, bT = dr.beta_at(0)[c], dr.beta_at(dr.T_WAVES - 1)[c]
    l0, lT = dr.lam_at(0)[c], dr.lam_at(dr.T_WAVES - 1)[c]
    print(f"  {dr.CHANNELS[c]}: beta {b0:.1f}->{bT:.1f}  lam {l0:.1f}->{lT:.1f}")
# full base-beta vector so we can see the drift channel's rank among all channels
print("base beta (all channels):", [f"{b:.0f}" for b in dr._BASE_BETA])
c0 = dr.DRIFT_CHANNELS[0]
print("drift_frac around center:",
      {t: round(float(dr.drift_frac(t)), 3)
       for t in (0, int(dr.DRIFT_CENTER) - 2, int(dr.DRIFT_CENTER),
                 int(dr.DRIFT_CENTER) + 2, dr.T_WAVES - 1)})
print(f"beta[{dr.CHANNELS[c0]}] trajectory:",
      {t: round(float(dr.beta_at(t)[c0]), 1)
       for t in (0, int(dr.DRIFT_CENTER) - 2, int(dr.DRIFT_CENTER),
                 int(dr.DRIFT_CENTER) + 2, dr.T_WAVES - 1)})
