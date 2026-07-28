"""Summarize the no-drift ('easy regime') sweep into the paper's Table 1 numbers.

Reads the per-seed JSONs written by static_sweep_ucb.py (results_nodrift/) and
static_sweep_annealed.py (results_annealed/) and prints, per policy, the
final-week 94% interval width on the flagship channel's half-saturation point
(lambda_1) as median [IQR] across the 20 seeds, plus the count of seeds where
the policy ends sharper than greedy and its terminal cumulative-regret median.

These are exactly the figures quoted in the white paper's stationary section and
in @tbl-uncert. Run on the Fly session (or anywhere the results_* dirs live):

    python exp/static/summarize_static.py
"""
import glob
import json
import os

import numpy as np

NODRIFT = os.environ.get("NODRIFT_DIR", "/home/appuser/results_nodrift")
ANNEALED = os.environ.get("ANNEALED_DIR", "/home/appuser/results_annealed")


def _load(dirn, policies):
    seeds = sorted(glob.glob(f"{dirn}/seed_*.json"))
    traj = {p: [] for p in policies}  # final-week ci on lambda_1, per seed
    reg = {p: [] for p in policies}  # terminal cumulative regret, per seed
    for f in seeds:
        d = json.load(open(f))
        for p in policies:
            if p in d:
                traj[p].append(d[p]["ci_lambda_ch0"][-1])
                reg[p].append(d[p]["cum_regret"][-1])
    return traj, reg


base_pols = ["greedy", "ucb", "thompson", "eps-greedy 0.10", "directed 0.10", "spread"]
traj, reg = _load(NODRIFT, base_pols)
atraj, areg = _load(ANNEALED, ["annealed"])
traj["annealed"] = atraj["annealed"]
reg["annealed"] = areg["annealed"]

greedy_term = np.array(traj["greedy"])
order = ["greedy", "ucb", "thompson", "eps-greedy 0.10", "annealed", "directed 0.10", "spread"]
print(f"{'policy':20s}  {'final-week width on lambda_1':32s}  {'sharper>greedy':14s}  reg_med")
for p in order:
    if not traj.get(p):
        continue
    t = np.array(traj[p])
    med, lo, hi = np.median(t), np.percentile(t, 25), np.percentile(t, 75)
    sharper = int(np.sum(t < greedy_term)) if p != "greedy" else 0
    print(f"{p:20s}  median={med:5.1f}  IQR=[{lo:5.1f}, {hi:5.1f}]      "
          f"{sharper:2d}/{len(t):<2d}          {np.median(reg[p]):6.1f}")
