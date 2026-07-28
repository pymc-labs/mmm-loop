"""Full-roster sweep worker: the 7 paper policies + matched-cadence UCB, one
replication `s`, all at the committed pixi.lock env (pytensor 3.0.7 / arviz
1.2.0 / nutpie 0.16.11). This makes every stationary number in the paper
reproducible from the committed lock at a single consistent scale.

Seeds match cell-26 / sweep_worker.py exactly:
    seed_base  = 1000*(k+1) + 100000*s     (k = policy index in the menu)
    noise_seed = MASTER_SEED + 11 + 1000*s (shared across policies within a seed)
    act_seed   = MASTER_SEED + 23 + 1000*s (shared across policies within a seed)
UCB is appended as the 8th menu entry (k=7), so within a seed every policy is
paired on the same world + noise + action RNG stream.

Usage:  python full_worker.py <seed_index>
Writes: /tmp/results/full/seed_<s>.pkl   ({label: run_result} for all 8 policies)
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
import numpy as np
import matplotlib
matplotlib.use("Agg")

s = int(sys.argv[1])
UCB_KAPPA = 1.5

NB = "notebooks/adaptive_budget_simulation.ipynb"
nb = json.load(open(NB))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

# --- inject the matched-cadence UCB branch into the run_loop cell (index 16) ---
src16 = "".join(cells[16]["source"])
UCB_BRANCH = '''        elif policy == "ucb_matched" and rng_act.random() < eps:
            # Matched-cadence UCB: the same gate and the same transfer menu as
            # the explorers above; only the aim differs. Each candidate transfer
            # is scored by its optimistic total revenue, the sum over channels of
            # (posterior-mean response + UCB_KAPPA * posterior-sd response). A
            # transfer is attractive when it either raises expected revenue or
            # sits where the posterior is wide (uncertain -> worth probing);
            # "optimism in the face of uncertainty". The menu construction is
            # duplicated from the branch above so the existing branches stay
            # byte-identical and the original runs reproduce exactly.
            feasible = [
                (i, j, step)
                for (i, j) in pairs
                for step in steps
                if s_report[i] - step >= 0.0 and s_report[j] + step <= BUDGET
            ]
            n_feas = len(feasible)
            if feasible:
                cand = np.tile(s_report, (len(feasible), 1))
                for k, (i, j, step) in enumerate(feasible):
                    cand[k, i] -= step
                    cand[k, j] += step
                r_cand = hill(
                    np.clip(cand, 1e-3, None)[:, None, :],
                    np.exp(eta_draws[None, :, :, 0]),
                    np.exp(eta_draws[None, :, :, 1]),
                    np.exp(eta_draws[None, :, :, 2]),
                )  # (candidates, draws, channels)
                score = (
                    r_cand.mean(axis=1) + UCB_KAPPA * r_cand.std(axis=1)
                ).sum(axis=1)  # optimistic total revenue per candidate
                pick = feasible[int(np.argmax(score))]
                s_act[pick[0]] -= pick[2]
                s_act[pick[1]] += pick[2]
                explored, move = True, pick
'''
anchor = '        elif policy == "directed_anneal":'
assert src16.count(anchor) == 1
src16 = src16.replace(anchor, UCB_BRANCH + anchor, 1)
p_gate = '        if policy in ("eps_greedy", "directed", "thompson_matched"):'
assert src16.count(p_gate) == 1
src16 = src16.replace(p_gate,
    '        if policy in ("eps_greedy", "directed", "thompson_matched", "ucb_matched"):', 1)
p_val = '        elif policy in ("directed", "thompson_matched", "directed_anneal"):'
assert src16.count(p_val) == 1
src16 = src16.replace(p_val,
    '        elif policy in ("directed", "thompson_matched", "directed_anneal", "ucb_matched"):', 1)

G: dict = {}


def run_cell(src: str) -> None:
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    exec(compile(body, "<cell>", "exec"), G)


for idx in [0, 1, 2, 3, 4, 5]:
    run_cell("".join(cells[idx]["source"]))
G["UCB_KAPPA"] = UCB_KAPPA
run_cell(src16)

# policy_menu from cell 17 (before `res = {}`), then append matched UCB last
src17 = "".join(cells[17]["source"]).split("res = {}")[0]
run_cell(src17)
G["policy_menu"]["ucb matched"] = ("ucb_matched", 0.10)

run_loop = G["run_loop"]
policy_menu = G["policy_menu"]
MASTER_SEED = G["MASTER_SEED"]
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
    print(f"seed {s:2d} | {label:20s} done | {time.perf_counter()-tp:6.1f}s | "
          f"div={out[label]['divergences']} | ci_lambda[-1,0]={out[label]['ci_lambda'][-1,0]:.2f}",
          flush=True)

os.makedirs("/tmp/results/full", exist_ok=True)
tmp = f"/tmp/results/full/seed_{s}.pkl.tmp"
final = f"/tmp/results/full/seed_{s}.pkl"
with open(tmp, "wb") as f:
    pickle.dump(out, f)
os.replace(tmp, final)
print(f"FULL SEED {s} COMPLETE | {(time.perf_counter()-t0)/60:.1f} min | -> {final}", flush=True)
