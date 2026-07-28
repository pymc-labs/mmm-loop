"""Compute the matched-cadence UCB policy for one sweep replication `s`,
paired bit-for-bit to the stored 7-policy sweep on branch sweep-checkpoints.

UCB is added as the 8th policy slot (k=7), so its per-seed seeds are
    seed_base = 1000*(7+1) + 100000*s = 8000 + 100000*s
    noise_seed = MASTER_SEED + 11 + 1000*s   (shared with the stored seven)
    act_seed   = MASTER_SEED + 23 + 1000*s   (shared with the stored seven)
which is exactly how cell-26 / sweep_worker.py seeds each policy. The existing
seven policies keep k = 0..6 and reproduce unchanged; UCB only adds a new branch
in run_loop, so nothing about the stored runs moves.

Usage:
    python ucb_worker.py <seed_index> [smoke]
    - normal: writes /tmp/results/ucb/seed_<s>.pkl   ({"ucb matched": run_result})
    - smoke:  also recomputes greedy (k=0) for this seed and diffs it against the
              stored seed_<s>.pkl["greedy"] to prove the env reproduces the sweep.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "0"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import sys
import json
import time
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")

s = int(sys.argv[1])
SMOKE = len(sys.argv) > 2 and sys.argv[2] == "smoke"

UCB_K = 9          # fresh slot after the 9 stored policies (no seed_base collision)
UCB_KAPPA = 1.5    # optimism weight on posterior sd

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
assert src16.count(anchor) == 1, "directed_anneal anchor not unique"
src16 = src16.replace(anchor, UCB_BRANCH + anchor, 1)

p_gate = '        if policy in ("eps_greedy", "directed", "thompson_matched"):'
assert src16.count(p_gate) == 1, "propensity gate anchor not unique"
src16 = src16.replace(
    p_gate,
    '        if policy in ("eps_greedy", "directed", "thompson_matched", "ucb_matched"):',
    1,
)

p_val = '        elif policy in ("directed", "thompson_matched", "directed_anneal"):'
assert src16.count(p_val) == 1, "propensity value anchor not unique"
src16 = src16.replace(
    p_val,
    '        elif policy in ("directed", "thompson_matched", "directed_anneal", "ucb_matched"):',
    1,
)

G: dict = {}


def run_cell(src: str) -> None:
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    exec(compile(body, "<cell>", "exec"), G)


# same setup cells as sweep_worker.py, but cell 16 is the UCB-patched source
for idx in [0, 1, 2, 3, 4, 5]:
    run_cell("".join(cells[idx]["source"]))
G["UCB_KAPPA"] = UCB_KAPPA
run_cell(src16)

# keep the policy_menu dict from cell 17 (before `res = {}`)
src17 = "".join(cells[17]["source"]).split("res = {}")[0]
run_cell(src17)

run_loop = G["run_loop"]
MASTER_SEED = G["MASTER_SEED"]

SWEEP_TUNE = 200
SWEEP_DRAWS = 200


def run_k(policy, k):
    return run_loop(
        policy,
        eps=0.10 if policy in ("ucb_matched", "thompson_matched", "eps_greedy", "directed") else 0.0,
        seed_base=1_000 * (k + 1) + 100_000 * s,
        noise_seed=MASTER_SEED + 11 + 1_000 * s,
        act_seed=MASTER_SEED + 23 + 1_000 * s,
        mcmc_tune=SWEEP_TUNE,
        mcmc_draws=SWEEP_DRAWS,
    )


t0 = time.perf_counter()
ucb_res = run_k("ucb_matched", UCB_K)
print(f"seed {s:2d} | ucb matched done | {time.perf_counter() - t0:6.1f}s | "
      f"div={ucb_res['divergences']} | final ci_lambda[0]={ucb_res['ci_lambda'][-1,0]:.2f} | "
      f"cum_regret={ucb_res['cum_regret'][-1]:.2f}", flush=True)

if SMOKE:
    tp = time.perf_counter()
    greedy_res = run_k("greedy", 0)
    stored = pickle.load(open(f"/tmp/results/seeds/seed_{s}.pkl", "rb"))
    sg = stored["greedy"]
    for key in ("ci_lambda", "cum_regret", "spend"):
        a, b = np.asarray(greedy_res[key]), np.asarray(sg[key])
        md = float(np.max(np.abs(a - b)))
        print(f"SMOKE greedy[{key}] max|diff| vs stored = {md:.3e}", flush=True)
    print(f"SMOKE greedy recompute {time.perf_counter()-tp:.1f}s "
          f"(stored final ci_lambda[0]={sg['ci_lambda'][-1,0]:.2f})", flush=True)

os.makedirs("/tmp/results/ucb", exist_ok=True)
tmp = f"/tmp/results/ucb/seed_{s}.pkl.tmp"
final = f"/tmp/results/ucb/seed_{s}.pkl"
with open(tmp, "wb") as f:
    pickle.dump({"ucb matched": ucb_res}, f)
os.replace(tmp, final)
print(f"UCB SEED {s} COMPLETE | {(time.perf_counter() - t0) / 60:.1f} min | -> {final}",
      flush=True)
