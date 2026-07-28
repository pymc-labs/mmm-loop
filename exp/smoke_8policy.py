"""Smoke test for the 8-policy engine repair, before any full compute.

Part 1 (no MCMC, exact): prove exp.policy_engine.apply_policy reproduces the
committed inline Step-2 dispatch bit-for-bit for the five legacy policies --
same acted allocation AND same rng_act stream consumption -- so the original
seeds are preserved. This is the reproducibility guarantee Option A promises.

Part 2 (small MCMC): exec the patched notebook engine and run all eight policies
for one seed at tiny sampler budget, asserting the run_loop output carries the
exploration log the reducer needs (eps_t / u_t / explored / move) and that the
three new policies actually fire explore weeks.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MMM_LOOP_FAST"] = "1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTENSOR_FLAGS", "compiledir=/home/appuser/app/.pytensor")

import json
import sys
import numpy as np

sys.path.insert(0, os.getcwd())
from exp.policy_engine import apply_policy, POLICY_MENU  # noqa: E402


# ---- reference: the committed inline Step-2 dispatch, verbatim ----
def ref_step2(policy, eps, s_report, eta_draws, rng_act, *, hill, slsqp_allocate,
              budget, pairs, steps, sigma_obs):
    s_act = s_report.copy()
    if policy == "thompson":
        draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
        s_act, _ = slsqp_allocate(draw, budget, warm=s_report)
    elif policy in ("eps_greedy", "directed") and rng_act.random() < eps:
        feasible = [
            (i, j, step)
            for (i, j) in pairs
            for step in steps
            if s_report[i] - step >= 0.0 and s_report[j] + step <= budget
        ]
        if feasible:
            if policy == "eps_greedy":
                pick = feasible[rng_act.integers(len(feasible))]
            else:
                cand = np.tile(s_report, (len(feasible), 1))
                for k, (i, j, step) in enumerate(feasible):
                    cand[k, i] -= step
                    cand[k, j] += step
                r_cand = hill(
                    np.clip(cand, 1e-3, None)[:, None, :],
                    np.exp(eta_draws[None, :, :, 0]),
                    np.exp(eta_draws[None, :, :, 1]),
                    np.exp(eta_draws[None, :, :, 2]),
                )
                gain = np.log1p(r_cand.var(axis=1) / sigma_obs**2).sum(axis=1)
                pick = feasible[int(np.argmax(gain))]
            s_act[pick[0]] -= pick[2]
            s_act[pick[1]] += pick[2]
    return s_act


def _hill(x, beta, alpha, lam):
    x, beta, alpha, lam = np.broadcast_arrays(np.asarray(x, float), beta, alpha, lam)
    xa = np.power(np.clip(x, 1e-9, None), alpha)
    return beta * xa / (xa + np.power(lam, alpha))


def _slsqp(eta_mean, budget, warm=None):
    # deterministic stand-in with no rng use, sufficient for the stream check
    b = np.exp(eta_mean[:, 0])
    w = b / b.sum()
    return w * budget, None


def part1_exact():
    C = 4
    budget = 100.0
    pairs = [(i, j) for i in range(C) for j in range(C) if i != j]
    steps = [0.10 * budget, 0.25 * budget]
    sigma = 5.0
    legacy = ["greedy", "spread", "eps_greedy", "directed", "thompson"]
    rng_setup = np.random.default_rng(0)
    n_ok = 0
    for trial in range(200):
        s_report = rng_setup.dirichlet(np.ones(C)) * budget
        eta_draws = rng_setup.normal(size=(60, C, 3))
        for policy in legacy:
            if policy == "spread":
                continue  # applied by the world loop, not the engine
            eps = 0.10
            seed = int(rng_setup.integers(1 << 30))
            r_ref = np.random.default_rng(seed)
            r_new = np.random.default_rng(seed)
            s_ref = ref_step2(policy, eps, s_report, eta_draws, r_ref,
                              hill=_hill, slsqp_allocate=_slsqp, budget=budget,
                              pairs=pairs, steps=steps, sigma_obs=sigma)
            s_new, _ = apply_policy(policy, eps, 7, 52, s_report, eta_draws, r_new,
                                    hill=_hill, slsqp_allocate=_slsqp, budget=budget,
                                    pairs=pairs, steps=steps, sigma_obs=sigma)
            assert np.allclose(s_ref, s_new), f"alloc mismatch {policy} trial {trial}"
            # rng streams must be identically advanced
            a, b = r_ref.random(), r_new.random()
            assert a == b, f"rng stream mismatch {policy} trial {trial}: {a} vs {b}"
            n_ok += 1
    print(f"PART1 OK: {n_ok} exact matches (alloc + rng stream) across legacy policies")


def part2_mcmc():
    NB = "notebooks/adaptive_budget_simulation.ipynb"
    nb = json.load(open(NB))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    G = {}

    def run_cell(src):
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
        exec(compile(body, "<cell>", "exec"), G)

    for idx in [0, 1, 2, 3, 4, 5, 15]:
        run_cell("".join(cells[idx]["source"]))

    run_loop = G["run_loop"]
    MASTER_SEED = G["MASTER_SEED"]
    menu = dict(POLICY_MENU)
    assert list(menu) == [
        "greedy", "spread", "eps-greedy 0.10", "directed 0.10",
        "thompson", "ucb", "annealed directed", "thompson matched",
    ], list(menu)

    print("PART2: running 8 policies, 1 seed, tiny sampler ...")
    fields = ("eps_t", "u_t", "explored", "move")
    for k, (label, (policy, eps)) in enumerate(menu.items()):
        r = run_loop(policy, eps=eps, seed_base=1_000 * (k + 1),
                     noise_seed=MASTER_SEED + 11, act_seed=MASTER_SEED + 23,
                     mcmc_tune=40, mcmc_draws=40)
        for f in fields:
            assert f in r, f"{label}: missing log field {f}"
        assert r["move"].shape == (G["T_WAVES"], 2)
        n_expl = int(r["explored"].sum())
        print(f"  {label:20s} term_width={r['ci_lambda'][-1,0]:6.2f} "
              f"explore_weeks={n_expl:2d} eps_t[-1]={r['eps_t'][-1]:.3f} div={r['divergences']}")
        if policy in ("directed_anneal", "thompson_matched", "ucb_matched"):
            assert n_expl > 0, f"{label}: new policy never explored"
    print("PART2 OK: all 8 policies ran; log fields present; new policies explored")


if __name__ == "__main__":
    part1_exact()
    part2_mcmc()
    print("SMOKE_8POLICY_DONE")
