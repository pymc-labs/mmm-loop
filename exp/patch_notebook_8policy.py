"""Repair the committed notebook to the full 8-policy roster (Option A).

The committed notebook shipped a reduced 5-policy run_loop with no exploration
logging, while the sweep workers and paper reducer were written against a fuller
engine that never got committed. This script makes the notebook the single
source of truth again by routing the Step-2 policy decision through
exp.policy_engine.apply_policy (all eight policies, byte-identical everywhere)
and logging the per-wave exploration record (eps_t / explored / move / u_t) that
the reducer consumes.

Idempotent-ish: it asserts each anchor appears exactly once, so re-running on an
already-patched notebook fails loudly instead of double-patching.
"""
import json
import pathlib

NB = pathlib.Path("notebooks/adaptive_budget_simulation.ipynb")
nb = json.loads(NB.read_text())
code_idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]

# ---------- cell 15: run_loop ----------
c15 = nb["cells"][code_idx[15]]
src = "".join(c15["source"])

# (a) make the shared policy engine importable and pull in the anneal constants.
import_anchor = "T_WAVES = 52\n"
assert src.count(import_anchor) == 1, "T_WAVES anchor"
IMPORT_BLOCK = (
    "import sys as _sys\n"
    "import pathlib as _pathlib\n"
    "_root = _pathlib.Path.cwd()\n"
    "if not (_root / 'exp').exists() and (_root.parent / 'exp').exists():\n"
    "    _root = _root.parent\n"
    "if str(_root) not in _sys.path:\n"
    "    _sys.path.insert(0, str(_root))\n"
    "from exp.policy_engine import (\n"
    "    apply_policy,\n"
    "    POLICY_MENU,\n"
    "    ANNEAL_EPS_MAX,\n"
    "    ANNEAL_EPS_FLOOR,\n"
    "    ANNEAL_STEP_U,\n"
    "    UCB_KAPPA,\n"
    ")\n\n"
)
src = src.replace(import_anchor, IMPORT_BLOCK + import_anchor, 1)

# (b) add the exploration-log arrays to the run_loop output dict.
out_anchor = '        "divergences": 0,\n    }'
assert src.count(out_anchor) == 1, "out init anchor"
OUT_EXTRA = (
    '        "divergences": 0,\n'
    '        "eps_t": np.zeros(T_WAVES),\n'
    '        "u_t": np.zeros(T_WAVES),\n'
    '        "explored": np.zeros(T_WAVES, dtype=bool),\n'
    '        "move": np.full((T_WAVES, 2), -1, dtype=int),\n'
    '    }'
)
src = src.replace(out_anchor, OUT_EXTRA, 1)

# (c) replace the whole Step-2 dispatch with a call to the shared engine.
OLD_STEP2 = '''        # Step 2 (perturb / act on a draw), policy-dependent.
        if policy == "spread":
            s_act = spread_design_spend(t, n_ch, BUDGET)
        elif policy == "thompson":
            draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
            s_act, _ = slsqp_allocate(draw, BUDGET, warm=s_report)
        elif policy in ("eps_greedy", "directed") and rng_act.random() < eps:
            # the feasible menu: budget-neutral transfers at either step size
            # that keep both channels inside the [0, B] guardrails
            feasible = [
                (i, j, step)
                for (i, j) in pairs
                for step in steps
                if s_report[i] - step >= 0.0 and s_report[j] + step <= BUDGET
            ]
            if feasible:
                if policy == "eps_greedy":
                    pick = feasible[rng_act.integers(len(feasible))]
                else:
                    # directed: draw-based D-style information gain per candidate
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
                    gain = np.log1p(r_cand.var(axis=1) / SIGMA_OBS**2).sum(axis=1)
                    pick = feasible[int(np.argmax(gain))]
                s_act[pick[0]] -= pick[2]
                s_act[pick[1]] += pick[2]'''

NEW_STEP2 = '''        # Step 2 (perturb / act on a draw), policy-dependent. spread is a fixed
        # world design applied here; every other policy is decided by the shared
        # engine so the roster is byte-identical across all three worlds.
        if policy == "spread":
            s_act = spread_design_spend(t, n_ch, BUDGET)
            rec = {"eps_t": 0.0, "explored": False, "move": (-1, -1), "u_t": 0.0}
        else:
            s_act, rec = apply_policy(
                policy, eps, t, T_WAVES, s_report, eta_draws, rng_act,
                hill=hill, slsqp_allocate=slsqp_allocate, budget=BUDGET,
                pairs=pairs, steps=steps, sigma_obs=SIGMA_OBS,
            )
        out["eps_t"][t] = rec["eps_t"]
        out["explored"][t] = rec["explored"]
        out["move"][t] = rec["move"]
        out["u_t"][t] = rec["u_t"]'''

assert src.count(OLD_STEP2) == 1, "Step-2 dispatch anchor"
src = src.replace(OLD_STEP2, NEW_STEP2, 1)

c15["source"] = src.splitlines(keepends=True)

# ---------- cell 16: policy_menu -> canonical 8 ----------
c16 = nb["cells"][code_idx[16]]
s16 = "".join(c16["source"])
OLD_MENU = '''policy_menu = {
    "greedy": ("greedy", 0.0),
    "spread": ("spread", 0.0),
    "eps-greedy 0.10": ("eps_greedy", 0.10),
    "directed 0.10": ("directed", 0.10),
    "thompson": ("thompson", 0.0),
}'''
NEW_MENU = (
    "# canonical roster lives in exp.policy_engine (single source of truth)\n"
    "policy_menu = dict(POLICY_MENU)"
)
assert s16.count(OLD_MENU) == 1, "policy_menu anchor"
s16 = s16.replace(OLD_MENU, NEW_MENU, 1)
c16["source"] = s16.splitlines(keepends=True)

NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("patched notebook: cell 15 run_loop -> shared engine + logging; cell 16 -> 8-policy menu")
