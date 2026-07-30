"""Route the gem and shock regime drivers through the shared 8-policy engine.

Both drivers shipped a verbatim copy of the reduced 5-policy run_loop. This
patch makes them consume exp.policy_engine.apply_policy (same eight policies,
byte-identical branches as the notebook) and log the exploration record, so the
non-stationary worlds run the identical roster the stationary world does.
"""
import pathlib

FILES = ["exp/harder_regime.py", "exp/shock_regime.py"]

IMPORT_ANCHOR = "from pytensor.graph import rewrite_graph\n"
IMPORT_BLOCK = (
    "from pytensor.graph import rewrite_graph\n"
    "import sys as _sys\n"
    "import pathlib as _pathlib\n"
    "_root = _pathlib.Path(__file__).resolve().parent.parent\n"
    "if str(_root) not in _sys.path:\n"
    "    _sys.path.insert(0, str(_root))\n"
    "from exp.policy_engine import apply_policy, POLICY_MENU as _ENGINE_MENU\n"
)

OUT_ANCHOR = '    out["divergences"] = 0\n'
OUT_BLOCK = (
    '    out["divergences"] = 0\n'
    '    out["eps_t"] = np.zeros(T_WAVES)\n'
    '    out["u_t"] = np.zeros(T_WAVES)\n'
    '    out["explored"] = np.zeros(T_WAVES, dtype=bool)\n'
    '    out["move"] = np.full((T_WAVES, 2), -1, dtype=int)\n'
)

OLD_STEP2 = '''        if policy == "spread":
            s_act = spread_design_spend(t, n_ch, BUDGET)
        elif policy == "thompson":
            draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
            s_act, _ = slsqp_allocate(draw, BUDGET, warm=s_report)
        elif policy in ("eps_greedy", "directed") and rng_act.random() < eps:
            feasible = [(i, j, step) for (i, j) in pairs for step in steps
                        if s_report[i] - step >= 0.0 and s_report[j] + step <= BUDGET]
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
                    gain = np.log1p(r_cand.var(axis=1) / SIGMA_OBS**2).sum(axis=1)
                    pick = feasible[int(np.argmax(gain))]
                s_act[pick[0]] -= pick[2]
                s_act[pick[1]] += pick[2]'''

NEW_STEP2 = '''        if policy == "spread":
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

OLD_MENU = '''POLICY_MENU = {
    "greedy": ("greedy", 0.0),
    "spread": ("spread", 0.0),
    "eps-greedy 0.10": ("eps_greedy", 0.10),
    "directed 0.10": ("directed", 0.10),
    "thompson": ("thompson", 0.0),
}'''
NEW_MENU = (
    "# canonical roster lives in exp.policy_engine (single source of truth)\n"
    "POLICY_MENU = dict(_ENGINE_MENU)"
)

for path in FILES:
    p = pathlib.Path(path)
    src = p.read_text()
    for name, old, new in [
        ("import", IMPORT_ANCHOR, IMPORT_BLOCK),
        ("out-init", OUT_ANCHOR, OUT_BLOCK),
        ("step2", OLD_STEP2, NEW_STEP2),
        ("menu", OLD_MENU, NEW_MENU),
    ]:
        assert src.count(old) == 1, f"{path}: {name} anchor count={src.count(old)}"
        src = src.replace(old, new, 1)
    p.write_text(src)
    print(f"patched {path}")
