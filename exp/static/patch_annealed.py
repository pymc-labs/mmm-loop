"""Derive static_sweep_annealed.py from static_sweep_ucb.py.

Adds a decaying-schedule ("annealed") explorer as a 7th policy: directed-EIG
acquisition, but with eps annealed linearly 0.14 -> 0.02 over the 52 waves
(starts ~1-in-7, passes ~1-in-10 near week 17, floored at ~1-in-50). Shares the
same world / noise / act seeds as the committed no-drift sweep, so it is
directly comparable to greedy/directed. k=6 keeps its MCMC seed distinct.
"""
import pathlib

src = pathlib.Path("static_sweep_ucb.py").read_text()

# 1) dispatch: annealed reuses the directed branch, eps becomes time-varying.
old_disp = 'elif policy in ("eps_greedy", "directed") and rng_act.random() < eps:'
new_disp = (
    'elif policy in ("eps_greedy", "directed", "annealed") and rng_act.random() < '
    '(max(0.02, 0.14 + (0.02 - 0.14) * (t / (T_WAVES - 1))) if policy == "annealed" else eps):'
)
assert src.count(old_disp) == 1, f"dispatch marker count={src.count(old_disp)}"
src = src.replace(old_disp, new_disp)

# annealed must take the directed (else) branch, not the eps_greedy random pick.
# The existing body already does `if policy == "eps_greedy": ... else: <directed>`,
# so annealed falls through to directed with no further change. Verify that guard.
assert 'if policy == "eps_greedy":' in src, "eps_greedy pick guard missing"

# 2) menu: append annealed as k=6, and run ONLY annealed (others already done).
old_menu = '    "ucb": ("ucb", 0.0),\n}'
new_menu = '    "ucb": ("ucb", 0.0),\n    "annealed": ("annealed", 0.0),\n}'
assert src.count(old_menu) == 1, f"menu marker count={src.count(old_menu)}"
src = src.replace(old_menu, new_menu)

old_loop = '    for k, (label, (policy, eps)) in enumerate(menu.items()):'
new_loop = (
    '    for k, (label, (policy, eps)) in enumerate(menu.items()):\n'
    '        if label != "annealed":\n'
    '            continue'
)
assert src.count(old_loop) == 1, f"loop marker count={src.count(old_loop)}"
src = src.replace(old_loop, new_loop)

pathlib.Path("static_sweep_annealed.py").write_text(src)
print("wrote static_sweep_annealed.py")
