"""Patch drift_regime.py: add an N_CHANNELS knob and a DRIFT_CH_IDX override.

Motivated by Ge et al. 2025 (multi-task / hierarchical TS over many arms): with
only a handful of channels greedy funds nearly all of them, so its blind region
is tiny. Scaling the channel count adds under-funded "emerging" channels that
greedy concentrates budget away from -- the structural blind region where
exploration should earn its keep. Everything downstream already derives from
world["C"], so extending the base arrays before build_world is safe.

  N_CHANNELS  : total channels (default 6 = the original world, untouched).
                extras are the base profile with targets scaled down 0.25x so
                budget concentrates on the original large channels.
  DRIFT_CH_IDX: comma-separated channel indices that drift (overrides the
                default [2,4,5]); used to drift a weak tail channel greedy starves.
"""
import io
import sys

PATH = "/home/appuser/mmm-loop/exp/drift_regime.py"
src = io.open(PATH, encoding="utf-8").read()
orig = src

OLD = (
    'world = build_world(\n'
    '    targets=[140.0, 180.0, 150.0, 50.0, 40.0, 40.0],\n'
    '    alphas=[0.8, 3.0, 0.7, 0.9, 0.7, 2.0],\n'
    '    lambdas=[40.0, 160.0, 50.0, 80.0, 120.0, 60.0],\n'
    '    deltas=[0.6, 0.4, 0.5, 0.3, 0.5, 0.2],\n'
    '    betas_direct=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],\n'
    '    mu_star=0.5, budget=BUDGET, sigma=SIGMA_OBS,\n'
    ')\n'
    'CHANNELS = [f"ch{c + 1}" for c in range(world["C"])]\n'
    '\n'
    '# Which channels drift: emerging channels the greedy static fit tends to starve.\n'
    'DRIFT_CHANNELS = [2, 4, 5][:N_DRIFT]  # ch3, ch5, ch6\n'
)

NEW = (
    '_BASE_TARGETS = [140.0, 180.0, 150.0, 50.0, 40.0, 40.0]\n'
    '_BASE_ALPHAS = [0.8, 3.0, 0.7, 0.9, 0.7, 2.0]\n'
    '_BASE_LAMBDAS = [40.0, 160.0, 50.0, 80.0, 120.0, 60.0]\n'
    '_BASE_DELTAS = [0.6, 0.4, 0.5, 0.3, 0.5, 0.2]\n'
    '# N_CHANNELS>6 appends under-funded "emerging" channels (targets x0.25) so\n'
    '# greedy concentrates budget on the original large channels and starves the tail.\n'
    'N_CHANNELS = int(os.environ.get("N_CHANNELS", "6"))\n'
    '_tgt, _alp, _lam, _dlt = (list(_BASE_TARGETS), list(_BASE_ALPHAS),\n'
    '                          list(_BASE_LAMBDAS), list(_BASE_DELTAS))\n'
    'for _k in range(max(0, N_CHANNELS - 6)):\n'
    '    _j = _k % 6\n'
    '    _tgt.append(_BASE_TARGETS[_j] * 0.25)\n'
    '    _alp.append(_BASE_ALPHAS[_j])\n'
    '    _lam.append(_BASE_LAMBDAS[_j])\n'
    '    _dlt.append(_BASE_DELTAS[_j])\n'
    'world = build_world(\n'
    '    targets=_tgt, alphas=_alp, lambdas=_lam, deltas=_dlt,\n'
    '    betas_direct=[0.0] * len(_tgt),\n'
    '    mu_star=0.5, budget=BUDGET, sigma=SIGMA_OBS,\n'
    ')\n'
    'CHANNELS = [f"ch{c + 1}" for c in range(world["C"])]\n'
    '\n'
    '# Which channels drift: emerging channels the greedy static fit tends to starve.\n'
    '# DRIFT_CH_IDX overrides the default (used to drift a weak tail channel).\n'
    '_dch_env = os.environ.get("DRIFT_CH_IDX", "")\n'
    'if _dch_env:\n'
    '    DRIFT_CHANNELS = [int(i) for i in _dch_env.split(",")][:N_DRIFT]\n'
    'else:\n'
    '    DRIFT_CHANNELS = [2, 4, 5][:N_DRIFT]  # ch3, ch5, ch6\n'
)

n = src.count(OLD)
if n != 1:
    print(f"!! ANCHOR NOT UNIQUE ({n}x)")
    sys.exit(1)
src = src.replace(OLD, NEW)

if src == orig:
    print("!! no change")
    sys.exit(1)
io.open(PATH, "w", encoding="utf-8").write(src)
print("PATCH WRITTEN (N_CHANNELS + DRIFT_CH_IDX)")
