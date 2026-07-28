# Static ("easy regime") sweep + paper-figure regeneration

This directory carries the code that generates the **stationary / no-drift**
experiments behind the white paper's first half, including the two textbook
bandit baselines (UCB and the annealed-schedule explorer) that were added after
the original sweep. It complements the harder-regime and drift code:

| Regime | Driver | Result dir |
|---|---|---|
| Stationary "easy" + UCB | `build_static_sweep.py` → `static_sweep_ucb.py` | `results_nodrift/` |
| Annealed schedule (7th policy) | `patch_annealed.py` → `static_sweep_annealed.py` | `results_annealed/` |
| Hidden-gem "harder" (model starts wrong) | `../harder_regime.py` | `results_gem/` |
| Market shock (truth jumps mid-year) | `../shock_regime.py` | `results_shock/` |
| Drift boundary sweeps | `../sweeps/*.py`, `../drift_regime*.py` | `sweep20/`, `sweep_detect20/`, … |

## Regenerating the stationary sweep

The stationary engine (world, model, SLSQP allocator, MCMC refit, `run_loop`) is
lifted verbatim from `notebooks/adaptive_budget_simulation.ipynb`. The two build
scripts extract it and inject one extra policy each, so the base five policies
keep their published seed-deterministic numbers:

```bash
# 1. build the UCB sweep script from the notebook and run it (20 seeds ~35 min)
python exp/static/build_static_sweep.py        # writes static_sweep_ucb.py
python static_sweep_ucb.py                      # -> results_nodrift/seed_*.json

# 2. derive + run the annealed (7th) policy on the same world/noise/act seeds
python exp/static/patch_annealed.py             # writes static_sweep_annealed.py
python static_sweep_annealed.py                 # -> results_annealed/seed_*.json

# 3. print the paper's Table 1 numbers
python exp/static/summarize_static.py
```

`UCB_KAPPA=1.5`; both explorers are appended *last* in the policy menu so the
`k`-index that seeds each run is unchanged for greedy/spread/eps/directed/
thompson, which is what makes the addition internally consistent with the
already-published stationary figures.

## Figures

- `regen_dollars_bar.py` rebuilds the harder-regime dollars bar
  (`figures/dollars_bar.png`) from the **verified 20-seed medians** in
  `results_gem/sweep_summary.json`, replacing the earlier single-featured-run
  version.
- The gem/earn/shock trajectory figures come from `harder_regime.py` and
  `shock_regime.py` directly (they save into their result dirs).
- **Known gap:** the original styler for the two *stationary* figures
  (`policy_comparison.png`, `regret_tradeoff.png`) was not preserved. The
  rendered PNGs are kept in `docs/white_paper/figures/`, and UCB is folded into
  the stationary section through Table 1 + text rather than by redrawing those
  two figures. Regenerating them from the per-seed JSONs is the natural next
  step if a UCB line is wanted in the chart itself.
