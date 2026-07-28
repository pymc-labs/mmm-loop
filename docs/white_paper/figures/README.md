# White paper figures

The figures fall into three groups by how they are generated.

## Stationary sections (through "Two dials")

These six come from the full-roster, one-scale sweep in
[`exp/ucb/`](../../../exp/ucb/) (seven paper policies **plus** matched-cadence
UCB, 20 seeds, recomputed at the committed `pixi.lock`). Regenerate them with
`python exp/ucb/reduce_paper.py`, which reads the committed
`exp/ucb/results/seed_*.pkl` and ports the notebook's own estimand and plotting
code with UCB folded in. See `exp/ucb/README.md` for why the sweep was re-run.

| Figure | Source |
|--------|--------|
| `policy_comparison.png` | Per-policy uncertainty over the year on the flagship channel; medians and middle-half bands across the 20-seed sweep, eight policies (UCB dash-dot). |
| `aimed_vs_unaimed.png` | Recipient channel and landing position of each logged transfer (`move[:, 1]`), pooled over the sweep's explore weeks. |
| `regret_tradeoff.png` | Revenue given up vs. remaining uncertainty; per-run dots and median diamonds for all eight policies (log-x). |
| `payback_curve.png` | Cumulative revenue conceded vs. share of the prior λ₁ width eliminated, week by week; medians for greedy and directed. |
| `move_size_annealing.png` | The move-size sweet spot on the true curves (static) and the annealed policy's realized schedule across the sweep. |
| `dollars_payback.png` | Easy-regime cost in dollars at a \$50M anchor and the directed premium by business size; medians recomputed at the lock. |

## Featured trajectory and true world (from the notebook)

`saturation_curves.png` and `informativeness.png` describe the featured single
run and the deterministic true world, and are unaffected by the sweep. They are
extracted from [`notebooks/adaptive_budget_simulation.ipynb`](../../../notebooks/adaptive_budget_simulation.ipynb).

## Harder-regime sections (from the `exp/` scripts)

`gem_spend.png`, `earn_curve.png`, `dollars_bar.png` come from
[`exp/harder_regime.py`](../../../exp/harder_regime.py); `shock_trajectory.png`
from [`exp/shock_regime.py`](../../../exp/shock_regime.py). These are separate
20-seed experiments and are not touched by the stationary UCB rerun.

## Design-principle demo figures

`nov_acq.png`, `nov_traj.png`, `nov_tradeoff.png` belong to the design-principle
demo and come from the self-contained single-curve notebook
[`notebooks/regret_constrained_eig_demo.ipynb`](../../../notebooks/regret_constrained_eig_demo.ipynb)
(one Michaelis-Menten curve, exact grid posterior, 40 seeds), **not** the
six-channel loop.
