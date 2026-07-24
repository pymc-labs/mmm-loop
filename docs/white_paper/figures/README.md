# White paper figures

All seven figures in `white_paper.qmd` come from a single end-to-end run of [`notebooks/adaptive_budget_simulation.ipynb`](../../../notebooks/adaptive_budget_simulation.ipynb), which is the source of every number quoted in the paper.

| Figure | Notebook source |
|--------|-----------------|
| `saturation_curves.png` | True per-channel saturation curves with the optimizer's chosen operating point (featured trajectory). |
| `informativeness.png` | Naive vs. pinned information signal about the flagship channel's half-saturation across spend levels (true world, deterministic). |
| `policy_comparison.png` | Per-policy uncertainty over the year on the flagship channel; medians and middle-half bands across the 20-replication sweep, seven policies. |
| `aimed_vs_unaimed.png` | Where the exploration transfers landed (recipient channel, landing position on its curve), pooled over the sweep's explore weeks. |
| `regret_tradeoff.png` | Revenue given up vs. remaining uncertainty; all 20 replications for all seven policies, with medians and the featured-seeds replication ringed. |
| `payback_curve.png` | Cumulative revenue conceded vs. identification bought, week by week; medians across the sweep for greedy and directed. |
| `move_size_annealing.png` | The move-size sweet spot on the true curves and the annealed policy's realized exploration schedule across the sweep. |

All seven PNGs are direct extractions of the executed notebook's embedded figure outputs: `saturation_curves` and `informativeness` describe the featured trajectory and the true world, the other five aggregate the notebook's 20-replication sweep. Re-execute the notebook end to end to regenerate them.

## Design-principle demo figures

The three figures below belong to the paper's section *"A design principle: spend information where it is cheapest"* and come from the self-contained single-curve demo in [`notebooks/regret_constrained_eig_demo.ipynb`](../../../notebooks/regret_constrained_eig_demo.ipynb). This is a stripped-down active-learning illustration (one Michaelis-Menten curve, exact grid posterior, 40 seeds), **not** the six-channel loop. Re-execute that notebook to regenerate them.

| Figure | Notebook source |
|--------|-----------------|
| `nov_acq.png` | Expected information gain about the half-saturation across spend levels; peak at the bend, near zero at the operating point. |
| `nov_traj.png` | Posterior SD of the half-saturation over the exploration weeks, per policy (medians across seeds). |
| `nov_tradeoff.png` | Revenue given up vs. share of uncertainty removed, per policy; the regret-capped policy sits down-right of revenue-aimed and random. |
