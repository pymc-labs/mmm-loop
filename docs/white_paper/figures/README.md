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

## Dollars and convergence-robustness figures

The six figures below were added in the final revision and come from the
self-contained [`notebooks/paper_new_figures.ipynb`](../../../notebooks/paper_new_figures.ipynb)
(runs in ~100 s, no MCMC). Re-execute it to regenerate them.

| Figure | Notebook source |
|--------|-----------------|
| `dollars_payback.png` | The six-channel revenue-regret medians expressed in dollars at a stated, tunable revenue anchor (`REVENUE_ANCHOR`, default \$50M), plus how the directed-exploration premium scales with business size. Uses only published medians; no trajectory is invented. |
| `convergence_robustness.png` | The single-curve demo swept across 9 difficulty regimes (noise σ × historical operating spend), 200 paired seeds each: directed EIG's paired win-rate vs greedy (left) and the noise-dominated corner where it breaks and a trust-gated probe repairs part of it (right). |
| `convergence_curves.png` | The convergence *curves over the weeks* for the deep-cold-start stronghold (σ=0.05, hist=6): median \|ŝ−s*\| with IQR band (left) and share of the 200 seeds converged by week (right), all four arms. Read from the trajectories retained during the same sweep as `convergence_robustness.png`. |
| `convergence_curves_noise_corner.png` | The same per-week view for the noise-dominated corner (σ=0.20, hist=6), where directed EIG's distance curve drifts above greedy's late in the year while the trust-gated and ε-decay arms stay lower. Appendix companion to `convergence_curves.png`. |
| `difficulty_regimes.png` | The nine sweep regimes drawn as datasets: the one true response curve in every panel with the bend λ and operating point s* marked, and the `N_HIST` historical weeks scattered by the row's noise σ at the column's historical spend. Explanatory appendix figure for the difficulty grid; needs no policy run. |
| `search_trajectory.png` | Where each of the four policies tests spend, week by week, on the response curve, for one representative run of the stronghold regime (σ=0.05, hist=6), coloured by exploration week. Shows greedy circling s* while directed EIG steps toward the informative rising region. Explanatory appendix figure. |

Only the dollar amounts in `dollars_payback.png` depend on the `REVENUE_ANCHOR`
constant; resetting it to a different business size is a one-line change.
