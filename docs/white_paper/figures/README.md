# White paper figures

All eight figures in `white_paper.qmd` come from a single end-to-end run of [`notebooks/adaptive_budget_simulation.ipynb`](../../../notebooks/adaptive_budget_simulation.ipynb), which is the source of every number quoted in the paper.

| Figure | Notebook source |
|--------|-----------------|
| `saturation_curves.png` | True per-channel saturation curves with the optimizer's chosen operating point (featured trajectory). |
| `informativeness.png` | Naive vs. pinned information signal about the flagship channel's half-saturation across spend levels (true world, deterministic). |
| `policy_comparison.png` | Per-policy uncertainty over the year on the flagship channel; medians and middle-half bands across the 20-replication sweep, seven policies. |
| `aimed_vs_unaimed.png` | Where the exploration transfers landed (recipient channel, landing position on its curve), pooled over the sweep's explore weeks. |
| `regret_tradeoff.png` | Revenue given up vs. remaining uncertainty; all 20 replications for all seven policies, with medians and the featured-seeds replication ringed. |
| `payback_curve.png` | Cumulative revenue conceded vs. identification bought, week by week; medians across the sweep for greedy and directed. |
| `move_size_annealing.png` | The move-size sweet spot on the true curves and the annealed policy's realized exploration schedule across the sweep. |
| `dollars_payback.png` | The same regret/identification results converted to money on an illustrative \$50M business, and the directed-vs-greedy premium as a fixed fraction of revenue across business sizes. All amounts are published medians times the stated revenue anchor. |

All eight PNGs are direct extractions of the executed notebook's embedded figure outputs: `saturation_curves` and `informativeness` describe the featured trajectory and the true world, the other six aggregate the notebook's 20-replication sweep. Re-execute the notebook end to end to regenerate them.
