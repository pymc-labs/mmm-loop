# White paper figures

All five figures in `white_paper.qmd` are derived from a single run of
[`notebooks/adaptive_budget_simulation.ipynb`](../../../notebooks/adaptive_budget_simulation.ipynb),
which is the source of every number quoted in the paper.

| Figure | Notebook source |
|--------|-----------------|
| `saturation_curves.png` | True per-channel saturation curves with the optimizer's chosen operating point (BAU fit section). |
| `curve_recovery.png` | Estimated vs. true curves with 94% bands after two years of business-as-usual data. |
| `measurement_decay.png` | Saturation-point uncertainty over a year of weekly re-fits, greedy loop vs. rotation reference (flagship + unfunded channel). |
| `policy_comparison.png` | Per-policy uncertainty over the year on the flagship channel; median and middle-half band across the notebook's 20-replication sweep. |
| `regret_tradeoff.png` | Revenue given up vs. remaining uncertainty; all 20 replications per policy, with medians and the featured run marked. |

All five PNGs are direct extractions of the executed notebook's figure outputs: the first three show the featured single trajectory, the last two aggregate the notebook's 20-replication sweep. Re-execute the notebook end to end to regenerate them.
