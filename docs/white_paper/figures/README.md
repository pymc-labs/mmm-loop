# White paper figures

All five figures in `white_paper.qmd` are derived from a single run of
[`notebooks/adaptive_budget_simulation.ipynb`](../../../notebooks/adaptive_budget_simulation.ipynb),
which is the source of every number quoted in the paper.

| Figure | Notebook source |
|--------|-----------------|
| `saturation_curves.png` | True per-channel saturation curves with the optimizer's chosen operating point (BAU fit section). |
| `curve_recovery.png` | Estimated vs. true curves with 94% bands after two years of business-as-usual data. |
| `measurement_decay.png` | Saturation-point uncertainty over a year of weekly re-fits, greedy loop vs. rotation reference (flagship + unfunded channel). |
| `policy_comparison.png` | Per-policy uncertainty over the year on the flagship channel. |
| `regret_tradeoff.png` | Revenue given up vs. remaining uncertainty, per policy. |

The PNGs committed here are re-styled versions of the notebook's plots
(different titles and layout tuned for print); the underlying data and the
computed statistics come straight from the notebook outputs. The run is a
single seeded trajectory, not a Monte Carlo average, so the qualitative
patterns are the robust result and the exact magnitudes are illustrative of
one run. Re-execute the notebook end to end to regenerate the source values.
