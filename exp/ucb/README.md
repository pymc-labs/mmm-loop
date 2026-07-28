# Stationary-section sweep: full roster + matched-cadence UCB

This directory regenerates every figure and number in the paper's **stationary**
sections (through "Two dials"), at one consistent scale, from committed code.

## Why this exists

The paper's stationary figures were originally exported from
`notebooks/adaptive_budget_simulation.ipynb`. That notebook's sweep was produced
in an environment (pytensor 3.0.5 / arviz 1.1.0) that was never committed and
cannot be reconstructed from the repo's `pixi.lock` (pytensor 3.0.7 / arviz
1.2.0). Recomputing the stored runs under the committed lock shifts the sampler
output, so the published numbers were not reproducible, and the notebook carried
no UCB policy at all.

This sweep fixes both: it recomputes the **full eight-policy roster** (the seven
paper policies plus matched-cadence UCB) at the committed lock, in one run, so
Figure 2, Table 1, the trade-off / payback / aimed / annealing figures and the
easy-regime dollars figure all regenerate from here at a single scale.

## Roster

`greedy, spread, eps-greedy 0.10, directed 0.10, thompson aggressive,
thompson matched, annealed directed, ucb matched`.

Matched-cadence UCB is the apples-to-apples analog of matched Thompson: same
one-week-in-ten gate and the same menu of small capped transfers, but the aim is
the transfer that maximizes the *optimistic* total revenue,
`sum_c (mean + kappa * sd)` of the Hill response across posterior draws, with
`kappa = 1.5`. It is appended as the last menu slot so the seven original
policies keep their per-seed seed slots.

## Pipeline

1. `full_worker.py` — runs all eight policies for one seed into
   `results/seed_<s>.pkl`. Per-seed seeds follow the notebook sweep
   (`seed_base = 1000*(k+1) + 100000*s`, `noise = 57 + 1000*s`,
   `act = 69 + 1000*s`), `tune = draws = 200`, `MMM_LOOP_FAST=0`. Run one worker
   per seed (`seq 0 19 | xargs -P4 ...`); ~35 min on 4 perf CPU.
2. `reduce_paper.py` — loads the 20 pkls, ports the notebook's own estimand and
   plotting code (cells 28/29/30/33) with UCB folded in, writes the six figures
   to `results/fig/` and prints a labelled number sheet mapping each paper claim
   to its value.

`ucb_worker.py` is the standalone UCB-only worker kept for reference; the fleet
uses `full_worker.py`.

Environment: the `pymc-marketing-dev` Fly template's baked venv
(`pymc 6.0.1 / pytensor 3.0.7 / arviz 1.2.0`, python 3.12) matches the committed
`pixi.lock` on the pymc/pytensor/arviz pins. Do **not** `pixi install` this repo
on the box: its pymc-marketing git fetch balloons to ~1.3 GB and it resolves
python 3.14.
