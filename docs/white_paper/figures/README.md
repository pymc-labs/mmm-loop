# White paper figures

Every PNG in this directory is written by one command, `pixi run report` (`python -m mmm_loop.report`), which reduces the committed fleet artifacts in `data/fleet/` and renders all fourteen figures the paper embeds through the clip-detecting saver in `mmm_loop.figures` (a label that falls off the canvas fails the build instead of shipping). Do not edit or export figures by hand; regenerate them.

Provenance by figure:

- `saturation_curves.png`: the world's true Hill curves and oracle operating points, computed from `mmm_loop.worlds.stationary()`.
- `policy_comparison.png`, `aimed_vs_unaimed.png`, `regret_tradeoff.png`, `payback_curve.png`, `dollars_payback.png`: deterministic reductions of the stationary fleet (20 seeds x 8 policies).
- `move_size_annealing.png`, `informativeness.png`: reduce the frozen posterior draws `data/fleet/move_size_eta_panel.npz` (the posterior after 13 weeks of the greedy plan, seed 20260730, `tune = draws = 500`); `pixi run report --refit-move-size` re-measures those draws with MCMC.
- `gem_spend.png`, `earn_curve.png`, `dollars_bar.png`: reductions of the gem fleet; the oracle line in `gem_spend` is computed from the regime, never hardcoded.
- `shock_trajectory.png`: reduction of the shock fleet, with the change-of-truth marker on the boundary after the last pre-shock week.
- `curve_probe_schematic.png`, `learning_band_collapse.png`: illustrative figures computed by `mmm_loop.figures` (a seeded plausible-curve family and an exact grid posterior); no simulation artifacts involved.

The numbers quoted in the paper's prose live in `data/fleet/fleet_numbers.json` and `data/bau_numbers.json`, and `tests/test_paper.py` checks the prose against them on every CI run.
