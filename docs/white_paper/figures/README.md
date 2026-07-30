# Figures

Every figure that carries data comes from one place: the 20-seed, 8-policy fleet
(stationary, hidden-gem and market-shock worlds), run from the dispatch in
`exp/policy_engine.py` and reduced by `exp/fleet_report.py`. The raw per-seed
records are committed at `exp/results/fleet/mmm_fleet_raw_20260728.tar.gz`, so
any chart here can be rebuilt without re-running the sweep:

    tar xzf exp/results/fleet/mmm_fleet_raw_20260728.tar.gz -C /tmp
    MMM_FLEET_ROOT=/tmp/results python exp/fleet_report.py      # all fleet figures + fleet_numbers.json
    MMM_FLEET_ROOT=/tmp/results python exp/move_size_panel.py   # move_size_annealing.png (needs one MCMC refit)
    python exp/check_paper_numbers.py                           # prose vs fleet_numbers.json

| figure | generator |
|---|---|
| policy_comparison, aimed_vs_unaimed, regret_tradeoff, payback_curve, dollars_payback | `exp/fleet_report.py` (stationary world) |
| gem_spend, earn_curve, dollars_bar, shock_trajectory | `exp/fleet_report.py` (gem and shock worlds) |
| move_size_annealing | `exp/move_size_panel.py` (posterior-scored slice sweep + realized annealed schedule) |
| saturation_curves, informativeness, curve_probe_schematic, learning_band_collapse | `notebooks/adaptive_budget_simulation.ipynb` (world and single-channel illustrations) |

Dollar axes use one $50M annual-revenue anchor throughout.
