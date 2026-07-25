# Parallel sweep — recovery manifest

- app: mmm-f96f7e96 (4 CPU / 8GB, repo pixi env = canonical pixi.lock: pymc 6.0.1 / pytensor 3.0.5 / arviz 1.1.0)
- repo: /tmp/mmm-loop @ branch rocco-review-round-novelty (commit 46d8499)
- worker: /tmp/mmm-loop/sweep_worker.py  (reproduces cell-26 sweep, one seed per proc, atomic pkl)
- fleet launcher: nohup xargs -P 4 over seeds 0..19
- per-seed output: /tmp/results/seeds/seed_<s>.pkl   (only appears when that seed is 100% done)
- per-seed log:    /tmp/results/seeds/log_<s>.txt
- fleet done marker: line "ALL_SWEEP_WORKERS_DONE <ts>" in /tmp/results/sweep_fleet.log

## Reproduction guarantee
Each seed s uses seed_base=1000*(k+1)+100000*s, noise_seed=57+1000*s, act_seed=69+1000*s,
mcmc_tune=mcmc_draws=200, LOOP_CHAINS=4 — bit-identical to notebooks/adaptive_budget_simulation.ipynb cell 26.

## Next steps after all 20 seeds land (TODO)
1. Reduce: assemble sweep_runs = {label: [seed_0..seed_19]} from the 20 pkls.
2. Patch cell 26 to LOAD the pkls instead of the serial loop; run full notebook via nbconvert
   (this still computes the featured `res`, the BAU MMM fit, all figures, the OPE section which
   consumes the sweep's logged propensities, and the scorecard).
3. Rewrite the white paper with the new 20-seed numbers/figures.
4. Build a PDF summarizing all updates (Thompson propensity fix, eps-greedy annealed, EIG regret-capped,
   Ionides-2008 truncated-IS clip, corrected randomized-policy propensities).
5. Force-push rocco-review-round-novelty; append the new material to PR #15.
