# Parallel 20-seed sweep — recovery manifest

- app: mmm-f96f7e96 (4 CPU / 8GB, canonical pixi.lock: pymc 6.0.1 / pytensor 3.0.5 / arviz 1.1.0)
- repo: /tmp/mmm-loop @ branch rocco-review-round-novelty (commit 46d8499)
- worker: /tmp/mmm-loop/sweep_worker.py  (reproduces cell-26 sweep, one seed per proc, atomic pkl)
- fleet launcher: nohup xargs -P 4 over seeds 0..19
- per-seed output: /tmp/results/seeds/seed_<s>.pkl   (only appears when that seed is 100% done)
- fleet done marker: line "ALL_SWEEP_WORKERS_DONE <ts>" in /tmp/results/sweep_fleet.log

## Reproduction guarantee
Each seed s uses seed_base=1000*(k+1)+100000*s, noise_seed=57+1000*s, act_seed=69+1000*s,
mcmc_tune=mcmc_draws=200, LOOP_CHAINS=4 — bit-identical to notebooks/adaptive_budget_simulation.ipynb cell 26.

## DURABILITY (added 2026-07-25 07:5x UTC)
Two independent recovery layers so we can always restart where we finished:

1. ON-BOX, atomic per-seed pkls. A seed_<s>.pkl appears only when that replication
   is 100% done, so partial seeds never corrupt state.
2. OFF-BOX mirror. /tmp/mmm-loop/checkpoint_push.sh force-pushes every completed pkl
   + this manifest + the scripts to branch `sweep-checkpoints` of pymc-labs/mmm-loop.
   An auto-loop (nohup, every 15 min) runs it independently of the orchestrator, so
   even if the box dies the latest done seeds survive on GitHub.

## RESTART — same box, fleet died but box alive
    bash /tmp/mmm-loop/resume_sweep.sh
(idempotent: relaunches ONLY seeds with no pkl, 4-wide; refuses if a fleet is still live.)

## RESTART — box died, from scratch on a fresh session
1. Launch a new session from the SAME template (pymc-marketing-dev / pixi env pymc 6.0.1).
2. git clone https://github.com/pymc-labs/mmm-loop /tmp/mmm-loop
   cd /tmp/mmm-loop && git checkout rocco-review-round-novelty && pixi install
3. Pull the done seeds back from the checkpoint branch:
       git fetch origin sweep-checkpoints
       mkdir -p /tmp/results/seeds
       git --work-tree=/tmp/ckpt-restore checkout origin/sweep-checkpoints -- seeds MANIFEST.md
       cp /tmp/ckpt-restore/seeds/seed_*.pkl /tmp/results/seeds/
   (or just clone the branch: git clone -b sweep-checkpoints ... and copy seeds/)
4. bash /tmp/mmm-loop/resume_sweep.sh   # runs only the still-missing seeds
5. Re-arm the auto-checkpoint loop (see checkpoint_push.sh header).

## After all 20 seeds land (TODO)
1. Reduce: assemble sweep_runs = {label: [seed_0..seed_19]} from the 20 pkls.
2. Patch cell 26 to LOAD the pkls instead of the serial loop; run full notebook via nbconvert
   (computes featured `res`, BAU MMM fit, all figures, the OPE section that consumes the
   sweep's logged propensities, and the scorecard).
3. Rewrite the white paper with the new 20-seed numbers/figures.
4. Build a PDF summarizing all updates (Thompson propensity fix, eps-greedy annealed,
   EIG regret-capped, Ionides-2008 truncated-IS clip, corrected randomized-policy propensities).
5. Force-push rocco-review-round-novelty; append the new material to PR #15.
