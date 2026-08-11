"""Frozen configuration of the adaptive-budget simulation study.

Every scalar here is part of the study's reproducibility contract: the committed
fleet artifacts in ``data/fleet/`` were produced with exactly these values, and
the white paper quotes numbers derived from them. Changing any value invalidates
the committed artifacts and the paper's numbers, so treat this module as data,
not as tunable configuration.

References
----------
.. [1] ``docs/simulation_design.md`` for the design rationale of the world,
   the loop cadence, and the seed policy.
.. [2] ``data/fleet/README.md`` for the provenance of the committed fleet
   artifacts (20 seeds, ``tune = draws = 200``, 4 chains).
"""

import os
from dataclasses import dataclass

BUDGET = 600.0
"""Weekly media budget in spend units (1 unit is roughly $1.6k on the paper's $50M anchor)."""

SIGMA_OBS = 25.0
"""Observation noise standard deviation of weekly revenue, in revenue units."""

T_WAVES = 52
"""Number of weekly decision waves in one simulated year."""

L_ADSTOCK = 6
"""Adstock memory: carryover spans the current week plus ``L_ADSTOCK`` previous weeks."""

Z94 = 1.8808
"""z-score of a central :math:`94\\%` interval of a Gaussian."""

MASTER_SEED = 42
"""Root seed of the study; all stream seeds are fixed offsets from it."""

NOISE_SEED = MASTER_SEED + 11
"""Seed of the observation-noise stream (53)."""

ACT_SEED = MASTER_SEED + 23
"""Seed of the exploration/action stream (65)."""

TRANSFER_STEP_FRACS = (0.10, 0.25)
"""Budget-neutral transfer step sizes offered to gated policies, as budget fractions."""

MULTI_START_WAVES = frozenset({0, 13, 26, 39})
"""Waves on which the allocator runs its full multi-start basin battery."""

SIGMA_MASKED = 1e6
"""Likelihood sigma used to mask not-yet-observed waves out of the refit model."""

PRIOR_SD = (0.5, 0.3, 0.5)
"""Prior standard deviations in eta-space ``(log beta, log alpha, log lambda)``."""

SPREAD_HOLD = 4
"""Weeks each rotating spread-design assignment is held (lets adstock settle)."""

S_MIN_FRAC = 1e-6
"""Lower spend bound per channel, as a fraction of the budget."""

ANNUAL_REVENUE_USD = 50_000_000.0
"""Dollar anchor of the paper: the oracle's annual revenue mapped to $50M."""

SWEEP_TUNE = 200
"""NUTS tuning steps per refit in the multi-seed fleet sweep."""

SWEEP_DRAWS = 200
"""NUTS posterior draws per chain per refit in the multi-seed fleet sweep."""

SWEEP_CHAINS = 4
"""NUTS chains per refit in the multi-seed fleet sweep."""

N_SWEEP_SEEDS = 20
"""Number of replications per world in the fleet sweep."""

GEM_DISCOVERED_FRAC = 0.10
"""Terminal gem spend above this budget fraction counts as having found the gem."""

PRIOR_WIDTH_LAMBDA1_RECORDED = 108.21
"""Recorded prior :math:`94\\%` width of ``lambda_1`` used by the fleet report.

Measured once on the fleet box from a ``tune = draws = 200``, 4-chain prior fit
at seed 1000 (a Monte Carlo estimate with roughly :math:`\\pm 5\\%` standard
error, not an exact quantity). It is frozen here because the committed
``data/fleet/fleet_numbers.json`` and the paper's blur-removed percentages are
derived from this exact value; recomputing it is opt-in via
``python -m mmm_loop.report --recompute-prior-width``.
"""


def fast_mode() -> bool:
    """Whether the fast (smoke) execution mode is active.

    Reads the ``MMM_LOOP_FAST`` environment variable at call time, never at
    import time, so a test or notebook can toggle it without re-importing.

    Returns
    -------
    bool
        True when ``MMM_LOOP_FAST=1`` is set in the environment.
    """
    return os.environ.get("MMM_LOOP_FAST", "0") == "1"


@dataclass(frozen=True)
class LoopSettings:
    """MCMC sampler settings for the per-wave refit.

    Parameters
    ----------
    chains : int
        Number of NUTS chains.
    tune : int
        Tuning steps per chain.
    draws : int
        Posterior draws per chain.
    """

    chains: int
    tune: int
    draws: int


def loop_settings() -> LoopSettings:
    """Sampler settings for featured (non-sweep) loop runs.

    Returns
    -------
    LoopSettings
        ``(2, 200, 200)`` in fast mode, ``(4, 500, 500)`` otherwise. The fleet
        sweep does not use these; it always runs at the reduced
        ``SWEEP_CHAINS/SWEEP_TUNE/SWEEP_DRAWS`` settings.
    """
    if fast_mode():
        return LoopSettings(chains=2, tune=200, draws=200)
    return LoopSettings(chains=4, tune=500, draws=500)
