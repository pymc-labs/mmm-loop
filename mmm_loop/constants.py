"""Frozen configuration of the adaptive-budget simulation study.

Every value here is part of the study's reproducibility contract: the committed
fleet artifacts in ``data/fleet/`` were produced with exactly these values, and
the white paper quotes numbers derived from them. Changing any value invalidates
the committed artifacts and the paper's numbers, so treat this module as data,
not as tunable configuration.

The values are grouped in one ``NamedTuple`` per component of the study, and
each component has one module-level instance (for example :data:`MARKET` and
:data:`SEEDS`). The two calibrated worlds are :class:`WorldSpec` instances
(:data:`STATIONARY_WORLD` and :data:`GEM_WORLD`). A value that follows from
another one is a property, not a second field.

References
----------
.. [1] Orduz, J. C. and De Rosa, R. (2026). "Earning and Learning in Marketing
   Mix Models." arXiv:2612.13736. For the design of the world, the loop
   cadence, and the seed policy.
.. [2] ``data/fleet/README.md`` for the provenance of the committed fleet
   artifacts (20 seeds, ``tune = draws = 200``, 4 chains).
"""

import os
from typing import Final, NamedTuple

from mmm_loop.names import Env


class Market(NamedTuple):
    """The simulated media market and the paper's dollar anchor.

    Attributes
    ----------
    budget : float
        Weekly media budget in spend units (1 unit is roughly $1.6k on the
        paper's $50M anchor).
    sigma_obs : float
        Observation noise standard deviation of weekly PER-CHANNEL revenue, in
        revenue units. The loop draws one independent
        ``Normal(0, sigma_obs)`` per channel per week, so the implied
        aggregate-revenue noise is ``sigma_obs * sqrt(n_channels)``.
    t_waves : int
        Number of weekly decision waves in one simulated year.
    l_adstock : int
        Adstock memory: carryover spans the current week plus ``l_adstock``
        previous weeks.
    annual_revenue_usd : float
        Dollar anchor of the paper: the oracle's annual revenue mapped to $50M.
    """

    budget: float = 600.0
    sigma_obs: float = 25.0
    t_waves: int = 52
    l_adstock: int = 6
    annual_revenue_usd: float = 50_000_000.0


class Seeds(NamedTuple):
    """Seeds of the study's random streams.

    Attributes
    ----------
    master : int
        Root seed of the study; all stream seeds are fixed offsets from it.
    """

    master: int = 42

    @property
    def noise(self) -> int:
        """Seed of the observation-noise stream (53)."""
        return self.master + 11

    @property
    def act(self) -> int:
        """Seed of the exploration (action) stream (65)."""
        return self.master + 23


class Allocator(NamedTuple):
    """Settings of the SLSQP budget allocator.

    Attributes
    ----------
    s_min_frac : float
        Lower spend bound per channel, as a fraction of the budget.
    multi_start_waves : frozenset of int
        Waves on which the allocator runs its full multi-start basin battery.
        Note this quarterly grid contains wave 26, the shock regime's default
        ``t_shock``: the plan gets its full basin battery on exactly the wave
        the truth jumps. Moving the shock off a quarter boundary changes the
        allocator's search quality at the shock and would confound a
        shock-timing comparison.
    """

    s_min_frac: float = 1e-6
    multi_start_waves: frozenset[int] = frozenset({0, 13, 26, 39})


class Exploration(NamedTuple):
    """Settings of the exploration policies.

    Attributes
    ----------
    transfer_step_fracs : tuple of float
        Budget-neutral transfer step sizes offered to gated policies, as
        budget fractions.
    spread_hold : int
        Weeks each rotating spread-design assignment is held (lets adstock
        settle).
    ucb_kappa : float
        Optimism weight of matched-cadence UCB (scores ``mean + kappa * sd``).
    anneal_eps_max : float
        Starting gate probability of the annealed explorer (roughly 1-in-7).
    anneal_eps_floor : float
        Floor gate probability of the annealed explorer (roughly 1-in-50),
        permanent drift insurance.
    """

    transfer_step_fracs: tuple[float, ...] = (0.10, 0.25)
    spread_hold: int = 4
    ucb_kappa: float = 1.5
    anneal_eps_max: float = 0.14
    anneal_eps_floor: float = 0.02

    @property
    def anneal_step_u(self) -> float:
        """The large transfer step fraction, which the reducer reads off the annealed schedule."""
        return self.transfer_step_fracs[-1]


class Refit(NamedTuple):
    """Prior and likelihood settings of the Bayesian refit.

    Attributes
    ----------
    prior_sd : tuple of float
        Prior standard deviations in eta-space
        ``(log beta, log alpha, log lambda)``.
    sigma_masked : float
        Likelihood sigma used to mask not-yet-observed waves out of the refit
        model.
    z94 : float
        z-score of a central :math:`94\\%` interval of a Gaussian.
    """

    prior_sd: tuple[float, float, float] = (0.5, 0.3, 0.5)
    sigma_masked: float = 1e6
    z94: float = 1.8808


class WorldSpec(NamedTuple):
    """Calibration targets of a known-truth world, one entry per channel.

    :func:`mmm_loop.worlds.build_world` turns a spec into a world: funded
    channels take their Hill ceiling from the KKT conditions at the targets,
    unfunded ones from ``betas_direct``.

    Attributes
    ----------
    targets : tuple of float
        Oracle spend targets per channel (zero = unfunded).
    alphas : tuple of float
        Hill shape per channel.
    lambdas : tuple of float
        Hill half-saturation per channel.
    deltas : tuple of float
        Geometric adstock retention per channel.
    betas_direct : tuple of float
        Direct ceilings of unfunded channels (ignored where ``targets > 0``).
    mu_star : float
        Common marginal ROAS of funded channels at the oracle spend.
    """

    targets: tuple[float, ...]
    alphas: tuple[float, ...]
    lambdas: tuple[float, ...]
    deltas: tuple[float, ...]
    betas_direct: tuple[float, ...]
    mu_star: float


class ImperfectPrior(NamedTuple):
    """Offsets of the deliberately imperfect prior mean from the truth.

    Attributes
    ----------
    beta_mult : float
        Believed ceilings relative to the truth (:math:`30\\%` low).
    lam_mult : float
        Believed half-saturations relative to the truth (:math:`30\\%` high).
    log_alpha_shrink : float
        Factor that shrinks ``log alpha`` toward 0 (shapes toward 1).
    """

    beta_mult: float = 0.7
    lam_mult: float = 1.3
    log_alpha_shrink: float = 0.7


class Gem(NamedTuple):
    """The never-probed channel of every regime (the hidden gem where it is strong).

    Attributes
    ----------
    channel : int
        Index of ch3, the never-probed channel in every regime.
    prior_sd : tuple of float
        Widened eta-space prior standard deviations of the gem channel in the
        gem and shock regimes (wrong AND wide).
    believed_beta, believed_alpha, believed_lam : float
        The misspecified prior's belief about the gem: weak and expensive (low
        ceiling, roughly linear shape, huge half-saturation) against a truth
        of roughly ``(495, 0.7, 50)``.
    funded_threshold_frac, parked_threshold_frac : float
        Notebook narrative levels for the ORACLE's gem spend, as budget
        fractions. The reducer's per-run gem-funding criterion is the separate
        ``Fleet.gem_funded_mean_frac``.
    """

    channel: int = 2
    prior_sd: tuple[float, float, float] = (1.5, 0.4, 1.8)
    believed_beta: float = 120.0
    believed_alpha: float = 1.0
    believed_lam: float = 2000.0
    funded_threshold_frac: float = 0.15
    parked_threshold_frac: float = 0.05


class Shock(NamedTuple):
    """Default schedule of the shock regime's gem ceiling.

    Attributes
    ----------
    t_shock : int
        First post-shock wave (0-based).
    pre_mult : float
        Pre-shock multiplier of the gem's base ceiling.
    post_mult : float
        Post-shock multiplier of the gem's base ceiling.
    """

    t_shock: int = 26
    pre_mult: float = 0.45
    post_mult: float = 1.7


class SamplerSettings(NamedTuple):
    """MCMC sampler settings of one refit.

    Attributes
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


class Fleet(NamedTuple):
    """Settings of the multi-seed fleet sweep and its reductions.

    Attributes
    ----------
    n_seeds : int
        Number of replications per world in the fleet sweep.
    sampler : SamplerSettings
        The reduced NUTS settings of every refit in the fleet sweep.
    gem_funded_mean_frac : float
        Wave-mean gem spend above this budget fraction counts as funding the
        gem. The reducer's ``funds_gem`` criterion: mean weekly gem spend over
        the year above ``gem_funded_mean_frac * budget`` (12 units on the 600
        budget). The paper's "N of 20 runs" gem-funding counts are insensitive
        to this threshold anywhere between 2% and 15% of the budget.
    prior_width_lambda1_recorded : float
        Historical MCMC estimate of the prior :math:`94\\%` width of
        ``lambda_1``. Measured once on the fleet box from a
        ``tune = draws = 200``, 4-chain prior fit at seed 1000: a Monte Carlo
        estimate with roughly :math:`\\pm 5\\%` standard error, and about
        :math:`4\\%` below the exact lognormal closed form (112.87,
        ``Regime.prior_width_lambda1``) that the report now uses as the
        blur-removed denominator. Kept only as provenance for artifacts
        produced before the switch;
        ``python -m mmm_loop.report --recompute-prior-width`` re-measures the
        MCMC estimate as a cross-check.
    """

    n_seeds: int = 20
    sampler: SamplerSettings = SamplerSettings(chains=4, tune=200, draws=200)
    gem_funded_mean_frac: float = 0.02
    prior_width_lambda1_recorded: float = 108.21


class Bau(NamedTuple):
    """Truth and horizons of the business-as-usual data and MMM demo.

    Attributes
    ----------
    t_bau : int
        Weeks of business-as-usual history (two years).
    intercept_true : float
        True baseline revenue per week.
    y_sigma_true : float
        True aggregate observation noise of weekly revenue.
    season_amplitude : float
        True seasonality amplitude, clamped onto the first yearly Fourier mode.
    h_opt : int
        Optimization horizon (weeks) of the budget-optimizer demo.
    """

    t_bau: int = 104
    intercept_true: float = 400.0
    y_sigma_true: float = 60.0
    season_amplitude: float = 80.0
    h_opt: int = 8


class MoveSize(NamedTuple):
    """The frozen posterior behind the paper's move-size panel.

    Attributes
    ----------
    history_weeks : int
        Posterior vintage of the move-size panel: one quarter of the greedy
        loop.
    seed : int
        Refit seed of the move-size panel's posterior.
    sampler : SamplerSettings
        NUTS settings of the move-size refit.
    """

    history_weeks: int = 13
    seed: int = 20260730
    sampler: SamplerSettings = SamplerSettings(chains=4, tune=500, draws=500)


MARKET: Final = Market()
"""The simulated media market."""

SEEDS: Final = Seeds()
"""Seeds of the random streams."""

ALLOCATOR: Final = Allocator()
"""Settings of the budget allocator."""

EXPLORATION: Final = Exploration()
"""Settings of the exploration policies."""

REFIT: Final = Refit()
"""Prior and likelihood settings of the refit."""

STATIONARY_WORLD: Final = WorldSpec(
    targets=(170.0, 230.0, 0.0, 80.0, 60.0, 60.0),
    alphas=(0.8, 3.0, 1.5, 0.9, 0.7, 2.0),
    lambdas=(40.0, 160.0, 300.0, 80.0, 120.0, 60.0),
    deltas=(0.6, 0.4, 0.5, 0.3, 0.5, 0.2),
    betas_direct=(0.0, 0.0, 180.0, 0.0, 0.0, 0.0),
    mu_star=0.5,
)
"""The stationary world: ch1 far up its plateau, ch2 past its S-threshold, ch3 dark."""

GEM_WORLD: Final = WorldSpec(
    targets=(140.0, 180.0, 150.0, 50.0, 40.0, 40.0),
    alphas=(0.8, 3.0, 0.7, 0.9, 0.7, 2.0),
    lambdas=(40.0, 160.0, 50.0, 80.0, 120.0, 60.0),
    deltas=(0.6, 0.4, 0.5, 0.3, 0.5, 0.2),
    betas_direct=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    mu_star=0.5,
)
"""The world of the gem and shock regimes: ch3 is the most efficient channel."""

IMPERFECT_PRIOR: Final = ImperfectPrior()
"""Offsets of the imperfect prior mean."""

GEM: Final = Gem()
"""The never-probed channel."""

SHOCK: Final = Shock()
"""Default schedule of the shock regime."""

FLEET: Final = Fleet()
"""Settings of the fleet sweep and its reductions."""

BAU: Final = Bau()
"""Truth and horizons of the business-as-usual demo."""

MOVE_SIZE: Final = MoveSize()
"""The frozen move-size posterior."""


def fast_mode() -> bool:
    """Whether the fast (smoke) execution mode is active.

    Reads the ``MMM_LOOP_FAST`` environment variable at call time, never at
    import time, so a test or notebook can toggle it without re-importing.

    Returns
    -------
    bool
        True when ``MMM_LOOP_FAST=1`` is set in the environment.
    """
    return os.environ.get(Env.FAST, "0") == "1"


def loop_settings() -> SamplerSettings:
    """Sampler settings for featured (non-sweep) loop runs.

    Returns
    -------
    SamplerSettings
        ``(2, 200, 200)`` in fast mode, ``(4, 500, 500)`` otherwise. The fleet
        sweep does not use these; it always runs at the reduced
        ``FLEET.sampler`` settings.
    """
    if fast_mode():
        return SamplerSettings(chains=2, tune=200, draws=200)
    return SamplerSettings(chains=4, tune=500, draws=500)
