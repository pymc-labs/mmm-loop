"""World, prior, and regime definitions of the adaptive-budget study.

A :class:`World` is a known-truth six-channel media market: Hill response
parameters, adstock retentions, and the calibration targets it was built from.
A :class:`Prior` is the estimator's starting belief in eta-space
:math:`\\eta_c = (\\log \\beta_c, \\log \\alpha_c, \\log \\lambda_c)`. A
:class:`Regime` bundles a world with a prior and the regime-specific structure
(the hidden-gem channel, an optional mid-year shock to the truth, and the
adstock burn-in policy) into the single object the closed loop consumes.

The three named regimes of the white paper are exposed as factories:

- :func:`stationary`: the easy regime; mildly offset prior, fair-share burn-in.
- :func:`gem`: the trapped-greedy regime; one channel (the gem) is secretly the
  most efficient, but the prior is confidently wrong AND wide about it, and the
  adstock burn-in is seeded at the prior-mean allocation so carryover cannot
  reveal the gem for free.
- :func:`shock`: the gem world with a non-stationary truth; the gem's true
  ceiling is modest before the shock week and surges after it.

Worlds are constructed from their Karush-Kuhn-Tucker (KKT) optimality
conditions: at the oracle spend every funded channel has marginal ROAS
:math:`\\mu^*`, so the ceiling solves

.. math:: \\beta_c = \\frac{\\mu^* s^*_c}{\\alpha_c h(s^*_c)(1 - h(s^*_c))},

where :math:`h` is the unit-ceiling Hill response. A channel with target zero
takes its ceiling from ``betas_direct`` instead, set so its maximal marginal
ROAS stays below :math:`\\mu^*` and complementary slackness parks it at zero.

The KKT construction enforces only the FIRST-ORDER conditions, so the targets
are a stationary point of the oracle problem but not necessarily its global
optimum: an S-shaped channel (:math:`\\alpha > 1`) funded below the level where
its average return matches :math:`\\mu^*` is worth defunding entirely even
though its marginal return matches. The stationary world's targets are
globally optimal; the gem and shock worlds' are not (their true oracle defunds
the last S-channel and reallocates), which is why ``oracle_pre``/``oracle_post``
solve with the oracle battery rather than trusting the targets.

References
----------
.. [1] Orduz, J. C. and De Rosa, R. (2026). "Earning and Learning in Marketing
   Mix Models." arXiv:2612.13736. For the world design.
.. [2] Jin, Y., et al. (2017). "Bayesian Methods for Media Mix Modeling with
   Carryover and Shape Effects." For the Hill/adstock parameterization.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mmm_loop.constants import (
    GEM,
    GEM_WORLD,
    IMPERFECT_PRIOR,
    MARKET,
    REFIT,
    SHOCK,
    STATIONARY_WORLD,
)
from mmm_loop.names import CalibrationKey, Dim, RegimeName

PerChannel = ArrayLike | Sequence[float]
"""Per-channel values. ``Sequence[float]`` admits the ``WorldSpec`` tuples,
which beartype does not accept as ``ArrayLike``."""


def _freeze_arrays(instance: "World | Prior | Regime") -> None:
    """Copy every ndarray field of a frozen dataclass and mark it read-only."""
    for f in fields(instance):
        value = getattr(instance, f.name)
        if isinstance(value, np.ndarray):
            frozen = np.array(value, dtype=float)
            frozen.setflags(write=False)
            object.__setattr__(instance, f.name, frozen)


@dataclass(frozen=True, eq=False)
class World:
    """A known-truth media market of Hill-response channels with adstock.

    ``eq=False`` keeps identity comparison: ndarray fields make the generated
    ``__eq__``/``__hash__`` unusable. All array fields are copied and made
    read-only at construction.

    Parameters
    ----------
    beta, alpha, lam : numpy.ndarray
        Hill ceiling, shape, and half-saturation per channel.
    delta : numpy.ndarray
        Geometric adstock retention per channel.
    targets : numpy.ndarray
        Oracle spend targets the world was calibrated to (zero = unfunded).
    mu_star : float
        Common marginal ROAS of funded channels at the oracle spend.
    budget : float
        Weekly budget in spend units.
    sigma : float
        Observation noise standard deviation of weekly per-channel revenue.
    """

    beta: NDArray[np.float64]
    alpha: NDArray[np.float64]
    lam: NDArray[np.float64]
    delta: NDArray[np.float64]
    targets: NDArray[np.float64]
    mu_star: float
    budget: float
    sigma: float

    def __post_init__(self) -> None:
        _freeze_arrays(self)

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return len(self.beta)

    @property
    def channels(self) -> list[str]:
        """Channel labels ``["ch1", ..., "chC"]``."""
        return [f"ch{c + 1}" for c in range(self.n_channels)]

    @property
    def eta_true(self) -> NDArray[np.float64]:
        """True parameters in eta-space, shape ``(n_channels, 3)``."""
        return np.stack(
            [np.log(self.beta), np.log(self.alpha), np.log(self.lam)], axis=-1
        )


@dataclass(frozen=True, eq=False)
class Prior:
    """Starting belief in eta-space: independent Normals per channel/parameter.

    Parameters
    ----------
    m0 : numpy.ndarray
        Prior means, shape ``(n_channels, 3)``.
    sd : numpy.ndarray
        Prior standard deviations, shape ``(n_channels, 3)``. Always a full
        matrix; the stationary regime tiles the shared ``REFIT.prior_sd`` row. Note
        the committed stationary fleet artifacts were produced by a
        mathematically identical model that used a scalar sigma per parameter;
        the unified matrix form changes the compiled graph (and hence exact
        floating-point trajectories of fresh runs) but not the model.
    """

    m0: NDArray[np.float64]
    sd: NDArray[np.float64]

    def __post_init__(self) -> None:
        _freeze_arrays(self)


@dataclass(frozen=True, eq=False)
class Regime:
    """A world plus prior plus regime structure: the closed loop's input.

    Parameters
    ----------
    name : str
        One of ``"stationary"``, ``"gem"``, ``"shock"``.
    world : World
        The base world. In the shock regime this carries the base (calibration)
        truth; the effective truth per wave comes from :meth:`beta_at`.
    prior : Prior
        The estimator's starting belief.
    gem_channel : int
        Index of the never-probed channel (the dark channel in the stationary
        regime, the hidden gem in the harder regimes).
    t_shock : int or None
        First post-shock wave (0-based), or None for a stationary truth.
    beta_pre, beta_post : numpy.ndarray or None
        True ceilings before/after the shock; None unless ``t_shock`` is set.
    burn_in_at_prior_mean : bool
        Whether the adstock burn-in history is seeded at the prior-mean
        allocation (gem and shock) instead of fair share (stationary). This is
        the load-bearing trap mechanism: business as usual before the
        experiment parked the gem, so seeding at fair share would leak gem
        carryover into the first observations and reveal it for free.
    """

    name: str
    world: World
    prior: Prior
    gem_channel: int
    t_shock: int | None
    beta_pre: NDArray[np.float64] | None
    beta_post: NDArray[np.float64] | None
    burn_in_at_prior_mean: bool

    def __post_init__(self) -> None:
        _freeze_arrays(self)

    def beta_at(self, t: int) -> NDArray[np.float64]:
        """True ceilings at wave ``t`` (constant unless the regime shocks).

        Parameters
        ----------
        t : int
            Wave index (0-based).

        Returns
        -------
        numpy.ndarray
            True ceilings per channel, shape ``(n_channels,)``.
        """
        if self.t_shock is None:
            return self.world.beta
        if self.beta_pre is None or self.beta_post is None:
            raise ValueError("a shocked regime must carry beta_pre and beta_post")
        return self.beta_pre if t < self.t_shock else self.beta_post

    def eta_true_at(self, t: int) -> NDArray[np.float64]:
        """True eta-space parameters at wave ``t``.

        Parameters
        ----------
        t : int
            Wave index (0-based).

        Returns
        -------
        numpy.ndarray
            True ``(log beta, log alpha, log lambda)`` per channel, shape
            ``(n_channels, 3)``.
        """
        return np.stack(
            [np.log(self.beta_at(t)), np.log(self.world.alpha), np.log(self.world.lam)],
            axis=-1,
        )

    @cached_property
    def oracle_pre(self) -> tuple[NDArray[np.float64], float]:
        """Oracle allocation and revenue under the (pre-shock) truth."""
        from mmm_loop.allocate import slsqp_allocate

        s, r = slsqp_allocate(
            self.eta_true_at(0),
            self.world.budget,
            multi_start=True,
            maxiter=200,
            oracle_battery=True,
        )
        return s, float(r)

    @cached_property
    def oracle_post(self) -> tuple[NDArray[np.float64], float]:
        """Oracle allocation and revenue under the post-shock truth."""
        if self.t_shock is None:
            return self.oracle_pre
        from mmm_loop.allocate import slsqp_allocate

        s, r = slsqp_allocate(
            self.eta_true_at(self.t_shock),
            self.world.budget,
            multi_start=True,
            maxiter=200,
            oracle_battery=True,
        )
        return s, float(r)

    def oracle_at(self, t: int) -> tuple[NDArray[np.float64], float]:
        """Oracle allocation and revenue at wave ``t``.

        Parameters
        ----------
        t : int
            Wave index (0-based).

        Returns
        -------
        tuple
            ``(s_oracle, r_oracle)``: the pre-shock oracle before ``t_shock``
            (or always, for a stationary truth), the post-shock oracle after.
        """
        if self.t_shock is None or t < self.t_shock:
            return self.oracle_pre
        return self.oracle_post

    @cached_property
    def s_prior_mean(self) -> NDArray[np.float64]:
        """Allocation the optimizer picks on the prior mean (greedy at wave 0)."""
        from mmm_loop.allocate import slsqp_allocate

        s, _ = slsqp_allocate(
            self.prior.m0, self.world.budget, multi_start=True, maxiter=200
        )
        return s

    @cached_property
    def burn_in(self) -> NDArray[np.float64]:
        """Adstock burn-in history, shape ``(MARKET.l_adstock + 1, n_channels)``."""
        n_ch = self.world.n_channels
        if self.burn_in_at_prior_mean:
            return np.tile(self.s_prior_mean, (MARKET.l_adstock + 1, 1))
        return np.full((MARKET.l_adstock + 1, n_ch), self.world.budget / n_ch)

    @property
    def prior_width_lambda1(self) -> float:
        """Exact prior :math:`94\\%` central-interval width of ``lambda_1``.

        The lognormal closed form :math:`2 e^{m} \\sinh(z s)` for the flagship
        channel (the same formula as
        :func:`mmm_loop.estimate.ci_width_lambda_prior`, kept here so the
        report needs no PyMC import). This is the blur-removed denominator;
        the recorded MCMC estimate ``FLEET.prior_width_lambda1_recorded`` sits about
        :math:`4\\%` below it and is kept only as provenance.
        """
        m = float(self.prior.m0[0, 2])
        s = float(self.prior.sd[0, 2])
        return float(np.exp(m + REFIT.z94 * s) - np.exp(m - REFIT.z94 * s))

    @property
    def annual_oracle_units(self) -> float:
        """Oracle revenue units over the simulated year (the dollar anchor)."""
        if self.t_shock is None:
            return MARKET.t_waves * self.oracle_pre[1]
        return (
            self.t_shock * self.oracle_pre[1]
            + (MARKET.t_waves - self.t_shock) * self.oracle_post[1]
        )


def build_world(
    targets: PerChannel,
    alphas: PerChannel,
    lambdas: PerChannel,
    deltas: PerChannel,
    betas_direct: PerChannel,
    mu_star: float,
    budget: float,
    sigma: float,
) -> World:
    """Construct a known-truth world from its KKT conditions, as a ``pm.Model``.

    The unit-ceiling response :math:`h(s^*_c)` is evaluated through the
    ``HillSaturation`` component inside a small PyMC model vectorized over the
    channel dim and realized with ``pm.draw`` (deterministic: the graph has no
    random variables). Funded channels get
    :math:`\\beta_c = \\mu^* s^*_c / (\\alpha_c h (1 - h))`; a channel with
    target zero takes its ceiling from ``betas_direct``.

    Parameters
    ----------
    targets : array_like
        Oracle spend targets per channel (zero = unfunded).
    alphas, lambdas : array_like
        Hill shape and half-saturation per channel.
    deltas : array_like
        Adstock retention per channel.
    betas_direct : array_like
        Direct ceilings of unfunded channels (ignored where ``targets > 0``).
    mu_star : float
        Common marginal ROAS of funded channels at the oracle spend.
    budget : float
        Weekly budget.
    sigma : float
        Observation noise standard deviation.

    Returns
    -------
    World
        The calibrated world.
    """
    from typing import cast

    import pymc as pm
    import pytensor.tensor as pt
    import pytensor.xtensor as ptx
    from pymc_marketing.mmm import HillSaturation

    targets_a, alphas_a, lambdas_a, deltas_a, betas_direct_a = (
        np.asarray(v, dtype=float)
        for v in (targets, alphas, lambdas, deltas, betas_direct)
    )
    funded = targets_a > 0
    s_eval = np.where(funded, targets_a, 1.0)  # dummy spend where unfunded (discarded)
    with pm.Model(coords={Dim.CHANNEL: np.arange(len(targets_a))}) as world_builder:
        s = pm.Data("s_star", s_eval, dims=Dim.CHANNEL)
        a = pm.Data("alpha", alphas_a, dims=Dim.CHANNEL)
        lam = pm.Data("lam", lambdas_a, dims=Dim.CHANNEL)
        pm.Deterministic(
            "h_unit",
            HillSaturation()
            .function(
                ptx.as_xtensor(s, dims=(Dim.CHANNEL,)),
                slope=ptx.as_xtensor(a, dims=(Dim.CHANNEL,)),
                kappa=ptx.as_xtensor(lam, dims=(Dim.CHANNEL,)),
                beta=ptx.as_xtensor(pt.ones_like(a), dims=(Dim.CHANNEL,)),
            )
            .values,
            dims=Dim.CHANNEL,
        )
    h = cast(np.ndarray, pm.draw(world_builder["h_unit"]))
    betas = np.where(
        funded, mu_star * targets_a / (alphas_a * h * (1.0 - h)), betas_direct_a
    )
    return World(
        beta=betas,
        alpha=alphas_a,
        lam=lambdas_a,
        delta=deltas_a,
        targets=targets_a,
        mu_star=mu_star,
        budget=budget,
        sigma=sigma,
    )


def imperfect_prior(world: World) -> NDArray[np.float64]:
    """The deliberately offset prior mean in eta-space, per channel.

    Ceilings are believed :math:`30\\%` low, half-saturations :math:`30\\%`
    high, and shapes shrunk toward 1 (``log alpha`` scaled by 0.7): plausible
    for a team with historical data but no experimentation.

    Parameters
    ----------
    world : World
        The world whose truth the prior is offset from.

    Returns
    -------
    numpy.ndarray
        Prior means, shape ``(n_channels, 3)``.
    """
    m0 = world.eta_true + np.array(
        [np.log(IMPERFECT_PRIOR.beta_mult), 0.0, np.log(IMPERFECT_PRIOR.lam_mult)]
    )
    # shrink log(alpha) toward 0
    m0[:, 1] = IMPERFECT_PRIOR.log_alpha_shrink * world.eta_true[:, 1]
    return m0


def misspecified_prior(world: World, gem: int = GEM.channel) -> NDArray[np.float64]:
    """Mildly offset belief everywhere, confidently WRONG about the gem.

    The gem is believed weak and expensive (low ceiling, roughly linear shape,
    huge half-saturation), fully decoupled from its strong truth, so the
    posterior mean parks it at zero and greedy never probes it.

    Parameters
    ----------
    world : World
        The world whose truth the prior is offset from.
    gem : int, default GEM.channel
        Index of the gem channel.

    Returns
    -------
    numpy.ndarray
        Prior means, shape ``(n_channels, 3)``. The gem row is
        ``[log 120, log 1, log 2000]`` against a truth of roughly
        ``[log 495, log 0.7, log 50]``.
    """
    m0 = imperfect_prior(world)
    m0[gem, 0] = np.log(GEM.believed_beta)  # believed ceiling 120 vs true ~495
    m0[gem, 1] = np.log(GEM.believed_alpha)  # believed ~linear (true alpha 0.7)
    m0[gem, 2] = np.log(GEM.believed_lam)  # believed half-sat 2000 vs true 50
    return m0


def _prior_sd_matrix(n_channels: int, gem: int | None = None) -> NDArray[np.float64]:
    """Tile the shared prior sd row; optionally widen the gem row."""
    sd = np.tile(np.asarray(REFIT.prior_sd, dtype=float), (n_channels, 1))
    if gem is not None:
        sd[gem] = np.asarray(GEM.prior_sd, dtype=float)
    return sd


def _gem_world() -> World:
    """The gem-regime world shared by :func:`gem` and :func:`shock`."""
    return build_world(
        **GEM_WORLD._asdict(), budget=MARKET.budget, sigma=MARKET.sigma_obs
    )


def stationary() -> Regime:
    """The easy regime: mildly offset prior, static truth, fair-share burn-in.

    Channel roles: ch1 far up its plateau (sharp prior conflict), ch2 funded
    just past its S-threshold, ch3 unfunded (the dark channel), ch4 to ch6
    moderately funded concave or S channels.

    Returns
    -------
    Regime
        The stationary regime.
    """
    world = build_world(
        **STATIONARY_WORLD._asdict(), budget=MARKET.budget, sigma=MARKET.sigma_obs
    )
    prior = Prior(m0=imperfect_prior(world), sd=_prior_sd_matrix(world.n_channels))
    return Regime(
        name=RegimeName.STATIONARY,
        world=world,
        prior=prior,
        gem_channel=GEM.channel,
        t_shock=None,
        beta_pre=None,
        beta_post=None,
        burn_in_at_prior_mean=False,
    )


def gem() -> Regime:
    """The trapped-greedy regime: a hidden gem behind a wrong-and-wide prior.

    One channel (ch3, the gem) is truly the most efficient: concave, low
    half-saturation, high ceiling, just over a quarter of the oracle budget
    (the calibration targets put it at 150 of 600, and the certified global
    oracle reallocates to about 161 by defunding the last S-channel). The prior
    believes it weak and expensive, with widened uncertainty, and the adstock
    burn-in is seeded at the prior-mean allocation, so greedy funds the gem at
    roughly zero, never observes it, and never self-corrects.

    Returns
    -------
    Regime
        The gem regime.
    """
    world = _gem_world()
    prior = Prior(
        m0=misspecified_prior(world),
        sd=_prior_sd_matrix(world.n_channels, gem=GEM.channel),
    )
    return Regime(
        name=RegimeName.GEM,
        world=world,
        prior=prior,
        gem_channel=GEM.channel,
        t_shock=None,
        beta_pre=None,
        beta_post=None,
        burn_in_at_prior_mean=True,
    )


def shock(
    t_shock: int = SHOCK.t_shock,
    pre_mult: float = SHOCK.pre_mult,
    post_mult: float = SHOCK.post_mult,
) -> Regime:
    """The moving-market regime: the gem's true ceiling surges mid-year.

    Before wave ``t_shock`` the gem's ceiling is ``pre_mult`` times its base
    calibration; from ``t_shock`` on it is ``post_mult`` times the base. The
    prior and burn-in are the gem regime's, so greedy is blind to both the
    modest early gem and the post-shock surge.

    Parameters
    ----------
    t_shock : int, default 26
        First post-shock wave (0-based).
    pre_mult : float, default 0.45
        Pre-shock multiplier of the gem's base ceiling.
    post_mult : float, default 1.7
        Post-shock multiplier of the gem's base ceiling.

    Returns
    -------
    Regime
        The shock regime.
    """
    world = _gem_world()
    beta_pre = world.beta.copy()
    beta_post = world.beta.copy()
    beta_pre[GEM.channel] = world.beta[GEM.channel] * pre_mult
    beta_post[GEM.channel] = world.beta[GEM.channel] * post_mult
    prior = Prior(
        m0=misspecified_prior(world),
        sd=_prior_sd_matrix(world.n_channels, gem=GEM.channel),
    )
    return Regime(
        name=RegimeName.SHOCK,
        world=world,
        prior=prior,
        gem_channel=GEM.channel,
        t_shock=t_shock,
        beta_pre=beta_pre,
        beta_post=beta_post,
        burn_in_at_prior_mean=True,
    )


def calibration_report(regime: Regime) -> dict[str, float]:
    """Regime calibration facts, formerly asserted at import time.

    Parameters
    ----------
    regime : Regime
        The regime to report on.

    Returns
    -------
    dict of str to float
        Oracle and prior-mean gem spends, the trap thresholds, oracle wave
        revenue (pre and post where the regime shocks), and the true versus
        believed gem ceiling. The funded/parked thresholds here are notebook
        narrative levels for the ORACLE's gem spend; the reducer's per-run
        gem-funding criterion is the separate
        ``constants.FLEET.gem_funded_mean_frac`` (wave-mean spend of a policy).
    """
    gem_ch = regime.gem_channel
    report = {
        CalibrationKey.ORACLE_GEM_SPEND: float(regime.oracle_pre[0][gem_ch]),
        CalibrationKey.PRIOR_MEAN_GEM_SPEND: float(regime.s_prior_mean[gem_ch]),
        CalibrationKey.ORACLE_WAVE_REVENUE: regime.oracle_pre[1],
        CalibrationKey.GEM_FUNDED_THRESHOLD: (
            GEM.funded_threshold_frac * regime.world.budget
        ),
        CalibrationKey.GEM_PARKED_THRESHOLD: (
            GEM.parked_threshold_frac * regime.world.budget
        ),
        CalibrationKey.TRUE_GEM_BETA: float(regime.beta_at(0)[gem_ch]),
        CalibrationKey.BELIEVED_GEM_BETA: float(np.exp(regime.prior.m0[gem_ch, 0])),
    }
    if regime.t_shock is not None:
        report[CalibrationKey.ORACLE_WAVE_REVENUE_POST] = regime.oracle_post[1]
        report[CalibrationKey.ORACLE_GEM_SPEND_POST] = float(
            regime.oracle_post[0][gem_ch]
        )
    return report
