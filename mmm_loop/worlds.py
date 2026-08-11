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
.. [1] ``docs/simulation_design.md``, sections 2 and 3, for the world design.
.. [2] Jin, Y., et al. (2017). "Bayesian Methods for Media Mix Modeling with
   Carryover and Shape Effects." For the Hill/adstock parameterization.
"""

from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mmm_loop.constants import BUDGET, L_ADSTOCK, PRIOR_SD, SIGMA_OBS, T_WAVES, Z94

GEM_CHANNEL = 2
"""Index of ch3: the never-probed channel in every regime (the gem where it is secretly strong)."""

GEM_PRIOR_SD = (1.5, 0.4, 1.8)
"""Widened eta-space prior standard deviations of the gem channel (wrong AND wide)."""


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
        matrix; the stationary regime tiles the shared ``PRIOR_SD`` row. Note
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
        """True ceilings at wave ``t`` (constant unless the regime shocks)."""
        if self.t_shock is None:
            return self.world.beta
        if self.beta_pre is None or self.beta_post is None:
            raise ValueError("a shocked regime must carry beta_pre and beta_post")
        return self.beta_pre if t < self.t_shock else self.beta_post

    def eta_true_at(self, t: int) -> NDArray[np.float64]:
        """True eta-space parameters at wave ``t``, shape ``(n_channels, 3)``."""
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
        """Oracle allocation and revenue at wave ``t``."""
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
        """Adstock burn-in history, shape ``(L_ADSTOCK + 1, n_channels)``."""
        n_ch = self.world.n_channels
        if self.burn_in_at_prior_mean:
            return np.tile(self.s_prior_mean, (L_ADSTOCK + 1, 1))
        return np.full((L_ADSTOCK + 1, n_ch), self.world.budget / n_ch)

    @property
    def prior_width_lambda1(self) -> float:
        """Exact prior :math:`94\\%` central-interval width of ``lambda_1``.

        The lognormal closed form :math:`2 e^{m} \\sinh(z s)` for the flagship
        channel (the same formula as
        :func:`mmm_loop.estimate.ci_width_lambda_prior`, kept here so the
        report needs no PyMC import). This is the blur-removed denominator;
        the recorded MCMC estimate ``PRIOR_WIDTH_LAMBDA1_RECORDED`` sits about
        :math:`4\\%` below it and is kept only as provenance.
        """
        m = float(self.prior.m0[0, 2])
        s = float(self.prior.sd[0, 2])
        return float(np.exp(m + Z94 * s) - np.exp(m - Z94 * s))

    @property
    def annual_oracle_units(self) -> float:
        """Oracle revenue units over the simulated year (the dollar anchor)."""
        if self.t_shock is None:
            return T_WAVES * self.oracle_pre[1]
        return (
            self.t_shock * self.oracle_pre[1]
            + (T_WAVES - self.t_shock) * self.oracle_post[1]
        )


def build_world(
    targets: ArrayLike,
    alphas: ArrayLike,
    lambdas: ArrayLike,
    deltas: ArrayLike,
    betas_direct: ArrayLike,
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
    with pm.Model(coords={"channel": np.arange(len(targets_a))}) as world_builder:
        s = pm.Data("s_star", s_eval, dims="channel")
        a = pm.Data("alpha", alphas_a, dims="channel")
        lam = pm.Data("lam", lambdas_a, dims="channel")
        pm.Deterministic(
            "h_unit",
            HillSaturation()
            .function(
                ptx.as_xtensor(s, dims=("channel",)),
                slope=ptx.as_xtensor(a, dims=("channel",)),
                kappa=ptx.as_xtensor(lam, dims=("channel",)),
                beta=ptx.as_xtensor(pt.ones_like(a), dims=("channel",)),
            )
            .values,
            dims="channel",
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
    m0 = world.eta_true + np.array([np.log(0.7), 0.0, np.log(1.3)])
    m0[:, 1] = 0.7 * world.eta_true[:, 1]  # shrink log(alpha) toward 0
    return m0


def misspecified_prior(world: World, gem: int = GEM_CHANNEL) -> NDArray[np.float64]:
    """Mildly offset belief everywhere, confidently WRONG about the gem.

    The gem is believed weak and expensive (low ceiling, roughly linear shape,
    huge half-saturation), fully decoupled from its strong truth, so the
    posterior mean parks it at zero and greedy never probes it.

    Parameters
    ----------
    world : World
        The world whose truth the prior is offset from.
    gem : int, default GEM_CHANNEL
        Index of the gem channel.

    Returns
    -------
    numpy.ndarray
        Prior means, shape ``(n_channels, 3)``. The gem row is
        ``[log 120, log 1, log 2000]`` against a truth of roughly
        ``[log 495, log 0.7, log 50]``.
    """
    m0 = imperfect_prior(world)
    m0[gem, 0] = np.log(120.0)  # believed ceiling 120 vs true ~495
    m0[gem, 1] = np.log(1.0)  # believed ~linear (true alpha 0.7)
    m0[gem, 2] = np.log(2000.0)  # believed half-sat 2000 vs true 50
    return m0


def _prior_sd_matrix(n_channels: int, gem: int | None = None) -> NDArray[np.float64]:
    """Tile the shared prior sd row; optionally widen the gem row."""
    sd = np.tile(np.asarray(PRIOR_SD, dtype=float), (n_channels, 1))
    if gem is not None:
        sd[gem] = np.asarray(GEM_PRIOR_SD, dtype=float)
    return sd


def _gem_world() -> World:
    """The gem-regime world shared by :func:`gem` and :func:`shock`."""
    return build_world(
        targets=[140.0, 180.0, 150.0, 50.0, 40.0, 40.0],
        alphas=[0.8, 3.0, 0.7, 0.9, 0.7, 2.0],
        lambdas=[40.0, 160.0, 50.0, 80.0, 120.0, 60.0],
        deltas=[0.6, 0.4, 0.5, 0.3, 0.5, 0.2],
        betas_direct=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        mu_star=0.5,
        budget=BUDGET,
        sigma=SIGMA_OBS,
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
        targets=[170.0, 230.0, 0.0, 80.0, 60.0, 60.0],
        alphas=[0.8, 3.0, 1.5, 0.9, 0.7, 2.0],
        lambdas=[40.0, 160.0, 300.0, 80.0, 120.0, 60.0],
        deltas=[0.6, 0.4, 0.5, 0.3, 0.5, 0.2],
        betas_direct=[0.0, 0.0, 180.0, 0.0, 0.0, 0.0],
        mu_star=0.5,
        budget=BUDGET,
        sigma=SIGMA_OBS,
    )
    prior = Prior(m0=imperfect_prior(world), sd=_prior_sd_matrix(world.n_channels))
    return Regime(
        name="stationary",
        world=world,
        prior=prior,
        gem_channel=GEM_CHANNEL,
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
        sd=_prior_sd_matrix(world.n_channels, gem=GEM_CHANNEL),
    )
    return Regime(
        name="gem",
        world=world,
        prior=prior,
        gem_channel=GEM_CHANNEL,
        t_shock=None,
        beta_pre=None,
        beta_post=None,
        burn_in_at_prior_mean=True,
    )


def shock(t_shock: int = 26, pre_mult: float = 0.45, post_mult: float = 1.7) -> Regime:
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
    beta_pre[GEM_CHANNEL] = world.beta[GEM_CHANNEL] * pre_mult
    beta_post[GEM_CHANNEL] = world.beta[GEM_CHANNEL] * post_mult
    prior = Prior(
        m0=misspecified_prior(world),
        sd=_prior_sd_matrix(world.n_channels, gem=GEM_CHANNEL),
    )
    return Regime(
        name="shock",
        world=world,
        prior=prior,
        gem_channel=GEM_CHANNEL,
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
        ``constants.GEM_FUNDED_MEAN_FRAC`` (wave-mean spend of a policy).
    """
    gem_ch = regime.gem_channel
    report = {
        "oracle_gem_spend": float(regime.oracle_pre[0][gem_ch]),
        "prior_mean_gem_spend": float(regime.s_prior_mean[gem_ch]),
        "oracle_wave_revenue": regime.oracle_pre[1],
        "gem_funded_threshold": 0.15 * regime.world.budget,
        "gem_parked_threshold": 0.05 * regime.world.budget,
        "true_gem_beta": float(regime.beta_at(0)[gem_ch]),
        "believed_gem_beta": float(np.exp(regime.prior.m0[gem_ch, 0])),
    }
    if regime.t_shock is not None:
        report["oracle_wave_revenue_post"] = regime.oracle_post[1]
        report["oracle_gem_spend_post"] = float(regime.oracle_post[0][gem_ch])
    return report
