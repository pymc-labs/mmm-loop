"""Bayesian refit of the channel response curves inside the closed loop.

Each wave the loop refits a matched Hill model to the accumulated
``(effective spend, revenue)`` history. The model is the estimation-side twin
of the world in :mod:`mmm_loop.response`: independent LogNormal beliefs per
channel over :math:`(\\beta_c, \\alpha_c, \\lambda_c)`, expressed as Normals in
eta-space, with a Gaussian likelihood of known observation noise.

To keep one compiled sampler serving all waves, the model is built at a fixed
number of waves and future observations are masked out of the likelihood by
giving them a huge noise sigma (``REFIT.sigma_masked``): a masked row contributes a
constant to the log density, so the posterior equals the one conditioned only
on the observed rows.

Compilation is lazy and cached per :class:`RefitSampler` instance; importing
this module compiles nothing.

References
----------
.. [1] Jin, Y., et al. (2017). "Bayesian Methods for Media Mix Modeling with
   Carryover and Shape Effects." For the Hill response parameterization.
.. [2] Orduz, J. C. and De Rosa, R. (2026). "Earning and Learning in Marketing
   Mix Models." arXiv:2612.13736. For the refit cadence.
"""

from functools import cached_property
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from mmm_loop.constants import FLEET, MARKET, REFIT
from mmm_loop.names import Dim, Var
from mmm_loop.worlds import Prior, Regime

if TYPE_CHECKING:
    import pymc


def make_refit_model(prior: Prior, n_waves: int, channels: list[str]) -> "pymc.Model":
    """Build the masked-likelihood Hill refit model.

    Parameters
    ----------
    prior : Prior
        Eta-space prior means and standard deviations, shape ``(C, 3)`` each.
    n_waves : int
        Fixed number of observation rows the model is compiled for.
    channels : list of str
        Channel coordinate labels.

    Returns
    -------
    pymc.Model
        The model, with ``x_obs``, ``y_obs``, and ``sigma_vec`` as mutable
        data. Rows with ``sigma_vec = REFIT.sigma_masked`` are effectively removed
        from the likelihood.
    """
    import pymc as pm
    import pytensor.tensor as pt
    import pytensor.xtensor as ptx
    from pymc_marketing.mmm import HillSaturation

    n_channels = len(channels)
    coords = {Dim.CHANNEL: channels, Dim.OBS: np.arange(n_waves)}
    with pm.Model(coords=coords) as model:
        x = pm.Data(
            Var.X_OBS, np.ones((n_waves, n_channels)), dims=(Dim.OBS, Dim.CHANNEL)
        )
        y = pm.Data(
            Var.Y_OBS, np.zeros((n_waves, n_channels)), dims=(Dim.OBS, Dim.CHANNEL)
        )
        sigma_vec = pm.Data(
            Var.SIGMA_VEC, np.full(n_waves, REFIT.sigma_masked), dims=Dim.OBS
        )
        log_beta = pm.Normal(
            Var.LOG_BETA, mu=prior.m0[:, 0], sigma=prior.sd[:, 0], dims=Dim.CHANNEL
        )
        log_alpha = pm.Normal(
            Var.LOG_ALPHA, mu=prior.m0[:, 1], sigma=prior.sd[:, 1], dims=Dim.CHANNEL
        )
        log_lambda = pm.Normal(
            Var.LOG_LAMBDA, mu=prior.m0[:, 2], sigma=prior.sd[:, 2], dims=Dim.CHANNEL
        )
        saturation = HillSaturation().function(
            ptx.as_xtensor(x, dims=(Dim.OBS, Dim.CHANNEL)),
            slope=ptx.as_xtensor(pt.exp(log_alpha), dims=(Dim.CHANNEL,)),
            kappa=ptx.as_xtensor(pt.exp(log_lambda), dims=(Dim.CHANNEL,)),
            beta=ptx.as_xtensor(pt.exp(log_beta), dims=(Dim.CHANNEL,)),
        )
        mu = saturation.transpose(Dim.OBS, Dim.CHANNEL).values
        pm.Normal(
            "y",
            mu=mu,
            sigma=sigma_vec[:, None],  # ty: ignore[not-subscriptable]
            observed=y,
            dims=(Dim.OBS, Dim.CHANNEL),
        )
    return model


@runtime_checkable
class Sampler(Protocol):
    """The refit interface the loop consumes (test doubles conform to this)."""

    n_waves: int

    def sample(
        self,
        x_hist: NDArray[np.float64],
        y_hist: NDArray[np.float64],
        n_obs: int,
        seed: int,
        *,
        tune: int,
        draws: int,
        chains: int,
    ) -> tuple[NDArray[np.float64], int]:
        """Sample the posterior given the first ``n_obs`` history rows.

        Parameters
        ----------
        x_hist, y_hist : numpy.ndarray
            Effective-spend and revenue history, shape ``(>= n_obs, C)``.
        n_obs : int
            Number of observed rows; later rows are masked out.
        seed : int
            Sampler seed.
        tune, draws, chains : int
            Sampler settings.

        Returns
        -------
        tuple
            ``(eta_draws, n_divergences)`` with ``eta_draws`` of shape
            ``(n_draws, C, 3)``.
        """
        ...


class RefitSampler:
    """Nutpie-compiled sampler of the masked Hill refit model.

    Construction stores the regime and shape only; the nutpie compilation of
    the PyMC model happens on the first :meth:`sample` call and is cached for
    the sampler's lifetime.

    Parameters
    ----------
    regime : Regime
        Supplies the prior and channel labels.
    n_waves : int, default MARKET.t_waves
        Fixed observation-row count of the compiled model. Must equal the
        ``n_waves`` of any loop this sampler serves.
    """

    def __init__(self, regime: Regime, n_waves: int = MARKET.t_waves) -> None:
        self._regime = regime
        self.n_waves = n_waves

    @cached_property
    def _compiled(self):
        import nutpie

        model = make_refit_model(
            self._regime.prior, self.n_waves, self._regime.world.channels
        )
        return nutpie.compile_pymc_model(model)

    def sample(
        self,
        x_hist: NDArray[np.float64],
        y_hist: NDArray[np.float64],
        n_obs: int,
        seed: int,
        *,
        tune: int,
        draws: int,
        chains: int,
    ) -> tuple[NDArray[np.float64], int]:
        """Refit the curves to the first ``n_obs`` rows of the history.

        Parameters
        ----------
        x_hist, y_hist : numpy.ndarray
            Effective-spend and revenue history, shape ``(>= n_obs, C)``.
        n_obs : int
            Number of observed rows; later rows are masked out.
        seed : int
            Sampler seed.
        tune, draws, chains : int
            NUTS settings (``target_accept = 0.9`` is fixed).

        Returns
        -------
        tuple
            ``(eta_draws, n_divergences)`` with ``eta_draws`` of shape
            ``(chains * draws, C, 3)`` stacking
            ``(log_beta, log_alpha, log_lambda)`` per channel.
        """
        import nutpie

        n_ch = self._regime.world.n_channels
        x_pad = np.ones((self.n_waves, n_ch))
        y_pad = np.zeros((self.n_waves, n_ch))
        x_pad[:n_obs] = x_hist[:n_obs]
        y_pad[:n_obs] = y_hist[:n_obs]
        sigma_vec = np.full(self.n_waves, REFIT.sigma_masked)
        sigma_vec[:n_obs] = self._regime.world.sigma
        trace = nutpie.sample(
            self._compiled.with_data(
                **{Var.X_OBS: x_pad, Var.Y_OBS: y_pad, Var.SIGMA_VEC: sigma_vec}
            ),
            chains=chains,
            tune=tune,
            draws=draws,
            target_accept=0.9,
            seed=seed,
            progress_bar=False,
        )
        eta_draws = np.stack(
            [
                trace.posterior[Var.LOG_BETA].to_numpy().reshape(-1, n_ch),
                trace.posterior[Var.LOG_ALPHA].to_numpy().reshape(-1, n_ch),
                trace.posterior[Var.LOG_LAMBDA].to_numpy().reshape(-1, n_ch),
            ],
            axis=-1,
        )
        n_div = int(trace.sample_stats[Var.DIVERGING].sum().item())
        return eta_draws, n_div


def ci_width_lambda_prior(
    m_lam: NDArray[np.float64], sd_lam: NDArray[np.float64], z: float = REFIT.z94
) -> NDArray[np.float64]:
    """Closed-form prior :math:`94\\%` interval width of the half-saturation.

    For :math:`\\log \\lambda \\sim \\text{Normal}(m, s)` the central interval
    width of :math:`\\lambda` is

    .. math:: e^{m + z s} - e^{m - z s} = 2 e^{m} \\sinh(z s).

    Parameters
    ----------
    m_lam, sd_lam : numpy.ndarray
        Prior mean and standard deviation of ``log lambda``.
    z : float, default REFIT.z94
        z-score of the central interval.

    Returns
    -------
    numpy.ndarray
        The interval widths, elementwise.
    """
    return np.exp(m_lam + z * sd_lam) - np.exp(m_lam - z * sd_lam)


def prior_width_lambda1(
    regime: Regime,
    *,
    seed: int = 1000,
    tune: int = FLEET.sampler.tune,
    draws: int = FLEET.sampler.draws,
    chains: int = FLEET.sampler.chains,
) -> float:
    """MCMC estimate of the prior :math:`94\\%` width of ``lambda_1``.

    Reproduces the fleet report's measurement: a zero-observation refit (all
    rows masked) sampled at the reduced sweep settings, reduced to the 3rd to
    97th percentile gap of :math:`\\lambda_1 = e^{\\log \\lambda_1}`. A Monte
    Carlo estimate with roughly :math:`\\pm 5\\%` standard error at the default
    settings; the recorded value used by the committed artifacts is
    ``FLEET.prior_width_lambda1_recorded``.

    Parameters
    ----------
    regime : Regime
        The regime whose prior is measured.
    seed, tune, draws, chains : int
        Sampler settings; the defaults match the fleet report.

    Returns
    -------
    float
        The estimated width.
    """
    n_ch = regime.world.n_channels
    sampler = RefitSampler(regime)
    eta_draws, _ = sampler.sample(
        np.zeros((MARKET.t_waves, n_ch)),
        np.zeros((MARKET.t_waves, n_ch)),
        0,
        seed,
        tune=tune,
        draws=draws,
        chains=chains,
    )
    lam_draws = np.exp(eta_draws[:, 0, 2])
    q_lo, q_hi = np.quantile(lam_draws, [0.03, 0.97])
    return float(q_hi - q_lo)
