"""Ground-truth response functions of the simulated media world.

The world responds to spend through a Hill saturation curve applied to
adstocked (carryover-smoothed) spend. Both pieces are evaluated through the
actual pymc-marketing component graphs, compiled once with pytensor, so the
world simulator, the oracle, the optimizer's jacobian, and every plot share
the exact math of the components used in the estimation model.

The Hill response of channel :math:`c` at effective spend :math:`x` is

.. math:: r_c(x) = \\beta_c \\frac{x^{\\alpha_c}}{x^{\\alpha_c} +
          \\lambda_c^{\\alpha_c}},

with ceiling :math:`\\beta_c`, shape :math:`\\alpha_c` (concave for
:math:`\\alpha < 1`, S-shaped for :math:`\\alpha > 1`), and half-saturation
:math:`\\lambda_c`. Effective spend is the geometric adstock of the spend
history with per-channel retention :math:`\\delta_c` over ``MARKET.l_adstock + 1``
weeks.

Compilation is lazy: importing this module performs no pytensor work; the
graphs compile on first use and are cached for the process lifetime.

References
----------
.. [1] Jin, Y., Wang, Y., Sun, Y., Chan, D., and Koehler, J. (2017).
   "Bayesian Methods for Media Mix Modeling with Carryover and Shape
   Effects." Google research paper.
.. [2] pymc-marketing documentation, ``HillSaturation`` and
   ``GeometricAdstock`` components.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from mmm_loop.constants import MARKET
from mmm_loop.names import Dim

SpendOrParams = float | int | np.floating | np.integer | NDArray[np.float64]
"""A scalar spend/parameter value or a float array of them."""


@functools.cache
def _compiled() -> tuple[Callable, Callable, Callable]:
    """Compile the component graphs into fast numpy-callable world functions.

    The response ``r(s) = HillSaturation.function(s, slope=alpha, kappa=lam,
    beta)`` and its spend gradient (the marginal ROAS) come from one symbolic
    graph. The xtensor (labeled-dims) graph is lowered to plain tensors before
    ``pt.grad``, which does not traverse xtensor ops directly.

    Returns
    -------
    tuple of callable
        ``(hill_flat, hill_grad_flat, adstock_now_flat)`` compiled pytensor
        functions over flat double vectors.
    """
    import pytensor
    import pytensor.tensor as pt
    import pytensor.xtensor as ptx
    from pymc_marketing.mmm import GeometricAdstock, HillSaturation
    from pytensor.graph import rewrite_graph

    saturation = HillSaturation()
    adstock = GeometricAdstock(l_max=MARKET.l_adstock + 1)

    s, beta, alpha, lam = (pt.dvector(n) for n in ("s", "beta", "alpha", "lam"))
    r: Any = saturation.function(
        ptx.as_xtensor(s, dims=("i",)),
        slope=ptx.as_xtensor(alpha, dims=("i",)),
        kappa=ptx.as_xtensor(lam, dims=("i",)),
        beta=ptx.as_xtensor(beta, dims=("i",)),
    ).values
    r = cast(pt.TensorVariable, rewrite_graph(r, include=("lower_xtensor",)))
    grad = cast(pt.TensorVariable, pt.grad(r.sum(), s))
    f_hill = pytensor.function([s, beta, alpha, lam], r)
    f_hill_grad = pytensor.function([s, beta, alpha, lam], [r, grad])

    hist = pt.dmatrix("history")  # (weeks, channels), oldest week first
    delta = pt.dvector("delta")
    x_now = (
        adstock.function(
            ptx.as_xtensor(hist, dims=("date", Dim.CHANNEL)),
            ptx.as_xtensor(delta, dims=(Dim.CHANNEL,)),
            dim="date",
        )
        .transpose("date", Dim.CHANNEL)
        .values[-1]
    )
    f_adstock_now = pytensor.function([hist, delta], x_now)
    return f_hill, f_hill_grad, f_adstock_now


def hill(
    x: SpendOrParams, beta: SpendOrParams, alpha: SpendOrParams, lam: SpendOrParams
) -> NDArray[np.float64]:
    """Hill saturation response, broadcasting over spends and parameters.

    Parameters
    ----------
    x : array_like
        Effective (adstocked) spend; any shape broadcastable with the
        parameters.
    beta, alpha, lam : array_like
        Ceiling, shape, and half-saturation parameters.

    Returns
    -------
    numpy.ndarray
        Response :math:`\\beta x^\\alpha / (x^\\alpha + \\lambda^\\alpha)`
        with the broadcast shape of the inputs.
    """
    x, beta, alpha, lam = np.broadcast_arrays(
        np.asarray(x, dtype=float), beta, alpha, lam
    )
    r = _compiled()[0](x.ravel(), beta.ravel(), alpha.ravel(), lam.ravel())
    return r.reshape(x.shape)


def hill_and_marginal(
    s: SpendOrParams, beta: SpendOrParams, alpha: SpendOrParams, lam: SpendOrParams
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Response and its spend gradient, both from the component graph.

    Parameters
    ----------
    s : array_like
        Spend; any shape broadcastable with the parameters.
    beta, alpha, lam : array_like
        Hill parameters.

    Returns
    -------
    tuple of numpy.ndarray
        ``(r, dr_ds)``: the response and its gradient with respect to spend
        (the marginal ROAS), both with the broadcast input shape.
    """
    s, beta, alpha, lam = np.broadcast_arrays(
        np.asarray(s, dtype=float), beta, alpha, lam
    )
    r, grad = _compiled()[1](s.ravel(), beta.ravel(), alpha.ravel(), lam.ravel())
    return r.reshape(s.shape), grad.reshape(s.shape)


def marginal_roas(
    s: SpendOrParams, beta: SpendOrParams, alpha: SpendOrParams, lam: SpendOrParams
) -> NDArray[np.float64]:
    """Marginal ROAS :math:`dr/ds` at spend ``s``, by automatic differentiation.

    Parameters
    ----------
    s : array_like
        Spend; any shape broadcastable with the parameters.
    beta, alpha, lam : array_like
        Hill parameters.

    Returns
    -------
    numpy.ndarray
        The spend gradient of the response, broadcast input shape.
    """
    return hill_and_marginal(s, beta, alpha, lam)[1]


def adstock_now(
    history: NDArray[np.float64], delta: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Current-week effective spend from the geometric adstock of the history.

    Parameters
    ----------
    history : numpy.ndarray
        Spend history of shape ``(MARKET.l_adstock + 1, n_channels)``, oldest week
        first, newest (current) week last.
    delta : numpy.ndarray
        Per-channel retention rates in ``[0, 1)``.

    Returns
    -------
    numpy.ndarray
        Effective spend of the current week per channel, the normalized
        geometric adstock
        :math:`x_t = \\sum_{l=0}^{L} \\delta^l s_{t-l} \\big/
        \\sum_{l=0}^{L} \\delta^l`
        exactly as the pymc-marketing ``GeometricAdstock`` component computes
        it (weights sum to one, so constant spend passes through unchanged).
    """
    return _compiled()[2](history, delta)
