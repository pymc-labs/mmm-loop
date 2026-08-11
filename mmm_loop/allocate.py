"""One-shot budget allocation by SLSQP on the posterior-mean response.

The allocator maximizes the steady-state total response

.. math:: \\max_{s \\ge s_{\\min},\\ \\sum_c s_c = B}
          \\sum_c \\beta_c \\frac{s_c^{\\alpha_c}}{s_c^{\\alpha_c} +
          \\lambda_c^{\\alpha_c}},

with the analytic jacobian from the shared component graph. Because S-shaped
channels (:math:`\\alpha > 1`) create disjoint basins (a channel below its
threshold looks locally worthless), the solver runs a small start battery on
multi-start waves: warm start, fair share, S-channels defunded, and S-channels
funded just past their half-saturation.

References
----------
.. [1] Nocedal, J. and Wright, S. (2006). Numerical Optimization, 2nd ed.
   Chapter 18, for sequential quadratic programming.
.. [2] ``docs/simulation_design.md``, section 4, for the start-battery design.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from mmm_loop.constants import S_MIN_FRAC
from mmm_loop.response import hill_and_marginal
from mmm_loop.worlds import World


def _neg_objective_and_jac(
    s: NDArray[np.float64],
    beta: NDArray[np.float64],
    alpha: NDArray[np.float64],
    lam: NDArray[np.float64],
) -> tuple[np.floating, NDArray[np.float64]]:
    """Negative total response and its jacobian, for the minimizer."""
    value, grad = hill_and_marginal(s, beta, alpha, lam)
    return -value.sum(), -grad


def slsqp_allocate(
    eta_mean: NDArray[np.float64],
    budget: float,
    warm: NDArray[np.float64] | None = None,
    multi_start: bool = False,
    maxiter: int = 50,
) -> tuple[NDArray[np.float64], np.floating]:
    """One-shot allocation: argmax of the posterior-mean steady-state response.

    Parameters
    ----------
    eta_mean : numpy.ndarray
        Eta-space parameters, shape ``(n_channels, 3)``; typically a posterior
        mean, or the truth for oracle allocations.
    budget : float
        Total budget; the equality constraint is ``sum(s) == budget``.
    warm : numpy.ndarray, optional
        Warm start (last wave's solution). Enough on most waves.
    multi_start : bool, default False
        Run the full start battery in addition to the warm start. Always run
        when ``warm`` is None.
    maxiter : int, default 50
        SLSQP iteration cap per start.

    Returns
    -------
    tuple
        ``(s, revenue)``: the best allocation found across starts and the
        (positive) objective value there.
    """
    beta, alpha, lam = np.exp(eta_mean.T)
    n = len(beta)
    s_min = S_MIN_FRAC * budget
    bounds = [(s_min, budget)] * n
    constraints = [
        {
            "type": "eq",
            "fun": lambda s: np.sum(s) - budget,
            "jac": lambda s: np.ones_like(s),
        }
    ]
    # Start battery. A warm start (last wave's solution) is enough on most waves;
    # on multi-start waves we add starts that bracket the S-curve basins, because
    # an S-channel below its threshold looks locally worthless and a single local
    # solve can leave it stranded at zero (or fund it when it should not).
    starts = []
    if warm is not None:
        starts.append(np.clip(warm, s_min, budget))
    if multi_start or warm is None:
        starts.append(np.full(n, budget / n))  # fair share
        s_curve = alpha > 1.0
        if s_curve.any():
            # basin 1: S-channels defunded, budget spread over concave channels
            low = np.where(s_curve, s_min, 0.0)
            low = low + (budget - low.sum()) * np.where(
                s_curve, 0.0, 1.0 / max(1, (~s_curve).sum())
            )
            starts.append(np.clip(low, s_min, budget))
            # basin 2: S-channels funded just past their half-saturation
            high = np.where(s_curve, 1.2 * lam, 0.0)
            rest = budget - high.sum()
            if rest > 0:
                high = high + rest * np.where(
                    s_curve, 0.0, 1.0 / max(1, (~s_curve).sum())
                )
                starts.append(np.clip(high, s_min, budget))
    # A solve that exits unsuccessfully can report a lower objective while
    # violating the budget constraint, so successful exits outrank failed ones;
    # failed solves are a fallback only, and only when their constraint holds.
    results = []
    for x0 in starts:
        x0 = x0 * (budget / x0.sum())  # project the start onto the budget plane
        res = minimize(
            _neg_objective_and_jac,
            x0=np.clip(x0, s_min, budget),
            args=(beta, alpha, lam),
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": maxiter, "ftol": 1e-9},
        )
        results.append(res)
    successful = [res for res in results if res.success]
    pool = successful or [
        res for res in results if abs(np.sum(res.x) - budget) <= 1e-6 * budget
    ]
    if not pool:
        raise RuntimeError(
            "SLSQP failed on every start and no failed solve satisfies the "
            f"budget constraint (budget={budget})"
        )
    best = min(pool, key=lambda res: res.fun)
    return best.x, -best.fun


def oracle_allocation(world: World) -> tuple[NDArray[np.float64], np.floating]:
    """Oracle allocation and revenue under the true parameters.

    Parameters
    ----------
    world : World
        The world whose truth to optimize against.

    Returns
    -------
    tuple
        ``(s_oracle, r_oracle)`` from a full multi-start solve.
    """
    return slsqp_allocate(world.eta_true, world.budget, multi_start=True, maxiter=200)
