"""The eight closed-loop budget policies and their per-wave decision rule.

Every world runs the SAME eight policies with identical branch logic. The
canonical roster order is load-bearing: the fleet sweep derives each policy's
MCMC seed from its index ``k`` via ``seed_base = 1000 * (k + 1) + 100000 * s``,
so reordering the menu silently changes every result.

The gated explorers perturb the greedy plan with a budget-neutral pairwise
transfer at cadence ``eps`` (roughly 1-in-10 weeks). The directed family aims
that transfer by an information score: for candidate allocation :math:`s` with
posterior predictive revenue draws :math:`r(s)`, the gain is

.. math:: \\sum_c \\log\\!\\left(1 +
          \\frac{\\operatorname{Var}[r_c(s)]}{\\sigma_{\\text{obs}}^2}\\right),

the log volume reduction of an independent-Gaussian approximation to what one
more observation at :math:`s` teaches (a D-optimal-design style score).

The exact ``rng_act`` consumption per policy is part of the reproducibility
contract (it fixes the exploration stream of every committed artifact):

============================  ===============================================
policy key                    ``rng_act`` calls, in order
============================  ===============================================
``greedy``                    none
``thompson``                  one ``integers(n_draws)`` (no gate)
``directed``/``_anneal``      one ``random()`` gate
``ucb_matched``               one ``random()`` gate
``eps_greedy``                gate, then if it passes and any transfer is
                              feasible: one ``integers(len(feasible))``
``thompson_matched``          gate, then if it passes and any transfer is
                              feasible: one ``integers(n_draws)``
============================  ===============================================

``spread`` never reaches :func:`apply_policy`; the loop applies its rotating
fixed-fraction design directly.

References
----------
.. [1] Kasy, M. and Sautmann, A. (2021). "Adaptive Treatment Assignment in
   Experiments for Policy Choice." Econometrica 89(1). For the
   exploration/exploitation framing.
.. [2] Chaloner, K. and Verdinelli, I. (1995). "Bayesian Experimental Design:
   A Review." Statistical Science 10(3). For the information-gain score.
"""

from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

from mmm_loop.allocate import slsqp_allocate
from mmm_loop.constants import EXPLORATION
from mmm_loop.names import PolicyKey, PolicyLabel, RunKey
from mmm_loop.response import hill

POLICY_ORDER: tuple[str, ...] = (
    PolicyLabel.GREEDY,
    PolicyLabel.SPREAD,
    PolicyLabel.EPS_GREEDY,
    PolicyLabel.DIRECTED,
    PolicyLabel.THOMPSON,
    PolicyLabel.UCB,
    PolicyLabel.ANNEALED_DIRECTED,
    PolicyLabel.THOMPSON_MATCHED,
)
"""Canonical roster order; index ``k`` fixes each policy's sweep MCMC seed."""


class PolicySpec(NamedTuple):
    """Decision rule and gate probability of one menu policy.

    Attributes
    ----------
    key : str
        Decision-rule key (a :class:`~mmm_loop.names.PolicyKey` value).
    eps : float
        Gate probability of the gated explorers (0.0 for ungated rules).
    """

    key: str
    eps: float


POLICY_MENU: dict[str, PolicySpec] = {
    PolicyLabel.GREEDY: PolicySpec(PolicyKey.GREEDY, 0.0),
    PolicyLabel.SPREAD: PolicySpec(PolicyKey.SPREAD, 0.0),
    PolicyLabel.EPS_GREEDY: PolicySpec(PolicyKey.EPS_GREEDY, 0.10),
    PolicyLabel.DIRECTED: PolicySpec(PolicyKey.DIRECTED, 0.10),
    PolicyLabel.THOMPSON: PolicySpec(PolicyKey.THOMPSON, 0.0),
    PolicyLabel.UCB: PolicySpec(PolicyKey.UCB_MATCHED, 0.10),
    PolicyLabel.ANNEALED_DIRECTED: PolicySpec(PolicyKey.DIRECTED_ANNEAL, 0.10),
    PolicyLabel.THOMPSON_MATCHED: PolicySpec(PolicyKey.THOMPSON_MATCHED, 0.10),
}
"""Canonical menu shared by every world: label to ``PolicySpec(key, eps)``."""


class PolicyRecord(TypedDict):
    """Per-wave policy log entry (a plain dict at runtime, pickle-safe).

    Keys
    ----
    eps_t : float
        The gate probability in force this wave.
    explored : bool
        Whether a transfer was applied.
    move : tuple of int
        ``(from_channel, to_channel)`` of the transfer, or ``(-1, -1)``.
    u_t : float
        Transfer size as a fraction of the budget, 0.0 if no exploration.
    n_feasible : int
        Size of the feasible transfer menu this wave (0 when the gate did not
        fire or the policy carries no menu); with ``eps_t`` and ``explored``,
        this reconstructs the realized action's propensity for off-policy
        evaluation.
    """

    eps_t: float
    explored: bool
    move: tuple[int, int]
    u_t: float
    n_feasible: int


def anneal_eps(t: int, n_waves: int) -> float:
    """Linear eps schedule from the annealing maximum to its floor, floored.

    The schedule runs from ``EXPLORATION.anneal_eps_max`` at wave 0 to
    ``EXPLORATION.anneal_eps_floor`` at the last wave.

    Parameters
    ----------
    t : int
        Current wave (0-based).
    n_waves : int
        Total waves of the run; the schedule spans ``n_waves - 1`` steps.

    Returns
    -------
    float
        The gate probability at wave ``t``.
    """
    frac = t / (n_waves - 1)
    return max(
        EXPLORATION.anneal_eps_floor,
        EXPLORATION.anneal_eps_max
        + (EXPLORATION.anneal_eps_floor - EXPLORATION.anneal_eps_max) * frac,
    )


def transfer_menu(n_channels: int) -> list[tuple[int, int]]:
    """All ordered channel pairs ``(from, to)`` available for transfers.

    Parameters
    ----------
    n_channels : int
        Number of channels.

    Returns
    -------
    list of tuple of int
        The ``n_channels * (n_channels - 1)`` ordered pairs.
    """
    return [(i, j) for i in range(n_channels) for j in range(n_channels) if i != j]


def spread_design_spend(t: int, n_channels: int, budget: float) -> NDArray[np.float64]:
    """Rotating fixed-fraction reference design (the ``spread`` policy).

    A fixed menu of unequal budget fractions rotates across channels every
    ``EXPLORATION.spread_hold`` weeks, so each channel is eventually observed
    at several distinct spend levels while adstock settles within each hold.

    Parameters
    ----------
    t : int
        Current wave (0-based).
    n_channels : int
        Number of channels.
    budget : float
        Total weekly budget.

    Returns
    -------
    numpy.ndarray
        The designed allocation of wave ``t``; sums to ``budget``.
    """
    raw = np.linspace(0.02, 0.31, n_channels)
    fractions = raw / raw.sum()
    idx = (np.arange(n_channels) + t // EXPLORATION.spread_hold) % n_channels
    return fractions[idx] * budget


def _feasible_transfers(
    s_report: NDArray[np.float64],
    pairs: list[tuple[int, int]],
    steps: list[float],
    budget: float,
) -> list[tuple[int, int, float]]:
    """Budget-neutral pairwise transfers keeping both channels inside [0, B]."""
    return [
        (i, j, step)
        for (i, j) in pairs
        for step in steps
        if s_report[i] - step >= 0.0 and s_report[j] + step <= budget
    ]


def _candidate_grid(
    s_report: NDArray[np.float64], feasible: list[tuple[int, int, float]]
) -> NDArray[np.float64]:
    """Materialize the post-transfer allocations, one row per feasible move."""
    cand = np.tile(s_report, (len(feasible), 1))
    for k, (i, j, step) in enumerate(feasible):
        cand[k, i] -= step
        cand[k, j] += step
    return cand


def apply_policy(
    policy: str,
    eps: float,
    t: int,
    n_waves: int,
    s_report: NDArray[np.float64],
    eta_draws: NDArray[np.float64],
    rng_act: np.random.Generator,
    *,
    budget: float,
    pairs: list[tuple[int, int]],
    steps: list[float],
    sigma_obs: float,
) -> tuple[NDArray[np.float64], PolicyRecord]:
    """Decide the acted allocation for one wave.

    Pure with respect to world state: the only side effect is advancing the
    caller's ``rng_act`` stream, exactly as documented in the module-level
    consumption table (this preserves the committed artifact seeds).

    Parameters
    ----------
    policy : str
        Policy key from :data:`POLICY_MENU` values; ``"spread"`` is rejected
        (the loop applies the spread design itself).
    eps : float
        Gate probability of the gated explorers (ignored by greedy/thompson).
    t : int
        Current wave (0-based); drives the annealed schedule.
    n_waves : int
        Total waves of the run; drives the annealed schedule.
    s_report : numpy.ndarray
        The greedy (reported) allocation of this wave.
    eta_draws : numpy.ndarray
        Posterior draws in eta-space, shape ``(n_draws, n_channels, 3)``.
    rng_act : numpy.random.Generator
        The exploration stream.
    budget : float
        Total weekly budget.
    pairs : list of tuple of int
        Transfer menu from :func:`transfer_menu`.
    steps : list of float
        Transfer step sizes in budget units.
    sigma_obs : float
        Observation noise standard deviation (scales the information gain).

    Returns
    -------
    tuple
        ``(s_act, record)``: the acted allocation and the per-wave
        :class:`PolicyRecord`.
    """
    s_act = s_report.copy()
    eps_t = anneal_eps(t, n_waves) if policy == PolicyKey.DIRECTED_ANNEAL else eps
    record: PolicyRecord = {
        RunKey.EPS_T: eps_t,
        RunKey.EXPLORED: False,
        RunKey.MOVE: (-1, -1),
        RunKey.U_T: 0.0,
        RunKey.N_FEASIBLE: 0,
    }

    if policy == PolicyKey.SPREAD:
        raise ValueError("spread is a fixed design; the world loop applies it")
    if policy == PolicyKey.GREEDY:
        return s_act, record
    if policy == PolicyKey.THOMPSON:
        # Aggressive Thompson: re-solve the WHOLE budget on one posterior draw,
        # every wave (no gate, no capped-slice menu).
        draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
        s_act, _ = slsqp_allocate(draw, budget, warm=s_report)
        return s_act, record

    gated = policy in (
        PolicyKey.EPS_GREEDY,
        PolicyKey.DIRECTED,
        PolicyKey.DIRECTED_ANNEAL,
        PolicyKey.THOMPSON_MATCHED,
        PolicyKey.UCB_MATCHED,
    )
    if not (gated and rng_act.random() < eps_t):
        return s_act, record

    feasible = _feasible_transfers(s_report, pairs, steps, budget)
    record[RunKey.N_FEASIBLE] = len(feasible)
    if not feasible:
        return s_act, record

    if policy == PolicyKey.EPS_GREEDY:
        pick = feasible[rng_act.integers(len(feasible))]
    elif policy == PolicyKey.THOMPSON_MATCHED:
        # Matched-cadence Thompson: same gate + capped-slice menu as directed;
        # score each candidate transfer by total revenue under ONE sampled
        # posterior draw. Thompson's act-on-a-draw analog of UCB optimism at the
        # matched 1-in-10 cadence.
        draw = eta_draws[rng_act.integers(eta_draws.shape[0])]
        cand = _candidate_grid(s_report, feasible)
        r_cand = hill(
            np.clip(cand, 1e-3, None),
            np.exp(draw[:, 0]),
            np.exp(draw[:, 1]),
            np.exp(draw[:, 2]),
        )  # (candidates, channels) under the single sampled world
        pick = feasible[int(np.argmax(r_cand.sum(axis=1)))]
    elif policy == PolicyKey.UCB_MATCHED:
        # Matched-cadence UCB: same gate + menu; score each candidate by
        # optimistic total revenue, sum_c(mean + kappa*sd) over the posterior.
        cand = _candidate_grid(s_report, feasible)
        r_cand = hill(
            np.clip(cand, 1e-3, None)[:, None, :],
            np.exp(eta_draws[None, :, :, 0]),
            np.exp(eta_draws[None, :, :, 1]),
            np.exp(eta_draws[None, :, :, 2]),
        )  # (candidates, draws, channels)
        score = (r_cand.mean(axis=1) + EXPLORATION.ucb_kappa * r_cand.std(axis=1)).sum(
            axis=1
        )
        pick = feasible[int(np.argmax(score))]
    else:
        # directed / directed_anneal: draw-based D-style information gain.
        cand = _candidate_grid(s_report, feasible)
        r_cand = hill(
            np.clip(cand, 1e-3, None)[:, None, :],
            np.exp(eta_draws[None, :, :, 0]),
            np.exp(eta_draws[None, :, :, 1]),
            np.exp(eta_draws[None, :, :, 2]),
        )  # (candidates, draws, channels)
        gain = np.log1p(r_cand.var(axis=1) / sigma_obs**2).sum(axis=1)
        pick = feasible[int(np.argmax(gain))]

    s_act[pick[0]] -= pick[2]
    s_act[pick[1]] += pick[2]
    record[RunKey.EXPLORED] = True
    record[RunKey.MOVE] = (pick[0], pick[1])
    record[RunKey.U_T] = pick[2] / budget
    return s_act, record
