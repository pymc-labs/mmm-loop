"""Adaptive-budget simulation study: MMM plus closed-loop budget allocation.

The package behind the paper "Earning and Learning in Marketing Mix Models"
(Orduz and De Rosa, 2026, arXiv:2612.13736). Modules (import them directly; the
top-level package imports nothing eagerly):

- ``names``: string names shared across modules and artifacts.
- ``constants``: frozen configuration of the study, one ``NamedTuple`` per component.
- ``response``: ground-truth Hill/adstock response functions.
- ``worlds``: world, prior, and regime definitions (stationary, gem, shock).
- ``allocate``: SLSQP budget allocator and oracle.
- ``explore``: the eight budget policies.
- ``estimate``: the Bayesian refit model and sampler.
- ``loop``: the closed plan/act/observe/refit loop.
- ``sweep``: the multi-seed fleet sweep CLI.
- ``artifacts``: per-seed result artifacts and the committed fleet.
- ``evaluate``: reductions from raw runs to the paper's numbers.
- ``figures``: every figure of the paper and the notebooks.
- ``report``: the fleet report CLI (numbers plus paper figures).
- ``paper``: the white-paper claims guard.
- ``bau``: the business-as-usual data generator and MMM demo helpers.
- ``offpolicy``: off-policy evaluation of an unrun budget rule from the exploration log.
"""

from beartype.claw import beartype_this_package

beartype_this_package()

__all__ = [
    "allocate",
    "artifacts",
    "bau",
    "constants",
    "estimate",
    "evaluate",
    "explore",
    "figures",
    "loop",
    "names",
    "offpolicy",
    "paper",
    "report",
    "response",
    "sweep",
    "worlds",
]
