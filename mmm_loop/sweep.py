"""Multi-seed fleet sweep: replicate the closed-loop year across seeds.

Command line (via the pixi task, which also pins BLAS to one thread and the
Agg matplotlib backend BEFORE python starts; thread counts must be set before
numpy loads to take effect):

.. code-block:: shell

   pixi run sweep --world gem --seeds 0-19 --out results

One seed of one world runs all eight policies through
:func:`mmm_loop.loop.run_loop` at the reduced sweep sampler settings
(``FLEET.sampler.chains`` chains, ``FLEET.sampler.tune`` tuning steps and
``FLEET.sampler.draws`` draws), sharing a single
compiled sampler, and writes one artifact pickle via
:mod:`mmm_loop.artifacts`. The committed fleet was produced by exactly this
procedure; the seed formulas below are its reproducibility contract:

.. math::

   \\text{seed\\_base} = 1000 (k + 1) + 100000 s, \\quad
   \\text{noise} = 53 + 1000 s, \\quad
   \\text{act} = 65 + 1000 s,

with ``k`` the policy index in :data:`mmm_loop.explore.POLICY_ORDER` and
``s`` the seed (replication) index. Seed 0 replays the featured run's seeds.

References
----------
.. [1] ``data/fleet/README.md`` for the committed fleet's provenance.
"""

import argparse
import time
from pathlib import Path

from mmm_loop.constants import FLEET, SEEDS
from mmm_loop.estimate import RefitSampler, Sampler
from mmm_loop.explore import POLICY_MENU, POLICY_ORDER
from mmm_loop.loop import RunRecord, run_loop
from mmm_loop.names import Dir, File, PolicyLabel, RegimeName, RunKey
from mmm_loop.worlds import Regime

from mmm_loop import artifacts, worlds  # isort: skip

WORLD_FACTORIES = {
    RegimeName.STATIONARY: worlds.stationary,
    RegimeName.GEM: worlds.gem,
    RegimeName.SHOCK: worlds.shock,
}


def sweep_seeds(policy_index: int, seed_index: int) -> tuple[int, int, int]:
    """The sweep's seed formulas.

    Parameters
    ----------
    policy_index : int
        Index ``k`` of the policy in :data:`mmm_loop.explore.POLICY_ORDER`.
    seed_index : int
        Replication index ``s``.

    Returns
    -------
    tuple of int
        ``(seed_base, noise_seed, act_seed)``.
    """
    return (
        1_000 * (policy_index + 1) + 100_000 * seed_index,
        SEEDS.noise + 1_000 * seed_index,
        SEEDS.act + 1_000 * seed_index,
    )


def run_seed(
    regime: Regime,
    seed_index: int,
    *,
    tune: int = FLEET.sampler.tune,
    draws: int = FLEET.sampler.draws,
    chains: int = FLEET.sampler.chains,
    sampler: Sampler | None = None,
) -> dict[str, RunRecord]:
    """Run all eight policies for one replication of one world.

    Parameters
    ----------
    regime : Regime
        The world to replicate.
    seed_index : int
        Replication index ``s``; drives every seed via :func:`sweep_seeds`.
    tune, draws, chains : int
        Sampler settings; defaults are the fleet's reduced settings.
    sampler : Sampler, optional
        Injectable sampler (stubbed in tests). None compiles one
        :class:`~mmm_loop.estimate.RefitSampler` shared by all eight policies.

    Returns
    -------
    dict
        ``{policy_label: run_record}`` in canonical roster order, with bare
        engine labels (artifact format).
    """
    if sampler is None:
        sampler = RefitSampler(regime)
    runs: dict[str, RunRecord] = {}
    for k, label in enumerate(POLICY_ORDER):
        policy, eps = POLICY_MENU[label]
        seed_base, noise_seed, act_seed = sweep_seeds(k, seed_index)
        runs[label] = run_loop(
            regime,
            policy,
            eps=eps,
            seed_base=seed_base,
            noise_seed=noise_seed,
            act_seed=act_seed,
            mcmc_tune=tune,
            mcmc_draws=draws,
            chains=chains,
            sampler=sampler,
        )
    return runs


def parse_seed_spec(spec: str) -> list[int]:
    """Parse a seed specification like ``"3"``, ``"0-19"``, or ``"0,2,7-9"``.

    Parameters
    ----------
    spec : str
        Comma-separated seed indices and inclusive ranges.

    Returns
    -------
    list of int
        The seed indices, in specification order without duplicates.
    """
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return list(dict.fromkeys(seeds))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point of the sweep.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector; None reads ``sys.argv``.

    Returns
    -------
    int
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m mmm_loop.sweep",
        description="Replicate the closed-loop year across seeds and write artifact pickles.",
    )
    parser.add_argument("--world", required=True, choices=sorted(WORLD_FACTORIES))
    parser.add_argument(
        "--seeds",
        default=f"0-{FLEET.n_seeds - 1}",
        help='seed indices, e.g. "3", "0-19", or "0,2,7-9" (default: %(default)s)',
    )
    parser.add_argument(
        "--out", type=Path, default=Path(Dir.RESULTS), help="output root directory"
    )
    parser.add_argument("--tune", type=int, default=FLEET.sampler.tune)
    parser.add_argument("--draws", type=int, default=FLEET.sampler.draws)
    parser.add_argument("--chains", type=int, default=FLEET.sampler.chains)
    args = parser.parse_args(argv)

    regime = WORLD_FACTORIES[args.world]()
    seeds = parse_seed_spec(args.seeds)
    sampler = RefitSampler(regime)
    print(
        f"sweep world={args.world} seeds={seeds} "
        f"(chains={args.chains} tune={args.tune} draws={args.draws})",
        flush=True,
    )
    for s in seeds:
        t0 = time.perf_counter()
        runs = run_seed(
            regime,
            s,
            tune=args.tune,
            draws=args.draws,
            chains=args.chains,
            sampler=sampler,
        )
        path = args.out / args.world / f"{File.SEED_PREFIX}{s}.pkl"
        artifacts.save_seed(path, runs)
        greedy_regret = (
            100
            * runs[PolicyLabel.GREEDY][RunKey.CUM_REGRET][-1]
            / regime.annual_oracle_units
        )
        print(
            f"  seed {s:2d} {time.perf_counter() - t0:6.1f}s | "
            f"greedy regret {greedy_regret:5.2f}% oracle | -> {path}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
