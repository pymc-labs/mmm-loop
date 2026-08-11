"""Tests of the fleet sweep seed formulas, CLI parsing, and per-seed runner."""

import pytest

from mmm_loop import artifacts, sweep
from mmm_loop.explore import POLICY_ORDER


@pytest.mark.parametrize("k", range(8))
@pytest.mark.parametrize("s", [0, 1, 7, 19])
def test_sweep_seed_formulas(k: int, s: int) -> None:
    seed_base, noise_seed, act_seed = sweep.sweep_seeds(k, s)
    assert seed_base == 1_000 * (k + 1) + 100_000 * s
    assert noise_seed == 53 + 1_000 * s
    assert act_seed == 65 + 1_000 * s


def test_seed_zero_replays_featured_seeds() -> None:
    assert sweep.sweep_seeds(0, 0) == (1_000, 53, 65)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("3", [3]),
        ("0-3", [0, 1, 2, 3]),
        ("0,2,7", [0, 2, 7]),
        ("0,2,7-9", [0, 2, 7, 8, 9]),
        ("1,1,2", [1, 2]),
    ],
)
def test_parse_seed_spec(spec: str, expected: list[int]) -> None:
    assert sweep.parse_seed_spec(spec) == expected


def test_world_factories_cover_fleet_worlds() -> None:
    assert set(sweep.WORLD_FACTORIES) == set(artifacts.FLEET_WORLDS)


def test_run_seed_roster_and_artifact_roundtrip(
    stationary_regime, stub_sampler_factory, tmp_path
) -> None:
    runs = sweep.run_seed(
        stationary_regime, 0, sampler=stub_sampler_factory(stationary_regime)
    )
    assert tuple(runs) == POLICY_ORDER  # canonical order preserved in the artifact
    path = tmp_path / "stationary" / "seed_0.pkl"
    artifacts.save_seed(path, runs)
    assert not list(tmp_path.rglob("*.tmp"))  # atomic write left no temp file
    loaded = artifacts.load_seed(path)
    assert tuple(loaded) == POLICY_ORDER


def test_run_seed_uses_per_policy_seeds(
    stationary_regime, stub_sampler_factory
) -> None:
    stub = stub_sampler_factory(stationary_regime)
    sweep.run_seed(stationary_regime, 2, sampler=stub)
    # First call of each policy's loop is the wave-0 prior fit at seed_base.
    prior_fit_seeds = [seed for n_obs, seed in stub.calls if n_obs == 0]
    assert prior_fit_seeds == [sweep.sweep_seeds(k, 2)[0] for k in range(8)]
