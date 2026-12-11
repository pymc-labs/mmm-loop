"""Shared fixtures of the mmm_loop test suite."""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import numpy as np
import pytest

from mmm_loop import artifacts, worlds
from mmm_loop.constants import MARKET


@pytest.fixture(scope="session")
def stationary_regime() -> worlds.Regime:
    """The stationary (easy) regime; session-scoped, arrays are read-only."""
    return worlds.stationary()


@pytest.fixture(scope="session")
def gem_regime() -> worlds.Regime:
    """The trapped-greedy hidden-gem regime."""
    return worlds.gem()


@pytest.fixture(scope="session")
def shock_regime() -> worlds.Regime:
    """The moving-market shock regime."""
    return worlds.shock()


@pytest.fixture(scope="session")
def eta_draws_synthetic(stationary_regime: worlds.Regime) -> np.ndarray:
    """Deterministic pseudo-posterior draws around the stationary truth."""
    rng = np.random.default_rng(1234)
    eta_true = stationary_regime.world.eta_true
    return eta_true[None, :, :] + 0.05 * rng.standard_normal((200, *eta_true.shape))


class StubSampler:
    """A Sampler-conforming double: canned deterministic draws, no MCMC.

    Draws are seeded pseudo-posteriors around the regime's prior mean, so the
    loop's allocator and policies exercise realistic shapes. Every call is
    recorded in ``calls`` as ``(n_obs, seed)``.
    """

    def __init__(
        self, regime: worlds.Regime, n_waves: int = MARKET.t_waves, n_draws: int = 80
    ) -> None:
        self._regime = regime
        self.n_waves = n_waves
        self._n_draws = n_draws
        self.calls: list[tuple[int, int]] = []

    def sample(self, x_hist, y_hist, n_obs, seed, *, tune, draws, chains):
        self.calls.append((n_obs, seed))
        rng = np.random.default_rng(seed)
        m0 = self._regime.prior.m0
        eta = m0[None, :, :] + 0.05 * rng.standard_normal((self._n_draws, *m0.shape))
        return eta, 0


@pytest.fixture
def stub_sampler_factory():
    """Factory of :class:`StubSampler` doubles bound to a regime."""

    def make(regime: worlds.Regime, n_waves: int = MARKET.t_waves) -> StubSampler:
        return StubSampler(regime, n_waves=n_waves)

    return make


@pytest.fixture(scope="session")
def fleet_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The committed fleet, extracted into a session-scoped temp directory."""
    tarball = artifacts.FLEET_TARBALL
    if not tarball.is_file():
        pytest.skip(f"fleet tarball not available: {tarball}")
    return artifacts.ensure_fleet(tmp_path_factory.mktemp("fleet"), tarball=tarball)


@pytest.fixture(scope="session")
def synthetic_runs(stationary_regime: worlds.Regime) -> list[dict[str, dict]]:
    """Two handcrafted seeds of 8-policy run records (pure numpy, no MCMC).

    Shapes and keys match real artifacts; values are seeded noise around
    plausible magnitudes so reductions have non-degenerate statistics.
    """
    from mmm_loop.explore import POLICY_ORDER

    n_ch = stationary_regime.world.n_channels
    n_waves = MARKET.t_waves
    r_oracle = stationary_regime.oracle_pre[1]
    seeds = []
    for s in range(2):
        runs = {}
        for k, label in enumerate(POLICY_ORDER):
            rng = np.random.default_rng(1000 * (k + 1) + s)
            revenue = r_oracle - np.abs(rng.normal(5.0 + 3.0 * k, 2.0, n_waves))
            regret = r_oracle - revenue
            explored = rng.random(n_waves) < (0.1 if k >= 2 else 0.0)
            u_t = np.where(explored, rng.choice([0.10, 0.25], n_waves), 0.0)
            move = np.full((n_waves, 2), -1, dtype=int)
            move[explored] = rng.integers(0, n_ch, (int(explored.sum()), 2))
            runs[label] = {
                "spend": rng.uniform(10.0, 200.0, (n_waves, n_ch)),
                "ci_lambda": np.abs(rng.normal(60.0 - 2.0 * k, 5.0, (n_waves, n_ch))),
                "revenue": revenue,
                "regret": regret,
                "cum_regret": np.cumsum(regret),
                "decision_ok": rng.random(n_waves) < 0.9,
                "divergences": 0,
                "eps_t": np.full(n_waves, 0.10 if k >= 2 else 0.0),
                "u_t": u_t,
                "explored": explored,
                "move": move,
                "x_log": rng.uniform(10.0, 200.0, (n_waves, n_ch)),
                "y_log": rng.normal(100.0, 25.0, (n_waves, n_ch)),
            }
        seeds.append(runs)
    return seeds
