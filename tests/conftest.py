"""Shared fixtures of the mmm_loop test suite."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from mmm_loop import worlds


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
