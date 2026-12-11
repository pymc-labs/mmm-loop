"""Tests of the compiled world response functions."""

import numpy as np
import pytest

from mmm_loop import response, worlds
from mmm_loop.constants import MARKET

STATIONARY_ALPHAS = [0.8, 3.0, 1.5, 0.9, 0.7, 2.0]
STATIONARY_LAMBDAS = [40.0, 160.0, 300.0, 80.0, 120.0, 60.0]


@pytest.mark.parametrize(
    ("alpha", "lam"), list(zip(STATIONARY_ALPHAS, STATIONARY_LAMBDAS))
)
def test_half_saturation_identity(alpha: float, lam: float) -> None:
    beta = 250.0
    assert response.hill(lam, beta, alpha, lam) == pytest.approx(beta / 2, rel=1e-9)


def test_zero_spend_zero_response() -> None:
    r = response.hill(0.0, 250.0, 1.5, 100.0)
    assert r == pytest.approx(0.0, abs=1e-12)


def test_monotone_in_spend(stationary_regime: worlds.Regime) -> None:
    w = stationary_regime.world
    s = np.linspace(0.0, 600.0, 50)
    for c in range(w.n_channels):
        r = response.hill(s, w.beta[c], w.alpha[c], w.lam[c])
        assert np.all(np.diff(r) > -1e-12)
        assert r[-1] < w.beta[c]  # below the ceiling


def test_broadcasting_shapes(stationary_regime: worlds.Regime) -> None:
    w = stationary_regime.world
    cand = np.full((7, 1, w.n_channels), 100.0)
    eta = np.tile(w.eta_true, (11, 1, 1))  # (draws, C, 3)
    r = response.hill(
        cand,
        np.exp(eta[None, :, :, 0]),
        np.exp(eta[None, :, :, 1]),
        np.exp(eta[None, :, :, 2]),
    )
    assert r.shape == (7, 11, w.n_channels)


@pytest.mark.parametrize("channel", range(6))
def test_gradient_matches_central_differences(
    stationary_regime: worlds.Regime, channel: int
) -> None:
    w = stationary_regime.world
    beta, alpha, lam = w.beta[channel], w.alpha[channel], w.lam[channel]
    s = np.linspace(5.0, 400.0, 25)
    _, grad = response.hill_and_marginal(s, beta, alpha, lam)
    eps = 1e-5
    numeric = (
        response.hill(s + eps, beta, alpha, lam)
        - response.hill(s - eps, beta, alpha, lam)
    ) / (2 * eps)
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-8)
    assert np.array_equal(response.marginal_roas(s, beta, alpha, lam), grad)


def test_adstock_matches_geometric_convolution(
    stationary_regime: worlds.Regime,
) -> None:
    w = stationary_regime.world
    rng = np.random.default_rng(7)
    history = rng.uniform(20.0, 200.0, size=(MARKET.l_adstock + 1, w.n_channels))
    x = response.adstock_now(history, w.delta)
    lags = np.arange(MARKET.l_adstock + 1)  # 0 = current week
    weights = w.delta[None, :] ** lags[:, None]  # (lag, channel)
    expected = (history[::-1] * weights).sum(axis=0) / weights.sum(axis=0)
    np.testing.assert_allclose(x, expected, rtol=1e-9)


def test_adstock_no_carryover_returns_current_week() -> None:
    history = np.arange(7.0 * 3).reshape(7, 3)
    x = response.adstock_now(history, np.zeros(3))
    np.testing.assert_allclose(x, history[-1])


def test_adstock_reallocation_does_not_conserve_effective_spend() -> None:
    # Normalized geometric adstock conserves effective spend only on constant
    # paths: switching the whole budget from the slowest-decay channel to the
    # fastest realizes the old channel's tail on top of the new channel's
    # immediate weight. This is why the steady-state oracle is not a weekly
    # upper bound.
    world = worlds.gem().world
    history = np.zeros((7, world.n_channels))
    history[:, 0] = world.budget  # delta = 0.6, all budget for six weeks
    switched = np.vstack([history[1:], np.zeros((1, world.n_channels))])
    switched[-1, 5] = world.budget  # delta = 0.2 channel gets the whole budget
    assert response.adstock_now(switched, world.delta).sum() == pytest.approx(
        833.09, abs=0.05
    )
    steady = response.adstock_now(history, world.delta).sum()
    assert steady == pytest.approx(world.budget, abs=1e-9)
