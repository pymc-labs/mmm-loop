"""Tests of the refit model and sampler."""

import numpy as np
import pytest

from mmm_loop import estimate, worlds
from mmm_loop.constants import REFIT


@pytest.mark.parametrize("n_waves", [5, 52])
def test_make_refit_model_shapes(gem_regime: worlds.Regime, n_waves: int) -> None:
    model = estimate.make_refit_model(
        gem_regime.prior, n_waves, gem_regime.world.channels
    )
    channel_coords, obs_coords = model.coords["channel"], model.coords["obs"]
    assert channel_coords is not None and obs_coords is not None
    assert set(channel_coords) == set(gem_regime.world.channels)
    assert len(obs_coords) == n_waves
    names = {rv.name for rv in model.free_RVs}
    assert names == {"log_beta", "log_alpha", "log_lambda"}
    assert model["x_obs"].get_value().shape == (n_waves, 6)
    assert model["sigma_vec"].get_value()[0] == REFIT.sigma_masked


def test_ci_width_lambda_prior_closed_form() -> None:
    m = np.array([np.log(40.0), np.log(300.0)])
    sd = np.array([0.5, 0.5])
    width = estimate.ci_width_lambda_prior(m, sd)
    expected = np.exp(m + REFIT.z94 * sd) - np.exp(m - REFIT.z94 * sd)
    np.testing.assert_allclose(width, expected)
    np.testing.assert_allclose(width, 2.0 * np.exp(m) * np.sinh(REFIT.z94 * sd))


def test_prior_width_matches_estimate_helper() -> None:
    regime = worlds.stationary()
    widths = estimate.ci_width_lambda_prior(
        regime.prior.m0[:, 2], regime.prior.sd[:, 2]
    )
    assert regime.prior_width_lambda1 == pytest.approx(float(widths[0]))


def test_refit_sampler_is_lazy(gem_regime: worlds.Regime) -> None:
    sampler = estimate.RefitSampler(gem_regime, n_waves=5)
    assert "_compiled" not in vars(sampler)  # nutpie compile deferred to first sample
    assert sampler.n_waves == 5


def test_stub_conforms_to_sampler_protocol(stub_sampler_factory, gem_regime) -> None:
    stub = stub_sampler_factory(gem_regime, n_waves=5)
    assert isinstance(stub, estimate.Sampler)


@pytest.mark.slow
class TestSampling:
    def test_tiny_sample_shapes_and_determinism(
        self, gem_regime: worlds.Regime
    ) -> None:
        sampler = estimate.RefitSampler(gem_regime, n_waves=5)
        rng = np.random.default_rng(3)
        x = rng.uniform(20.0, 200.0, (5, 6))
        y = rng.normal(100.0, 25.0, (5, 6))
        eta, n_div = sampler.sample(x, y, 3, 777, tune=25, draws=25, chains=2)
        assert eta.shape == (2 * 25, 6, 3)
        assert np.all(np.isfinite(eta))
        assert isinstance(n_div, int)
        eta2, _ = sampler.sample(x, y, 3, 777, tune=25, draws=25, chains=2)
        np.testing.assert_array_equal(eta, eta2)

    def test_masking_ignores_unobserved_rows(self, gem_regime: worlds.Regime) -> None:
        # Garbage in the masked rows must not move the posterior.
        sampler = estimate.RefitSampler(gem_regime, n_waves=5)
        rng = np.random.default_rng(4)
        x = rng.uniform(20.0, 200.0, (5, 6))
        y = rng.normal(100.0, 25.0, (5, 6))
        eta_a, _ = sampler.sample(x, y, 2, 88, tune=25, draws=25, chains=2)
        x2, y2 = x.copy(), y.copy()
        x2[2:] = 9999.0
        y2[2:] = -9999.0
        eta_b, _ = sampler.sample(x2, y2, 2, 88, tune=25, draws=25, chains=2)
        np.testing.assert_array_equal(eta_a, eta_b)
