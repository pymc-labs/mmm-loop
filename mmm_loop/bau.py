"""Business-as-usual data generation and the two-year MMM demo.

The stationary notebook's opening act: two years of weekly spend with a
seasonal rhythm and lognormal jitter, revenue generated through an actual
pymc-marketing ``MMM`` whose parameters are pinned to the world's truth with
``pm.do``, then a matched MMM fit on that data. Two numbers the white paper
quotes come from here and are frozen in ``data/bau_numbers.json`` by the CLI
(``pixi run bau``):

- the oracle-capture percentage of a budget optimized on the fitted posterior
  (the paper's ":math:`94\\%` of oracle revenue" and its "missing
  :math:`6\\%`" dollar framing), and
- the ratio of the blurriest to the sharpest channel's relative
  half-saturation interval width (the paper's "roughly five times").

The random stream is a single generator seeded from ``MASTER_SEED`` and
threaded through generation, fitting, and posterior predictive sampling in
order, exactly as the source notebook did; :func:`bau_rng` recreates it.

References
----------
.. [1] Jin, Y., et al. (2017). "Bayesian Methods for Media Mix Modeling with
   Carryover and Shape Effects."
.. [2] pymc-marketing documentation, ``MMM`` and ``BudgetOptimizerWrapper``.
"""

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mmm_loop.constants import (
    ANNUAL_REVENUE_USD,
    BUDGET,
    L_ADSTOCK,
    MASTER_SEED,
    PRIOR_SD,
    fast_mode,
)
from mmm_loop.response import hill
from mmm_loop.worlds import Regime, imperfect_prior

T_BAU = 104
"""Weeks of business-as-usual history (two years)."""

INTERCEPT_TRUE = 400.0
"""True baseline revenue per week."""

Y_SIGMA_TRUE = 60.0
"""True aggregate observation noise of weekly revenue."""

SEASON_AMPLITUDE = 80.0
"""True seasonality amplitude, clamped onto the first yearly Fourier mode."""

H_OPT = 8
"""Optimization horizon (weeks) of the budget-optimizer demo."""

BAU_NUMBERS_PATH = Path(__file__).resolve().parent.parent / "data" / "bau_numbers.json"
"""Where the CLI freezes the paper's BAU-derived numbers (anchored to the repo root)."""


def bau_rng() -> np.random.Generator:
    """The notebook's BAU random stream, derived from the master seed."""
    rng_master = np.random.default_rng(MASTER_SEED)
    return np.random.default_rng(rng_master.integers(2**32))


def generate_bau_data(
    regime: Regime, rng: np.random.Generator, *, t_bau: int = T_BAU
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate two years of business-as-usual spend and revenue.

    Spend follows a yearly seasonal budget rhythm with lognormal jitter per
    channel; revenue is generated through a pymc-marketing ``MMM`` whose
    adstock, saturation, seasonality, baseline, and noise parameters are
    pinned to the world's truth with ``pm.do``, then realized with one prior
    predictive draw. The first ``L_ADSTOCK`` weeks are adstock burn-in and are
    dropped from the returned frames.

    Parameters
    ----------
    regime : Regime
        Supplies the world truth and the imperfect prior documented in the
        generator's config.
    rng : numpy.random.Generator
        The BAU stream (see :func:`bau_rng`); advanced in place.
    t_bau : int, default T_BAU
        Weeks of history after burn-in.

    Returns
    -------
    tuple
        ``(X_bau, y_bau)``: the spend frame (date plus one column per
        channel) and the revenue series, both of length ``t_bau``.
    """
    import polars as pl
    import pymc as pm
    import pytensor.tensor as pt
    from pymc_extras.prior import Prior
    from pymc_marketing.mmm import MMM, GeometricAdstock, HillSaturation

    world = regime.world
    channels = world.channels
    m0_prior = imperfect_prior(world)

    weeks_full = np.arange(t_bau + L_ADSTOCK)  # L extra weeks: adstock burn-in
    season_budget = 1.0 + 0.25 * np.sin(2.0 * np.pi * weeks_full / 52.0)
    coords_gen = {"date_full": weeks_full, "channel": channels}
    with pm.Model(coords=coords_gen) as spend_model:
        season = pm.Data("season_budget", season_budget, dims="date_full")
        log_spend = pm.Normal(
            "log_spend",
            mu=np.log(world.budget / world.n_channels),
            sigma=0.35,
            dims=("date_full", "channel"),
        )
        pm.Deterministic(
            "spend",
            season[:, None] * pt.exp(log_spend),  # ty: ignore[not-subscriptable]
            dims=("date_full", "channel"),
        )
    spend_bau = cast(np.ndarray, pm.draw(spend_model["spend"], random_seed=rng))

    n_rows = t_bau + L_ADSTOCK
    m_c_gen = spend_bau.max(axis=0)  # per-channel spend scaler the MMM will apply
    df_full = pl.DataFrame(
        {
            "date": pl.date_range(
                pl.date(2024, 1, 1),
                pl.date(2024, 1, 1) + pl.duration(weeks=n_rows - 1),
                "1w",
                eager=True,
            ),
            **{ch: spend_bau[:, c] for c, ch in enumerate(channels)},
        }
    )
    x_full = df_full.to_pandas()
    y_dummy = df_full.with_columns(y_dummy=pl.lit(1.0)).to_pandas()["y_dummy"]

    # The generator's model_config carries the imperfect prior in the MMM's
    # scaled units (kappa = lambda / M_c, beta in target units with M_y = 1);
    # pm.do below overrides these with the world's truth, so they only
    # document intent.
    gen_config = {
        "intercept": Prior("Normal", mu=INTERCEPT_TRUE, sigma=50.0),
        "saturation_slope": Prior(
            "LogNormal", mu=m0_prior[:, 1], sigma=PRIOR_SD[1], dims="channel"
        ),
        "saturation_kappa": Prior(
            "LogNormal",
            mu=m0_prior[:, 2] - np.log(m_c_gen),
            sigma=PRIOR_SD[2],
            dims="channel",
        ),
        "saturation_beta": Prior(
            "LogNormal", mu=m0_prior[:, 0], sigma=PRIOR_SD[0], dims="channel"
        ),
        "gamma_fourier": Prior("Laplace", mu=0, b=0.5, dims="fourier_mode"),
        "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=Y_SIGMA_TRUE)),
    }
    mmm_generator = MMM(
        date_column="date",
        channel_columns=channels,
        target_column="y_dummy",
        adstock=GeometricAdstock(l_max=L_ADSTOCK + 1),
        saturation=HillSaturation(),
        yearly_seasonality=2,
        model_config=gen_config,
    )
    mmm_generator.build_model(x_full, y_dummy)
    mmm_generator.add_original_scale_contribution_variable(
        var=["channel_contribution", "y"]
    )

    coords = mmm_generator.model.coords
    assert coords is not None
    fourier_mode = coords["fourier_mode"]
    assert fourier_mode is not None
    gamma_true = np.zeros(len(fourier_mode))
    gamma_true[0] = SEASON_AMPLITUDE  # amplitude on the sin_1 yearly mode
    mmm_generator.model = pm.do(
        mmm_generator.model,
        {
            "intercept_contribution": INTERCEPT_TRUE,
            "adstock_alpha": world.delta,
            "saturation_slope": world.alpha,
            "saturation_kappa": world.lam / m_c_gen,
            "saturation_beta": world.beta,
            "gamma_fourier": gamma_true,
            "y_sigma": Y_SIGMA_TRUE,
        },
    )
    with mmm_generator.model:
        idata_bau = pm.sample_prior_predictive(
            draws=1,
            var_names=["y_original_scale", "channel_contribution_original_scale"],
            random_seed=rng,
        )
    y_bau = idata_bau["prior"]["y_original_scale"].sel(chain=0, draw=0).to_numpy()

    df_bau = df_full.with_columns(y=pl.Series(y_bau)).slice(L_ADSTOCK)  # drop burn-in
    x_bau = df_bau.drop("y").to_pandas()
    y_series_bau = df_bau.select("y").to_pandas()["y"]
    return x_bau, y_series_bau


def fit_bau_mmm(
    x_bau: pd.DataFrame,
    y_bau: pd.Series,
    regime: Regime,
    rng: np.random.Generator,
    *,
    chains: int | None = None,
    tune: int | None = None,
    draws: int | None = None,
) -> tuple[Any, Any]:
    """Fit the matched Hill MMM to the business-as-usual data.

    Parameters
    ----------
    x_bau, y_bau : pandas.DataFrame, pandas.Series
        The output of :func:`generate_bau_data`.
    regime : Regime
        Supplies the channel labels.
    rng : numpy.random.Generator
        The BAU stream, advanced in place.
    chains, tune, draws : int, optional
        Sampler settings; None picks the notebook's settings (fast mode:
        2/250/250, full: 4/1500/1000) with ``target_accept = 0.95``.

    Returns
    -------
    tuple
        ``(mmm, idata)``: the fitted pymc-marketing model and its trace.
    """
    from pymc_marketing.mmm import MMM, GeometricAdstock, HillSaturation

    fast = fast_mode()
    chains = (2 if fast else 4) if chains is None else chains
    tune = (250 if fast else 1_500) if tune is None else tune
    draws = (250 if fast else 1_000) if draws is None else draws
    mmm = MMM(
        date_column="date",
        channel_columns=regime.world.channels,
        target_column="y",
        adstock=GeometricAdstock(l_max=L_ADSTOCK + 1),
        saturation=HillSaturation(),
        yearly_seasonality=2,
    )
    mmm.build_model(x_bau, y_bau)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution", "y"])
    idata = mmm.fit(
        X=x_bau,
        y=y_bau,
        nuts_sampler="nutpie",
        chains=chains,
        tune=tune,
        draws=draws,
        target_accept=0.95,
        random_seed=rng,
        progressbar=False,
        nuts_sampler_kwargs={"progress_bar": False},
    )
    return mmm, idata


def lambda_relative_widths(
    idata: Any, x_bau: pd.DataFrame, regime: Regime
) -> NDArray[np.float64]:
    """Per-channel :math:`94\\%` HDI width of the half-saturation, relative to truth.

    The paper's "roughly five times blurrier" claim is the ratio of the
    largest to the smallest of these.

    Parameters
    ----------
    idata : arviz.InferenceData
        The fitted MMM trace.
    x_bau : pandas.DataFrame
        The spend frame the MMM was fit on (fixes the spend scaling).
    regime : Regime
        Supplies the true half-saturations.

    Returns
    -------
    numpy.ndarray
        ``(hdi_width of lambda_c) / lambda_c^true`` per channel.
    """
    import arviz as az

    world = regime.world
    m_c = x_bau[world.channels].max().to_numpy()
    widths = np.zeros(world.n_channels)
    kappa = az.extract(
        idata, group="posterior", var_names="saturation_kappa"
    ).to_numpy()
    for c in range(world.n_channels):
        lam_lo, lam_hi = az.hdi(kappa[c] * m_c[c], prob=0.94)
        widths[c] = (lam_hi - lam_lo) / world.lam[c]
    return widths


def optimizer_capture(
    mmm: Any, x_bau: pd.DataFrame, regime: Regime, *, h_opt: int = H_OPT
) -> dict[str, Any]:
    """Optimize the budget on the fitted posterior and score it on the truth.

    Runs pymc-marketing's ``BudgetOptimizerWrapper`` over an ``h_opt``-week
    horizon starting at the end of the data, converts the result to a weekly
    allocation, and evaluates its true steady-state revenue against the
    oracle. The paper's ":math:`94\\%` of oracle" and "missing :math:`6\\%`"
    numbers come from here.

    Parameters
    ----------
    mmm : pymc_marketing.mmm.MMM
        The fitted model.
    x_bau : pandas.DataFrame
        The spend frame (fixes the optimization start date).
    regime : Regime
        Supplies the truth and the oracle.
    h_opt : int, default H_OPT
        Optimization horizon in weeks.

    Returns
    -------
    dict
        ``oracle_capture_pct``, ``missing_pct``, ``missing_usd`` (on the
        paper's dollar anchor), ``mad_vs_oracle``, and the weekly allocation.
    """
    from pymc_marketing.mmm.mmm import BudgetOptimizerWrapper

    world = regime.world
    opt_start = date.fromisoformat(str(x_bau["date"].max().date()))
    optimizable = BudgetOptimizerWrapper(
        model=mmm,
        start_date=str(opt_start),
        end_date=str(opt_start + timedelta(weeks=h_opt)),
    )
    opt_out = optimizable.optimize_budget(
        budget=h_opt * BUDGET,
        minimize_kwargs={
            "method": "SLSQP",
            "options": {"ftol": 1e-6, "maxiter": 1_000},
        },
    )
    alloc_weekly = np.asarray(opt_out[0]).ravel() / h_opt
    s_oracle, r_oracle = regime.oracle_pre
    rev_bo = float(hill(alloc_weekly, world.beta, world.alpha, world.lam).sum())
    capture = rev_bo / r_oracle
    return {
        "oracle_capture_pct": 100.0 * capture,
        "missing_pct": 100.0 * (1.0 - capture),
        "missing_usd": (1.0 - capture) * ANNUAL_REVENUE_USD,
        "mad_vs_oracle": float(np.mean(np.abs(alloc_weekly - s_oracle))),
        "alloc_weekly": [float(v) for v in alloc_weekly],
    }


def bau_summary(
    capture: dict[str, Any], rel_widths: NDArray[np.float64]
) -> dict[str, Any]:
    """Assemble the frozen BAU number sheet.

    Parameters
    ----------
    capture : dict
        The output of :func:`optimizer_capture`.
    rel_widths : numpy.ndarray
        The output of :func:`lambda_relative_widths`.

    Returns
    -------
    dict
        The ``data/bau_numbers.json`` payload.
    """
    return {
        "oracle_capture_pct": round(float(capture["oracle_capture_pct"]), 1),
        "missing_pct": round(float(capture["missing_pct"]), 1),
        "missing_usd_M": round(float(capture["missing_usd"]) / 1e6, 1),
        "mad_vs_oracle": round(float(capture["mad_vs_oracle"]), 1),
        "lambda_rel_width": [round(float(v), 2) for v in rel_widths],
        "width_ratio_worst_best": round(float(rel_widths.max() / rel_widths.min()), 1),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: run the full BAU pipeline and freeze ``data/bau_numbers.json``.

    Parameters
    ----------
    argv : list of str, optional
        Unused; present for symmetry with the other CLIs.

    Returns
    -------
    int
        Process exit code.
    """
    from mmm_loop import worlds

    regime = worlds.stationary()
    rng = bau_rng()
    print("generating two years of business-as-usual data ...", flush=True)
    x_bau, y_bau = generate_bau_data(regime, rng)
    print("fitting the matched MMM (full settings) ...", flush=True)
    mmm, idata = fit_bau_mmm(x_bau, y_bau, regime, rng)
    n_div = int(idata["sample_stats"]["diverging"].sum().item())
    rel_widths = lambda_relative_widths(idata, x_bau, regime)
    print(
        f"divergences: {n_div} | relative lambda widths: {np.round(rel_widths, 2)}",
        flush=True,
    )
    print("optimizing the budget on the fitted posterior ...", flush=True)
    capture = optimizer_capture(mmm, x_bau, regime)
    payload = bau_summary(capture, rel_widths)
    payload["meta"] = {
        "master_seed": MASTER_SEED,
        "divergences": n_div,
        "provenance": "python -m mmm_loop.bau (full sampler settings)",
    }
    BAU_NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BAU_NUMBERS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {BAU_NUMBERS_PATH}: {json.dumps(payload, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
