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

The random stream is a single generator seeded from ``SEEDS.master`` and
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

from mmm_loop.constants import BAU, MARKET, REFIT, SEEDS, fast_mode
from mmm_loop.names import BauKey, Column, Dim, Dir, File, Group, MMMVar, Var
from mmm_loop.response import hill
from mmm_loop.worlds import Regime, imperfect_prior

BAU_NUMBERS_PATH = (
    Path(__file__).resolve().parent.parent / Dir.DATA / File.BAU_NUMBERS_JSON
)
"""Where the CLI freezes the paper's BAU-derived numbers (anchored to the repo root)."""


def bau_rng() -> np.random.Generator:
    """The notebook's BAU random stream, derived from the master seed.

    Returns
    -------
    numpy.random.Generator
        A generator seeded with one integer drawn from a generator seeded
        with ``SEEDS.master``.
    """
    rng_master = np.random.default_rng(SEEDS.master)
    return np.random.default_rng(rng_master.integers(2**32))


def generate_bau_data(
    regime: Regime, rng: np.random.Generator, *, t_bau: int = BAU.t_bau
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate two years of business-as-usual spend and revenue.

    Spend follows a yearly seasonal budget rhythm with lognormal jitter per
    channel; revenue is generated through a pymc-marketing ``MMM`` whose
    adstock, saturation, seasonality, baseline, and noise parameters are
    pinned to the world's truth with ``pm.do``, then realized with one prior
    predictive draw. The first ``MARKET.l_adstock`` weeks are adstock burn-in
    and are dropped from the returned frames.

    Parameters
    ----------
    regime : Regime
        Supplies the world truth and the imperfect prior documented in the
        generator's config.
    rng : numpy.random.Generator
        The BAU stream (see :func:`bau_rng`); advanced in place.
    t_bau : int, default BAU.t_bau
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

    weeks_full = np.arange(t_bau + MARKET.l_adstock)  # L extra weeks: adstock burn-in
    season_budget = 1.0 + 0.25 * np.sin(2.0 * np.pi * weeks_full / 52.0)
    coords_gen = {"date_full": weeks_full, Dim.CHANNEL: channels}
    with pm.Model(coords=coords_gen) as spend_model:
        season = pm.Data("season_budget", season_budget, dims="date_full")
        log_spend = pm.Normal(
            "log_spend",
            mu=np.log(world.budget / world.n_channels),
            sigma=0.35,
            dims=("date_full", Dim.CHANNEL),
        )
        pm.Deterministic(
            "spend",
            season[:, None] * pt.exp(log_spend),  # ty: ignore[not-subscriptable]
            dims=("date_full", Dim.CHANNEL),
        )
    spend_bau = cast(np.ndarray, pm.draw(spend_model["spend"], random_seed=rng))

    n_rows = t_bau + MARKET.l_adstock
    m_c_gen = spend_bau.max(axis=0)  # per-channel spend scaler the MMM will apply
    df_full = pl.DataFrame(
        {
            Column.DATE: pl.date_range(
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
        "intercept": Prior("Normal", mu=BAU.intercept_true, sigma=50.0),
        MMMVar.SATURATION_SLOPE: Prior(
            "LogNormal", mu=m0_prior[:, 1], sigma=REFIT.prior_sd[1], dims=Dim.CHANNEL
        ),
        MMMVar.SATURATION_KAPPA: Prior(
            "LogNormal",
            mu=m0_prior[:, 2] - np.log(m_c_gen),
            sigma=REFIT.prior_sd[2],
            dims=Dim.CHANNEL,
        ),
        MMMVar.SATURATION_BETA: Prior(
            "LogNormal", mu=m0_prior[:, 0], sigma=REFIT.prior_sd[0], dims=Dim.CHANNEL
        ),
        "gamma_fourier": Prior("Laplace", mu=0, b=0.5, dims="fourier_mode"),
        "likelihood": Prior(
            "Normal", sigma=Prior("HalfNormal", sigma=BAU.y_sigma_true)
        ),
    }
    mmm_generator = MMM(
        date_column=Column.DATE,
        channel_columns=channels,
        target_column="y_dummy",
        adstock=GeometricAdstock(l_max=MARKET.l_adstock + 1),
        saturation=HillSaturation(),
        yearly_seasonality=2,
        model_config=gen_config,
    )
    mmm_generator.build_model(x_full, y_dummy)
    mmm_generator.add_original_scale_contribution_variable(
        var=[MMMVar.CHANNEL_CONTRIBUTION, MMMVar.Y]
    )

    coords = mmm_generator.model.coords
    assert coords is not None
    fourier_mode = coords["fourier_mode"]
    assert fourier_mode is not None
    gamma_true = np.zeros(len(fourier_mode))
    gamma_true[0] = BAU.season_amplitude  # amplitude on the sin_1 yearly mode
    mmm_generator.model = pm.do(
        mmm_generator.model,
        {
            "intercept_contribution": BAU.intercept_true,
            MMMVar.ADSTOCK_ALPHA: world.delta,
            MMMVar.SATURATION_SLOPE: world.alpha,
            MMMVar.SATURATION_KAPPA: world.lam / m_c_gen,
            MMMVar.SATURATION_BETA: world.beta,
            "gamma_fourier": gamma_true,
            "y_sigma": BAU.y_sigma_true,
        },
    )
    with mmm_generator.model:
        idata_bau = pm.sample_prior_predictive(
            draws=1,
            var_names=["y_original_scale", "channel_contribution_original_scale"],
            random_seed=rng,
        )
    y_bau = idata_bau["prior"]["y_original_scale"].sel(chain=0, draw=0).to_numpy()

    df_bau = df_full.with_columns(**{Column.Y: pl.Series(y_bau)}).slice(
        MARKET.l_adstock
    )  # drop burn-in
    x_bau = df_bau.drop(Column.Y).to_pandas()
    y_series_bau = df_bau.select(Column.Y).to_pandas()[Column.Y]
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
        date_column=Column.DATE,
        channel_columns=regime.world.channels,
        target_column=Column.Y,
        adstock=GeometricAdstock(l_max=MARKET.l_adstock + 1),
        saturation=HillSaturation(),
        yearly_seasonality=2,
    )
    mmm.build_model(x_bau, y_bau)
    mmm.add_original_scale_contribution_variable(
        var=[MMMVar.CHANNEL_CONTRIBUTION, MMMVar.Y]
    )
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
        idata, group=Group.POSTERIOR, var_names=MMMVar.SATURATION_KAPPA
    ).to_numpy()
    for c in range(world.n_channels):
        lam_lo, lam_hi = az.hdi(kappa[c] * m_c[c], prob=0.94)
        widths[c] = (lam_hi - lam_lo) / world.lam[c]
    return widths


def optimizer_capture(
    mmm: Any, x_bau: pd.DataFrame, regime: Regime, *, h_opt: int = BAU.h_opt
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
    h_opt : int, default BAU.h_opt
        Optimization horizon in weeks.

    Returns
    -------
    dict
        ``oracle_capture_pct``, ``missing_pct``, ``missing_usd`` (on the
        paper's dollar anchor), ``mad_vs_oracle``, and the weekly allocation.
    """
    from pymc_marketing.mmm.mmm import BudgetOptimizerWrapper

    world = regime.world
    opt_start = date.fromisoformat(str(x_bau[Column.DATE].max().date()))
    optimizable = BudgetOptimizerWrapper(
        model=mmm,
        start_date=str(opt_start),
        end_date=str(opt_start + timedelta(weeks=h_opt)),
    )
    opt_out = optimizable.optimize_budget(
        budget=h_opt * MARKET.budget,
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
        BauKey.ORACLE_CAPTURE_PCT: 100.0 * capture,
        BauKey.MISSING_PCT: 100.0 * (1.0 - capture),
        BauKey.MISSING_USD: (1.0 - capture) * MARKET.annual_revenue_usd,
        BauKey.MAD_VS_ORACLE: float(np.mean(np.abs(alloc_weekly - s_oracle))),
        BauKey.ALLOC_WEEKLY: [float(v) for v in alloc_weekly],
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
        BauKey.ORACLE_CAPTURE_PCT: round(float(capture[BauKey.ORACLE_CAPTURE_PCT]), 1),
        BauKey.MISSING_PCT: round(float(capture[BauKey.MISSING_PCT]), 1),
        BauKey.MISSING_USD_M: round(float(capture[BauKey.MISSING_USD]) / 1e6, 1),
        BauKey.MAD_VS_ORACLE: round(float(capture[BauKey.MAD_VS_ORACLE]), 1),
        BauKey.LAMBDA_REL_WIDTH: [round(float(v), 2) for v in rel_widths],
        BauKey.WIDTH_RATIO_WORST_BEST: round(
            float(rel_widths.max() / rel_widths.min()), 1
        ),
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
    n_div = int(idata["sample_stats"][Var.DIVERGING].sum().item())
    rel_widths = lambda_relative_widths(idata, x_bau, regime)
    print(
        f"divergences: {n_div} | relative lambda widths: {np.round(rel_widths, 2)}",
        flush=True,
    )
    print("optimizing the budget on the fitted posterior ...", flush=True)
    capture = optimizer_capture(mmm, x_bau, regime)
    payload = bau_summary(capture, rel_widths)
    payload[BauKey.META] = {
        BauKey.MASTER_SEED: SEEDS.master,
        BauKey.DIVERGENCES: n_div,
        BauKey.PROVENANCE: "python -m mmm_loop.bau (full sampler settings)",
    }
    BAU_NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BAU_NUMBERS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {BAU_NUMBERS_PATH}: {json.dumps(payload, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
