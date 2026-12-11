"""The fleet report: every fleet-derived number and figure of the paper.

Command line (via the pixi task, which pins the Agg matplotlib backend):

.. code-block:: shell

   pixi run report                    # numbers + all 14 paper figures, no MCMC
   pixi run report --refit-move-size  # re-measure the move-size posterior

Reads the committed fleet (extracted on demand by
:func:`mmm_loop.artifacts.ensure_fleet`), reduces the three worlds with
:mod:`mmm_loop.evaluate`, writes ``data/fleet/fleet_numbers.{json,txt}``, and
renders the paper figures of :data:`mmm_loop.figures.PAPER_FIGURES` into
``docs/white_paper/figures/`` through the clip- and overlap-detecting
:func:`mmm_loop.figures.save_figure`.

The move-size panel and the informativeness figure reduce the committed
posterior draws ``data/fleet/move_size_eta_panel.npz`` (one refit of the
greedy loop's 13-week history at seed ``MOVE_SIZE.seed``; MCMC is
platform-sensitive, so the draws are frozen like the fleet itself and the
default report runs no MCMC at all). ``--refit-move-size`` re-measures the
panel and rewrites the frozen draws. The prior width of ``lambda_1`` defaults
to the exact lognormal closed form (``Regime.prior_width_lambda1``), which
anchors every blur-removed percentage; ``--recompute-prior-width`` measures
the same quantity with a fresh MCMC prior fit as a cross-check (a Monte Carlo
estimate, so expect small shifts; the historical recorded estimate is
``FLEET.prior_width_lambda1_recorded``).
"""

import argparse
from pathlib import Path

import numpy as np

from mmm_loop.constants import FLEET, MOVE_SIZE
from mmm_loop.names import Dir, FigureName, File, PolicyLabel, RegimeName, RunKey

from mmm_loop import artifacts, evaluate, figures, worlds  # isort: skip

MOVE_SIZE_DRAWS_PATH = (
    artifacts.REPO_ROOT / Dir.DATA / Dir.FLEET / "move_size_eta_panel.npz"
)
"""The frozen move-size posterior draws (committed; see the module note)."""


def load_move_size_draws(path: Path | None = None) -> np.ndarray:
    """Load the frozen move-size posterior draws.

    Parameters
    ----------
    path : pathlib.Path, optional
        The npz file; None reads the committed :data:`MOVE_SIZE_DRAWS_PATH`.

    Returns
    -------
    numpy.ndarray
        Eta-space draws, shape ``(S, C, 3)``.
    """
    path = MOVE_SIZE_DRAWS_PATH if path is None else path
    if not path.is_file():
        raise FileNotFoundError(
            f"frozen move-size draws not found: {path}; regenerate with "
            "'pixi run report --refit-move-size'"
        )
    with np.load(path) as data:
        return np.asarray(data[File.ETA_DRAWS_KEY], dtype=float)


def refit_move_size_draws(
    regime: worlds.Regime, greedy_run: dict, path: Path
) -> np.ndarray:
    """Re-measure the move-size posterior and freeze it to ``path``.

    Parameters
    ----------
    regime : Regime
        The stationary regime.
    greedy_run : dict
        Seed 0's greedy run record (supplies the 13-week history).
    path : pathlib.Path
        Destination npz.

    Returns
    -------
    numpy.ndarray
        The fresh eta draws, shape ``(S, C, 3)``.
    """
    from mmm_loop.estimate import RefitSampler

    sampler = RefitSampler(regime)
    eta_panel, _ = sampler.sample(
        np.asarray(greedy_run[RunKey.X_LOG]),
        np.asarray(greedy_run[RunKey.Y_LOG]),
        MOVE_SIZE.history_weeks,
        MOVE_SIZE.seed,
        tune=MOVE_SIZE.sampler.tune,
        draws=MOVE_SIZE.sampler.draws,
        chains=MOVE_SIZE.sampler.chains,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{File.ETA_DRAWS_KEY: eta_panel})  # ty: ignore[invalid-argument-type]
    return eta_panel


def main(argv: list[str] | None = None) -> int:
    """CLI entry point of the fleet report.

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
        prog="python -m mmm_loop.report",
        description="Reduce the committed fleet to the paper's numbers and figures.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="extracted fleet root (default: extract the committed tarball)",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=artifacts.REPO_ROOT / Dir.DOCS / Dir.WHITE_PAPER / "figures",
    )
    parser.add_argument(
        "--numbers", type=Path, default=artifacts.REPO_ROOT / Dir.DATA / Dir.FLEET
    )
    parser.add_argument(
        "--move-size-draws",
        type=Path,
        default=MOVE_SIZE_DRAWS_PATH,
        help="frozen move-size posterior draws (npz)",
    )
    parser.add_argument(
        "--refit-move-size",
        action="store_true",
        help="re-measure the move-size posterior with MCMC and rewrite the npz",
    )
    parser.add_argument(
        "--prior-width",
        type=float,
        default=None,
        help="prior 94%% width of lambda_1 (default: the exact closed form)",
    )
    parser.add_argument(
        "--recompute-prior-width",
        action="store_true",
        help="cross-check the prior width with a fresh MCMC prior fit",
    )
    args = parser.parse_args(argv)

    figures.style()
    root = artifacts.ensure_fleet(args.root)
    stationary_regime = worlds.stationary()
    gem_regime = worlds.gem()
    shock_regime = worlds.shock()

    prior_width = args.prior_width
    if prior_width is None:
        prior_width = stationary_regime.prior_width_lambda1
    if args.recompute_prior_width:
        from mmm_loop.estimate import prior_width_lambda1

        prior_width = prior_width_lambda1(stationary_regime)
        print(
            f"recomputed prior width on lambda_1: {prior_width:.2f} "
            f"(exact closed form: {stationary_regime.prior_width_lambda1:.2f}, "
            f"recorded MCMC estimate: {FLEET.prior_width_lambda1_recorded})",
            flush=True,
        )

    print("reducing the three worlds ...", flush=True)
    stationary_runs = artifacts.load_world(root, RegimeName.STATIONARY)
    stat = evaluate.reduce_stationary(
        stationary_runs, stationary_regime, prior_width=prior_width
    )
    gem_red = evaluate.reduce_regime(
        artifacts.load_world(root, RegimeName.GEM), gem_regime
    )
    shock_red = evaluate.reduce_regime(
        artifacts.load_world(root, RegimeName.SHOCK), shock_regime
    )

    if args.refit_move_size:
        print(
            "refitting the move-size panel posterior (500/500, one fit) ...", flush=True
        )
        eta_panel = refit_move_size_draws(
            stationary_regime,
            stationary_runs[0][PolicyLabel.GREEDY],
            args.move_size_draws,
        )
        print(f"froze the draws to {args.move_size_draws}", flush=True)
    else:
        eta_panel = load_move_size_draws(args.move_size_draws)
    panel = evaluate.move_size_curves(eta_panel, stationary_regime)

    payload = evaluate.fleet_payload(
        stat,
        gem_red,
        shock_red,
        gem_oracle_spend=float(gem_regime.oracle_pre[0][gem_regime.gem_channel]),
        move_size=evaluate.move_size_meta(panel, MOVE_SIZE.history_weeks),
        dark_channel=stationary_regime.gem_channel,
    )
    evaluate.write_fleet_numbers(
        payload,
        args.numbers / File.FLEET_NUMBERS_JSON,
        args.numbers / File.FLEET_NUMBERS_TXT,
    )
    print(f"wrote {args.numbers}/fleet_numbers.{{json,txt}}", flush=True)

    args.figures.mkdir(parents=True, exist_ok=True)
    renders = {
        FigureName.SATURATION_CURVES: lambda: figures.saturation_curves(
            stationary_regime
        ),
        FigureName.POLICY_COMPARISON: lambda: figures.policy_comparison(stat),
        FigureName.AIMED_VS_UNAIMED: lambda: figures.aimed_vs_unaimed(
            stat, stationary_regime
        ),
        FigureName.REGRET_TRADEOFF: lambda: figures.regret_tradeoff(stat),
        FigureName.PAYBACK_CURVE: lambda: figures.payback_curve(stat),
        FigureName.DOLLARS_PAYBACK: lambda: figures.dollars_payback(stat),
        FigureName.GEM_SPEND: lambda: figures.gem_spend(gem_red, gem_regime),
        FigureName.EARN_CURVE: lambda: figures.earn_curve(gem_red),
        FigureName.DOLLARS_BAR: lambda: figures.dollars_bar(gem_red),
        FigureName.SHOCK_TRAJECTORY: lambda: figures.shock_trajectory(
            shock_red, shock_regime
        ),
        FigureName.CURVE_PROBE_SCHEMATIC: figures.curve_probe_schematic,
        FigureName.LEARNING_BAND_COLLAPSE: lambda: figures.learning_band_collapse(
            stationary_regime
        ),
        FigureName.MOVE_SIZE_ANNEALING: lambda: figures.move_size_annealing(
            stat, panel, stationary_regime
        ),
        FigureName.INFORMATIVENESS: lambda: figures.informativeness(
            stationary_regime, eta_panel
        ),
    }
    for name in figures.PAPER_FIGURES:
        path = args.figures / f"{name}.png"
        save_dpi = (
            150
            if name
            in (
                FigureName.GEM_SPEND,
                FigureName.EARN_CURVE,
                FigureName.SHOCK_TRAJECTORY,
                FigureName.DOLLARS_BAR,
            )
            else 160
        )
        figures.save_figure(renders[name](), path, dpi=save_dpi)
        print(f"  wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
