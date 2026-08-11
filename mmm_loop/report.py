"""The fleet report: every fleet-derived number and figure of the paper.

Command line (via the pixi task, which pins the Agg matplotlib backend):

.. code-block:: shell

   pixi run report                 # numbers + all 14 paper figures
   pixi run report --skip-mcmc     # skip the two figures needing a fresh refit

Reads the committed fleet (extracted on demand by
:func:`mmm_loop.artifacts.ensure_fleet`), reduces the three worlds with
:mod:`mmm_loop.evaluate`, writes ``data/fleet/fleet_numbers.{json,txt}``, and
renders the paper figures of :data:`mmm_loop.figures.PAPER_FIGURES` into
``docs/white_paper/figures/`` through the clip-detecting
:func:`mmm_loop.figures.save_figure`.

The prior width of ``lambda_1`` defaults to the recorded
``PRIOR_WIDTH_LAMBDA1_RECORDED`` (the value the committed artifacts and the
paper are anchored to); ``--recompute-prior-width`` re-measures it with a
fresh MCMC prior fit (a Monte Carlo estimate, so expect small shifts).
"""

import argparse
from pathlib import Path

import numpy as np

from mmm_loop.constants import PRIOR_WIDTH_LAMBDA1_RECORDED

from mmm_loop import artifacts, evaluate, figures, worlds  # isort: skip

MOVE_SIZE_HISTORY_WEEKS = 13
"""Posterior vintage of the move-size panel: one quarter of the greedy loop."""

MOVE_SIZE_SEED = 20260730
"""Refit seed of the move-size panel's posterior."""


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
        "--figures", type=Path, default=Path("docs/white_paper/figures")
    )
    parser.add_argument("--numbers", type=Path, default=Path("data/fleet"))
    parser.add_argument(
        "--prior-width",
        type=float,
        default=PRIOR_WIDTH_LAMBDA1_RECORDED,
        help="prior 94%% width of lambda_1 (default: the recorded value)",
    )
    parser.add_argument(
        "--recompute-prior-width",
        action="store_true",
        help="re-measure the prior width with a fresh MCMC prior fit",
    )
    parser.add_argument(
        "--skip-mcmc",
        action="store_true",
        help="skip the move-size and informativeness figures (they need a fresh refit)",
    )
    args = parser.parse_args(argv)

    figures.style()
    root = artifacts.ensure_fleet(args.root)
    stationary_regime = worlds.stationary()
    gem_regime = worlds.gem()
    shock_regime = worlds.shock()

    prior_width = args.prior_width
    if args.recompute_prior_width:
        from mmm_loop.estimate import prior_width_lambda1

        prior_width = prior_width_lambda1(stationary_regime)
        print(
            f"recomputed prior width on lambda_1: {prior_width:.2f} "
            f"(recorded: {PRIOR_WIDTH_LAMBDA1_RECORDED})",
            flush=True,
        )

    print("reducing the three worlds ...", flush=True)
    stat = evaluate.reduce_stationary(
        artifacts.load_world(root, "stationary"),
        stationary_regime,
        prior_width=prior_width,
    )
    gem_red = evaluate.reduce_regime(artifacts.load_world(root, "gem"), gem_regime)
    shock_red = evaluate.reduce_regime(
        artifacts.load_world(root, "shock"), shock_regime
    )

    panel = None
    eta_panel = None
    if not args.skip_mcmc:
        from mmm_loop.estimate import RefitSampler

        print(
            "refitting the move-size panel posterior (500/500, one fit) ...", flush=True
        )
        greedy0 = artifacts.load_world(root, "stationary")[0]["greedy"]
        sampler = RefitSampler(stationary_regime)
        eta_panel, _ = sampler.sample(
            np.asarray(greedy0["x_log"]),
            np.asarray(greedy0["y_log"]),
            MOVE_SIZE_HISTORY_WEEKS,
            MOVE_SIZE_SEED,
            tune=500,
            draws=500,
            chains=4,
        )
        panel = evaluate.move_size_curves(eta_panel, stationary_regime)

    move_size_meta = None
    if panel is not None:
        move_size_meta = {
            "history_weeks": MOVE_SIZE_HISTORY_WEEKS,
            "knee_delta": round(panel.knee_delta, 1),
            "knee_frac_of_budget": round(
                panel.knee_delta / stationary_regime.world.budget, 3
            ),
            "steps": panel.step_stats,
        }
    payload = evaluate.fleet_payload(
        stat,
        gem_red,
        shock_red,
        gem_oracle_spend=float(gem_regime.oracle_pre[0][gem_regime.gem_channel]),
        move_size=move_size_meta,
    )
    evaluate.write_fleet_numbers(
        payload, args.numbers / "fleet_numbers.json", args.numbers / "fleet_numbers.txt"
    )
    print(f"wrote {args.numbers}/fleet_numbers.{{json,txt}}", flush=True)

    args.figures.mkdir(parents=True, exist_ok=True)
    renders = {
        "saturation_curves": lambda: figures.saturation_curves(stationary_regime),
        "policy_comparison": lambda: figures.policy_comparison(stat),
        "aimed_vs_unaimed": lambda: figures.aimed_vs_unaimed(stat, stationary_regime),
        "regret_tradeoff": lambda: figures.regret_tradeoff(stat),
        "payback_curve": lambda: figures.payback_curve(stat),
        "dollars_payback": lambda: figures.dollars_payback(stat),
        "gem_spend": lambda: figures.gem_spend(gem_red, gem_regime),
        "earn_curve": lambda: figures.earn_curve(gem_red),
        "dollars_bar": lambda: figures.dollars_bar(gem_red),
        "shock_trajectory": lambda: figures.shock_trajectory(shock_red, shock_regime),
        "curve_probe_schematic": figures.curve_probe_schematic,
        "learning_band_collapse": lambda: figures.learning_band_collapse(
            stationary_regime
        ),
    }
    if panel is not None and eta_panel is not None:
        renders["move_size_annealing"] = lambda: figures.move_size_annealing(
            stat, panel, stationary_regime
        )
        renders["informativeness"] = lambda: figures.informativeness(
            stationary_regime, eta_panel
        )
    skipped = [name for name in figures.PAPER_FIGURES if name not in renders]
    for name in figures.PAPER_FIGURES:
        if name not in renders:
            continue
        path = args.figures / f"{name}.png"
        save_dpi = (
            150
            if name in ("gem_spend", "earn_curve", "shock_trajectory", "dollars_bar")
            else 160
        )
        figures.save_figure(renders[name](), path, dpi=save_dpi)
        print(f"  wrote {path}", flush=True)
    if skipped:
        print(f"skipped (need --skip-mcmc off): {skipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
