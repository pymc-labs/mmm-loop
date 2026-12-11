"""Tests of the figure generators and the clip- and overlap-detecting saver."""

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

from mmm_loop import evaluate, figures
from mmm_loop.constants import FLEET


@pytest.fixture(scope="module", autouse=True)
def _style():
    figures.style()


@pytest.fixture(scope="module")
def stat_synthetic(synthetic_runs, stationary_regime) -> evaluate.StationaryReduction:
    return evaluate.reduce_stationary(
        synthetic_runs,
        stationary_regime,
        prior_width=FLEET.prior_width_lambda1_recorded,
    )


@pytest.fixture(scope="module")
def gem_synthetic(synthetic_runs, gem_regime) -> evaluate.RegimeReduction:
    return evaluate.reduce_regime(synthetic_runs, gem_regime)


@pytest.fixture(scope="module")
def shock_synthetic(
    stationary_regime, shock_regime, synthetic_runs
) -> evaluate.RegimeReduction:
    # Synthetic records lack the logged oracle; add a plausible moving path.
    seeds = []
    for runs in synthetic_runs:
        seed_runs = {}
        for la, rec in runs.items():
            rec = dict(rec)
            rec["oracle"] = np.where(
                np.arange(52) < 26,
                shock_regime.oracle_pre[1],
                shock_regime.oracle_post[1],
            )
            seed_runs[la] = rec
        seeds.append(seed_runs)
    return evaluate.reduce_regime(seeds, shock_regime)


@pytest.fixture(scope="module")
def panel_synthetic(eta_draws_synthetic, stationary_regime) -> evaluate.MoveSizePanel:
    return evaluate.move_size_curves(eta_draws_synthetic, stationary_regime)


def test_paper_figure_roster() -> None:
    assert len(figures.PAPER_FIGURES) == 14
    assert set(figures.COLORS) == set(evaluate.NAMES)
    assert set(figures.GLOSS) == set(evaluate.NAMES)


def _save_all(figs: dict, tmp_path) -> None:
    """Route every generated figure through the clip/overlap guard."""
    for name, fig in figs.items():
        assert isinstance(fig, matplotlib.figure.Figure)
        figures.save_figure(fig, tmp_path / f"{name}.png")


def test_stationary_paper_figures(
    stat_synthetic, panel_synthetic, stationary_regime, tmp_path
) -> None:
    _save_all(
        {
            "saturation_curves": figures.saturation_curves(stationary_regime),
            "policy_comparison": figures.policy_comparison(stat_synthetic),
            "aimed_vs_unaimed": figures.aimed_vs_unaimed(
                stat_synthetic, stationary_regime
            ),
            "regret_tradeoff": figures.regret_tradeoff(stat_synthetic),
            "payback_curve": figures.payback_curve(stat_synthetic),
            "dollars_payback": figures.dollars_payback(stat_synthetic),
            "move_size_annealing": figures.move_size_annealing(
                stat_synthetic, panel_synthetic, stationary_regime
            ),
        },
        tmp_path,
    )


def test_regime_paper_figures(
    gem_synthetic, shock_synthetic, gem_regime, shock_regime, tmp_path
) -> None:
    _save_all(
        {
            "gem_spend": figures.gem_spend(gem_synthetic, gem_regime),
            "earn_curve": figures.earn_curve(gem_synthetic),
            "dollars_bar": figures.dollars_bar(gem_synthetic),
            "shock_trajectory": figures.shock_trajectory(shock_synthetic, shock_regime),
        },
        tmp_path,
    )


def test_appendix_figures(stationary_regime, eta_draws_synthetic, tmp_path) -> None:
    _save_all(
        {
            "curve_probe_schematic": figures.curve_probe_schematic(),
            "informativeness": figures.informativeness(
                stationary_regime, eta_draws_synthetic
            ),
            "learning_band_collapse": figures.learning_band_collapse(stationary_regime),
        },
        tmp_path,
    )


def test_notebook_figures(
    stationary_regime, gem_regime, shock_regime, synthetic_runs, tmp_path
) -> None:
    demo = {la: synthetic_runs[0][la] for la in ("greedy", "directed 0.10")}
    _save_all(
        {
            "prior_vs_truth": figures.prior_vs_truth(stationary_regime),
            "measurement_decay": figures.measurement_decay(
                demo, FLEET.prior_width_lambda1_recorded
            ),
            "optimizer_vs_oracle": figures.optimizer_vs_oracle(
                [100.0] * 6, stationary_regime
            ),
            "shock_schedule": figures.shock_schedule(shock_regime),
            "demo_gem_spend": figures.demo_gem_spend(demo, gem_regime),
        },
        tmp_path,
    )


class TestSaveFigure:
    def test_saves_clean_figure(self, tmp_path) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("x")
        out = tmp_path / "clean.png"
        figures.save_figure(fig, out)
        assert out.is_file()

    def test_rejects_clipped_label(self, tmp_path) -> None:
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [0, 1])
        ax.set_ylabel("a label far longer than this tiny figure is tall " * 4)
        with pytest.raises(RuntimeError, match="do not fit"):
            figures.save_figure(fig, tmp_path / "clipped.png")
        assert not (tmp_path / "clipped.png").exists()

    def test_rejects_overlapping_labels(self, tmp_path) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([0, 1], [0, 1])
        ax.text(0.5, 0.5, "first label", transform=ax.transAxes)
        ax.text(0.5, 0.5, "second label", transform=ax.transAxes)
        with pytest.raises(RuntimeError, match="overlap"):
            figures.save_figure(fig, tmp_path / "overlap.png")
        assert not (tmp_path / "overlap.png").exists()

    def test_tolerates_adjacent_labels_and_legends(self, tmp_path) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([0, 1], [0, 1], label="a line")
        ax.plot([0, 1], [1, 0], label="another line")
        ax.legend()
        ax.text(0.1, 0.1, "left", transform=ax.transAxes)
        ax.text(0.3, 0.1, "right", transform=ax.transAxes)
        out = tmp_path / "adjacent.png"
        figures.save_figure(fig, out)
        assert out.is_file()
