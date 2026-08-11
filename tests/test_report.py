"""End-to-end test of the fleet report CLI (no MCMC path)."""

import json

import pytest

from mmm_loop import figures, report

MCMC_FIGURES = {"move_size_annealing", "informativeness"}


@pytest.fixture(scope="module")
def report_out(fleet_root, tmp_path_factory):
    figs = tmp_path_factory.mktemp("figs")
    numbers = tmp_path_factory.mktemp("numbers")
    code = report.main(
        [
            "--root",
            str(fleet_root),
            "--figures",
            str(figs),
            "--numbers",
            str(numbers),
            "--skip-mcmc",
        ]
    )
    assert code == 0
    return figs, numbers


def test_writes_numbers_with_trailing_newline(report_out) -> None:
    _, numbers = report_out
    payload = json.loads((numbers / "fleet_numbers.json").read_text())
    assert payload["meta"]["n_seeds"] == 20
    assert payload["meta"]["move_size_panel"] is None  # skipped without MCMC
    txt = (numbers / "fleet_numbers.txt").read_text()
    assert txt.endswith("\n")
    assert "===== GEM =====" in txt
    # The gem share line lives inside the gem block (fixes PR #20's layout bug).
    gem_block = txt.split("===== GEM =====")[1].split("=====")[0]
    assert "gem final cumulative revenue share" in gem_block


def test_writes_exactly_the_non_mcmc_paper_figures(report_out) -> None:
    figs, _ = report_out
    written = {p.stem for p in figs.glob("*.png")}
    assert written == set(figures.PAPER_FIGURES) - MCMC_FIGURES


def test_prior_width_defaults_to_recorded(report_out) -> None:
    _, numbers = report_out
    payload = json.loads((numbers / "fleet_numbers.json").read_text())
    assert payload["meta"]["prior_width_lambda1"] == 108.21
