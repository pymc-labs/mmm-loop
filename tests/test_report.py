"""End-to-end test of the fleet report CLI (frozen-draws path, no MCMC)."""

import json

import pytest

from mmm_loop import figures, report


@pytest.fixture(scope="module")
def report_out(fleet_root, tmp_path_factory):
    if not report.MOVE_SIZE_DRAWS_PATH.is_file():
        pytest.skip(
            f"frozen move-size draws not committed: {report.MOVE_SIZE_DRAWS_PATH}"
        )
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
        ]
    )
    assert code == 0
    return figs, numbers


def test_writes_numbers_with_trailing_newline(report_out) -> None:
    _, numbers = report_out
    payload = json.loads((numbers / "fleet_numbers.json").read_text())
    assert payload["meta"]["n_seeds"] == 20
    # The frozen draws back the move-size block; it is never null.
    assert payload["meta"]["move_size_panel"]["history_weeks"] == 13
    txt = (numbers / "fleet_numbers.txt").read_text()
    assert txt.endswith("\n")
    assert "===== GEM =====" in txt
    # The gem share line lives inside the gem block (fixes PR #20's layout bug).
    gem_block = txt.split("===== GEM =====")[1].split("=====")[0]
    assert "gem final cumulative revenue share" in gem_block


def test_writes_every_paper_figure(report_out) -> None:
    figs, _ = report_out
    written = {p.stem for p in figs.glob("*.png")}
    assert written == set(figures.PAPER_FIGURES)


def test_prior_width_defaults_to_recorded(report_out) -> None:
    _, numbers = report_out
    payload = json.loads((numbers / "fleet_numbers.json").read_text())
    assert payload["meta"]["prior_width_lambda1"] == 112.87


def test_missing_frozen_draws_is_a_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="refit-move-size"):
        report.load_move_size_draws(tmp_path / "absent.npz")
