"""The white paper claims guard, promoted to CI."""

from pathlib import Path

import pytest

from mmm_loop import paper

REPO = Path(__file__).resolve().parent.parent
QMD = REPO / "docs" / "white_paper" / "white_paper.qmd"
FLEET_JSON = REPO / "data" / "fleet" / "fleet_numbers.json"
BAU_JSON = REPO / "data" / "bau_numbers.json"
OPE_JSON = REPO / "data" / "ope" / "ope_numbers.json"


@pytest.fixture(scope="module")
def results() -> list[paper.Claim]:
    for path in (QMD, FLEET_JSON, BAU_JSON, OPE_JSON):
        if not path.is_file():
            pytest.skip(f"{path} not committed yet")
    return paper.check_claims(QMD, FLEET_JSON, BAU_JSON, OPE_JSON)


def test_registry_is_substantial(results) -> None:
    assert len(results) >= 35


def test_every_claim_passes(results) -> None:
    failures = [
        f"{c.label}: expected {c.phrase!r} ({c.detail})" for c in results if not c.ok
    ]
    assert not failures, "\n".join(failures)


def test_mutated_number_fails_the_right_claim(tmp_path) -> None:
    mutated = QMD.read_text().replace(
        r"earns* about \$15.0 million", r"earns* about \$16.0 million"
    )
    assert mutated != QMD.read_text()
    mutated_path = tmp_path / "white_paper.qmd"
    mutated_path.write_text(mutated)
    results = paper.check_claims(mutated_path, FLEET_JSON, BAU_JSON, OPE_JSON)
    failed = {c.label for c in results if not c.ok}
    assert failed == {"gem directed dollars"}


def test_claims_are_section_anchored(tmp_path) -> None:
    # Moving a number's sentence out of its section must fail the claim even
    # though the digits still occur somewhere in the document.
    text = QMD.read_text()
    sentence = "The full year costs the directed loop about $\\$584$k and greedy about $\\$411$k."
    assert sentence in text
    moved = text.replace(sentence, "") + "\n\n## Orphan notes\n\n" + sentence + "\n"
    mutated_path = tmp_path / "white_paper.qmd"
    mutated_path.write_text(moved)
    results = paper.check_claims(mutated_path, FLEET_JSON, BAU_JSON, OPE_JSON)
    failed = {c.label for c in results if not c.ok}
    assert "payback dollars" in failed


def test_split_sections_keys() -> None:
    sections = paper.split_sections(QMD.read_text())
    assert any("Reproducibility" in k for k in sections)
    assert any("Thompson sampling puzzle" in k for k in sections)
