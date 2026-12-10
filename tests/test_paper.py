"""The white paper claims guard, promoted to CI."""

import json
import re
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
        r"earns* about \$14.9 million", r"earns* about \$16.0 million"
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


def test_claims_ignore_line_wrapping(tmp_path) -> None:
    # The qmd wraps at ~120 characters, so a claim phrase can span a line break.
    text = QMD.read_text()
    sentence = "The full year costs the directed loop about $\\$584$k and greedy about $\\$411$k."
    assert sentence in text
    # Break inside the "payback dollars" phrase "about ... and greedy about ...".
    wrapped = text.replace(sentence, sentence.replace(" and greedy", "\nand greedy"))
    mutated_path = tmp_path / "white_paper.qmd"
    mutated_path.write_text(wrapped)
    results = paper.check_claims(mutated_path, FLEET_JSON, BAU_JSON, OPE_JSON)
    assert all(c.ok for c in results)


def test_split_sections_keys() -> None:
    sections = paper.split_sections(QMD.read_text())
    assert any("Reproducibility" in k for k in sections)
    assert any("Thompson Sampling and UCB" in k for k in sections)
    assert "Abstract" in sections
    assert sections["Abstract"].startswith("Marketing mix models (MMMs)")


def test_abstract_claims_are_anchored_to_the_yaml_abstract(tmp_path) -> None:
    # Moving the abstract's numbers out of the YAML header must fail the
    # abstract claims even though the digits still occur in the body.
    text = QMD.read_text()
    abstract = paper.extract_abstract(text)
    assert abstract
    # The YAML block is indented and wrapped, so cut it by pattern, not by text.
    stripped = re.sub(
        r"^abstract: \|\n(?:[ \t]+\S.*\n)+",
        "abstract: |\n  (abstract removed)\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    assert stripped != text
    mutated_path = tmp_path / "white_paper.qmd"
    mutated_path.write_text(stripped + "\n\n## Orphan notes\n\n" + abstract + "\n")
    results = paper.check_claims(mutated_path, FLEET_JSON, BAU_JSON, OPE_JSON)
    failed = {c.label for c in results if not c.ok}
    assert failed == {
        "abstract payback pct",
        "abstract blur",
        "abstract gem greedy",
        "abstract gem directed",
    }


class TestClaimsAreDataBuilt:
    """The guard must be built from the number sheets, not hardcoded English."""

    def test_null_move_size_panel_is_a_clear_error(self, tmp_path) -> None:
        fleet = json.loads(FLEET_JSON.read_text())
        fleet["meta"]["move_size_panel"] = None
        mutated = tmp_path / "fleet_numbers.json"
        mutated.write_text(json.dumps(fleet))
        with pytest.raises(ValueError, match="move_size_panel"):
            paper.check_claims(QMD, mutated, BAU_JSON, OPE_JSON)

    def test_blur_ratio_claim_follows_the_datum(self, tmp_path) -> None:
        # Drift the ratio to 8.0: the built phrase becomes "roughly eight
        # times" and the claim must fail against the unchanged prose.
        bau = json.loads(BAU_JSON.read_text())
        bau["width_ratio_worst_best"] = 8.0
        mutated = tmp_path / "bau_numbers.json"
        mutated.write_text(json.dumps(bau))
        results = paper.check_claims(QMD, FLEET_JSON, mutated, OPE_JSON)
        failed = {c.label for c in results if not c.ok}
        assert "bau blur ratio" in failed

    def test_out_of_vocabulary_ratio_raises(self, tmp_path) -> None:
        bau = json.loads(BAU_JSON.read_text())
        bau["width_ratio_worst_best"] = 37.0
        mutated = tmp_path / "bau_numbers.json"
        mutated.write_text(json.dumps(bau))
        with pytest.raises(ValueError, match="no prose word"):
            paper.check_claims(QMD, FLEET_JSON, mutated, OPE_JSON)

    def test_decision_quality_gate_reads_the_datum(self, tmp_path) -> None:
        # "every week of every re-run" is asserted only while the datum is
        # exactly 100; a drop must fail loudly, not keep the claim green.
        fleet = json.loads(FLEET_JSON.read_text())
        fleet["stationary"]["decision_ok_worst_pct"] = 97.0
        mutated = tmp_path / "fleet_numbers.json"
        mutated.write_text(json.dumps(fleet))
        with pytest.raises(ValueError, match="decision_ok_worst_pct"):
            paper.check_claims(QMD, mutated, BAU_JSON, OPE_JSON)
