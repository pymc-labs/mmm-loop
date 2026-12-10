"""The arXiv source stays a faithful mirror of the white paper.

``docs/arxiv/figures/`` is the committed flat copy of the white paper's
figures that arXiv compiles against, and ``docs/arxiv/references.bib`` is the
BibTeX form of the paper's reference list. Neither needs LaTeX to check.
"""

import filecmp
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
QMD = REPO / "docs" / "white_paper" / "white_paper.qmd"
PAPER_FIGURES = REPO / "docs" / "white_paper" / "figures"
ARXIV = REPO / "docs" / "arxiv"
ARXIV_FIGURES = ARXIV / "figures"
MAIN_TEX = ARXIV / "main.tex"
BIB = ARXIV / "references.bib"
# arXiv's submission form rejects abstracts longer than this. The qmd's
# abstract is pasted there with its math markup stripped, so checking the
# marked-up length is the stricter count.
ARXIV_ABSTRACT_LIMIT = 1920


@pytest.fixture(scope="module", autouse=True)
def _require_sources() -> None:
    for path in (QMD, PAPER_FIGURES, ARXIV_FIGURES, MAIN_TEX, BIB):
        if not path.exists():
            pytest.skip(f"{path} not committed yet")


def _pngs(directory: Path) -> set[str]:
    return {p.name for p in directory.glob("*.png")}


def test_arxiv_figures_mirror_the_white_paper_figures() -> None:
    assert _pngs(ARXIV_FIGURES) == _pngs(PAPER_FIGURES)
    stale = [
        name
        for name in sorted(_pngs(PAPER_FIGURES))
        if not filecmp.cmp(PAPER_FIGURES / name, ARXIV_FIGURES / name, shallow=False)
    ]
    assert not stale, (
        f"docs/arxiv/figures out of date (run docs/arxiv/build.py): {stale}"
    )


def test_every_figure_the_paper_embeds_ships_with_the_arxiv_source() -> None:
    embedded = set(re.findall(r"\]\(figures/([A-Za-z0-9_-]+\.png)\)", QMD.read_text()))
    assert embedded, "no figures found in the qmd"
    assert embedded <= _pngs(ARXIV_FIGURES)


def test_main_tex_carries_the_qmd_abstract() -> None:
    from mmm_loop.paper import extract_abstract

    qmd_abstract = extract_abstract(QMD.read_text())
    assert qmd_abstract, "the qmd YAML header has no abstract"
    tex = MAIN_TEX.read_text()
    block = re.search(
        r"\\maketitle\s*\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}",
        tex,
        flags=re.DOTALL,
    )
    assert block, "main.tex has no abstract right after \\maketitle"
    # Plain-prose fragments survive the markdown -> LaTeX conversion verbatim.
    for fragment in (
        "does not learn on its own",
        "keep a little aimed exploration on at all times",
    ):
        assert fragment in qmd_abstract
        assert fragment in block.group(1)
    # The abstract is a single paragraph in both sources.
    assert "\n\n" not in block.group(1)


def test_abstract_fits_the_arxiv_field() -> None:
    from mmm_loop.paper import extract_abstract

    abstract = extract_abstract(QMD.read_text())
    assert abstract, "the qmd YAML header has no abstract"
    assert len(abstract) <= ARXIV_ABSTRACT_LIMIT, (
        f"abstract is {len(abstract)} characters; arXiv's abstract field "
        f"cannot be longer than {ARXIV_ABSTRACT_LIMIT}"
    )


def test_table_captions_end_at_their_label() -> None:
    # A paragraph after a table must not be pulled into its caption.
    tex = MAIN_TEX.read_text()
    labels = re.findall(r"\\label\{tbl-[A-Za-z0-9-]+\}", tex)
    assert labels, "main.tex has no table labels"
    closed = re.findall(r"\\label\{tbl-[A-Za-z0-9-]+\}\}\\tabularnewline", tex)
    assert len(closed) == len(labels)


def test_every_citation_in_main_tex_has_a_bib_entry() -> None:
    cited = set()
    for group in re.findall(r"\\cite[a-z]*\{([^}]+)\}", MAIN_TEX.read_text()):
        cited.update(key.strip() for key in group.split(","))
    defined = set(re.findall(r"^@\w+\{([^,]+),", BIB.read_text(), flags=re.MULTILINE))
    assert cited, "main.tex cites nothing; build.py's CITES table is empty"
    assert cited <= defined, (
        f"cited but not in references.bib: {sorted(cited - defined)}"
    )


def test_hand_written_reference_list_matches_the_bib() -> None:
    # One bullet per BibTeX entry, so the Quarto PDF and the arXiv PDF list
    # the same works.
    _, _, refs = QMD.read_text().partition("\n## References\n")
    bullets = [line for line in refs.splitlines() if line.startswith("- ")]
    defined = re.findall(r"^@\w+\{([^,]+),", BIB.read_text(), flags=re.MULTILINE)
    assert len(bullets) == len(defined), (len(bullets), len(defined))
