# arXiv submission source

LaTeX + BibTeX version of the white paper, for upload to arXiv. Content is the
white paper's, unchanged: `main.tex` is generated from
`../white_paper/white_paper.qmd` by `build.py`, so the paper has exactly one
source of truth and this directory never diverges from it by hand-editing.

## Files

| File | What it is |
|:--|:--|
| `main.tex` | Generated LaTeX. Do not edit by hand; edit the `.qmd` and re-run `build.py`. |
| `references.bib` | The paper's reference list as BibTeX (29 entries). |
| `figures/` | The fourteen figures, a committed flat mirror of `../white_paper/figures/*.png`. |
| `build.py` | `white_paper.qmd` → `main.tex` via pandoc, and syncs `figures/`. |
| `build.sh` | `main.tex` → `main.pdf`, then stages `arxiv-submission.tar.gz`. |

`main.tex` resolves figures through `\graphicspath` against the flat `figures/`
next to it, which is the only layout arXiv can compile, so that directory is
committed and ships in the tarball as is. It is never edited by hand: the
figures are drawn by `pixi run report` into `../white_paper/figures/`, and
`build.py` copies them here (and removes stale ones) every time it regenerates
`main.tex`; `tests/test_arxiv.py` fails if the two directories ever differ. No
path in the source escapes the tarball root.

## Rebuilding

```shell
python build.py     # regenerate main.tex and sync figures/ from the .qmd (needs pandoc)
./build.sh          # compile main.pdf and stage arxiv-submission.tar.gz
./build.sh pdf      # compile main.pdf only
```

`build.sh` fails if `figures/` is empty or, when `pdftotext` is installed, if
the compiled PDF contains an unresolved cross-reference.

## What the conversion changes, and what it does not

Verbatim: the abstract (lifted from the `abstract:` field of the qmd's YAML
header into the `abstract` environment right after `\maketitle`), all prose
and every number, the fourteen figures with their captions and float
placement, the four tables, both footnotes, all three appendices, section
order, the 10pt / 1.8cm-margin / unnumbered-heading layout of the Quarto
build. The compiled PDF has the same page count as `white_paper.pdf`,
and a word-level diff of the two PDFs differs only inside the reference list
and at line-break hyphenation.

Two deliberate differences, both because arXiv wants them:

1. **The bibliography is BibTeX.** The hand-written markdown list becomes
   `references.bib` rendered with `plainnat`, so entries are alphabetical and
   carry full author names, expanded journal fields, and printed URLs. Every
   inline author-year mention in the text is rewritten as `\citep` / `\citet`
   (the `CITES` table in `build.py`, which fails if a mention is reworded), and
   `\nocite{*}` keeps the entries the prose never cites in the printed list, so
   no reference is dropped.
2. **Cross-references are LaTeX.** Quarto's `@fig-x` / `@tbl-x` become
   `\figref` / `\tblref` over `\ref`, which renumber identically.

## Before submitting

- arXiv compiles with `pdflatex` and does **not** run BibTeX, so `main.bbl`
  must be in the tarball. `build.sh` puts it there; if you rebuild by hand,
  check it is present.
- Fill in the arXiv abstract field with the paper's abstract (the `abstract:`
  field of the qmd's YAML header, or the `abstract` block of `main.tex`), with
  the `$..$` math stripped to plain text (`10% or 25%`, `$14.9 million`). It
  fits arXiv's 1,920-character cap as is; `tests/test_arxiv.py` enforces that
  cap on the marked-up text, so an edit that overflows it fails CI.
- Suggested categories: `stat.AP` primary, with `cs.LG` and `econ.EM` as
  cross-lists.
- Once the preprint has an ID, add the link to the blog post
  (`docs/blog/`), which currently carries a placeholder.
