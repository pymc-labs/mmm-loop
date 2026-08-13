# arXiv submission source

LaTeX + BibTeX version of the white paper, for upload to arXiv. Content is the
white paper's, unchanged: `main.tex` is generated from
`../white_paper/white_paper.qmd` by `build.py`, so the paper has exactly one
source of truth and this directory never diverges from it by hand-editing.

## Files

| File | What it is |
|:--|:--|
| `main.tex` | Generated LaTeX. Do not edit by hand; edit the `.qmd` and re-run `build.py`. |
| `references.bib` | The paper's reference list as BibTeX (12 entries). |
| `build.py` | `white_paper.qmd` → `main.tex`, via pandoc. |
| `build.sh` | `main.tex` → `main.pdf`, then stages `arxiv-submission.tar.gz`. |

Figures are not committed here. `main.tex` resolves them through
`\graphicspath` against a flat `figures/` next to itself, which is the only
layout arXiv can compile. `build.sh` copies the pngs from
`../white_paper/figures/` into a gitignored `figures/` before compiling, so the
local build exercises the same paths as the submission. No path in the source
escapes the tarball root.

## Rebuilding

```shell
python build.py     # regenerate main.tex from the .qmd (needs pandoc)
./build.sh          # compile main.pdf and stage arxiv-submission.tar.gz
./build.sh pdf      # compile main.pdf only
```

`build.sh` fails if the compiled PDF contains an unresolved cross-reference.

## What the conversion changes, and what it does not

Verbatim: all prose and every number, the fourteen figures with their captions
and float placement, the four tables, both footnotes, all three appendices,
section order, the 10pt / 1.8cm-margin / unnumbered-heading layout of the
Quarto build. The compiled PDF is 20 pages, the same as `white_paper.pdf`, and
a word-level diff of the two PDFs differs only inside the reference list and at
line-break hyphenation.

Two deliberate differences, both because arXiv wants them:

1. **The bibliography is BibTeX.** The hand-written markdown list becomes
   `references.bib` rendered with `plainnat`, so entries are alphabetical and
   carry full author names, expanded journal fields, and printed URLs. The four
   inline author-year mentions in the text (Thompson, Lai & Robbins, Lindley,
   Bottou) are now `\citep`, and `\nocite{*}` keeps the entries the prose never
   cites in the printed list, so no reference is dropped.
2. **Cross-references are LaTeX.** Quarto's `@fig-x` / `@tbl-x` become
   `\figref` / `\tblref` over `\ref`, which renumber identically.

## Before submitting

- arXiv compiles with `pdflatex` and does **not** run BibTeX, so `main.bbl`
  must be in the tarball. `build.sh` puts it there; if you rebuild by hand,
  check it is present.
- Fill in the arXiv abstract field. The paper has no abstract section, so the
  submission form's abstract has to be written or lifted from the opening
  paragraphs.
- Suggested categories: `stat.AP` primary, with `cs.LG` and `econ.EM` as
  cross-lists.
- Once the preprint has an ID, add the link to the blog post
  (`docs/blog/`), which currently carries a placeholder.
