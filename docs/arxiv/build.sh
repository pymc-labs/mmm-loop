#!/usr/bin/env bash
# Compile main.tex and stage a flat arXiv submission tarball.
#
#   ./build.sh          compile main.pdf and build arxiv-submission.tar.gz
#   ./build.sh pdf      compile main.pdf only
#
# Requires pdflatex, bibtex and latexmk (pandoc only for build.py; pdftotext
# for the cross-reference check).
set -euo pipefail

cd "$(dirname "$0")"

command -v latexmk >/dev/null || { echo "latexmk not found" >&2; exit 1; }

# main.tex resolves figures through the committed flat figures/ next to it,
# which is the only layout arXiv can compile. build.py keeps that directory in
# sync with ../white_paper/figures/; this script only compiles what is there.
ls figures/*.png >/dev/null 2>&1 || {
  echo "figures/ is empty; run python build.py first" >&2
  exit 1
}

echo "==> compiling main.tex"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

if command -v pdftotext >/dev/null; then
  if pdftotext main.pdf - 2>/dev/null | grep -q '??'; then
    echo "ERROR: unresolved cross-references in main.pdf" >&2
    exit 1
  fi
else
  echo "WARNING: pdftotext not found, skipping the unresolved-reference check" >&2
fi

[[ "${1:-all}" == "pdf" ]] && { echo "==> main.pdf"; exit 0; }

# arXiv does not run bibtex, so the .bbl ships with the source, and every
# figure has to sit next to main.tex in a flat tree.
echo "==> staging arxiv-submission.tar.gz"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/figures"
cp main.tex references.bib main.bbl "$STAGE/"
cp figures/*.png "$STAGE/figures/"

tar -czf arxiv-submission.tar.gz -C "$STAGE" .
echo "==> arxiv-submission.tar.gz ($(du -h arxiv-submission.tar.gz | cut -f1))"
tar -tzf arxiv-submission.tar.gz | sort
