#!/usr/bin/env bash
# Compile main.tex and stage a flat arXiv submission tarball.
#
#   ./build.sh          compile main.pdf and build arxiv-submission.tar.gz
#   ./build.sh pdf      compile main.pdf only
#
# Requires pandoc (only for build.py), pdflatex, bibtex and latexmk.
set -euo pipefail

cd "$(dirname "$0")"

command -v latexmk >/dev/null || { echo "latexmk not found" >&2; exit 1; }

echo "==> compiling main.tex"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

if pdftotext main.pdf - 2>/dev/null | grep -q '??'; then
  echo "ERROR: unresolved cross-references in main.pdf" >&2
  exit 1
fi

[[ "${1:-all}" == "pdf" ]] && { echo "==> main.pdf"; exit 0; }

# arXiv does not run bibtex, so the .bbl ships with the source, and every
# figure has to sit next to main.tex in a flat tree.
echo "==> staging arxiv-submission.tar.gz"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/figures"
cp main.tex references.bib main.bbl "$STAGE/"
cp ../white_paper/figures/*.png "$STAGE/figures/"

tar -czf arxiv-submission.tar.gz -C "$STAGE" .
echo "==> arxiv-submission.tar.gz ($(du -h arxiv-submission.tar.gz | cut -f1))"
tar -tzf arxiv-submission.tar.gz | sort
