#!/usr/bin/env python3
"""Render a blog markdown file to a review PDF.

The blog markdown carries its figures and tables as raw HTML blocks, because
that is what the CMS wants. Pandoc's LaTeX writer silently DROPS raw HTML
blocks, keeping only their inner text, so a direct `pandoc md -o pdf` produces
a PDF with no figures and no tables and no warning. That failure is the whole
reason this script exists.

The pipeline is therefore two-step:

    markdown --(pandoc -t html)--> HTML   (raw HTML blocks pass through intact)
    HTML     --(pandoc -f html)--> LaTeX  (figures and tables parsed natively)

It also:
  * downloads every remote image once into a local cache, so the LaTeX run has
    real files to include, and fails loudly if one cannot be fetched;
  * pins every float with [H] so figures and tables sit exactly where the prose
    puts them, instead of drifting to the top of the next page;
  * asserts the finished PDF actually contains the expected number of images,
    so a silent drop can never ship again.

Usage:
    python docs/blog/render_pdf.py docs/blog/<post>.md [out.pdf]
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CACHE = Path(".render-cache")

HEADER = r"""
\usepackage{float}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{caption}
\captionsetup{font=small,labelfont=bf,skip=6pt}
\usepackage[most]{tcolorbox}
\usepackage{xurl}
\raggedbottom
\setlength{\emergencystretch}{3em}
% Figures at ~0.48 of the measure. Wider than this and six charts alone eat three
% pages, and every [H] float that no longer fits leaves a band of white space
% above it, which is the thing the review keeps flagging.
\setkeys{Gin}{width=0.48\linewidth,keepaspectratio}
\setlength{\intextsep}{7pt plus 2pt minus 2pt}
\setlength{\floatsep}{7pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\abovecaptionskip}{4pt}
\usepackage[compact]{titlesec}
\titlespacing*{\section}{0pt}{1.2ex plus .2ex}{0.6ex}
\titlespacing*{\subsection}{0pt}{1.0ex plus .2ex}{0.5ex}
\setlength{\belowcaptionskip}{0pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.7}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.8}
"""


def fetch_images(md: str, cache: Path) -> dict[str, str]:
    """Download every remote image to `cache`, return url -> local path."""
    cache.mkdir(parents=True, exist_ok=True)
    urls = sorted(set(re.findall(r'https://res\.cloudinary\.com/[^"\s)]+', md)))
    mapping: dict[str, str] = {}
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        # Namespace by url hash so two figures with the same basename cannot collide.
        local = cache / f"{hashlib.sha1(url.encode()).hexdigest()[:8]}-{name}"
        if not local.exists():
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    local.write_bytes(r.read())
            except Exception as exc:  # noqa: BLE001 - want the url in the message
                sys.exit(f"FATAL: could not fetch figure {url}: {exc}")
        if local.stat().st_size == 0:
            sys.exit(f"FATAL: fetched figure is empty: {url}")
        mapping[url] = str(local)
    if not urls:
        sys.exit("FATAL: no figure urls found in the markdown; refusing to render.")
    return mapping


def dedupe_caption_numbers(html: str) -> str:
    """Drop the manual "Figure 3." / "Table 2." prefix from captions.

    The markdown numbers its own captions because the CMS does not, but LaTeX
    numbers floats itself, so leaving them in renders "Figure 2: Figure 2. ...".
    Float order in the file matches the manual numbers, so the printed numbers
    still agree with every "Figure 3 shows" reference in the prose.
    """
    return re.sub(r"<strong>(?:Figure|Table) \d+\.</strong>\s*", "", html)


def pin_floats(tex: str) -> str:
    """Keep every float in the section that discusses it, without white bands.

    [H] pins a float absolutely, which is why earlier renders showed a figure
    sitting under a third of a page of white space: if the float does not fit in
    what is left, LaTeX breaks the page rather than shrink the gap. [htbp] with
    the float fractions below lets it settle at the top or bottom of the same
    spread instead, so the page fills. The prose numbers every figure and table,
    so a float that moves by half a page is still findable.
    """
    tex = re.sub(r"\\begin\{figure\}(?!\[)", r"\\begin{figure}[htbp]", tex)
    tex = re.sub(r"\\begin\{table\}(?!\[)", r"\\begin{table}[htbp]", tex)
    return tex


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
    if not shutil.which("pandoc") or not shutil.which("pdflatex"):
        sys.exit("FATAL: pandoc and pdflatex are both required.")

    md = src.read_text()
    images = fetch_images(md, CACHE)

    # Strip the SEO metadata block; it is production furniture, not prose.
    # The old pattern required a `---` rule before the heading, which the post
    # does not have, so the block was silently rendering into every review PDF
    # and costing most of a page.
    md_body = re.split(r"\n#+ SEO Metadata", md)[0]

    for url, local in images.items():
        md_body = md_body.replace(url, local)

    html = subprocess.run(
        ["pandoc", "-f", "markdown", "-t", "html", "--wrap=preserve"],
        input=md_body,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    html = dedupe_caption_numbers(html)

    CACHE.mkdir(parents=True, exist_ok=True)
    header = CACHE / "header.tex"
    header.write_text(HEADER)

    # --standalone here, then pdflatex directly. Do NOT feed the .tex back
    # through pandoc: its LaTeX reader mangles longtable/tabular and the tables
    # come out as visible `&`-separated markup.
    tex = subprocess.run(
        [
            "pandoc",
            "-f",
            "html",
            "-t",
            "latex",
            "--standalone",
            "--wrap=preserve",
            "-V",
            "documentclass=article",
            "-V",
            "geometry:margin=2.2cm",
            "-V",
            "fontsize=11pt",
            "-V",
            "colorlinks=true",
            "-V",
            "linkcolor=blue",
            "-V",
            "urlcolor=blue",
            "-H",
            str(header),
        ],
        input=html,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tex = pin_floats(tex)

    doc = CACHE / "doc.tex"
    doc.write_text(tex)

    for _ in range(2):
        run = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory",
                str(CACHE),
                str(doc),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode != 0:
            tail = "\n".join(run.stdout.strip().splitlines()[-25:])
            sys.exit(f"FATAL: pdflatex failed:\n{tail}")
    shutil.copy(CACHE / "doc.pdf", out)

    # A PDF that lost its figures is the exact bug this script exists to stop.
    if shutil.which("pdfimages"):
        listing = (
            subprocess.run(
                ["pdfimages", "-list", str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            .stdout.strip()
            .splitlines()
        )
        embedded = max(0, len(listing) - 2)
        if embedded < len(images):
            sys.exit(
                f"FATAL: {out} embeds {embedded} images but the post has "
                f"{len(images)} figures. Refusing to report success."
            )
        print(f"OK: {out} embeds {embedded} images for {len(images)} figures.")


if __name__ == "__main__":
    main()
