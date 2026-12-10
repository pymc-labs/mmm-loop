# AGENTS

Guidance for AGENTS or Claude Code when working in this repository.

### Developing example notebooks

Author notebooks with [jupytext](https://jupytext.readthedocs.io/) as a `py:percent` script rather than editing the `.ipynb` JSON by hand: it keeps clean text diffs and is lintable like any other `.py`. Write `notebooks/<name>.py` with `# %%` cell markers, then convert and execute it in one step with `pixi run jupytext --to notebook --execute notebooks/<name>.py`, which produces `notebooks/<name>.ipynb` with all outputs (figures, tables) embedded. Only the `.ipynb` is committed: delete the `.py` afterwards (the two files are intentionally not paired). The committed notebook stores its outputs, so the docs build never re-executes it.

- Do not use `plt.show()` in notebooks.

## Writing

### No em-dashes

Do not use em-dashes (`—`) in any prose. Use the most natural alternative for the grammatical role the dash was playing: a colon for an explanation or expansion, a comma (or pair of commas) for a parenthetical aside, parentheses for a softer aside, a semicolon for a closely-related independent clause, or a full stop to start a new sentence. Pick the form that reads most cleanly; do not just substitute one punctuation mark mechanically for another.

### No hard line breaks in prose

When writing text files (`.txt`, `.md`, `.qmd`, and similar), do **not** wrap prose at a fixed column. Write each paragraph as a single long line and let the editor/renderer handle visual wrapping.

- Yes: one line per paragraph, one line per bullet.
- No: inserting newlines every 80 (or 100, or any other) characters inside a paragraph.

Exceptions: code blocks, tables, YAML front matter, and anything where the newline is semantically meaningful (e.g. markdown lists, mermaid diagrams) — keep those formatted normally.

The white paper is the one file that wraps: `docs/white_paper/white_paper.qmd` wraps prose (including the YAML abstract) at about 120 characters, and the generated `docs/arxiv/main.tex` inherits those line breaks. Keep that wrap when editing it. Table rows and table captions stay on one line, because `docs/arxiv/build.py` reads each caption as a single line.

### Latex Formulas

Use explicit name distributions like $\text{Normal}(\mu, \sigma)$ instead of $\mathcal{N}(\mu, \sigma)$.

### HDI Bands

- Use latex format r"$94\%$ HDI" instead of "94% HDI" for matplotlib plots.
- In the text, also use LaTex like $94\%$ HDI instead of "94% HDI".

### American English spelling

Use American English spelling. Do not use British English spelling.

## Package-first development

All simulation logic lives in the `mmm_loop` package: worlds, allocator, policies, refit, loop, reductions, and figures. Notebooks and the white paper only call the package; do not define simulation logic, statistics, or figure-drawing functions inline in a notebook. The committed fleet artifacts in `data/fleet/` are the study's source of record: the reduction of that data to the paper's numbers is guarded by `tests/test_evaluate.py`, and the paper's prose is guarded against the frozen numbers by `tests/test_paper.py`. If you change a number-producing code path, regenerate with `pixi run report` (and `pixi run bau` for the two-year-fit numbers) and let the guards tell you what moved.
