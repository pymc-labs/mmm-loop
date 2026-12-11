# Earning and Learning in Marketing Mix Models

This repository contains the code to reproduce the results of the paper [Earning and Learning in Marketing Mix Models](https://arxiv.org/abs/2612.13736) (Orduz and De Rosa, 2026).

Marketing mix models (MMMs) usually run in a loop. We fit the model on past spend and revenue, an optimizer turns its saturation curves into a budget split, we spend that split, and we fit the model again when new data arrive. The paper simulates this loop in a market with $6$ channels and known true curves. It fits a Bayesian MMM again every week for one simulated year and compares $8$ budget policies on what they earn and on what they let the model learn. Each policy runs $20$ times in $3$ markets:

- **Stationary:** The model starts roughly right and the market does not change.
- **Hidden gem:** The model starts wrong about one channel that gets almost no budget.
- **Shock:** The hidden-gem market, where the ceiling of that channel jumps in the middle of the year.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{orduz2026earninglearningmarketingmix,
  title={Earning and Learning in Marketing Mix Models},
  author={Juan Camilo Orduz and Rocco De Rosa},
  year={2026},
  eprint={2612.13736},
  archivePrefix={arXiv},
  primaryClass={q-fin.TR},
  url={https://arxiv.org/abs/2612.13736},
}
```

## Features

- **Known truth:** Each channel has Hill saturation and geometric adstock. We build each market from its Karush-Kuhn-Tucker (KKT) optimality conditions and evaluate the truth through the component graphs of pymc-marketing.
- **Closed loop:** Every week we plan, act, observe, and fit the Bayesian model again with nutpie. The $8$ budget policies are greedy, rotating spread, eps-greedy, directed information gain, annealed directed, matched UCB, matched Thompson, and aggressive Thompson.
- **Committed results:** The raw fleet ($20$ seeds, $8$ policies, $3$ markets) is in `data/fleet/`, and the off-policy logs are in `data/ope/`. Deterministic reductions turn them into the fleet and off-policy numbers and figures of the paper. On every CI run, the test suite recomputes these numbers from the committed files and checks the prose of the paper against the frozen number sheets in `data/`.

## Installation

We manage the environment with [pixi](https://pixi.sh/latest/). The package needs Python $3.12$ or higher.

```shell
pixi install
```

## Usage

The pixi tasks regenerate the results of the paper:

```shell
pixi run report                       # data/fleet/fleet_numbers.{json,txt} and the paper figures
pixi run bau                          # data/bau_numbers.json (the two-year MMM demo)
pixi run ope                          # data/ope/ (the off-policy evaluation logs and numbers)
pixi run sweep --world gem --seeds 0  # one fleet replication (all eight policies, 10 to 20 minutes)
pixi run paper                        # the white paper PDF with Quarto
```

`pixi run report` reads the committed fleet and runs no MCMC. The sweep runs MCMC, and MCMC results depend on the platform and the library builds. So a new sweep reproduces the qualitative results but not the exact pickles. The committed fleet is the reference for the numbers of the paper (see `data/fleet/README.md`).

From Python, we import the modules directly:

```python
from mmm_loop import estimate, worlds
from mmm_loop.loop import run_loop
from mmm_loop.names import PolicyKey

regime = worlds.gem()
run = run_loop(regime, PolicyKey.DIRECTED, eps=0.10, sampler=estimate.RefitSampler(regime))
```

The story of the paper is in $2$ notebooks that only call the package:

- `notebooks/adaptive_budget_simulation.ipynb`: the stationary market.
- `notebooks/harder_regimes.ipynb`: the hidden-gem and shock markets.

## Project Structure

- `mmm_loop/`: The package. It holds the simulated markets, the allocator, the policies, the refit, the loop, the sweep, the artifacts, the reductions, the figures, the command-line tools, and the claims guard of the paper. `names.py` holds the string names that the modules share, and `constants.py` holds the frozen configuration of the study.
- `tests/`: The pytest suite, with one test file per module. The reproduction guard recomputes the fleet reduction from the committed tarball, and the claims guard checks the numbers in the paper against the frozen number sheets.
- `notebooks/`: The story notebooks.
- `data/`: The committed fleet tarball with its provenance (`data/fleet/README.md`), the off-policy logs, and the frozen number sheets that the paper quotes.
- `docs/`: The white paper (Quarto source, figures, and PDF), the arXiv source, and a blog post.

## Development

We created this package with [pymc-labs/project-starter](https://github.com/pymc-labs/project-starter). It uses these tools:

- **pixi:** We manage the dependencies and the environments with pixi.
- **pre-commit:** Before every commit, ruff formats and lints the code, ty checks the types, and codespell checks the spelling.
- **beartype:** It checks the type hints of the package at run time.
- **pytest:** The fast tests run with `pixi run test` and the slow MCMC tests with `pixi run test-slow`.
- **GitHub Actions:** The pre-commit checks and the tests run on every pull request, and Dependabot keeps the GitHub Actions up to date.

To install the pre-commit hooks, run:

```shell
pixi run pre-commit install
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
