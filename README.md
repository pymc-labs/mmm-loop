# mmm_loop

The simulation study behind the white paper **"Earning and Learning in Marketing Mix Models"** (`docs/white_paper/white_paper.qmd`): a closed loop where a marketing mix model (MMM) is re-fit weekly by exact MCMC, a budget optimizer acts on it, and eight exploration policies compete on what they earn versus what they let the model learn, across three regimes (a stable roughly-right market, a hidden-gem market the model is wrong about, and a mid-year market shock).

## Features

- A known-truth six-channel MMM world (Hill saturation, geometric adstock) built from its KKT optimality conditions, with the truth evaluated through the actual pymc-marketing component graphs.
- The closed plan/act/observe/refit loop with a nutpie-compiled Bayesian refit every week and eight budget policies (greedy, rotating spread, eps-greedy, directed information-gain, annealed directed, matched UCB, matched Thompson, aggressive Thompson).
- Committed raw fleet artifacts (20 seeds x 8 policies x 3 worlds in `data/fleet/`) plus deterministic reductions, so every number and figure in the white paper regenerates from one command and is re-checked by the test suite on every CI run.

## Usage

```shell
pixi run report                       # regenerate data/fleet/fleet_numbers.{json,txt} + all paper figures
pixi run bau                          # regenerate data/bau_numbers.json (the two-year MMM demo numbers)
pixi run sweep --world gem --seeds 0  # re-run one fleet replication (all 8 policies, ~10-20 min)
pixi run paper                        # render the white paper PDF with quarto
```

From Python, everything is importable:

```python
from mmm_loop import worlds, estimate
from mmm_loop.loop import run_loop

regime = worlds.gem()
run = run_loop(regime, "directed", eps=0.10, sampler=estimate.RefitSampler(regime))
```

The two committed notebooks (`notebooks/adaptive_budget_simulation.ipynb` for the stationary regime, `notebooks/harder_regimes.ipynb` for the hidden-gem and shock regimes) tell the story with package calls only.

## Project Structure

- `mmm_loop/`: the package (world construction, allocator, policies, refit, loop, sweep, artifact handling, reductions, figures, the report/bau CLIs, and the white-paper claims guard)
- `tests/`: pytest suite mirroring the package, including the reproduction guard that recomputes the fleet reduction from the committed tarball and the claims guard that checks the paper's prose against the frozen numbers
- `notebooks/`: the two committed story notebooks (authored as jupytext `py:percent`, executed end to end; see `AGENTS.md`)
- `data/`: the committed fleet tarball with provenance (`data/fleet/README.md`) and the frozen number sheets the paper quotes
- `docs/`: the white paper (qmd, figures, PDF) and the simulation design document

## Development

This package has been created with [pymc-labs/project-starter](https://github.com/pymc-labs/project-starter). It features:

- 📦 **`pixi`** for dependency and environment management.
- 🧹 **`pre-commit`** for formatting, spellcheck, etc. If everyone uses the same standard formatting, then PRs won't have flaky formatting updates that distract from the actual contribution. Reviewing code will be much easier.
- 🏷️ **`beartype`** for runtime type checking. If you know what's going in and out of functions just by reading the code, then it's easier to debug. And if these types are even enforced at runtime with tools like `beartype`, then there's a whole class of bugs that can never enter your code.
- 🧪 **`pytest`** for testing. Meanwhile, with `beartype` handling type checks, tests do not have to assert types, and can merely focus on whether the actual logic works.
- 🔄 **Github Actions** for running the pre-commit checks on each PR, automated testing and dependency management (dependabot).

### Prerequisites

- Python 3.11 or higher
- [Pixi package manager](https://pixi.sh/latest/)

### Get started

1. Run `pixi install` to install the dependencies.
2. Run `pixi r test` to run the tests.
3. Run `pre-commit install` to set up pre-commit hooks.
