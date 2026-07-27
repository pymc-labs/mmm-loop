# Short paper: when does adaptive exploration beat greedy?

`gen_paper.py` builds `exploration-mmm-paper.pdf` from the 20-seed sweep numbers
(baked in, sourced from `../results/`). Requires `reportlab` + `matplotlib`:

    pip install reportlab matplotlib   # not in the base sim env
    python gen_paper.py

Sweeps that produced the numbers live in `../sweeps/` (drivers) and `../results/`
(aggregate JSON). Simulator regimes: `../drift_regime.py`, `../drift_regime_param.py`,
`../shock_regime.py`.
