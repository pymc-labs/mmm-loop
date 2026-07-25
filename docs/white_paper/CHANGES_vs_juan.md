# White paper: changes vs. the last Juan version (PR #15)

Baseline: `docs/white_paper/white_paper.qmd` as committed on branch
`rocco-review-round-novelty` (PR #15, "Related work, honest novelty framing, and
a regret-constrained EIG demo").

This revision is **additive**: Juan's validated spine (the six-channel loop, the
seven-policy analysis, the Thompson puzzle, the literature and honest-novelty
sections, the toy design-principle demo, the appendix) is untouched. The qmd diff
is `+27` lines, `1` deletion (two paragraph splits, no prose removed), plus `+27`
lines in `references.bib` for three new citations. Everything below is new material
Rocco asked for, plus the trimming of the day's dead-end experiments down to a
single honest sentence rather than new sections.

## 1. New section: "What it costs in dollars" (marketer real-dollars example)

Added inside *What exploration costs, and when it pays back*, right before *The
Thompson sampling puzzle*. Translates the paper's revenue-regret percentages into
money for an illustrative advertiser, and shows the "how fast" story explicitly.

- Anchor: **\$50M/yr** of revenue through the modeled channels. Stated as
  illustrative and tunable; every figure is a published median × the anchor.
- The blur already being lived with: 6% of achievable revenue ≈ **\$3.0M/yr**
  trapped in model uncertainty (the optimizer captured 94%).
- Running costs at \$50M: greedy 0.8% ≈ **\$400k**, matched Thompson 0.9% ≈
  **\$450k**, directed 1.1% ≈ **\$550k** (an extra **\$150k** over greedy),
  constant rotation 17% ≈ **\$8.5M** (never run it).
- The trade in one line: ~**\$150k/yr** (0.3 revenue points) cuts model blur from
  ~30% removed to ~53% removed — roughly a third to a half. Premium scales to
  ~\$30k at \$10M and ~\$600k at \$200M; a fixed small fraction of revenue.
- "How fast": cost is front-loaded but so is learning — directed pulls ahead of
  undirected shifts within the first quarter; the budget split is solid within a
  couple of months; the year is the measurement window, not the payback period.
- **New figure `dollars_payback.png`** (`{#fig-dollars}`): per-policy annual \$
  cost + uncertainty removed at \$50M (left); the directed-exploration premium
  across \$10M / \$50M / \$200M (right).

## 2. New section: "Does the principle hold across difficulty regimes?" (robust convergence)

Added at the end of *A design principle: spend information where it is cheapest*,
right before *Takeaways and next steps*. This is the "prove convergence more
robustly" work, folded into one tight subsection.

- Same minimal single-curve model as the existing demo, swept across **9 regimes**
  (noise σ ∈ {0.05, 0.10, 0.20} × historical operating spend ∈ {1, 3, 6}),
  **200 seeds** each, observation noise paired across policies. Convergence scored
  as terminal distance of the plan to the true operating point s*.
- Headline: directed EIG converges strictly closer than greedy in **8 of 9
  regimes** (paired win-rate 54–72%), edge largest in the deep cold start.
- Honest boundary: in the **noise-dominated corner** (σ=0.20, hist=6) directed EIG
  lands *worse* than greedy (36% win-rate) — it chases noise, not shape.
- **Trimmed to one sentence** (Rocco's "remove unnecessary algos"): the day's
  adaptive-schedule attempts — fixed regret cap, variance-annealed budget,
  uncertainty-scaled ε-greedy, and majority-vote ensembles — are reported as *none
  beat plain directed EIG*, which is the thesis restated (direction > schedule).
  They are named, not given sections.
- The one real improvement kept: **gating the probe's reach on signal-to-noise**
  (trust radius) repairs part of the corner; a decaying random-shift rule is the
  safest single arm there. Practical rule: direct when signal is strong, rein in
  when noise dominates.
- **New figure `convergence_robustness.png`** (`{#fig-convergence}`): win-rate
  heatmap (left) + the noise-corner bar showing the break and its partial repair
  (right).

## 3. New theory grounding Rocco asked for (OPE stabilization + convergence)

Two theory additions, placed where they explain the empirical results rather than
bolted on as their own sections. Both are text-only (no new figures), and they
add three citations to `references.bib`.

**3a. Propensity clipping for IPS / doubly robust** — added into the existing
*The log becomes a reusable asset* section (off-policy evaluation), right where
the paper notes the naive IPS estimate is "jumpy." New paragraph:

- The instability is the importance weight π_new/π_log blowing up when the logging
  policy gave a matched week a tiny probability.
- Fix: floor the logged probability at a small fixed **ε** (cap the weight at 1/ε)
  = truncated / clipped importance sampling. Clean **bias-variance theorem**: a
  small controlled bias for a large variance cut, MSE minimized at a finite
  threshold, not at no-clip [@ionides2008truncated; @bottou2013counterfactual];
  self-normalized variant reaches the same by construction [@swaminathan2015self].
- The **doubly robust** estimator inherits it: clipping the propensity in its IPS
  correction bounds that term's variance while the model part carries the clipped
  weeks, so stabilization costs almost no information.
- Placed here (not on the sim results) because IPS/DR is about scoring a policy
  from *logged* data — the one place in the paper that actually does OPE.

**3b. Coverage + GLIE convergence theorems** — added into the new convergence
subsection, as the theory under the empirical crossover:

- **Positivity / overlap:** a policy is only identifiable on actions the data
  visits; a never-probed region is unrecoverable at any sample size. Giving every
  action ≥ ε probability is what makes the optimum findable [@dudik2011doubly].
- **GLIE (Greedy in the Limit with Infinite Exploration):** a rule that explores
  infinitely often while becoming greedy in the limit converges to the optimal
  action w.p. 1; pure greedy can lock onto a wrong estimate forever
  [@singh2000convergence; @lattimore2020bandit]. ε-decay with Σεₜ = ∞ satisfies it.
- This is the formal case for a **randomized floor** beneath the directed policy:
  direction wins the race when signal is strong; randomization guarantees you
  converge at all when it is not.

## 4. Reproduction notebook

- **New `notebooks/paper_new_figures.ipynb`** (+ jupytext `.py` source):
  self-contained, ~90 s, no MCMC. Reproduces both new figures and prints every
  number quoted in the two new sections. Executed with inline outputs so the
  figures are visible on open.
- The three toy demo figures still come from the existing
  `notebooks/regret_constrained_eig_demo.py`; the seven six-channel figures still
  come from `notebooks/adaptive_budget_simulation.ipynb`. `figures/README.md`
  updated to document all three notebooks and which figure each owns.

## 5. What was deliberately *not* changed

- Juan's seven-policy six-channel menu and all its numbers, figures, and prose.
- The Thompson puzzle, literature, honest-novelty, and appendix sections.
- Author list and formatting. `references.bib` gained three entries only
  (Ionides 2008 truncated IS; Swaminathan-Joachims 2015 self-normalized; Singh et
  al. 2000 GLIE convergence); all other references are Juan's, unchanged.

If you want the six-channel menu itself trimmed (e.g. demote a policy to
notebook-only) or the dollar anchor reset to a specific client scale, both are
small, isolated edits — say the word.

## Page count

7 pages (PR #14 baseline) → longer in PR #15 with the toy demo → **13 pages** now
with the dollars and convergence sections. If length is a concern the convergence
subsection can move to an appendix.
