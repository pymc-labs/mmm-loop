# White paper: changes vs. the last Juan version (PR #15)

Baseline: `docs/white_paper/white_paper.qmd` as committed on branch
`rocco-review-round-novelty` (PR #15, "Related work, honest novelty framing, and
a regret-constrained EIG demo").

This revision is **additive**: Juan's validated spine (the six-channel loop, the
seven-policy analysis, the Thompson puzzle, the literature and honest-novelty
sections, the toy design-principle demo, the appendix) is untouched. The qmd diff
is `+35` lines, `1` deletion (two paragraph splits, no prose removed), plus `+27`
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

### 2b. Convergence *curves over the weeks* (Rocco review round 2)

The robustness figure reports terminal outcomes only. Rocco flagged that the
paper had no chart of the convergence actually unfolding over the exploration
weeks. Added two per-week figures, both read from the **same 9-regime sweep** (no
new run — the notebook now retains the per-week trajectories for the two featured
regimes):

- **New lead figure `convergence_curves.png`** (`{#fig-conv-curves}`), in the
  convergence section: the deep-cold-start stronghold (σ=0.05, hist=6), two
  panels — median |ŝ−s*| with IQR band vs. week (left), and share of the 200
  seeds inside the tolerance band by week (right), all four arms. Shows the
  distance diving fastest under directed EIG and the trust-gated probe, with
  directed EIG landing **42%** of runs converged vs greedy's **16%**, most of the
  descent inside the first ten weeks.
- **New appendix figure `convergence_curves_noise_corner.png`**
  (`{#fig-conv-curves-corner}`), in a short new appendix subsection: the
  noise-dominated corner (σ=0.20, hist=6) traced week by week, where directed
  EIG's distance curve drifts *above* greedy's late in the year while the
  trust-gated and ε-decay curves stay lower — the week-by-week face of the
  terminal crossover.
- Numbers are consistent with `convergence_robustness.png` (same simulation):
  stronghold terminal medians greedy 0.87 / EIG 0.34 / trust 0.37 / ε-decay 0.71;
  corner medians greedy 1.36 / EIG 1.73 / trust 1.55 / ε-decay 1.34.

### 2c. Explanatory appendix charts + contextual-bandit next step (Rocco review round 3)

Rocco asked for supporting charts that make the convergence experiments legible
(what the difficulty datasets look like, how the algorithms move around the curve
to find the best point) and for a "next steps" idea on extending the algorithms
to the contextual-bandit setting. Added:

- **New appendix figure `difficulty_regimes.png`** (`{#fig-regimes}`), section
  *"What the difficulty regimes look like"*: the nine sweep regimes drawn as the
  datasets the loop starts from — the one true response curve in every panel with
  the bend λ and operating point s* marked, and the 16 historical weeks scattered
  vertically by the row's noise σ at the column's historical spend. Makes the
  noise-corner failure intuitive (the observation cloud is too wide for any probe
  to separate look-alike curves). Referenced from the convergence section. Needs
  no policy run.
- **New appendix figure `search_trajectory.png`** (`{#fig-search}`), section
  *"How each policy walks the curve"*: for one representative stronghold run, where
  each of the four policies tests spend week by week, dropped onto the response
  curve and coloured by exploration week. Greedy circles s*; directed EIG steps
  toward the informative rising region and back; ε-decay scatters then settles;
  trust-radius aims like EIG with shorter reach. The paper's thesis as a picture:
  direction of a move, not size, buys the learning. Referenced from the
  convergence section.
- **New next-steps paragraph on the contextual version** in *"Takeaways and next
  steps"*: let the saturation parameters depend on a per-week context x
  (λ(x), β(x)) so the loop learns a family of curves and chooses spend given
  context — the contextual-bandit generalization. The EIG principle carries over
  scored over (context, spend); positivity/overlap and the propensity-clip/ε-floor
  matter *more* because coverage must hold over a larger space. Names the three
  side-information sources that speed convergence and optimality most: covariates
  that index the difficulty regime (shrink effective σ), hierarchical partial
  pooling (informative priors → warm start), and anchoring lift/geo experiments
  (pin s*(x) for a few high-value contexts, interpolate the rest). Text-only, no
  new figure.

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

- **`notebooks/paper_new_figures.ipynb`** (+ jupytext `.py` source):
  self-contained, ~100 s, no MCMC. Reproduces **all six** new figures
  (`dollars_payback`, `convergence_robustness`, the two per-week
  `convergence_curves*`, and the two round-3 explanatory figures
  `difficulty_regimes` and `search_trajectory`) and prints every number quoted in
  the new sections. The per-week and search-trajectory figures read the
  trajectories retained during the same sweep that produces the robustness figure,
  so nothing is run twice. Executed with inline outputs so the figures are visible
  on open.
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

7 pages (PR #14 baseline) → longer in PR #15 with the toy demo → 13 pages with the
dollars and convergence sections → 14 pages with the two per-week
convergence-curve figures → **17 pages** now with the two round-3 explanatory
appendix figures (`difficulty_regimes`, `search_trajectory`) and the
contextual-bandit next-steps paragraph. All three explanatory figures and both
extra appendix subsections sit in the appendix, so the main-text length is barely
affected; if the total is a concern the two round-3 figures are the first to move
or drop.
