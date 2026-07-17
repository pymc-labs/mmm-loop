# Simulation design: adaptive budget experimentation for MMM

*Status: design and scaffolding document for the first `mmm-loop` simulation. It specifies what to build, why, and how, so that a single self-contained Jupyter notebook can be written directly from it. It is a plan, not the notebook.*

## 0. Purpose and how to read this

`mmm-loop` wraps PyMC-Marketing's MMM and `BudgetOptimizer` in an adaptive, logged budget-experiment loop: decide, act, wait, measure, learn, decide again. Before we build any of the live machinery, we need to prove (or scope down) the central claim the whole idea rests on. This document specifies the first deliverable that does that: a single self-contained notebook that runs a closed-loop simulation on a known, MMM-shaped world and shows, in plots, where the value is and where it is not.

"Self-contained" means one `.ipynb` under `notebooks/` that a reader can open and run top to bottom, with the explanation (markdown) and the code interleaved, producing every figure inline. No external data, no hidden state, no separate scripts to run first. Seeds are fixed so the numbers are reproducible.

This design is grounded in three artifacts, and the notebook should reuse their code and numbers rather than reinvent them:

1. Rocco De Rosa's reference simulation, `adaptive_budget_bandits.py` (numpy plus matplotlib, four parts): <https://xvejeqigllrgyapdyaxk.supabase.co/storage/v1/object/public/uploads/2026-07-08/059489667634-adaptive_budget_bandits.py>. This is "the code from Rocco" the notebook builds on. It already implements, and prints/plots numbers for, hierarchical Thompson sampling, doubly-robust off-policy evaluation, delay correction, and carryover credit assignment.
2. Rocco's blueprint, *Adaptive Budget Experimentation for MMM* (v2): <https://xvejeqigllrgyapdyaxk.supabase.co/storage/v1/object/public/uploads/2026-07-08/d78b4cbe9681-Adaptive_Budget_Experimentation_Blueprint_v2_RoccoDeRosa.pdf>. Prose plus code for the same four parts, with the actor model, reward-function menu, and roadmap. A companion note on feedback efficiency is here: <https://xvejeqigllrgyapdyaxk.supabase.co/storage/v1/object/public/uploads/2026-07-03/5837006c548e-Feedback_Efficiency_AdaptiveBudget_RoccoDeRosa.pdf>.
3. The `daimon-memory` design proposal with critical review, `teams/rd/marketing-analytics/mmm-bandits/coupling_bandits_pymc_marketing.qmd` (PR #377). This is the more skeptical document. Its "simulation-first roadmap" names the closed-loop verification as item 0, the single highest-value next step, and its critical review lists the four places the confident story should be doubted (objective conflict, carryover, overstated confounding, small-`T`). The notebook exists to turn those contested claims into plots.

The two Rocco documents are the enthusiastic framing. The qmd is the honest framing. The notebook should serve the honest framing: it must be as willing to *fail to reproduce* the pathology under benign conditions as it is to demonstrate it under adverse ones.

## 1. What the simulation must prove (and must be willing to disprove)

The notebook has one primary claim and four supporting ones. Each maps to a figure and a printed number.

**Primary claim (the thesis, qmd item 0).** A naive optimize-then-refit loop degrades the model that feeds it. Concretely: if you follow the one-shot optimizer's allocation every wave and re-fit the MMM on the resulting data, spend collapses onto the optimizer's preferred operating points, the spend variation that identifies each channel's response curve shrinks, and the posterior credible intervals on the curve parameters (especially the half-saturation `lambda_c`, which needs off-optimum variation to pin down) stop shrinking or widen, *despite more data accumulating*. A small, logged exploration budget restores identification at a bounded revenue cost. This is the "CIs widen despite more data" signature from qmd section 4.2 and section 7.4, and it is the sole reason the live loop is worth building.

This claim is contested inside the qmd's own critical review (section 8.3): real MMM data is identified off seasonality, budget-level changes, promotions, price, and competitor shocks that the myopic optimizer does not collapse, so the pathology may be second-order. The notebook must therefore run the demonstration under two regimes and report both honestly:

- **Adverse regime**: flat budget, no seasonality, no exogenous shocks. Expect the pathology to appear clearly.
- **Benign regime**: with seasonality and budget-level variation added. Expect the pathology to shrink or vanish, which *bounds* the claim rather than proving it universally.

If the pathology does not appear even in the adverse regime, that is a real and publishable finding, and the notebook should say so rather than tuning the world until it does.

**Supporting claim S1: pooling improves estimation of every effect, not just the winner.** Hierarchical Thompson sampling (channel then campaign) reaches lower RMSE across *all* campaign effects and tighter posteriors than independent arms, which is the property MMM cares about. Rocco part 1. Expected numbers from the blueprint: final RMSE about 0.09 (HierTS) versus about 0.14 (independent), roughly 34% lower.

**Supporting claim S2: delayed feedback must be corrected or reward is biased low.** Inverse-CDF reweighting (and its doubly-robust-in-time variant) recovers the eventual total from a partially-observed one. Rocco part 3. Expected number: 100 true conversions observed two periods out at `F=0.875` corrects from 87.5 back to 100.0.

**Supporting claim S3: carryover breaks naive attribution, and deconvolution fixes it.** When today's outcome is a superposition of several recent actions' adstocked effects, assigning it to the most recent action compresses estimates toward the mean (reward bleeding). Ridge deconvolution against the carryover-weighted design matrix recovers the true per-channel marginal effects. Rocco part 4. Expected numbers: naive RMSE about 0.13, deconvolution RMSE about 0.01, roughly 10x lower.

**Supporting claim S4: you can score policies offline from one logged run.** Because every action's propensity is logged, doubly-robust off-policy evaluation recovers the value of an unseen target policy from a single behavior-policy log, at much lower variance than plain IPS. Rocco part 2. Expected numbers: true value about 1.28, IPS about 1.30 (std 0.76), DR about 1.26 (std 0.25), roughly 3x lower variance.

S1 through S4 are Rocco's four parts, largely already coded. The novel work in this notebook is the primary claim, which requires extending Rocco's arm-bandit harness to an MMM-shaped response (adstock plus saturation), and running the actual optimize-then-refit loop. This is exactly Rocco's roadmap item 1 ("extend the section 9 harness to a full MMM response with adstock/saturation") and the qmd's item 0.

## 2. The data-generating process (the simulated world)

Everything hinges on a known-truth simulator so we can measure estimation error and identification against ground truth. Keep it deliberately simple and MMM-shaped.

**Channels and response.** `C` channels (start with `C = 6`). Each channel `c` has a steady-state Hill saturation response, matching the notation in the qmd:

```
r_c(s; theta_c) = beta_c * s**alpha_c / (s**alpha_c + lambda_c**alpha_c)
```

with `beta_c` the ceiling in revenue units, `lambda_c` the half-saturation spend, and `alpha_c` the shape (`alpha_c <= 1` concave, `alpha_c > 1` S-curve). Include at least one S-curve channel so the funding decision is a genuine threshold (knapsack) choice, not a smooth water-filling one, which is where the numerical optimizer earns its place over a ranking heuristic.

**Carryover.** Apply geometric adstock before saturation, with a per-channel decay `delta_c` and a max lag `L` (start with `L = 6`, weekly). This is the piece that the qmd's critical review (section 8.2) says the static per-wave dose-response mis-specifies, so the simulator must include it and the notebook must confront it (see section 3, block F and H).

**Observation and delay.** Weekly waves `t = 1..T`. Response is observed with Gaussian (or Poisson, for conversion counts) noise of scale `sigma`, and with a reporting delay: a fraction `F_d(tau)` of a wave's eventual outcome has landed `tau` weeks later (geometric or Weibull CDF). Default `T` in the tens (start `T = 52`, then stress at `T = 30`), because that is the realistic MMM regime and the qmd (section 8.5) insists the small-`T` case be tested rather than assumed away.

**Context and non-stationarity (for the benign and drift regimes).** Optional weekly seasonality multiplier and an optional slow drift in `theta` (creative fatigue) to test the value-of-information timescale precondition (qmd section 8.4). Off by default; toggled on for the benign and stress runs.

**Parameter table (starting values, all tunable at the top of the notebook).**

| Symbol | Meaning | Default |
|---|---|---|
| `C` | channels | 6 |
| `T` | decision waves (weeks) | 52 (stress: 30) |
| `beta_c`, `alpha_c`, `lambda_c` | Hill parameters (known truth) | drawn from fixed ranges, one S-curve forced |
| `delta_c`, `L` | adstock decay and max lag | 0.5, 6 |
| `sigma` | observation noise | set for a realistic signal-to-noise |
| `F_d` | delay CDF | geometric, `p = 0.5` |
| `B_t` | total budget per wave | flat (adverse) or seasonal (benign) |
| `epsilon` | exploration fraction | swept over {0, 0.05, 0.1, 0.2} |
| `SEEDS` | Monte Carlo repetitions | 300 (match Rocco) |

## 3. Notebook structure, block by block

Target file: `notebooks/adaptive_budget_simulation.ipynb`. Each block below is one or more markdown-plus-code cell groups. Blocks A, B, and C are the new closed-loop core. Blocks D through G lift Rocco's four parts almost verbatim as validated building blocks. Block H is the honest stress test. Each block states the claim it serves and the figure it produces.

### Block 0: setup and framing
Markdown: the one-paragraph thesis and the "willing to disprove it" stance from section 1. Imports (`numpy`, `matplotlib`, `scipy`; optionally `pymc_marketing` for the faithful variant, see section 4). Fixed master seed. A small parameters cell holding the table from section 2.

### Block A: the world and the one-shot optimizer (baseline)
Serves: establishes ground truth and the myopic baseline that the bandit value is defined against (qmd section 3).
Code: implement `r_c(s; theta)` (Hill), geometric adstock, and the known-`theta` simulator that maps a spend vector plus history to noisy, delayed outcomes. Implement the one-shot allocation as a constrained `argmax` of posterior-mean response under a budget equality constraint and per-channel bounds. For the first cut, solve it with `scipy.optimize.minimize` (SLSQP), which mirrors what PyMC-Marketing's `BudgetOptimizer` does internally; note in markdown that the faithful variant swaps in `BudgetOptimizer` directly (section 4).
Output: a plot of the six response curves with the one-shot optimal operating point marked on each. This makes "the optimizer parks each channel at one point" visible before the loop even runs.

### Block B: the measurement-decay demonstration (the primary claim, adverse regime)
Serves: the primary thesis.
Code: the closed loop. Start from a deliberately imperfect prior (as Rocco does, prior mean set a bit off the truth). Each wave: (1) fit the response posterior to data through wave `t-1`; (2) run the one-shot optimizer on the posterior mean to get `s_t*`; (3) simulate noisy, delayed outcomes at `s_t*`; (4) append to the log and re-fit. Track, per wave: the posterior credible-interval width on each `lambda_c` (and `alpha_c`), the realized spend per channel, and cumulative revenue. Run over `SEEDS` and average.
For the fit, use fast conjugate or linearized-Gaussian updates rather than a full MCMC refit per wave (qmd section 6.1 recommends `conjugate` for exactly this; the open gap in Rocco's blueprint is that HierTS's closed form is Gaussian-linear while the MMM response is nonlinear, so linearize around the current operating point or use a Laplace approximation). State this approximation explicitly in markdown as a known simplification of the first cut.
Output (the headline figure): posterior CI width on `lambda_c` versus wave, for under-funded channels, showing the width flattening or widening even as the number of observations grows. A second panel shows spend variation (per-channel spend range over a trailing window) collapsing. This is the "CIs widen despite more data" plot that justifies or scopes down the whole program.

### Block C: the exploration fix (the primary claim, recovery)
Serves: the primary thesis, second half.
Code: repeat Block B but mix the greedy allocation with a logged reference design: with probability `epsilon`, perturb the budget shares within guardrails (a `{down, hold, up}` discrete perturbation per channel, per the blueprint section 4), and log the generalized propensity `e_{c,t}` of the decision. Sweep `epsilon` over {0, 0.05, 0.1, 0.2}.
Output: (1) the same CI-width figure as Block B overlaid for each `epsilon`, showing identification recovering as `epsilon` rises; (2) the explicit trade-off plot: revenue regret (roughly `epsilon * mean_gap * T`) on one axis against lift-CI width on the other, so exploration reads as a measurement budget with a known premium, not waste. Mark the `epsilon` that hits a target CI width.
Include the two exploration flavors the critical review demands be compared (qmd section 8.1): a regret-minimizing Thompson perturbation and a variance-minimizing (Neyman or D-optimal) perturbation. The tension is that Thompson under-samples the off-optimum regions that identification needs, so the notebook should show whether the variance-minimizing design recovers `lambda_c` faster per unit of regret. This is the sharpest technical question in the whole design; do not bury it.

### Block D: hierarchical Thompson sampling (Rocco part 1)
Serves: S1.
Code: lift `run_TS(seed, hier)` and `run_static(seed)` from Rocco's `adaptive_budget_bandits.py` almost verbatim (one channel, `K = 15` campaigns, imperfect low prior). Keep his conjugate HierTS update (channel-mean posterior, sample channel mean, campaign posterior given mean).
Output: Rocco's two-panel figure, RMSE of all campaign effects and posterior uncertainty, HierTS versus independent. Print the final cumulative-regret and RMSE line. Add the honest caveat from the blueprint: on pure best-arm regret the two are comparable; hierarchy's payoff is estimation quality and cold-start correction under sparse data, which is the drill-down regime.

### Block E: delayed feedback correction (Rocco part 3)
Serves: S2.
Code: lift `delay_correct(observed, F_tau, m_pred=None)` verbatim (inverse-CDF and doubly-robust-in-time). Reproduce the worked number.
Output: printed check (100.0 recovered from 87.5). Optionally a small plot of correction quality versus observation age.

### Block F: carryover credit assignment (Rocco part 4)
Serves: S3, and it is the concrete answer to the qmd's carryover objection (section 8.2).
Code: lift the `deconvolve(y, a, K, h, lam)` demonstration verbatim (5 campaigns, geometric carryover, 500 days) comparing naive attribution to ridge deconvolution against the carryover-weighted design matrix.
Output: Rocco's grouped bar chart (true, naive, deconvolution) with RMSE in the legend. Markdown ties this back to Block B: the loop's reward should be the deconvolved posterior marginal contribution per action, not raw observed sales, which is why the belief object stays the MMM and not a model-free bandit.

### Block G: off-policy evaluation (Rocco part 2)
Serves: S4.
Code: lift `logged(seed, eps)` and the IPS-versus-DR scoring verbatim. Score an unseen target policy from one logged behavior-policy run.
Output: printed true-versus-IPS-versus-DR with standard deviations, showing DR's roughly 3x lower variance. Markdown notes this is what lets us pre-screen many candidate loops offline before committing budget, and to pair it with purged or combinatorial cross-validation to guard against backtest overfit.

### Block H: honest stress tests (from the critical review)
Serves: bounding the primary claim; this block is what separates a sales demo from an internal decision document.
Three short runs, each a paragraph plus one figure:
1. **Small-`T`** (`T = 30`, `C = 10`): re-run Block B and C and report whether the DR and kernel estimators are data-starved and whether the `epsilon` needed to move a lift CI to a decision-relevant width is a large fraction of budget (tripping the welfare floor). The qmd (section 8.5) says the "exploration as a tunable measurement budget" story lives in an asymptotic regime this problem rarely reaches; show where the constants dominate.
2. **Non-stationarity** (`theta` drifts on the reallocation timescale): re-run Block B and C with drift on, and show the value-of-information premium over the myopic optimizer shrinking as the stability horizon approaches the learning time (qmd section 8.4). The honest recommendation under heavy drift may be "re-fit more often, explore less."
3. **Benign regime** (seasonality plus budget-level variation on): re-run Block B and show the pathology shrinking, bounding the claim (qmd section 8.3).

### Block I: what this does and does not prove
Markdown only. A candid summary: which claims the plots support, which they scope down, and the residual open gaps (nonlinear response versus Gaussian-linear closed form, reward-definition ambiguity, carryover on top of reporting delay). Restate that the deployable product is weekly logged budget reallocation across controllable online channels plus periodic lift tests, not a per-impression auction bandit, and not offline channels (qmd section 7.1). End with the roadmap pointer: the cheap, high-value pieces that follow this simulation are the posterior-sampling wrapper, the propensity-logging contract, and the identification diagnostic (qmd roadmap items 1 through 3).

## 4. Fast-first, faithful-second

The first cut should run in seconds to a couple of minutes on a laptop across all seeds. That means conjugate or linearized-Gaussian posterior updates (Rocco's approach) rather than a full PyMC refit per wave. This is a deliberate faithfulness debt, stated in the notebook.

A second, optional variant (guarded behind a flag, or a follow-up notebook) swaps two components for their faithful counterparts to check the approximation did not drive the result:

- Replace the SLSQP `argmax` with PyMC-Marketing's `BudgetOptimizer` called on posterior draws (the posterior-sampling wrapper, qmd roadmap item 1, blueprint algorithm A). The inner `argmax` already exists; the wrapper draws `theta_tilde` from the posterior and calls the optimizer per draw, which turns the default `average_response` utility into a single-draw Thompson step.
- Replace the conjugate update with a real PyMC-Marketing MMM refit on the accumulated log, at a coarser wave cadence to keep it tractable.

The exploration policies do not need to be written from scratch either. `rovingbandit` (<https://github.com/py-econometrics/rovingbandit>) already implements Thompson, UCB, epsilon-greedy, best-arm identification, and the identification-relevant `VarianceMinimization` family (`EpsilonNeymanAllocation`, `KasySautmann`). It is the natural library for the Block C regret-versus-variance comparison. `conjugate` (<https://williambdean.github.io/conjugate/>) provides the fast conjugate updates for the harness. Treat both as optional dependencies used to test framings, not as hard requirements of the self-contained notebook; the numpy-only path (Rocco's) must remain runnable with no extra installs.

## 5. Dependencies and scaffolding

The repo already ships `pymc`, `pymc-marketing` 0.19.4, and `pandas` via pixi. The notebook additionally needs `numpy`, `scipy`, and `matplotlib`; add `matplotlib` and `scipy` to the pixi dependencies if not already resolved transitively. Keep the self-contained path to `numpy`, `scipy`, and `matplotlib` only. `pymc-marketing`, `rovingbandit`, and `conjugate` are for the faithful and comparison variants.

As reusable functions stabilize in the notebook, migrate them into the `mmm_loop` package so later work imports rather than copies:

- `mmm_loop/response.py`: Hill saturation, geometric adstock, the known-`theta` simulator.
- `mmm_loop/allocate.py`: the one-shot SLSQP allocation and the posterior-sampling wrapper.
- `mmm_loop/explore.py`: the epsilon reference design and propensity logging (`e_{c,t}`).
- `mmm_loop/estimate.py`: conjugate or linearized updates, delay correction, kernel deconvolution.
- `mmm_loop/evaluate.py`: IPS, SNIPS, and DR off-policy evaluation.

The notebook is the source of truth for v0; the package extraction is a follow-up, not a blocker.

## 6. Out of scope for v0

Live platform API plumbing, attribution reconciliation against real ad-platform reporting, real client data, a full MCMC-per-wave loop at scale, offline channels (TV and out-of-home), and the paper-faithful reimplementation of simplified reference policies. These are downstream of a green light from this simulation. The blueprint's own scope note applies: the math is roughly 10% of a real deployment; this notebook is that 10%, run against a known world.

## 7. Acceptance criteria

The notebook is done when it runs top to bottom from a clean environment with fixed seeds and produces:

1. The Block B headline figure showing the CI-widening pathology in the adverse regime (or a clear, stated null result).
2. The Block C figure showing exploration recovering identification, with the explicit regret-versus-CI-width trade-off and the `epsilon` that hits a target.
3. The Block C regret-minimizing-versus-variance-minimizing exploration comparison.
4. Rocco's four reference numbers reproduced within Monte Carlo error: HierTS RMSE roughly 0.09 versus 0.14 (S1), delay 87.5 corrected to 100.0 (S2), deconvolution roughly 10x lower RMSE (S3), DR roughly 3x lower variance than IPS (S4).
5. The Block H stress panels for small-`T`, non-stationarity, and the benign regime.
6. A Block I summary that states plainly what was and was not shown.

Reproducibility is a hard requirement: same seeds, same numbers.

## 8. Provenance

This design consolidates Rocco De Rosa's reference simulation and blueprint (the four building blocks and their target numbers) with the `daimon-memory` proposal and its critical review (the closed-loop thesis, the four objections, and the simulation-first roadmap). The novel content here is the MMM-shaped closed-loop harness (Blocks A through C) that turns the contested primary claim into a testable plot, and the insistence that the notebook report null and bounding results as readily as confirming ones.
