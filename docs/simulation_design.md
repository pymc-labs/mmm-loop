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

**Primary claim (the thesis, qmd item 0).** A naive optimize-then-refit loop degrades the model that feeds it. Concretely: if you follow the one-shot optimizer's allocation every wave and re-fit the MMM on the resulting data, spend collapses onto the optimizer's preferred operating points, the spend variation that identifies each channel's response curve shrinks, and the posterior credible intervals on the curve parameters (especially the half-saturation `lambda_c`, which needs off-optimum variation to pin down) stop shrinking, *despite more data accumulating*. A small, logged exploration budget restores identification at a bounded revenue cost. This is the "learning stalls despite more data" signature from qmd section 4.2 and section 7.4, and it is the sole reason the live loop is worth building.

A precise note on the signature, because it is easy to overclaim. In the **stationary** adverse regime (flat budget, no seasonality, no drift), a correctly specified Bayesian/Laplace update has posterior variance that is monotonically non-increasing in accumulated data: it can *plateau* or *stop shrinking*, but it cannot *widen* from more data alone. So the falsifiable signature in the stationary regime is "CI width plateaus well above the width a spread-out design would reach," not literal widening. Literal widening of a `lambda_c` interval as observations grow requires one of: model drift (the Block H2 non-stationary regime), misspecification, or the re-linearization-around-a-moving-operating-point artifact of the fast harness (section 5). Reserve the word "widen" for those cases and name the mechanism when the notebook claims it; otherwise report a plateau.

This claim is contested inside the qmd's own critical review (section 8.3): real MMM data is identified off seasonality, budget-level changes, promotions, price, and competitor shocks that the myopic optimizer does not collapse, so the pathology may be second-order. The notebook must therefore run the demonstration under two regimes and report both honestly:

- **Adverse regime**: flat budget, no seasonality, no exogenous shocks. Expect the pathology to appear clearly.
- **Benign regime**: with seasonality and budget-level variation added. Expect the pathology to shrink or vanish, which *bounds* the claim rather than proving it universally.

If the pathology does not appear even in the adverse regime, that is a real and publishable finding, and the notebook should say so rather than tuning the world until it does.

**Supporting claim S1: pooling improves estimation of every effect, not just the winner.** Hierarchical Thompson sampling (channel then campaign) reaches lower RMSE across *all* campaign effects and tighter posteriors than independent arms, which is the property MMM cares about. Rocco part 1. Expected numbers from the blueprint: final RMSE about 0.09 (HierTS) versus about 0.14 (independent), roughly 36% lower.

**Supporting claim S2: delayed feedback must be corrected or reward is biased low.** Inverse-CDF reweighting (and its doubly-robust-in-time variant) recovers the eventual total from a partially-observed one. Rocco part 3. Expected number: 100 true conversions observed two periods out at `F=0.875` corrects from 87.5 back to 100.0.

**Supporting claim S3: carryover breaks naive attribution, and deconvolution fixes it.** When today's outcome is a superposition of several recent actions' adstocked effects, assigning it to the most recent action compresses estimates toward the mean (reward bleeding). Ridge deconvolution against the carryover-weighted design matrix recovers the true per-channel marginal effects. Rocco part 4. Expected numbers: naive RMSE about 0.13, deconvolution RMSE about 0.01, roughly 13x lower.

**Supporting claim S4: you can score policies offline from one logged run.** Because every action's propensity is logged, doubly-robust off-policy evaluation recovers the value of an unseen target policy from a single behavior-policy log, at much lower variance than plain IPS. Rocco part 2. Expected numbers: true value about 1.28, IPS about 1.30 (std 0.76), DR about 1.26 (std 0.25), roughly 3x lower standard deviation (about 9x lower variance).

S1 through S4 are Rocco's four parts, largely already coded. The novel work in this notebook is the primary claim, which requires extending Rocco's arm-bandit harness to an MMM-shaped response (adstock plus saturation), and running the actual optimize-then-refit loop. This is exactly Rocco's blueprint-roadmap item 1 ("extend the section 9 harness to a full MMM response with adstock/saturation") and the qmd's item 0.

## 2. The data-generating process (the simulated world)

Everything hinges on a known-truth simulator so we can measure estimation error and identification against ground truth. Keep it deliberately simple and MMM-shaped.

**Channels and response.** `C` channels (start with `C = 6`). Each channel `c` has a steady-state Hill saturation response, matching the notation in the qmd:

```
r_c(s; theta_c) = beta_c * s**alpha_c / (s**alpha_c + lambda_c**alpha_c)
```

with `beta_c` the ceiling in revenue units, `lambda_c` the half-saturation spend, and `alpha_c` the shape (`alpha_c <= 1` concave, `alpha_c > 1` S-curve). Include at least one S-curve channel so the funding decision is a genuine threshold (knapsack) choice, not a smooth water-filling one, which is where the numerical optimizer earns its place over a ranking heuristic.

**Carryover.** Apply geometric adstock before saturation, with a per-channel decay `delta_c` and a max lag `L` (start with `L = 6`, weekly). This is the piece that the qmd's critical review (section 8.2) says the static per-wave dose-response mis-specifies, so the simulator must include it and the notebook must confront it (see section 4, block F and H).

**Observation and delay.** Weekly waves `t = 1..T`. Response is observed with Gaussian (or Poisson, for conversion counts) noise of scale `sigma`, and with a reporting delay: a fraction `F_d(tau)` of a wave's eventual outcome has landed `tau` weeks later (geometric or Weibull CDF). Default `T` in the tens (start `T = 52`, then stress at `T = 30`), because that is the realistic MMM regime and the qmd (section 8.5) insists the small-`T` case be tested rather than assumed away.

**Context and non-stationarity (for the benign and drift regimes).** Optional weekly seasonality multiplier and an optional slow drift in `theta` (creative fatigue) to test the value-of-information timescale precondition (qmd section 8.4). Off by default; toggled on for the benign and stress runs.

**Parameter table (starting values, all tunable at the top of the notebook).**

| Symbol | Meaning | Default |
|---|---|---|
| `C` | channels | 6 (stress: 10) |
| `T` | decision waves (weeks) | 52 (stress: 30) |
| `beta_c`, `alpha_c`, `lambda_c` | Hill parameters (known truth) | drawn from fixed ranges, one S-curve forced |
| `delta_c`, `L` | adstock decay and max lag | 0.5, 6 |
| `sigma` | observation noise | set for a realistic signal-to-noise |
| `F_d` | delay CDF | geometric, `p = 0.5` |
| `B_t` | total budget per wave | flat (adverse) or seasonal (benign) |
| `epsilon` | exploration fraction | swept over {0, 0.05, 0.1, 0.2} |
| `rho` | cumulative-regret cap (fraction of oracle revenue) | swept over {0.01, 0.02, 0.05} |
| `SEEDS` | Monte Carlo repetitions | 300 (match Rocco) |

## 3. The two exploration objectives and their trade-off

This is the conceptual core Juan asked to be made explicit, and it is the deciding question for whether `mmm-loop` needs to build anything beyond Thompson sampling. Every wave the loop allocates a fixed budget across channels. Two different objectives can drive that allocation, and they pull in opposite directions. The simulation exists to measure where they disagree, by how much, and under what conditions, rather than to assert one wins.

### 3.1 Objective 1: regret minimization (earn now)

The classic bandit objective is to maximize expected cumulative revenue, equivalently to minimize regret against an oracle that knows the true `theta`.

Let `s*(theta) = argmax_s R(s; theta)` be the oracle allocation under a budget constraint, where `R(s; theta) = sum_c r_c(s_c; theta_c)` is total steady-state response. Per-wave regret is `R(s*(theta), theta) - R(s_t, theta)`, and the objective is to minimize the sum over `t = 1..T`.

Two policies serve it. Greedy acts at the `argmax` of the posterior-mean response (pure exploitation, no exploration). Thompson sampling draws `theta_tilde` from the posterior and acts optimally for that draw, so it explores, but only in proportion to posterior uncertainty about the reward-optimal action. Thompson has no term that values learning the shape of the curve away from the optimum; its exploration is a by-product of not yet knowing which allocation is best.

The property this objective exposes, and the reason the whole program exists: as data accumulates the posterior concentrates on the reward-relevant region, so Thompson's spend distribution collapses toward `s*`. For a well-funded channel that operating point sits high on the saturation plateau, where the curve is flat and the sensitivity of response to the half-saturation parameter, `dr/dlambda`, is near zero. The allocations that minimize regret therefore carry almost no information about `lambda_c`. Regret minimization is structurally information-starving for exactly the saturation parameters MMM needs to pin down.

### 3.2 Objective 2: variance minimization (learn the curve)

The experimental-design objective is to choose the allocation (or a perturbation of it) to maximize information about `theta`, equivalently to minimize the posterior variance of the parameters we will report and act on.

Under the linearized-Gaussian model used in the fast harness, one wave at spend `s` on channel `c` contributes Fisher information `g_c(s) g_c(s)^T / sigma^2` to that channel's information matrix `M_c`, where `g_c(s) = grad_theta r_c(s; theta) = [dr/dbeta, dr/dalpha, dr/dlambda]` evaluated at the current estimate. The post-wave posterior covariance is approximately `(M_c + prior_precision)^-1`. Different scalar summaries of `M_c` give different design criteria:

- **D-optimality**: maximize `log det M_c`, shrinking the volume of the joint credible ellipsoid over all parameters.
- **A-optimality**: minimize `trace(M_c^-1)`, shrinking average parameter variance.
- **c-optimality (targeted)**: minimize the variance of a single reported scalar, for example the incremental lift or the marginal ROAS `dr/ds` at the planned operating point. This is usually the interval a Head of Marketing actually needs tight, so it is the honest target and the one the frontier plots use.

Neyman allocation and the Kasy-Sautmann adaptive rule are the multi-arm special cases: allocate sampling across arms proportional to outcome standard deviation (Neyman), or directly to minimize the variance of the welfare-relevant contrast (Kasy-Sautmann, which is c-optimality for the treatment-effect estimand). Both are available in `rovingbandit`'s `VarianceMinimization` family (see section 6).

The property this objective exposes: `g_c(s)` for the Hill curve peaks in the `lambda_c` direction near the half-saturation spend and in the `alpha_c` direction near the inflection, both of which lie off the optimizer's operating point. The information-maximizing perturbation deliberately pushes spend toward those levels. It buys identification but concedes revenue, because those are not the reward-optimal spend levels.

### 3.3 Why they conflict (the crux)

The regret objective wants to sit still at `s*`. The variance objective wants to move to where the curve bends. The distance between those two spend levels is the conflict, and it is not constant:

- **Concave channel funded near saturation**: `s*` sits on the flat plateau, far from the informative half-saturation region. Conflict is sharp. This is the adverse case and where directed exploration should pay off most.
- **S-curve channel funded near its steep region**: `s*` already sits close to the inflection where information is high. Conflict is mild, and Thompson's incidental exploration may already identify the curve.
- **Under-funded channel**: `s*` is at or near zero spend, so the curve above the current level is never probed at all under greedy, and only rarely under Thompson. Conflict is total, and identification depends entirely on deliberate exploration.

Reporting the conflict as a function of curve shape and funding level, rather than as one headline number, is what makes the finding actionable: it tells us which channels in a real MMM would benefit from directed exploration and which would not.

### 3.4 The unified view: constrained design (the product's real objective)

The deployable objective is neither pure. It is to minimize the posterior variance of the reported lift / marginal-ROAS contrast subject to a cap on cumulative regret, a welfare floor the client agrees to. Equivalently, spend a bounded measurement budget of revenue to buy identification. The constrained-design formulation is what turns the loose "exploration as a tunable measurement budget" slogan into something testable:

```
maximize    information functional of M over the exploration waves
subject to  E[cumulative regret] <= rho * (oracle revenue),
            per-channel spend guardrails, and budget equality per wave.
```

`epsilon` (the exploration fraction, how often we perturb) and `rho` (the regret cap, how much revenue we are willing to spend on measurement) are the two knobs. Sweeping them traces the trade-off frontier. Greedy (P0) is the `rho -> 0` corner of this family: with no measurement budget the constrained design never perturbs and falls back to the posterior-mean `argmax`. A pure D-optimal design is the large-`rho` corner (spend freely to identify). Thompson sampling is *not* an endpoint of this family: its exploration is incidental to posterior width rather than a directed measurement spend, so it is a separate reference policy the frontier is measured against, not a corner of it. The interesting question is whether any interior point on that frontier dominates Thompson, and by how much.

### 3.5 How the notebook compares them (protocol)

All policies run on the identical world, seeds, and budget, so any difference in outcome is causal, not a sampling artifact. The menu:

- **P0 greedy**: posterior-mean `argmax`, no exploration. The regret floor and the identification worst case.
- **P1 Thompson**: regret-minimizing with incidental exploration. The baseline the product must beat to justify itself.
- **P2 epsilon-greedy**: undirected uniform perturbation at cost `epsilon`. Isolates how much of any gain is just "move around at all" versus "move around cleverly."
- **P3 variance-minimizing**: directed perturbation at the same `epsilon`, in two variants, D-optimal (all parameters) and c-optimal (the reported lift contrast).
- **P4 constrained hybrid**: variance-minimizing subject to the regret cap `rho`, the section 3.4 objective. This is the candidate product policy.

Metrics, per policy, averaged over `SEEDS`:

1. **Regret**: cumulative revenue regret versus wave.
2. **Identification**: posterior CI width (and terminal variance, or `-log det M`) on `lambda_c` and on the reported lift contrast, versus wave, plus waves-to-target-CI.
3. **Decision quality**: probability the chosen allocation is within 5% of oracle revenue, versus wave and terminal. This is the metric that matters if identification is only instrumental: a policy that identifies the curve slower but still allocates well may be fine.
4. **The trade-off frontier**: a single scatter with cumulative regret on the x-axis and terminal lift-CI width (or waves-to-target) on the y-axis, one point per policy and per `epsilon`/`rho` on the sweep. The product thesis is that P3 and P4 sit below-left of P1 and P2 on this frontier in the adverse regime, buying more identification per unit of regret.

The expected finding, stated as a hypothesis the run is allowed to refute: at matched exploration cost the variance-minimizing design reaches a decision-relevant lift CI in materially fewer waves than Thompson, because Thompson under-samples the off-optimum region that identifies `lambda_c`; the gap is largest for concave, well-funded channels and in the adverse regime, and it narrows, possibly to zero, in the benign regime and for S-curve channels whose optimum already sits in the informative region. If P1 and P3 land on the same frontier point, the honest conclusion is that directed exploration is not worth building and Thompson suffices, which is an equally publishable and money-saving result.

Two caveats to write directly into the notebook. First, the D-optimal and c-optimal designs are computed under the same linearization used for the fit, so they are optimal for the approximation, not the true nonlinear curve; the faithful variant (section 5) re-checks this by scoring the same designs against a full posterior. Second, the information calculus assumes stationary `theta`, so the drift stress test (Block H) is where the variance objective's advantage should erode: under fast drift the curve you identified is already stale, and the honest recommendation may be to explore less and re-fit more often.

## 4. Notebook structure, block by block

Target file: `notebooks/adaptive_budget_simulation.ipynb`. Each block below is one or more markdown-plus-code cell groups. Blocks A, B, C, and C2 are the new closed-loop core, with C2 (the regret-vs-variance objective comparison) as the centerpiece. Blocks D through G lift Rocco's four parts almost verbatim as validated building blocks. Block H is the honest stress test, and Block I the candid summary. Each block states the claim it serves and the figure it produces.

### Block 0: setup and framing
Markdown: the one-paragraph thesis, the "willing to disprove it" stance from section 1, and a pointer to the two-objective trade-off (section 3) as the question the notebook is built to answer. Imports (`numpy`, `matplotlib`, `scipy`; optionally `pymc_marketing` for the faithful variant, see section 5). Fixed master seed. A small parameters cell holding the table from section 2.

### Block A: the world and the one-shot optimizer (baseline)
Serves: establishes ground truth and the myopic baseline that the bandit value is defined against (qmd section 3).
Code: implement `r_c(s; theta)` (Hill), geometric adstock, and the known-`theta` simulator that maps a spend vector plus history to noisy, delayed outcomes. Implement the one-shot allocation as a constrained `argmax` of posterior-mean response under a budget equality constraint and per-channel bounds. For the first cut, solve it with `scipy.optimize.minimize` (SLSQP), which mirrors what PyMC-Marketing's `BudgetOptimizer` does internally; note in markdown that the faithful variant swaps in `BudgetOptimizer` directly (section 5).
Output: a plot of the six response curves with the one-shot optimal operating point marked on each. This makes "the optimizer parks each channel at one point" visible before the loop even runs.

### Block B: the measurement-decay demonstration (the primary claim, adverse regime)
Serves: the primary thesis.
Code: the closed loop. Start from a deliberately imperfect prior (as Rocco does, prior mean set a bit off the truth). Each wave: (1) fit the response posterior to data through wave `t-1`; (2) run the one-shot optimizer on the posterior mean to get `s_t*`; (3) simulate noisy, delayed outcomes at `s_t*`; (4) append to the log and re-fit. Track, per wave: the posterior credible-interval width on each `lambda_c` (and `alpha_c`), the realized spend per channel, and cumulative revenue. Run over `SEEDS` and average.
For the fit, use fast conjugate or linearized-Gaussian updates rather than a full MCMC refit per wave (qmd section 6.1 recommends `conjugate` for exactly this; the open gap in Rocco's blueprint is that HierTS's closed form is Gaussian-linear while the MMM response is nonlinear, so linearize around the current operating point or use a Laplace approximation). State this approximation explicitly in markdown as a known simplification of the first cut.
Output (the headline figure): posterior CI width on `lambda_c` versus wave, for a **concave, well-funded channel whose `s*` sits on the saturation plateau**, showing the width plateauing well above the width a spread-out design reaches, even as the number of observations grows. This is the sharp "more data, no shrinkage" case per section 3.3 (`s*` is far from the informative half-saturation region). A second panel shows spend variation (per-channel spend range over a trailing window) collapsing. Also plot an **under-funded channel** (`s*` near zero) as the "total conflict / never identified" case: it reads as always-wide because it is never probed, which is a distinct failure mode from the plateau channel and should not be conflated with "no shrinkage despite more data." This is the learning-stall plot that justifies or scopes down the whole program.

### Block C: the exploration fix (the primary claim, recovery)
Serves: the primary thesis, second half.
Code: repeat Block B but mix the greedy allocation with a logged reference design: with probability `epsilon`, perturb the budget shares within guardrails (a `{down, hold, up}` discrete perturbation per channel, per the blueprint section 4), and log the generalized propensity `e_{c,t}` of the decision. Sweep `epsilon` over {0, 0.05, 0.1, 0.2}.
Output: (1) the same CI-width figure as Block B overlaid for each `epsilon`, showing identification recovering as `epsilon` rises; (2) the explicit trade-off plot: revenue regret (roughly `epsilon * mean_gap * T`) on one axis against lift-CI width on the other, so exploration reads as a measurement budget with a known premium, not waste. Mark the `epsilon` that hits a target CI width.
This block establishes that *some* logged exploration restores identification. Block C2 asks the sharper question of *which kind* of exploration does it most cheaply.

### Block C2: the objective comparison (regret vs variance, the trade-off)
Serves: the primary thesis, decisive half. This is the block that implements section 3 and answers Juan's question directly, so do not compress it. It decides whether `mmm-loop` needs more than Thompson sampling.
Code: run the full policy menu from section 3.5 (P0 greedy, P1 Thompson, P2 epsilon-greedy, P3 variance-minimizing in D-optimal and c-optimal variants, P4 constrained hybrid under regret cap `rho`) on the identical world, seeds, and per-wave budget, so any outcome difference is causal. Each policy shares Block B's fit and one-shot optimizer; they differ only in how the wave's allocation is perturbed:
- P1 Thompson: draw `theta_tilde` from the posterior, allocate at its `argmax`. Randomization is incidental to posterior width.
- P3 variance-minimizing: with probability `epsilon`, choose the guardrailed perturbation that maximizes the design criterion on the linearized information matrix `M_c` (D-optimal `log det M_c`, or c-optimal on the reported lift contrast) instead of a random or greedy move. Reuse `rovingbandit`'s `VarianceMinimization` / `EpsilonNeymanAllocation` / `KasySautmann` where possible (section 6) rather than hand-rolling.
- P4 constrained hybrid: the variance-minimizing move, but only spent while cumulative regret stays under `rho * oracle_revenue`; otherwise fall back to greedy. Sweep `rho` over {0.01, 0.02, 0.05}. Note that `epsilon` and `rho` are not independent knobs here: `epsilon` sets the *frequency* of the directed perturbation (how often a measurement wave is attempted) and `rho` is the *hard cumulative stop* that ends all perturbation once the regret budget is exhausted. When both bind, the run degenerates to greedy for its remaining waves, which produces flat-tail frontier points; hold `epsilon` fixed and sweep `rho` (or vice versa) when reading the frontier so the two effects are not confounded.
Track, per policy and per wave: cumulative regret, posterior CI width on `lambda_c` and on the reported lift contrast (plus `-log det M`), and the decision-quality probability that the chosen allocation is within 5% of oracle revenue.
Output (three figures, the heart of the deliverable):
1. Identification vs cost curves: CI width on the lift contrast vs wave, one line per policy at matched `epsilon`, showing whether P3/P4 collapse the interval faster than P1/P2.
2. The trade-off frontier: cumulative regret on the x-axis against terminal lift-CI width (and against waves-to-target-CI) on the y-axis, one point per policy and per `epsilon`/`rho`. The product thesis is that P3 and P4 lie below-left of P1 and P2, buying more identification per unit of regret; a policy that Pareto-dominates is the recommendation.
3. Conflict-by-channel: the regret-vs-variance gap resolved per channel against curve shape (`alpha_c`) and funding level, per section 3.3, so the reader sees *which* channels justify directed exploration rather than a single averaged verdict.
Honest reporting: if P1 (Thompson) sits on the same frontier point as P3, state plainly that directed exploration is not worth building. Repeat the whole comparison under the benign regime (Block H) where the gap is expected to shrink, and flag that the D-optimal criterion is optimal only for the linearization (the faithful variant, section 5, re-scores the same designs against a full posterior).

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
Output: printed true-versus-IPS-versus-DR with standard deviations, showing DR's roughly 3x lower standard deviation (about 9x lower variance). Markdown notes this is what lets us pre-screen many candidate loops offline before committing budget, and to pair it with purged or combinatorial cross-validation to guard against backtest overfit.

### Block H: honest stress tests (from the critical review)
Serves: bounding the primary claim; this block is what separates a sales demo from an internal decision document.
Three short runs, each a paragraph plus one figure:
1. **Small-`T`** (`T = 30`, `C = 10`): re-run Block B and C and report whether the DR and kernel estimators are data-starved and whether the `epsilon` needed to move a lift CI to a decision-relevant width is a large fraction of budget (tripping the welfare floor). The qmd (section 8.5) says the "exploration as a tunable measurement budget" story lives in an asymptotic regime this problem rarely reaches; show where the constants dominate.
2. **Non-stationarity** (`theta` drifts on the reallocation timescale): re-run Block B and C with drift on, and show the value-of-information premium over the myopic optimizer shrinking as the stability horizon approaches the learning time (qmd section 8.4). The honest recommendation under heavy drift may be "re-fit more often, explore less."
3. **Benign regime** (seasonality plus budget-level variation on): re-run Block B and show the pathology shrinking, bounding the claim (qmd section 8.3).

### Block I: what this does and does not prove
Markdown only. A candid summary: which claims the plots support, which they scope down, and the residual open gaps (nonlinear response versus Gaussian-linear closed form, reward-definition ambiguity, carryover on top of reporting delay). Restate that the deployable product is weekly logged budget reallocation across controllable online channels plus periodic lift tests, not a per-impression auction bandit, and not offline channels (qmd section 7.1). End with the roadmap pointer: the cheap, high-value pieces that follow this simulation are the posterior-sampling wrapper, the propensity-logging contract, and the identification diagnostic (qmd roadmap items 1 through 3).

## 5. Fast-first, faithful-second

The first cut should run in seconds to a couple of minutes on a laptop across all seeds. That means conjugate or linearized-Gaussian posterior updates (Rocco's approach) rather than a full PyMC refit per wave. This is a deliberate faithfulness debt, stated in the notebook.

A second, optional variant (guarded behind a flag, or a follow-up notebook) swaps two components for their faithful counterparts to check the approximation did not drive the result:

- Replace the SLSQP `argmax` with PyMC-Marketing's `BudgetOptimizer` called on posterior draws (the posterior-sampling wrapper, qmd roadmap item 1, blueprint algorithm A). The inner `argmax` already exists; the wrapper draws `theta_tilde` from the posterior and calls the optimizer per draw, which turns the default `average_response` utility into a single-draw Thompson step.
- Replace the conjugate update with a real PyMC-Marketing MMM refit on the accumulated log, at a coarser wave cadence to keep it tractable.

The exploration policies do not need to be written from scratch either. `rovingbandit` (<https://github.com/py-econometrics/rovingbandit>) already implements Thompson, UCB, epsilon-greedy, best-arm identification, and the identification-relevant `VarianceMinimization` family (`EpsilonNeymanAllocation`, `KasySautmann`). It is the natural library for the Block C regret-versus-variance comparison. `conjugate` (<https://williambdean.github.io/conjugate/>) provides the fast conjugate updates for the harness. Treat both as optional dependencies used to test framings, not as hard requirements of the self-contained notebook; the numpy-only path (Rocco's) must remain runnable with no extra installs.

## 6. Dependencies and scaffolding

The repo already ships `pymc`, `pymc-marketing` 0.19.4, and `pandas` via pixi. The notebook additionally needs `numpy`, `scipy`, and `matplotlib`; add `matplotlib` and `scipy` to the pixi dependencies if not already resolved transitively. Keep the self-contained path to `numpy`, `scipy`, and `matplotlib` only. `pymc-marketing`, `rovingbandit`, and `conjugate` are for the faithful and comparison variants.

The package extraction has happened; the `mmm_loop` package, not the notebook, is now the source of truth. As built:

- `mmm_loop/response.py`: Hill saturation and geometric adstock, compiled once from the pymc-marketing component graphs.
- `mmm_loop/worlds.py`: the world/prior/regime definitions with the three named presets (stationary, gem, shock).
- `mmm_loop/allocate.py`: the one-shot SLSQP allocation with its multi-start basin battery, and the oracle (truth-side solves add a per-subset S-channel battery, because the global optimum can defund one S-channel while funding another; the calibration targets satisfy only the first-order KKT conditions, so in the gem and shock worlds the certified oracle differs from the targets).
- `mmm_loop/explore.py`: the eight budget policies (greedy, spread, eps-greedy, directed, annealed directed, matched UCB, matched Thompson, aggressive Thompson) with their pinned canonical order and rng contract.
- `mmm_loop/estimate.py`: the masked-likelihood Hill refit model and the lazily compiled nutpie sampler.
- `mmm_loop/loop.py`: the closed plan/act/observe/refit loop.
- `mmm_loop/sweep.py`, `mmm_loop/artifacts.py`: the multi-seed fleet CLI and the committed per-seed artifacts.
- `mmm_loop/evaluate.py`, `mmm_loop/figures.py`, `mmm_loop/report.py`, `mmm_loop/paper.py`, `mmm_loop/bau.py`: reductions to the paper's numbers, every figure, the report CLI, the white-paper claims guard, and the two-year MMM demo.

One planned item was repurposed: `evaluate.py` holds the fleet reductions rather than IPS/SNIPS/DR off-policy evaluation, and propensity logging beyond the per-wave gate record was not built. The loop's records log the acted allocation, the gate probability, and the outcome, so the off-policy evaluation layer remains natural follow-up work (see the white paper's appendix on reusing the exploration log).

## 7. Out of scope for v0

Live platform API plumbing, attribution reconciliation against real ad-platform reporting, real client data, a full MCMC-per-wave loop at scale, offline channels (TV and out-of-home), and the paper-faithful reimplementation of simplified reference policies. These are downstream of a green light from this simulation. The blueprint's own scope note applies: the math is roughly 10% of a real deployment; this notebook is that 10%, run against a known world.

## 8. Acceptance criteria

The notebook is done when it runs top to bottom from a clean environment with fixed seeds and produces:

1. The Block B headline figure showing the learning-stall pathology (CI width plateauing above the spread-out-design width) in the adverse regime, on a well-funded plateau channel (or a clear, stated null result).
2. The Block C figure showing exploration recovering identification, with the explicit regret-versus-CI-width trade-off and the `epsilon` that hits a target.
3. The Block C2 objective comparison: the full policy menu (P0 through P4) on one shared world, the identification-vs-cost curves, the regret-vs-CI-width trade-off frontier, and the per-channel conflict breakdown, with a plain verdict on whether directed (variance-minimizing) exploration beats Thompson and for which channels.
4. Rocco's four reference numbers reproduced within Monte Carlo error: HierTS RMSE roughly 0.09 versus 0.14, about 36% lower (S1), delay 87.5 corrected to 100.0 (S2), deconvolution roughly 13x lower RMSE (S3), DR roughly 3x lower standard deviation, about 9x lower variance, than IPS (S4).
5. The Block H stress panels for small-`T`, non-stationarity, and the benign regime.
6. A Block I summary that states plainly what was and was not shown.

Reproducibility is a hard requirement: same seeds, same numbers.

## 9. Provenance

This design consolidates Rocco De Rosa's reference simulation and blueprint (the four building blocks and their target numbers) with the `daimon-memory` proposal and its critical review (the closed-loop thesis, the four objections, and the simulation-first roadmap). The novel content here is the MMM-shaped closed-loop harness (Blocks A through C2) that turns the contested primary claim into a testable plot, the formal treatment of the regret-minimizing versus variance-minimizing objectives and their trade-off (section 3, Block C2), and the insistence that the notebook report null and bounding results as readily as confirming ones.
