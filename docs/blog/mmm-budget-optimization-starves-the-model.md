# Media Mix Model Budget Optimization Starves Its Own Model

## At a Glance

- A media mix model used in a loop stops learning once the budget follows its own recommendation. Uncertainty on the flagship channel flatlines after about two months, while a deliberately rotating budget ends the year **35% sharper** on the same data **[1]**.
- Two years of clean weekly data still leaves the curves blurry. The optimizer built on that fit captured **94.5%** of what a perfectly informed allocation would earn, and the missing **5.5%** is about **$2.8M a year** on a $50M advertiser **[1]**.
- The premium is small: moving a slice of spend about one week in ten cost **$178k a year** on that $50M business, and cut the model's saturation blur by **52%** instead of **30% [1]**.
- The sign flips when the model is wrong. With one under-rated channel, pure optimization gave up **34%** of achievable revenue and never once funded that channel in **20 runs**, while aimed exploration recovered about **$14.9M a year [1]**.

Most teams that run a media mix model run it in a loop: the model reads spend and revenue history, an optimizer turns its estimates into a recommended budget split, the team spends accordingly, and next quarter the model is re-fit on the new data. That loop looks self-improving. It is not. We ran it inside a controlled simulation where the true saturation curves were known exactly, and found that **media mix model budget optimization** produces data that cannot sharpen the model it came from. This post covers the mechanism, what the fix costs in dollars, and the two free checks that tell you whether your own live model has stopped learning.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626696/blog/mmm-loop-curve_probe_schematic-f46539e2.png"
    alt="Two panels of saturation curves: on the left many differently bent curves pass through one shared operating point, on the right two probes away from that point prune the family down to curves near the truth"
  />
  <figcaption>Why one operating point is not enough: many differently bent saturation curves fit the same well-observed spend level, and only spend at other levels separates them.</figcaption>
</figure>

## What Is a Media Mix Model Actually Estimating?

Behind every budget recommendation sits a set of saturation curves, one per channel: put this much money in this week, get this much revenue back. The curves bend because channels saturate. First dollars work hard, and past some level extra dollars buy less and less. The optimizer's job is to read those curves and put the budget where the next dollar still works. That is the whole of [Bayesian media mix modeling](https://www.pymc-labs.com/blog-posts/bayesian-media-mix-modeling-for-marketing-optimization) in one sentence.

The catch is where the recommendation leaves you. Once the split is set, each channel sits at a single point on its own curve, week after week. A curve cannot be traced from one point. To learn its shape, the model has to see the channel at different spend levels, and steady spend is precisely the data that teaches it nothing new.

Think of each week of spend as a small experiment. Spending the same amount as always is an experiment you have already run a hundred times, so running it once more teaches almost nothing. The weeks that would teach the model something are the weeks that spend *differently* from the plan, at the levels where the model's plausible curves still disagree. Which means the most informative weeks are exactly the weeks the optimizer, left alone, will never order.

## Two Years of Clean Data, and the Curves Are Still Blurry

Our simulated market has six channels with known true curves, realistic carryover, seasonality and noise, fit with the open-source [PyMC-Marketing](https://www.pymc-marketing.io/) package that a real team would use **[2]**. Two years of weekly data recovers the big picture and leaves the uncertainty bands wide.

How wide depends on where a channel sits on its curve, not on how much it is funded. Every channel here receives a similar budget, yet relative to its true value, uncertainty about the saturation point is roughly **five times larger** on the blurriest channel than on the sharpest **[1]**. A channel parked far out on the flat part of its curve delivers almost the same contribution every week, so its results blend into the background. A channel spending lower down, on the visibly curving part, is measured far more sharply from the very same data.

That blur has a price. Handed to the budget optimizer, the fitted model's allocation captured **94.5%** of the revenue an all-knowing allocation would earn **[1]**. The missing **5.5%** is the cost of asking for a precise answer from curves the data never pinned down. We call that all-knowing benchmark the *oracle*, and the revenue any real policy gives up against it its **regret**.

## How Does Budget Optimization Stop the Model From Learning?

It removes the variation the model needs. We ran the full loop for a simulated year: every week the model is re-fit on all data so far, the optimizer sets next week's budget, and the market responds. Because this policy always puts money where the model currently sees the highest return, we call it **greedy**.

If the loop were self-improving, uncertainty would shrink steadily. It does not. On the flagship channel, uncertainty under greedy falls for about two months and then flatlines, because every week looks like the last. The unfunded channel never leaves the starting gate. A deliberately rotating budget, on the identical number of observations, ends the year with about **35% less uncertainty [1]**. The difference is not the amount of data. It is the variety in it.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626697/blog/mmm-loop-policy_comparison-c98bc879.png"
    alt="Line chart of posterior uncertainty about the flagship channel's saturation point over 52 weeks for eight budget policies, with the greedy policy flattening high above the exploring policies"
  />
  <figcaption>Uncertainty about the flagship channel's saturation point week by week, median across 20 re-runs of the simulated year. The greedy loop flattens early; every policy that keeps its data moving keeps sharpening.</figcaption>
</figure>

## Aim Beats Amount: Where You Move the Budget

The most useful finding in the study is that **where** you move the budget matters more than **how much**. To isolate that, six of the eight policies we compared share one skeleton. Every week each re-fits the model, asks the optimizer for the recommended split, then flips a biased coin: most weeks it spends the recommendation, and about one week in ten it moves one small slice of budget from one channel to another, leaving total spend unchanged. The menu of moves is identical for all of them: any pair of channels, and a slice of either **10%** or **25%** of the weekly budget, provided both channels stay inside their guardrails.

Only the scoring rule differs, and that turns out to be everything.

- **Greedy** never flips the coin. It spends the recommended split all year. This is the baseline.
- **Random shifts** pick a move off the menu at random, so the data varies without anyone choosing what to learn about.
- **Directed exploration** scores each move by how much the model's plausible curves *disagree* about the revenue it would produce, relative to the week's noise, and takes the move they disagree about most. Disagreement is what new data can settle, and scoring it needs nothing beyond the fitted model's own posterior.
- **Thompson sampling** and **optimistic exploration (UCB)** are the textbook bandit rules, matched to the same coin and menu **[3][4][5][6]**. Both aim at revenue rather than learning: Thompson takes the move that would earn most if one draw from the model's uncertainty were true, UCB the move with the best mean-plus-1.5-standard-deviations payoff.
- **Constant rotation** ignores the optimizer and rotates spend on a fixed schedule. It marks how fast the model *could* learn if earning did not matter, and nobody should run it.

One detail from the logs makes the aim concrete before any results arrive: these policies do not choose the same-sized slice. Directed exploration took the larger **25%** slice on **97%** of its explore weeks, because a bigger move puts the recipient somewhere the model has genuinely not seen. Matched Thompson took the large slice on **4%** of its moves and optimistic UCB on none at all **[1]**. Aiming at revenue means preferring the least disruptive move available, and the least disruptive move is also the least informative one.

Across 20 re-runs, directed moves of the same size and frequency as random ones ended the year sharper in **18 of 20 runs**, by about **21%** at the median. Aiming that identical move at revenue instead of at learning ended wider than directed in **18 of 20 runs**, by about **31% [1]**. What you aim at is what you learn about.

The money lands where the aim points. Directed exploration sent **36%** of its moves into the channel the loop otherwise leaves dark, against the random explorer's even-handed **14% [1]**. Both policies move the same slice the same number of times. The only difference is the address.

<table>
  <caption>Final-week 94% interval width on the flagship channel's half-saturation point, median and inter-quartile range across 20 re-runs of the simulated year. Lower is sharper.</caption>
  <colgroup>
    <col style="width: 45%" />
    <col style="width: 55%" />
  </colgroup>
  <thead>
    <tr>
      <th>Budget policy</th>
      <th>Final-week uncertainty width, median [IQR]</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Greedy (pure optimization)</td>
      <td>79.3 [75.8, 87.2]</td>
    </tr>
    <tr>
      <td>Thompson sampling, matched</td>
      <td>77.4 [65.7, 83.7]</td>
    </tr>
    <tr>
      <td>Optimistic (UCB), matched</td>
      <td>72.4 [67.2, 85.1]</td>
    </tr>
    <tr>
      <td>Random shifts (eps-greedy 0.10)</td>
      <td>68.4 [57.5, 75.9]</td>
    </tr>
    <tr>
      <td>Thompson sampling, aggressive</td>
      <td>58.4 [54.5, 64.9]</td>
    </tr>
    <tr>
      <td>Annealed directed</td>
      <td>57.2 [50.3, 72.6]</td>
    </tr>
    <tr>
      <td>Directed exploration (0.10)</td>
      <td>54.6 [46.6, 58.7]</td>
    </tr>
    <tr>
      <td>Constant rotation (measurement ceiling)</td>
      <td>48.9 [42.6, 55.5]</td>
    </tr>
  </tbody>
</table>

Neither textbook bandit rescues greedy. Optimistic UCB does end the year sharper than greedy, in **16 of 20 runs**, but only to a median width of **72.4** against greedy's **79.3**, nowhere near the aimed explorers at **54.6 [1]**. It earns cheaply and teaches little, because optimism tilts spend toward the channels it *hopes* are strong, which is close to what greedy already does.

## What Does Exploration Cost in Dollars?

About a third of one revenue point a year. At the median, greedy gave up **0.8%** of annual revenue against the oracle, the capped exploration policies between **0.9%** and **1.2%**, and constant rotation about **17%**, which is why it is a benchmark and never a policy **[1]**.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626699/blog/mmm-loop-regret_tradeoff-651b34e4.png"
    alt="Scatter plot of revenue given up against remaining model uncertainty for eight budget policies across 20 simulation runs, with directed exploration furthest down-left among usable policies"
  />
  <figcaption>Each policy's year in two numbers: revenue given up against remaining uncertainty, across 20 re-runs. Down-left is better on both counts.</figcaption>
</figure>

Read those two axes together and directed exploration is the bargain. Of every policy a team would actually run, it buys the most identification per point of revenue conceded. On an illustrative advertiser with **$50 million** in annual revenue, every figure below is that revenue times a percentage already reported, so you can reset the anchor to your own scale:

- Pure optimization gives up about **$411k a year** and removes about **30%** of the model's saturation blur.
- Directed exploration gives up about **$584k**, an extra **$178k**, and removes about **52%** of the blur.
- Aiming the same moves at revenue (matched Thompson) is cheaper at about **$496k**, but removes only **31%** of the blur, barely more than greedy.
- Constant rotation costs about **$8.3 million**. It is the cautionary tale.

So the trade on offer is roughly **$178k a year** to cut the model's blur in half instead of by under a third. On a $10 million business the same premium is about **$36k**; on $200 million, about **$711k [1]**. It stays a small fixed fraction of revenue at any size, and it buys the thing a loose fit cannot: efficiency numbers behind the split that you can defend line by line in a planning meeting, plus a start on closing that **$2.8 million** gap.

The timing favours the buyer too. The cost is front-loaded and so is the learning: by the time directed exploration has spent what greedy quietly concedes over a whole year, it has already bought more learning than greedy ever will. The budget split itself is solid within a couple of months.

## When Does Exploration Stop Being a Cost and Start Being Revenue?

The moment the model is wrong about a channel. Everything above lived in one regime: the model's starting beliefs were roughly right and the market never moved. That is exactly the regime where a revenue-maximizing budget is already near-optimal, so exploration reads as an insurance premium. It is also the regime a skeptical marketer will push back on, because the promise of a learning loop is to find *more* revenue, not just to firm up numbers.

So we changed the market in exactly one way. One of the six channels, the one the loop otherwise leaves dark, is in truth the most efficient in the mix: it saturates late and pays back hard, and a perfectly informed budget sends it just over a quarter of total spend. The model does not know that. It starts convinced the channel is weak and expensive, and, because the team has barely funded it, deeply unsure. Everything else is unchanged. This is the ordinary situation of a channel a team underrates and therefore never tests.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626700/blog/mmm-loop-gem_spend-f8f22044.png"
    alt="Weekly spend on the under-rated channel by policy, showing greedy flat at zero all year while exploring policies discover the channel and climb toward the oracle level"
  />
  <figcaption>Weekly spend on the under-rated channel, median across 20 re-runs. Greedy never funds it and stays trapped at zero; the aimed explorers find it within a few weeks.</figcaption>
</figure>

The result is the mirror image of the first half. Greedy puts money where the model currently sees the highest return, the model never sees the gem, so greedy funds it at essentially zero for the entire year and **never once** funds it across 20 runs. Nothing corrects the mistake, because greedy only ever gathers data on the channels it already funds. It is trapped, and no amount of extra data frees it.

Greedy gave up about **34%** of achievable revenue, not as a measurement cost but as pure uncorrected misallocation. Every policy that keeps probing the dark channel recovers most of that gap: directed exploration gave up only **4.0%**, annealed directed **3.4%**, aggressive Thompson **3.5%**, optimistic UCB **3.9% [1]**. The instructive failure is the random explorer, which stumbles onto the gem in only **10 of 20 runs** and so sits near greedy at the median. Moving budget at random is not enough. The move has to be aimed at what the model does not know.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626701/blog/mmm-loop-dollars_bar-4a1f8ae1.png"
    alt="Bar chart of annual dollars earned over greedy by each exploring policy on a $50M revenue anchor, with the aimed explorers each recovering about $15 million"
  />
  <figcaption>What each policy earns over pure optimization when the model starts out wrong, on the $50M anchor, as 20-seed medians.</figcaption>
</figure>

In dollars on the same $50 million advertiser, the sign flip is the whole point. In the easy regime, directed exploration *cost* about **$178k** a year over greedy. Here it *earns* about **$14.9 million** a year at the median, with annealed directed at **$15.2M**, aggressive Thompson **$15.2M** and optimistic UCB **$15.0M** all recovering essentially the same **[1]**. The random explorer earns only about **$1.1 million**, because half the time it never finds the gem. Same six channels, same loop, same small capped moves; opposite sign on the bottom line.

Be honest about what generalizes. The *magnitude* is ours by construction: we chose a single large fully misjudged channel to make the mechanism unmissable, so a third of revenue is specific to how wrong we made the starting model. The *direction* is general. Whenever the model is materially wrong about a channel a revenue-maximizing budget will not probe, that error persists exactly because greedy never gathers the data that would fix it.

### The Market Can Move Too, Not Just the Model

The other way a greedy loop gets trapped is when the model starts right and the market moves underneath it. We kept everything the same but made the under-rated channel's true strength surge at a mid-year shock. Over the full year greedy gave up about **37%** of the moving oracle and captured the surge in **0 of 20 runs [1]**. It could not capture the surge, and it could not even see that anything had changed.

Here the fastest reallocators lead rather than the uncertainty-aimed one: aggressive Thompson and optimistic UCB each earned about **$14.8 million** a year over greedy, directed exploration **$12.3 million**, annealed directed **$11.7 million [1]**. A sudden surge rewards pouring budget onto a channel the instant it is found, which is what the revenue-aimed rules do. That matters for any team whose channels drift as [marketing effectiveness changes over time](https://www.pymc-labs.com/blog-posts/modelling-changes-marketing-effectiveness-over-time): a loop whose spend never varies cannot track a curve that moves.

## Where Exploration Does Not Pay

A separate sweep across wider worlds maps where the win disappears, and the mechanism that organizes the map is **endogenous blindness**: a policy only learns about channels it funds. That gives two necessary conditions, and violating either kills the win. Greedy must actually be blind, because a change on a channel it already funds it tracks on its own. And the loop must be live: in the frozen-fit configurations greedy is badly blinded, giving up **14.2%**, and yet no policy wins, because none can learn **[1]**.

Blindness alone is not sufficient either. In a twelve-channel market greedy goes fully blind on the weak tail, and only optimistic UCB captures it, beating greedy in **19 of 20 seeds**. The uncertainty-aimed explorers lose there, because with many channels a move aimed at raw uncertainty spreads too thin to land on the one that matters. The right exploration rate is regime-matched, not maximal.

## How Do You Set the Two Dials?

Exploration has two dials, how far to move and how often, and both can be set from your own fitted model rather than from ours. For each candidate slice size, score the best available move by how much the posterior's plausible curves disagree about it, price that same move at the posterior mean, and read off where the learning curve flattens while the cost curve is still bending upward. Nothing in that calculation uses an answer key, so any team can run it before the quarter starts.

On our posterior after one quarter of ordinary business, a **10%** slice captured about a sixth of the information available at any size, for about **1.3%** of that week's revenue. A **25%** slice captured about **three quarters** of it, for about **14%** of that week's revenue **[1]**. One such week in ten is roughly the **1.2%** annual bill directed exploration ran up.

Then two monitors keep the dials honest, and both are free:

- **If the uncertainty intervals on your saturation estimates have stopped shrinking quarter on quarter, the loop has gone blind.** Turn the dials up.
- **If the recommended split keeps moving materially at every re-fit, you are already getting variation for nothing.** The dials can come down.

Bound the downside directly rather than through the dials: cap the slice per channel, hold total spend constant, and keep the guardrails your planners already use. A bad exploratory week should be a rounding error, not an incident.

<table>
  <caption>A starting guide to matching a budget exploration policy to your actual risk. The right choice is regime-matched, not maximal.</caption>
  <colgroup>
    <col style="width: 30%" />
    <col style="width: 26%" />
    <col style="width: 44%" />
  </colgroup>
  <thead>
    <tr>
      <th>Your situation</th>
      <th>Recommended policy</th>
      <th>Why</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Model already trusted, market stable</td>
      <td>Greedy, with a small always-on exploration floor</td>
      <td>Cheapest allocation, but blind to anything it does not fund, so keep a little exploration on as an early warning</td>
    </tr>
    <tr>
      <td>Need to defend the efficiency numbers behind the split</td>
      <td>Directed exploration</td>
      <td>Most identification per point of revenue given up; sharpens exactly the next-dollar returns you have to stand behind</td>
    </tr>
    <tr>
      <td>Suspect the model is wrong about an under-funded channel</td>
      <td>Directed or annealed directed</td>
      <td>Aims the probe at what the model is least sure about, so it finds a mispriced channel fastest</td>
    </tr>
    <tr>
      <td>Cannot compute per-channel uncertainty to aim at</td>
      <td>Random shifts (eps-greedy)</td>
      <td>Cheap insurance that still beats greedy on learning, just less efficiently than aiming</td>
    </tr>
    <tr>
      <td>Market may shift abruptly (creative fatigue, competitive shock)</td>
      <td>Aggressive Thompson or optimistic UCB</td>
      <td>Fastest reallocators; pour budget onto a channel the instant it turns valuable</td>
    </tr>
    <tr>
      <td>Many channels, diffuse priors, real upside to chase</td>
      <td>Optimistic UCB</td>
      <td>The one policy that captured the weak tail in the twelve-channel sweep</td>
    </tr>
    <tr>
      <td>Measuring the learning ceiling</td>
      <td>Constant rotation</td>
      <td>A benchmark for how fast the model could learn; never a production policy</td>
    </tr>
  </tbody>
</table>

<!-- LINK SUGGESTIONS
Internal (resolved):
- Bayesian media mix modeling — https://www.pymc-labs.com/blog-posts/bayesian-media-mix-modeling-for-marketing-optimization — section: What Is a Media Mix Model Actually Estimating?
- Modelling changes in marketing effectiveness over time — https://www.pymc-labs.com/blog-posts/modelling-changes-marketing-effectiveness-over-time — section: The Market Can Move Too
- PyMC-Marketing overview — https://www.pymc-labs.com/blog-posts/pymc-marketing-a-bayesian-approach-to-marketing-data-science — section: Why Uncertainty Is the Deliverable
- Optimization under uncertainty — https://www.pymc-labs.com/blog-posts/probabilistic-forecasting-optimization-under-uncertainty — section: Why Uncertainty Is the Deliverable
- Marketing mix modeling complete guide — https://www.pymc-labs.com/blog-posts/marketing-mix-modeling-a-complete-guide — section: FAQ
- MMM ROAS and lift tests — https://www.pymc-labs.com/blog-posts/mmm_roas_lift — section: FAQ
- Causal inference in PyMC — https://www.pymc-labs.com/blog-posts/causal-inference-in-pymc — section: FAQ
- HelloFresh budget optimization case study — https://www.pymc-labs.com/blog-posts/reducing-customer-acquisition-costs-how-we-helped-optimizing-hellofreshs-marketing-budget — section: Keep the Loop Learning
- Contact CTA — https://www.pymc-labs.com/contact — section: Keep the Loop Learning

External (in Sources):
- arXiv preprint of the full paper — PLACEHOLDER, swap in the real ID once the preprint is live
-->

## Why Uncertainty Is the Deliverable

Every warning sign in this study lives in the model's uncertainty, not in its best guess. A model reporting each curve as a single number would have looked equally confident all year while quietly staying wrong. It is the *width* of the bands, and whether that width still shrinks, that tells you whether the model is learning. Collapsing a model to its mean throws that away, which is why we work with [Bayesian models](https://www.pymc-labs.com/blog-posts/pymc-marketing-a-bayesian-approach-to-marketing-data-science) that carry their uncertainty with them, and why [optimization under uncertainty](https://www.pymc-labs.com/blog-posts/probabilistic-forecasting-optimization-under-uncertainty) is a different exercise from optimization on a point estimate.

Two limitations are worth naming. Most of our simulated markets are static outside the shock case, so every week of data keeps its full value forever, which real drift does not allow. Drift makes the case for deliberate variation stronger, because a curve that moves has to be tracked rather than learned once and filed away, though under fast drift the arithmetic can flip toward re-fitting more often and exploring less. The second is pace: the full gap between policies takes a year of weekly re-fits to develop. Read that as the measurement window, not the payback period.

## Frequently Asked Questions

### Does this mean I should stop optimizing my media mix model?

No. In a calm market where the model is already roughly right, pure optimization is nearly free, giving up about **0.8%** of annual revenue against a perfectly informed allocation **[1]**. The problem is that it cannot tell you when you have left that market. Keep the optimizer, and keep a small always-on exploration floor as an early warning system.

### How much budget do I have to move to keep an MMM learning?

A slice of **10%** to **25%** of a single week's budget, about one week in ten, with total spend held constant. That sits inside the tolerance most teams already accept between plan and actual, and it priced out near one point of annual revenue **[1]**. Both dials can be set from your own model's posterior before the quarter starts.

### How do I tell whether my media mix model has stopped learning?

Check whether the uncertainty intervals on your saturation estimates are still shrinking quarter on quarter. If they have flattened while data keeps accumulating, the loop is starving the model. A second free check: if the recommended split keeps moving materially at every re-fit, you are already getting useful variation for nothing.


### Why not just use Thompson sampling, the textbook answer?

Because moves aimed at revenue go where they cost least, which is also where they teach least. Given the identical coin and menu of moves, Thompson sampling was the best earner among the explorers and ended the year with wider uncertainty than directed exploration in **18 of 20 runs [3][4]**. It took the larger, more informative slice on only **4%** of its moves **[1]**.

### Does deliberate variation do anything beyond sharpening the curves?

Yes. Every exploratory move is made at random with its probability written down, so each one is a tiny controlled experiment, and a log full of them supports genuinely [causal](https://www.pymc-labs.com/blog-posts/causal-inference-in-pymc) questions a greedy history never can. In the paper we score a rule the loop never ran: a doubly robust estimator landed within **0.2%** of the truth and about **6.7 times steadier** than naive inverse-propensity weighting **[7][8]**.

## Keep the Loop Learning

A media mix model used in a loop is only as good as the data the loop feeds it, and a budget that maximizes this quarter's revenue starves it. The fix is cheap: move a small slice of spend about one week in ten, and aim those moves at what the model is least sure about. In a calm, roughly-right market that costs about a third of a revenue point a year and roughly halves the model's uncertainty. In a market where the model is wrong, or one that moves, the same small budget becomes how the loop finds revenue that pure optimization never sees, **millions a year** in our harder regimes. You do not get to know in advance which market you are in, which is the entire case for keeping a little aimed exploration on, always.

Run the free check first: pull the last four quarters of your MMM's saturation intervals and see whether they are still narrowing. If they have flattened, your loop has gone blind, and the two dials in this post are how you fix it. The full study, including the boundary-condition sweep and the off-policy evaluation appendix, is in the paper **[1]**.

> **PyMC Labs:** We develop PyMC-Marketing and work with marketing teams on exactly this kind of measurement design, from [budget optimization](https://www.pymc-labs.com/blog-posts/reducing-customer-acquisition-costs-how-we-helped-optimizing-hellofreshs-marketing-budget) to exploration policy and lift test calibration. [Get in touch](https://www.pymc-labs.com/contact) if you want to know whether your own loop is still learning.

## Sources

1. Orduz, J. and De Rosa, R., "Earning and Learning in Media Mix Models," PyMC Labs, 2026. arXiv preprint: https://arxiv.org/abs/PLACEHOLDER *(replace with the real arXiv ID once the preprint is live)*
2. PyMC-Marketing documentation, including MMM lift test calibration. https://www.pymc-marketing.io/
3. Thompson, W. R., "On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples," Biometrika, 1933.
4. Russo, D., Van Roy, B., Kazerouni, A., Osband, I., and Wen, Z., "A Tutorial on Thompson Sampling," Foundations and Trends in Machine Learning, 2018. https://arxiv.org/abs/1707.02038
5. Lai, T. L. and Robbins, H., "Asymptotically Efficient Adaptive Allocation Rules," Advances in Applied Mathematics, 1985.
6. Auer, P., Cesa-Bianchi, N., and Fischer, P., "Finite-time Analysis of the Multiarmed Bandit Problem," Machine Learning, 2002.
7. Dudík, M., Langford, J., and Li, L., "Doubly Robust Policy Evaluation and Learning," ICML, 2011. https://arxiv.org/abs/1103.4601
8. Bottou, L. et al., "Counterfactual Reasoning and Learning Systems," Journal of Machine Learning Research, 2013. https://jmlr.org/papers/v14/bottou13a.html

## SEO Metadata

- **Meta description:** Media mix model budget optimization stops the model learning. See what a small aimed exploration budget costs, and when it earns millions instead.
- **Primary keyword:** media mix model budget optimization
- **Secondary keywords:** MMM saturation curves, budget allocation exploration, Bayesian MMM uncertainty, adaptive budget experiments, marketing mix model learning
- **Suggested slug:** /media-mix-model-budget-optimization-starves-the-model
- **Estimated read time:** 12 min read
