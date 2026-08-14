# Earning and Learning in Media Mix Models

**How budget decisions shape what your model can learn, and what a small exploration budget buys.**

## At a Glance

- **The budget split that earns the most this week is the one that teaches the model the least.** Once spend follows the optimizer's recommendation, every channel sits at the same point on its own curve week after week, and a curve cannot be traced from a single point. In our simulation, uncertainty on the flagship channel flatlines after about two months **[1]**.
- **Where you move the budget matters more than how much you move.** Moves aimed at what the model is least sure about ended the simulated year sharper than moves of identical size and frequency chosen at random, in 18 of 20 runs **[1]**.
- **The fix is small and priceable.** A slice of 10% to 25% of one week's budget, about one week in ten, total spend unchanged, cost about a third of one revenue point a year and roughly halved the model's saturation blur **[1]**.
- **The return depends on the market you are in.** Where the model is roughly right, that spend is insurance costing about $178k a year on a $50 million advertiser. Where the model is wrong about a channel, the same moves earn about $14.9 million **[1]**.
- **What is new here is the framing and the measuring apparatus, not a new algorithm.** We propose no novel method and run no public-dataset benchmark. We build a market where the true answer is known, so the value of learning can be measured at all, and we map where it pays.

Most teams that run a media mix model (MMM) use it in a loop. The model reads the history of spend and revenue, an optimizer turns its estimates into a recommended budget split, the team spends accordingly, and next quarter the model is re-fit with the new data. Each cycle looks like a chance for the whole system to get smarter, and treating it that way is the standard assumption behind every quarterly re-fit.

It is not what happens. We ran that loop inside a controlled simulation to see how much it learns on its own, and found a blind spot with an inexpensive fix. When the budget follows the recommendation exactly, spend stops varying, and data without variation teaches the model nothing new. Revenue stays strong while the model's answers stop getting sharper.

**The problem in one sentence.** The budget split that earns the most this week is also the one that teaches the model the least. So the question is how often, and where, to deliberately move a small slice of budget so the model's answers sharpen as fast as possible while the revenue given up stays capped. The tension is built in: the most profitable spend level for a strong channel sits on the flat part of its curve, where every new week looks like the last, while the weeks that would teach the model something sit at the curve's bend.

This post walks through the mechanism, prices the variation, shows how little of it is needed, and then turns the question around. In the regime where the model starts out wrong about a channel, that same small variation stops being a cost and becomes how the loop finds revenue the recommendation alone never would.

## First, a Quick Refresher on Media Mix Models

If you already build these, skip to the next section. If you inherit their outputs, this is the minimum that makes the rest of the post read cleanly.

A media mix model is a single model fitted to aggregate history. One row per week, one column per marketing channel holding what you spent there, plus columns for the things you do not control. It splits the revenue you observed into pieces and attributes each piece to something. Four pieces do the work:

- **Baseline.** What you would have sold this week with no advertising at all: repeat customers, brand equity, distribution. In practice it is the largest single piece, which is why a channel that looks powerful can turn out to be riding demand it did not create.
- **Carryover, or adstock.** Advertising keeps working after the week you paid for it. A TV flight running Monday still shows up in the following fortnight's sales, so the model spreads each week's spend forward with a decay.
- **Saturation.** Within a week, each channel's returns bend. The first slice of budget on a channel works hardest and the last slice works least. This is the piece the rest of this post is about.
- **Controls and seasonality.** Price changes, promotions, stock-outs, holidays, competitor activity, even weather. They are in the model so that a December sales spike is credited to December rather than to whichever channel happened to be spending.

It is worth being clear about what kind of measurement this is. An MMM never follows a person. It has no cookies, no device graph, no click path, which is exactly why it survived the collapse of user-level tracking, and it is why an MMM answers a question no platform dashboard can: every platform reports the conversions it saw, those reports overlap, and they sum to more than the company actually sold. The MMM starts from the one revenue number the finance team recognises and divides *that* up.

Two questions get asked of the fitted model. Backward-looking: what did each channel contribute last year, and what did we earn per dollar. Forward-looking, and this is the one that matters here: given those curves, how should we split next quarter's budget. That second question is answered by handing the fitted curves to a **budget optimizer**, which searches for the split with the highest predicted revenue under the constraints, usually a fixed total and a floor and cap per channel.

The catch that sets up everything below is that this is observational, not experimental. Nobody randomised your spend; you get roughly one data point per week, and channels tend to move together because they are planned together. So more than one set of curves is consistent with the same history, and an honest model says so. That is why these are fitted in a Bayesian way, and why the output of a channel's saturation is not a number but a range: **the width of that range is the model's own statement of how much it does not know**. It is the quantity this whole post is about, and the point is that the budget you choose changes it.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626696/blog/mmm-loop-curve_probe_schematic-f46539e2.png"
    alt="Two panels of saturation curves: on the left many differently bent curves pass through one shared operating point, on the right two probes away from that point prune the family down to curves near the truth"
  />
  <figcaption>Why one operating point is not enough: many differently bent saturation curves fit the same well-observed spend level, and only spend at other levels separates them.</figcaption>
</figure>

## Saturation Curves: What the Budget Recommendation Rests On

Of those four pieces, one carries the budget decision. Behind every recommendation sits a set of **saturation curves**, one per channel: put this much money in this week, get this much revenue back. The curves bend because channels saturate. The first dollars work hard, and past some level extra dollars buy less and less.

The everyday version is a search campaign on your own brand terms. The first slice of budget captures people already looking for you, and it looks spectacular. Keep raising the bid and you start paying more for the same people. The curve is nearly flat out there, and the flatness is the point: it is what tells you the money should go elsewhere. The optimizer's whole job is to read those curves and put the budget where the next dollar still works. That is [Bayesian media mix modeling](https://www.pymc-labs.com/blog-posts/bayesian-media-mix-modeling-for-marketing-optimization) in one sentence.

The catch is where the recommendation leaves you. Once the split is set, each channel sits at a single point on its own curve, week after week. **A curve cannot be traced from one point.** Think of working out how a car's fuel economy varies with speed when you have only ever driven at 60 miles an hour. You will know your consumption at 60 with tremendous precision, and you will know nothing about the shape of the relationship.

That is what the schematic above is showing. In its left panel, many differently bent curves pass through the same well-observed operating point and fit the data equally well, so the data cannot tell them apart. Only spend at other levels separates them, which is the right panel: two probes away from the usual level prune the family down to curves near the truth.

So each week of spend is a small experiment. Spending the same amount as always is an experiment you have already run a hundred times, and running it again teaches almost nothing. The weeks that would teach the model something are the weeks that spend *differently* from the plan, at the levels where the model's plausible curves still disagree. Which means the most informative weeks are exactly the weeks the optimizer, left alone, will never order.

## Two Years of Clean Data, and the Curves Are Still Blurry

The problem is real even with a generous data history. Our simulated market has six channels whose true curves are known exactly, so every estimate can be graded against an answer key. Two years of weekly data with realistic carryover, seasonality and noise, fit with the open-source [PyMC-Marketing](https://www.pymc-marketing.io/) package a real team would use, recovers the big picture and still leaves the uncertainty bands wide **[2]**.

How wide depends on where a channel sits on its curve, not on how much it is funded. Every channel here receives a similar budget, yet uncertainty about the saturation point is roughly **five times larger** on the blurriest channel than on the sharpest **[1]**. A channel parked far out on the flat part of its curve delivers almost the same contribution every week, so its results blend into the background. A channel spending lower down, on the visibly curving part, is measured far more sharply from the very same data. Position on the curve, not budget size, buys precision.

That blur has a price. Handed to the budget optimizer, the fitted model's allocation captured **94.5%** of the revenue a perfectly informed allocation would earn, so **5.5%** went missing, about **$2.8 million a year** on a $50 million advertiser **[1]**. We call that all-knowing benchmark the **oracle**, and the revenue any real policy gives up against it its **regret**, the standard term in the bandit literature. Regret is a hindsight measure, like judging a fund manager against the best portfolio you could have picked knowing the returns in advance. It is unattainable by design, which is what makes it a fair yardstick between policies.

## The Trap: Optimized Budgets Stop Teaching the Model

We then ran the full loop for a simulated year: every week the model is re-fit on all data so far, the optimizer sets next week's budget, and the market responds. Because this policy always puts money exactly where the model currently sees the highest return, we call it **greedy**, again borrowing the standard term.

If the loop were self-improving, uncertainty would shrink steadily as data accumulated. It does not. On the flagship channel, uncertainty under greedy falls for about two months and then flatlines, because every week looks like the last. The unfunded channel never leaves the starting gate. A deliberately rotating budget, on the identical number of weekly observations, ends the year with about **35% less uncertainty [1]**. The difference is not the amount of data. It is the variety in it.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626697/blog/mmm-loop-policy_comparison-c98bc879.png"
    alt="Line chart of posterior uncertainty about the flagship channel's saturation point over 52 weeks for eight budget policies, with the greedy policy flattening high above the exploring policies"
  />
  <figcaption>Uncertainty about the flagship channel's saturation point week by week, median across 20 re-runs of the simulated year. The greedy loop flattens early; every policy that keeps its data moving keeps sharpening.</figcaption>
</figure>

### The Same Trap Elsewhere, Under Other Names

This failure is not an MMM curiosity. It shows up wherever a decision rule also controls the data it will be judged on, and it is well documented under other names.

**Credit scoring** is the cleanest case. A lender's model is trained on the applicants it approved, because those are the only ones whose repayment it observes. The rejected applicants generate no data, so the model's belief that they were bad risks is never tested, and it can stay wrong indefinitely. The problem is known well enough to have its own family of fixes, *reject inference*. The parallel with a channel the optimizer never funds is exact.

**Recommender systems** learn from what users clicked, and users can only click what was shown. A system that shows what it already predicts you will like collapses toward a narrow slice of the catalog, which is why production recommenders deliberately inject items they are uncertain about.

**Clinical dose finding** cannot learn a dose-response curve by giving every patient the same dose, for exactly the reason a single spend level cannot identify a saturation curve. Adaptive trial designs assign across a range of doses on purpose, accepting a cost in expected outcome to buy knowledge of the curve.

**Mineral and oil exploration** has the sharpest version: a firm that only drills where it has already found oil has a high hit rate and a shrinking future.

In all four, the naive policy scores well on its own scorecard while going quietly blind. An MMM loop that always spends the recommendation belongs on that list.

## Earning and Learning: Naming the Problem

The reason the trap is structural rather than accidental becomes clear once you name the kind of problem an MMM loop actually is. It is not a forecasting problem. It is a sequential decision problem, the subject **reinforcement learning** studies: decisions that change the information you will have later. The textbook framing has an agent taking actions in an environment, receiving rewards, and updating what it believes, where the twist is that the agent only ever learns about the actions it actually takes **[11]**.

Every piece of that has a direct counterpart in the loop we just ran.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786696378/blog/mmm-loop-rl-cycle-c9538fbf.png"
    alt="Diagram of the MMM loop drawn as a reinforcement learning cycle: market as environment, spend and revenue data, re-fit model as state, optimizer as policy, budget split as action, with a note that exploitation-only removes the variation the next re-fit needs"
  />
  <figcaption>The quarterly MMM loop, drawn with the reinforcement learning labels. The budget split is an action, and an action in this kind of problem does double duty: it earns this week's revenue and it determines what next quarter's data is able to teach.</figcaption>
</figure>

<table>
  <caption>The reinforcement learning vocabulary, translated into a media mix model loop and into a decision everyone has made.</caption>
  <colgroup>
    <col style="width: 20%" />
    <col style="width: 46%" />
    <col style="width: 34%" />
  </colgroup>
  <thead>
    <tr>
      <th>Concept</th>
      <th>In an MMM loop</th>
      <th>A familiar version of the same thing</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Environment</strong></td>
      <td>The market: how revenue responds to spend per channel, including carryover and seasonality</td>
      <td>The weather, if you were a farmer deciding what to plant</td>
    </tr>
    <tr>
      <td><strong>Action</strong></td>
      <td>This week's budget split across channels</td>
      <td>Which dish to order at a restaurant you visit weekly</td>
    </tr>
    <tr>
      <td><strong>Reward</strong></td>
      <td>Revenue that week</td>
      <td>The meal you actually got</td>
    </tr>
    <tr>
      <td><strong>State</strong></td>
      <td>What the model currently believes about each channel's saturation curve, uncertainty included</td>
      <td>Your accumulated opinion of every dish on the menu</td>
    </tr>
    <tr>
      <td><strong>Policy</strong></td>
      <td>The rule turning beliefs into a budget, usually "spend what the optimizer recommends"</td>
      <td>"Order the best thing I have tried so far"</td>
    </tr>
    <tr>
      <td><strong>Regret</strong></td>
      <td>Revenue given up against a perfectly informed allocation</td>
      <td>The meals you missed by never trying anything new</td>
    </tr>
    <tr>
      <td><strong>Exploration</strong></td>
      <td>Deliberately spending against the recommendation in order to learn</td>
      <td>Ordering the unfamiliar dish</td>
    </tr>
    <tr>
      <td><strong>Exploitation</strong></td>
      <td>Spending where the model currently sees the highest return</td>
      <td>Ordering your usual</td>
    </tr>
    <tr>
      <td><strong>Delayed reward</strong></td>
      <td>Carryover: this week's spend also lifts revenue in later weeks</td>
      <td>A brand campaign that shows up in sales a month later</td>
    </tr>
  </tbody>
</table>

The restaurant row is worth sitting with, because it contains the whole argument. If you only ever order the best dish you have tried, you will eat well and you will also never discover that the third item on the menu is better than anything you have had. Your rule for choosing determines what you get to know, and ordering more meals does not fix it. You could eat there weekly for a decade and learn nothing new, because the rule keeps sending you to the same dish. That is the position a greedy MMM loop puts itself in.

Two pieces of the correspondence are where MMM differs from the toy case, and both are good news. **The action is a constrained split, not a choice of arm.** Because total spend is held constant, an exploratory move is a *reallocation* rather than extra money, so the downside is bounded by construction. And **the reward is delayed**, because advertising carries over into later weeks, which in MMM the adstock structure inside the model already handles rather than the decision rule.

**What is new here, and what is not.** The contribution is the framing and the apparatus, not an algorithm. The decision rules we compare are textbook, with one exception: a variant that scores candidate budget moves by how much the model's own plausible curves disagree about them, which is a straightforward application of Bayesian experimental design **[9][10]**. This is also the bandit and sequential-experimental-design corner of reinforcement learning, not deep RL with a learned value function.

There is no public-dataset benchmark here either, and there could not be a meaningful one. To know whether a budget policy taught the model something *true*, you have to know what was true, and real MMM data never tells you that. You see spend and revenue, never the saturation curve that generated them, so you cannot distinguish a model that got sharper from one that got more confidently wrong. That is why the simulation is the instrument rather than a shortcut: because the truth is known, learning becomes measurable, and every policy can be priced against a perfectly informed allocation. Every number in this post is an output of that simulation. Read them as illustrations of a mechanism calibrated to a plausible market, not as measurements from a live advertiser.

## Paying a Little to Keep Learning: Aim Beats Amount

If steady budgets are the problem, the fix is to vary spend on purpose. The most useful finding in the study is that **where** you move the budget matters more than **how much**. To isolate that, six of the eight policies we compared share one skeleton. Every week each re-fits the model, asks the optimizer for the recommended split, then flips a biased coin: most weeks it spends the recommendation, and about one week in ten it moves one small slice of budget from one channel to another, leaving total spend unchanged. The menu of moves is identical for all of them: any pair of channels, and a slice of either **10%** or **25%** of the weekly budget, provided both channels stay inside their guardrails.

Only the scoring rule differs, and that turns out to be everything. Each rule below is a familiar idea, and the everyday reference is where you have probably met it before.

- **Greedy** never flips the coin. It spends the recommended split all year. This is the restaurant regular ordering the usual, and it is the baseline.
- **Random shifts** (epsilon-greedy) pick a move off the menu at random. The classic hedge: order your usual nine times out of ten, and roll a die the tenth. The data varies, but nobody chose what to learn about.
- **Directed exploration** scores each move by how much the model's plausible curves *disagree* about the revenue it would produce, relative to the week's noise, and takes the move they disagree about most. The everyday version is a diagnostician ordering the one test whose result would most change the diagnosis, rather than the cheapest test or the most reassuring one. Disagreement is what new data can settle, and scoring it needs nothing beyond the fitted model's own posterior **[9][10]**.
- **Thompson sampling** draws one plausible version of the world from the model's uncertainty and plays the move that would be best if that draw were true. It is the standard bandit workhorse in production systems, widely used for routing traffic in web experiments and ad selection, and it dates to 1933 **[3][4]**.
- **Optimistic exploration (UCB)** takes the move with the best mean-plus-1.5-standard-deviations payoff, the formalization of "give the benefit of the doubt to the option you know least about" **[5][6]**.
- **Constant rotation** ignores the optimizer and rotates spend on a fixed schedule. It marks how fast the model *could* learn if earning did not matter at all. It is the pure research budget, and nobody should run it.

Note where Thompson sampling and UCB sit in that list. Both are exploration rules, and both aim their exploration at *revenue*: they take moves that might turn out to be profitable. Only directed exploration aims at *learning*. That distinction is invisible in the standard bandit setting, where earning and learning point the same way, and it turns out to be decisive here.

One detail from the logs makes the aim concrete before any results arrive: these policies do not even choose the same-sized slice. Directed exploration took the larger **25%** slice on **97%** of its explore weeks, because a bigger move puts the recipient somewhere the model has genuinely not seen. Matched Thompson took the large slice on **4%** of its moves and optimistic UCB on none at all **[1]**. Aiming at revenue means preferring the least disruptive move available, and the least disruptive move is also the least informative one.

The results follow the aim. Across 20 re-runs, directed moves of the same size and frequency as random ones ended the year sharper in **18 of 20 runs**, by about **21%** at the median, and aiming that identical move at revenue instead ended wider than directed in **18 of 20**, by about **31% [1]**. Directed exploration also sent **36%** of its moves into the channel the loop otherwise leaves dark, against the random explorer's even-handed **14%**. Same slice, same number of moves. The only difference is the address.

<table>
  <caption>Final-week 94% interval width on the flagship channel's half-saturation point, median and inter-quartile range across 20 re-runs of the simulated year. Lower is sharper. These are simulation outputs, not a benchmark ranking.</caption>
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

Neither textbook bandit rescues greedy on learning. Optimistic UCB does end the year sharper than greedy, in **16 of 20 runs**, but nowhere near the aimed explorers **[1]**. It earns cheaply and teaches little, because optimism tilts spend toward the channels it *hopes* are strong, which is close to what greedy already does. This is the one place where importing bandit algorithms into MMM unmodified is actively misleading: they are optimal for problems where the reward *is* the thing you want to learn about, and in a budget loop the thing you want to learn about is a curve shape that revenue only indirectly reveals.

## What Does Exploration Cost in Dollars?

About a third of one revenue point a year. At the median, greedy gave up **0.8%** of annual revenue against the oracle, the capped exploration policies between **0.9%** and **1.2%**, aggressive Thompson about **1.4%**, and constant rotation about **17%**, which is why it is a benchmark and never a policy **[1]**.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626699/blog/mmm-loop-regret_tradeoff-651b34e4.png"
    alt="Scatter plot of revenue given up against remaining model uncertainty for eight budget policies across 20 simulation runs, with directed exploration furthest down-left among usable policies"
  />
  <figcaption>Each policy's year in two numbers: revenue given up against remaining uncertainty, across 20 re-runs. Down-left is better on both counts.</figcaption>
</figure>

Read those two axes together and directed exploration is the bargain. Of every policy a team would actually run, it buys the most identification per point of revenue conceded. Percentages are easy to wave away, so here is the same result in money, on an illustrative advertiser with **$50 million** in annual revenue.

Start with what the loose two-year fit leaves on the table: **$2.8 million a year** sitting inside the model's uncertainty, waiting on a sharper answer. Against that backdrop the running costs are small. Just optimizing gives up about **$411k** a year and removes about **30%** of the model's saturation blur. Directed exploration gives up about **$584k**, an extra **$178k**, and removes about **52%** of the blur, over half instead of under a third. Aiming the same moves at revenue is cheaper still, about **$496k**, but buys the least learning of any explorer, removing **31%** of the blur against greedy's 30%. Constant rotation is the cautionary tale at about **$8.3 million** a year **[1]**.

So the trade actually on offer is about **$178k a year**, roughly a third of one revenue point, to cut the model's blur in half instead of by under a third. Every figure there is a percentage already reported times the revenue anchor, so you can reset it to your own scale: on a $10 million business the premium is about **$36k**, on $200 million about **$711k**. It stays a small fixed fraction of revenue at any size.

What that buys is the thing a loose fit cannot give you: efficiency numbers behind the split, the return on the next dollar in each channel, that you can defend line by line in a planning meeting. The timing favors the buyer too. Both the cost and the learning are front-loaded, so by the time directed exploration has spent what greedy quietly concedes over a whole year, it has already bought more learning than greedy ever will.

## When Does Exploration Stop Being a Cost and Start Being Revenue?

The moment the model is wrong about a channel. Everything above lived in one regime, where the model's starting beliefs were roughly right and the market never moved. That is exactly the regime where a revenue-maximizing budget is already near-optimal, so exploration can only read as an insurance premium. It is also the objection a skeptical marketer will raise, because the promise of a learning loop is to find *more* revenue, not to firm up numbers.

So we changed the market in exactly one way. One of the six channels, the one the loop otherwise leaves dark, is in truth the most efficient in the mix: it saturates late and pays back hard, and a perfectly informed budget sends it just over a quarter of total spend. The model does not know that. It starts convinced the channel is weak and expensive and, because the team has barely funded it, deeply unsure.

This is not an exotic setup. It is the ordinary situation of a channel a team underrates and therefore never tests: the connected-TV line nobody will defend in a planning meeting, the podcast buy that got cut three years ago on one bad quarter, the retail media network everyone assumes is overpriced. The belief and the lack of evidence hold each other up.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626700/blog/mmm-loop-gem_spend-f8f22044.png"
    alt="Weekly spend on the under-rated channel by policy, showing greedy flat at zero all year while exploring policies discover the channel and climb toward the oracle level"
  />
  <figcaption>Weekly spend on the under-rated channel, median across 20 re-runs. Greedy never funds it and stays trapped at zero; the aimed explorers find it within a few weeks.</figcaption>
</figure>

The result is the mirror image of the first half. Greedy puts money where the model currently sees the highest return, the model never sees this channel's value, so greedy funds it at essentially zero for the entire year and **never once** funds it across 20 runs. Nothing corrects the mistake, because greedy only ever gathers data on the channels it already funds. It is the rejected credit applicant who never gets a loan and therefore never proves the model wrong. It is trapped, and no amount of extra data frees it.

Greedy gave up about **34%** of achievable revenue at the median, not as a measurement cost but as pure uncorrected misallocation. Every policy that keeps probing the dark channel recovers most of that gap: directed exploration gave up only **4.0%**, annealed directed **3.4%**, aggressive Thompson **3.5%** and optimistic UCB **3.9%**, all finding and funding the channel in almost every run **[1]**. The instructive failure is the random explorer, which stumbles onto the channel in only **10 of 20 runs** and so sits near greedy at the median, about 33% given up. Moving budget at random is not enough. The move has to be aimed at what the model does not know.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626701/blog/mmm-loop-dollars_bar-4a1f8ae1.png"
    alt="Bar chart of annual dollars earned over greedy by each exploring policy on a $50M revenue anchor, with the aimed explorers each recovering about $15 million"
  />
  <figcaption>What each policy earns over pure optimization when the model starts out wrong, on the $50M anchor, as 20-seed medians.</figcaption>
</figure>

In dollars on the same $50 million advertiser, the sign flip is the whole point. In the calm regime, directed exploration *cost* about **$178k** a year over greedy. Here it *earns* about **$14.9 million** a year at the median, with annealed directed at **$15.2M**, aggressive Thompson at **$15.2M** and optimistic UCB at **$15.0M** all recovering essentially the same **[1]**. Capped matched Thompson earns less, about **$9.8 million**, because its slow revenue-aimed slice takes longer to find the channel. The random explorer earns only about **$1.1 million**, because half the time it never finds it at all. Same six channels, same loop, same small capped moves. Opposite sign on the bottom line.

These are medians across the same 20 re-runs, not one lucky draw: directed and optimistic UCB beat greedy in **19 of 20** runs, annealed directed and aggressive Thompson in all 20, while greedy funds the channel in none.

Be honest about what generalizes. The *magnitude* is ours by construction: we chose a single large fully misjudged channel to make the mechanism unmissable, so a third of revenue is specific to how wrong we made the starting model. The *direction* is general. Whenever the model is materially wrong about a channel that a revenue-maximizing budget will not probe, that error persists precisely because greedy never gathers the data that would fix it.

### The Market Can Move Too, Not Just the Model

The other way a greedy loop gets trapped is when the model starts right and the market moves underneath it. Creative fatigue, a competitor entering an auction, a platform changing its algorithm: the curve you fit last quarter is not the curve you face now.

We kept everything the same but made the under-rated channel's true strength surge at a mid-year shock. Over the full year greedy gave up about **37%** of the moving oracle and captured the surge in **0 of 20 runs [1]**. It could not capture the surge, and, more damning, it could not even see that anything had changed.

Here the fastest reallocators lead rather than the uncertainty-aimed one: aggressive Thompson and optimistic UCB each earned about **$14.8 million** a year over greedy, matched Thompson **$14.0M**, directed exploration **$12.3M** and annealed directed **$11.7M [1]**. A sudden surge rewards pouring budget onto a channel the instant it is found, which is exactly what the revenue-aimed rules do, while directed exploration, still splitting attention toward whatever else the model is unsure about, reallocates a step more slowly. Different regime, different best policy, which is the recurring lesson of this whole exercise. It matters for any team whose channels drift as [marketing effectiveness changes over time](https://www.pymc-labs.com/blog-posts/modelling-changes-marketing-effectiveness-over-time): a loop whose spend never varies cannot track a curve that moves.

## Where Exploration Does Not Pay

A separate sweep across wider worlds maps where the win disappears, and the mechanism that organizes the map is **endogenous blindness**: a policy only learns about what it funds. That gives two necessary conditions, and violating either kills the win.

Greedy must actually be blind, since a change on a channel it already funds it tracks on its own. And the loop must be live: where the fit is frozen rather than re-estimated each week, greedy is badly blinded and yet no policy wins, because none can learn **[1]**. Exploration is worthless if nothing consumes the data it generates, which is a practical warning for teams who re-fit annually.

Blindness alone is not sufficient either. In a twelve-channel market greedy goes fully blind on the weak tail, and only optimistic UCB captures it, beating greedy in **19 of 20 seeds**. The uncertainty-aimed explorers lose there, because with many channels a move aimed at raw uncertainty spreads too thin to land on the one that matters. The right exploration rule is regime-matched, not maximal.

## How Do You Set the Two Dials?

Exploration has two dials, how far to move and how often, and both can be set from your own fitted model rather than from ours. For each candidate slice size, score the best available move by how much the posterior's plausible curves disagree about it, price that same move at the posterior mean, and read off where the learning curve flattens while the cost curve is still bending upward. Nothing in that calculation uses an answer key, so any team can run it before the quarter starts.

On our posterior after one quarter of ordinary business, a **10%** slice captured about a sixth of the information available at any size, for about **1.3%** of that week's revenue. A **25%** slice captured about **three quarters** of it, for about **14%** of that week's revenue **[1]**. One such week in ten is roughly the 1.2% annual bill directed exploration ran up.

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

None of this works if the model does not report what it does not know. Every warning sign in this study lives in the model's uncertainty, not in its best guess. A model reporting each curve as a single number would have looked equally confident all year while quietly staying wrong, and there would have been nothing for directed exploration to aim at. It is the *width* of the bands, and whether that width still shrinks, that tells you whether the model is learning. Collapsing a model to its mean throws that away, which is why we work with [Bayesian models](https://www.pymc-labs.com/blog-posts/pymc-marketing-a-bayesian-approach-to-marketing-data-science) that carry their uncertainty with them, and why [optimization under uncertainty](https://www.pymc-labs.com/blog-posts/probabilistic-forecasting-optimization-under-uncertainty) is a different exercise from optimization on a point estimate.

Two limitations beyond the simulation caveat already given. Most of our markets are static outside the shock case, so every week of data keeps its full value forever, which real drift does not allow; drift strengthens the case for deliberate variation, though under fast drift the arithmetic can flip toward re-fitting more often and exploring less. And the full gap between policies takes a year of weekly re-fits to develop. Read that as the measurement window, not the payback period.

## Frequently Asked Questions

### Does this mean I should stop optimizing my media mix model?

No. In a calm market where the model is already roughly right, pure optimization is nearly free, giving up about **0.8%** of annual revenue against a perfectly informed allocation **[1]**. The problem is that it cannot tell you when you have left that market. Keep the optimizer, and keep a small always-on exploration floor as an early warning system.

### How much budget do I have to move to keep an MMM learning?

A slice of **10%** to **25%** of a single week's budget, about one week in ten, with total spend held constant. That sits inside the tolerance most teams already accept between plan and actual, and it priced out near one point of annual revenue **[1]**. Both dials can be set from your own model's posterior before the quarter starts.

### How do I tell whether my media mix model has stopped learning?

Check whether the uncertainty intervals on your saturation estimates are still shrinking quarter on quarter. If they have flattened while data keeps accumulating, the loop is starving the model. A second free check: if the recommended split keeps moving materially at every re-fit, you are already getting useful variation for nothing.

### Why not just use Thompson sampling, the textbook answer?

Because moves aimed at revenue go where they cost least, which is also where they teach least. Given the identical coin and menu of moves, Thompson sampling was the best earner among the explorers and ended the year with wider uncertainty than directed exploration in **18 of 20 runs [3][4]**. It took the larger, more informative slice on only **4%** of its moves **[1]**. In a classic bandit the reward is the thing you want to learn about, so this gap does not arise; in a budget loop it does.

### Did you benchmark against other MMM methods on public data?

No, and that is deliberate. Measuring whether a policy taught the model something true requires knowing what was true, which no public MMM dataset provides: you see spend and revenue, never the underlying saturation curve. That is why a simulation with known ground truth is the instrument. Every number here is a simulation output, and none of it is a claim to outperform a published method.

### Does deliberate variation do anything beyond sharpening the curves?

Yes, and this is the underrated benefit. Every exploratory move is made at random with its probability written down, so each one is a tiny controlled experiment, and a log full of them supports genuinely [causal](https://www.pymc-labs.com/blog-posts/causal-inference-in-pymc) questions a greedy history never can. It is the same reason platforms hold back a control group. In the paper we score a rule the loop never ran and recover its value closely from the exploration log alone **[7][8]**.

## Keep the Loop Learning

An MMM in a loop is a learning system whether or not anyone designed it as one, and the policy it usually runs, spend the recommendation, is the one policy that guarantees it stops learning. The fix is not a better optimizer. It is accepting that the budget is also an experiment, and spending a small slice accordingly: about one week in ten, aimed at what the model is least sure about, total spend unchanged.

What that buys depends entirely on the regime you are in. In a calm, roughly-right market it is insurance, costing about a third of a revenue point a year and roughly halving the model's uncertainty. In a market where the model is wrong, or one that moves, the same small budget is how the loop finds revenue that pure optimization never sees. You do not get to know in advance which regime you are in, which is the entire case for keeping a little aimed exploration on, always.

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
9. Lindley, D. V., "On a Measure of the Information Provided by an Experiment," Annals of Mathematical Statistics, 1956.
10. Chaloner, K. and Verdinelli, I., "Bayesian Experimental Design: A Review," Statistical Science, 1995.
11. Sutton, R. S. and Barto, A. G., *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. http://incompleteideas.net/book/the-book.html

## SEO Metadata

- **Title tag:** Earning and Learning in Media Mix Models: What Budget Optimization Costs Your Model
- **Meta description:** The budget that earns most this week teaches your media mix model least. See why MMM budget optimization stops the loop learning, and what a small exploration budget buys.
- **Primary keyword:** media mix model budget optimization
- **Secondary keywords:** reinforcement learning media mix model, exploration exploitation marketing budget, MMM saturation curves, Bayesian MMM uncertainty, adaptive budget experiments, MMM learning loop, what is a media mix model, media mix model components
- **Suggested slug:** /earning-and-learning-in-media-mix-models
- **Estimated read time:** 16 min read
