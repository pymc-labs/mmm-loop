# Reinforcement Learning for Media Mix Models: Why Budget Optimization Starves Its Own Model

## At a Glance

- **A media mix model used in a loop is a reinforcement learning problem, and almost nobody treats it as one.** The budget you set this week is not only a spending decision. It is also the experiment that produces next quarter's training data.
- **Pure optimization is the one policy guaranteed to stop the loop learning.** Once the budget follows the model's own recommendation, every channel sits at the same point on its own curve week after week, and a curve cannot be traced from a single point. In our simulation, uncertainty on the flagship channel flatlines after about two months **[1]**.
- **Where you move the budget matters more than how much you move.** Moves aimed at what the model is least sure about ended the simulated year sharper than moves of identical size and frequency chosen at random, in 18 of 20 runs **[1]**.
- **The return on exploration is not one number. It depends on the environment.** Where the model is roughly right, deliberate variation is insurance costing about one point of annual revenue. Where the model is wrong about a channel, or the market moves, the same spend is how the loop finds revenue pure optimization never sees **[1]**.
- **What is new here is the framing and the measuring apparatus, not a new algorithm.** We propose no novel method and run no public-dataset benchmark. We build a market where the true answer is known, so the value of learning can be measured at all, and we map where it pays.

Most teams that run a media mix model run it in a loop. The model reads spend and revenue history, an optimizer turns its estimates into a recommended budget split, the team spends accordingly, and next quarter the model is re-fit on the new data. That loop looks self-improving, and treating it as such is the standard assumption behind every quarterly re-fit.

It is not self-improving. The loop is a **reinforcement learning** problem wearing the clothes of a forecasting problem, and once you see it that way the failure is obvious: **media mix model budget optimization** generates exactly the data that cannot sharpen the model it came from. This post is about that reframing, what each of its moving parts means in ordinary business terms, and what a small deliberate departure from the recommended budget buys you across different market conditions.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626696/blog/mmm-loop-curve_probe_schematic-f46539e2.png"
    alt="Two panels of saturation curves: on the left many differently bent curves pass through one shared operating point, on the right two probes away from that point prune the family down to curves near the truth"
  />
  <figcaption>Why one operating point is not enough: many differently bent saturation curves fit the same well-observed spend level, and only spend at other levels separates them.</figcaption>
</figure>

## What Is Actually New Here, and What Is Not

Being precise about the contribution matters, because the claim is easy to inflate and the real one is more useful than the inflated version.

**We are not proposing a new algorithm.** The decision rules we compare are, with one exception, textbook: greedy allocation, epsilon-greedy random variation, Thompson sampling, and upper-confidence-bound (UCB) optimism. The exception is a variant that scores candidate budget moves by how much the model's own plausible curves disagree about them, which is a straightforward application of a well-established idea from Bayesian experimental design **[9][10]**.

**We are not claiming to beat published methods on a benchmark.** There is no public dataset comparison here, and there could not be a meaningful one, for a reason worth stating plainly. To know whether a budget policy taught the model something true, you have to know what was true. Real MMM data never tells you that. You observe the spend and the revenue, never the saturation curve that generated them, so you cannot distinguish a model that got sharper from a model that got more confidently wrong. It is the same problem as grading a weather forecaster without ever being told what the weather did.

**What we contribute is three things.**

*The framing.* Casting the MMM re-fit loop as a sequential decision problem, so that the budget is understood as an experimental design and not only as a spending plan. This is what the next section unpacks.

*The instrument.* A simulated six-channel market with known true saturation curves, realistic carryover, seasonality and noise, fit each week with the same open-source [PyMC-Marketing](https://www.pymc-marketing.io/) package a real team would use **[2]**. Because the truth is known, learning becomes measurable: we can watch the model's uncertainty about a real quantity shrink or fail to shrink, and we can price what any policy gave up against a perfectly informed allocation.

*The map.* Where deliberate exploration pays, where it does not, and which flavor suits which market condition. This is the part that generalizes, and it is the reason the answer is not a single ROI figure.

Every number in this post is an output of that simulation. Read them as illustrations of a mechanism, calibrated to a plausible market, not as measurements from a live advertiser and not as a score in a competition.

## The MMM Loop Is a Reinforcement Learning Problem

Reinforcement learning is the study of decisions that change the information you will have later. The textbook framing has an agent taking actions in an environment, receiving rewards, and updating what it believes, where the twist is that the agent only ever learns about the actions it actually takes **[11]**.

Every one of those pieces has a direct counterpart in a media mix model loop.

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
      <th>RL concept</th>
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

The restaurant is a real decision problem and worth sitting with, because it contains the whole argument. If you only ever order the best dish you have tried, you will eat well and you will also never discover that the third item on the menu is better than anything you have had. Your rule for choosing is what determines what you get to know. Nothing about ordering more meals fixes this. You could eat there every week for a decade and learn nothing new, because the rule keeps sending you to the same dish.

That is the position an MMM loop puts itself in. The optimizer's job is to exploit: put the next dollar where the model says returns are highest. Done every week, it is the restaurant rule, and it produces a history in which every channel has been observed at essentially one spend level.

Two pieces of the correspondence are where MMM differs from the toy case. **The action space is a constrained split, not a choice of arm**, which helps in practice: because total spend is held constant, an exploratory move is a *reallocation* rather than extra money, so the downside is bounded by construction. And **the reward is delayed**, because advertising carries over into later weeks, so revenue has to be attributed to the right cause. That is the credit assignment problem, and in MMM the adstock structure inside the model handles it rather than the decision rule.

For the record on labels: this is the bandit and sequential-experimental-design corner of reinforcement learning, not deep RL with a learned value function. We borrow the framing and two standard decision rules. We do not train a neural policy, and the loop is one decision a week for a year, not millions of steps.

### The Same Trap Elsewhere, Under Other Names

The reason this framing is worth adopting is that the failure it predicts is documented in field after field, wherever a decision rule also controls its own data.

**Credit scoring** is the cleanest case. A lender's model is trained on the applicants it approved, because those are the only ones whose repayment it observes. The rejected applicants generate no data, so the model's belief that they were bad risks is never tested, and it can stay wrong indefinitely. The problem is well known enough to have its own name and its own family of fixes, *reject inference*. The parallel with a channel the optimizer never funds is exact.

**Recommender systems** learn from what users clicked, and users can only click what was shown. A system that shows what it already predicts you will like collapses toward a narrow slice of the catalog and never discovers the rest, which is why production recommenders deliberately inject items they are uncertain about.

**Clinical dose finding** cannot learn a dose-response curve by giving every patient the same dose, for exactly the reason a single spend level cannot identify a saturation curve. Adaptive trial designs assign across a range of doses on purpose, accepting a cost in expected patient outcome to buy knowledge of the curve.

**Mineral and oil exploration** has the sharpest version of the phrase: a firm that only drills where it has already found oil has a high hit rate and a shrinking future.

In all four, the naive policy scores well on its own scorecard while going quietly blind. An MMM loop that always spends the recommendation belongs on that list.

## What Is a Media Mix Model Actually Estimating?

Behind every budget recommendation sits a set of **saturation curves**, one per channel: put this much money in this week, get this much revenue back. The curves bend because channels saturate. The first dollars work hard, and past some level extra dollars buy less and less.

The everyday version is a search campaign on your own brand terms. The first slice of budget captures people already looking for you, and it looks spectacular. Keep raising the bid and you start paying more for the same people. The curve is nearly flat out there, and the flatness is the point: it is what tells you the money should go elsewhere. The optimizer's whole job is to read those curves and put the budget where the next dollar still works. That is [Bayesian media mix modeling](https://www.pymc-labs.com/blog-posts/bayesian-media-mix-modeling-for-marketing-optimization) in one sentence.

The catch is where the recommendation leaves you. Once the split is set, each channel sits at a single point on its own curve, week after week. **A curve cannot be traced from one point.** Think of trying to work out how a car's fuel economy varies with speed when you have only ever driven at 60 miles an hour. You will know your consumption at 60 with tremendous precision, and you will know nothing about the shape of the relationship.

That is what the curve schematic at the top of this post is showing. In its left panel, many differently bent curves pass through the same well-observed operating point and fit the data equally well, so the data cannot tell them apart. Only spend at other levels separates them, which is the right panel: two probes away from the usual level prune the family down to curves near the truth.

So each week of spend is a small experiment. Spending the same amount as always is an experiment you have already run a hundred times, and running it again teaches almost nothing. The weeks that would teach the model something are the weeks that spend *differently* from the plan, at the levels where the model's plausible curves still disagree. Which means the most informative weeks are exactly the weeks the optimizer, left alone, will never order.

## Two Years of Clean Data, and the Curves Are Still Blurry

The problem is real even with a generous data history. Two years of weekly data on our simulated market recovers the big picture and still leaves the uncertainty bands wide.

How wide depends on where a channel sits on its curve, not on how much it is funded. Every channel here receives a similar budget, yet uncertainty about the saturation point is roughly **five times larger** on the blurriest channel than on the sharpest **[1]**. A channel parked far out on the flat part of its curve delivers almost the same contribution every week, so its results blend into the background. A channel spending lower down, on the visibly curving part, is measured far more sharply from the very same data. Position on the curve, not budget size, buys precision.

That blur has a price. Handed to the budget optimizer, the fitted model's allocation captured **94.5%** of the revenue a perfectly informed allocation would earn, so **5.5%** went missing, about **$2.8 million a year** on a $50 million advertiser **[1]**. We call that all-knowing benchmark the **oracle**, and the revenue any real policy gives up against it its **regret**, the standard term in the bandit literature. Regret is a hindsight measure, like judging a fund manager against the best portfolio you could have picked knowing the returns in advance. It is unattainable by design, which is what makes it a fair yardstick between policies.

## How Does Budget Optimization Stop the Model From Learning?

It removes the variation the model needs. We ran the full loop for a simulated year: every week the model is re-fit on all data so far, the optimizer sets next week's budget, and the market responds. Because this policy always puts money where the model currently sees the highest return, we call it **greedy**, again borrowing the standard term.

If the loop were self-improving, uncertainty would shrink steadily as data accumulated. It does not. On the flagship channel, uncertainty under greedy falls for about two months and then flatlines, because every week looks like the last. The unfunded channel never leaves the starting gate. A deliberately rotating budget, on the identical number of observations, ends the year with about **35% less uncertainty [1]**. The difference is not the amount of data. It is the variety in it.

This is the single most important consequence of taking the RL framing seriously. In a forecasting problem, more data is unambiguously better. In a sequential decision problem, the *policy* decides what data you get, and a policy can be excellent at earning while producing a stream of observations with almost no information in it.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626697/blog/mmm-loop-policy_comparison-c98bc879.png"
    alt="Line chart of posterior uncertainty about the flagship channel's saturation point over 52 weeks for eight budget policies, with the greedy policy flattening high above the exploring policies"
  />
  <figcaption>Uncertainty about the flagship channel's saturation point week by week, median across 20 re-runs of the simulated year. The greedy loop flattens early; every policy that keeps its data moving keeps sharpening.</figcaption>
</figure>

## Aim Beats Amount: Where You Move the Budget

The most useful finding in the study is that **where** you move the budget matters more than **how much**. To isolate that, six of the eight policies we compared share one skeleton. Every week each re-fits the model, asks the optimizer for the recommended split, then flips a biased coin: most weeks it spends the recommendation, and about one week in ten it moves one small slice of budget from one channel to another, leaving total spend unchanged. The menu of moves is identical for all of them: any pair of channels, and a slice of either **10%** or **25%** of the weekly budget, provided both channels stay inside their guardrails.

Only the scoring rule differs, and that turns out to be everything. Each rule below is a familiar idea; the real-world reference in each case is where you have probably met it before.

- **Greedy** never flips the coin. It spends the recommended split all year. This is the restaurant regular ordering the usual, and it is the baseline.
- **Random shifts** (epsilon-greedy) pick a move off the menu at random. This is the classic hedge: order your usual nine times out of ten, and roll a die the tenth. The data varies, but nobody chose what to learn about.
- **Directed exploration** scores each move by how much the model's plausible curves *disagree* about the revenue it would produce, relative to the week's noise, and takes the move they disagree about most. The everyday version is a diagnostician ordering the one test whose result would most change the diagnosis, rather than the cheapest test or the most reassuring one. Disagreement is what new data can settle, and scoring it needs nothing beyond the fitted model's own posterior **[9][10]**.
- **Thompson sampling** draws one plausible version of the world from the model's uncertainty and plays the move that would be best if that draw were true. It is the standard bandit workhorse in production systems, widely used for routing traffic in web experiments and ad selection, and it dates to 1933 **[3][4]**.
- **Optimistic exploration (UCB)** takes the move with the best mean-plus-1.5-standard-deviations payoff, the formalization of "give the benefit of the doubt to the option you know least about" **[5][6]**.
- **Constant rotation** ignores the optimizer and rotates spend on a fixed schedule. It marks how fast the model *could* learn if earning did not matter at all. It is the pure research budget, and nobody should run it.

Note where Thompson sampling and UCB sit in that list. Both are exploration rules, and both aim their exploration at *revenue*: they take moves that might turn out to be profitable. Only directed exploration aims at *learning*. That distinction is invisible in the standard bandit setting, where earning and learning point the same way, and it turns out to be decisive here.

One detail from the logs makes the aim concrete before any results arrive: these policies do not even choose the same-sized slice. Directed exploration took the larger **25%** slice on **97%** of its explore weeks, because a bigger move puts the recipient somewhere the model has genuinely not seen. Matched Thompson took the large slice on **4%** of its moves and optimistic UCB on none at all **[1]**. Aiming at revenue means preferring the least disruptive move available, and the least disruptive move is also the least informative one.

The results follow the aim. Across 20 re-runs, directed moves of the same size and frequency as random ones ended the year sharper in **18 of 20 runs**, and aiming that identical move at revenue instead ended wider than directed in **18 of 20 [1]**. Directed exploration also sent **36%** of its moves into the channel the loop otherwise leaves dark, against the random explorer's even-handed **14%**. Same slice, same number of moves. The only difference is the address.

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

About a third of one revenue point a year. At the median, greedy gave up **0.8%** of annual revenue against the oracle, the capped exploration policies between **0.9%** and **1.2%**, and constant rotation about **17%**, which is why it is a benchmark and never a policy **[1]**.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626699/blog/mmm-loop-regret_tradeoff-651b34e4.png"
    alt="Scatter plot of revenue given up against remaining model uncertainty for eight budget policies across 20 simulation runs, with directed exploration furthest down-left among usable policies"
  />
  <figcaption>Each policy's year in two numbers: revenue given up against remaining uncertainty, across 20 re-runs. Down-left is better on both counts.</figcaption>
</figure>

Read those two axes together and directed exploration is the bargain. Of every policy a team would actually run, it buys the most identification per point of revenue conceded. On an illustrative advertiser with **$50 million** in annual revenue, pure optimization gives up about **$411k** a year and removes about **30%** of the model's saturation blur, while directed exploration gives up about **$584k** and removes **52%**. Aiming the same moves at revenue is cheaper still, and removes barely more blur than greedy **[1]**.

So the trade on offer is roughly **$178k a year** to cut the model's blur in half instead of by under a third. Every figure there is a percentage already reported times the revenue anchor, so you can reset it to your own scale, and it stays a small fixed fraction of revenue at any size. What it buys is the thing a loose fit cannot give you: efficiency numbers behind the split that you can defend line by line in a planning meeting.

The timing favors the buyer too. Both the cost and the learning are front-loaded, so by the time directed exploration has spent what greedy quietly concedes over a whole year, it has already bought more learning than greedy ever will.

## When Does Exploration Stop Being a Cost and Start Being Revenue?

The moment the model is wrong about a channel. Everything above lived in one environment, where the model's starting beliefs were roughly right and the market never moved. That is exactly the environment where a revenue-maximizing budget is already near-optimal, so exploration can only read as an insurance premium. It is also the objection a skeptical marketer will raise, because the promise of a learning loop is to find *more* revenue, not to firm up numbers.

So we changed the market in one way. One of the six channels, the one the loop otherwise leaves dark, is in truth the most efficient in the mix: it saturates late and pays back hard, and a perfectly informed budget sends it just over a quarter of total spend. The model does not know that. It starts convinced the channel is weak and expensive and, because the team has barely funded it, deeply unsure.

This is not an exotic setup. It is the ordinary situation of a channel a team underrates and therefore never tests: the connected-TV line nobody will defend in a planning meeting, the podcast buy that got cut three years ago on one bad quarter, the retail media network everyone assumes is overpriced. The belief and the lack of evidence hold each other up.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626700/blog/mmm-loop-gem_spend-f8f22044.png"
    alt="Weekly spend on the under-rated channel by policy, showing greedy flat at zero all year while exploring policies discover the channel and climb toward the oracle level"
  />
  <figcaption>Weekly spend on the under-rated channel, median across 20 re-runs. Greedy never funds it and stays trapped at zero; the aimed explorers find it within a few weeks.</figcaption>
</figure>

The result is the mirror image of the first half. Greedy puts money where the model currently sees the highest return, the model never sees this channel's value, so greedy funds it at essentially zero for the entire year and **never once** funds it across 20 runs. Nothing corrects the mistake, because greedy only ever gathers data on the channels it already funds. It is the rejected credit applicant who never gets a loan and therefore never proves the model wrong. It is trapped, and no amount of extra data frees it.

Greedy gave up about **34%** of achievable revenue, not as a measurement cost but as pure uncorrected misallocation. Every policy that keeps probing the dark channel recovers most of that gap **[1]**. The instructive failure is the random explorer, which stumbles onto the channel in only **10 of 20 runs** and so sits near greedy at the median. Moving budget at random is not enough. The move has to be aimed at what the model does not know.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626701/blog/mmm-loop-dollars_bar-4a1f8ae1.png"
    alt="Bar chart of annual dollars earned over greedy by each exploring policy on a $50M revenue anchor, with the aimed explorers each recovering about $15 million"
  />
  <figcaption>What each policy earns over pure optimization when the model starts out wrong, on the $50M anchor, as 20-seed medians.</figcaption>
</figure>

In dollars on the same $50 million advertiser, the sign flip is the whole point. In the calm environment, directed exploration *cost* about **$178k** a year over greedy. Here the aimed explorers each *earn* on the order of **$15 million** a year at the median **[1]**. The random explorer earns only about **$1.1 million**, because half the time it never finds the channel. Same six channels, same loop, same small capped moves. Opposite sign on the bottom line.

Be honest about what generalizes. The *magnitude* is ours by construction: we chose a single large fully misjudged channel to make the mechanism unmissable, so a third of revenue is specific to how wrong we made the starting model. The *direction* is general, and it is a property of the framing rather than of our numbers. Whenever the model is materially wrong about a channel that a revenue-maximizing budget will not probe, that error persists precisely because greedy never gathers the data that would fix it.

### The Market Can Move Too, Not Just the Model

The other way a greedy loop gets trapped is when the model starts right and the market moves underneath it. Creative fatigue, a competitor entering an auction, a platform changing its algorithm: the curve you fit last quarter is not the curve you face now.

We kept everything the same but made the under-rated channel's true strength surge at a mid-year shock. Over the full year greedy gave up about **37%** of the moving oracle and captured the surge in **0 of 20 runs [1]**. It could not capture the surge, and, more damning, it could not even see that anything had changed.

Here the fastest reallocators lead rather than the uncertainty-aimed one: aggressive Thompson and optimistic UCB each earned around **$14.8 million** a year over greedy, against **$12.3 million** for directed exploration **[1]**. A sudden surge rewards pouring budget onto a channel the instant it is found, which is exactly what the revenue-aimed rules do. Different environment, different best policy, which is the recurring lesson of this whole exercise. It matters for any team whose channels drift as [marketing effectiveness changes over time](https://www.pymc-labs.com/blog-posts/modelling-changes-marketing-effectiveness-over-time): a loop whose spend never varies cannot track a curve that moves.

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

The RL framing only works if the model reports what it does not know. Every warning sign in this study lives in the model's uncertainty, not in its best guess. A model reporting each curve as a single number would have looked equally confident all year while quietly staying wrong, and there would have been nothing for directed exploration to aim at. It is the *width* of the bands, and whether that width still shrinks, that tells you whether the model is learning. Collapsing a model to its mean throws that away, which is why we work with [Bayesian models](https://www.pymc-labs.com/blog-posts/pymc-marketing-a-bayesian-approach-to-marketing-data-science) that carry their uncertainty with them, and why [optimization under uncertainty](https://www.pymc-labs.com/blog-posts/probabilistic-forecasting-optimization-under-uncertainty) is a different exercise from optimization on a point estimate.

Two limitations beyond the simulation caveat already given. Most of our markets are static outside the shock case, so every week of data keeps its full value forever, which real drift does not allow; drift strengthens the case for deliberate variation, though under fast drift the arithmetic can flip toward re-fitting more often and exploring less. And the full gap between policies takes a year of weekly re-fits to develop. Read that as the measurement window, not the payback period.

## Frequently Asked Questions

### Is this really reinforcement learning, or just bandits with extra steps?

It is the bandit and sequential-experimental-design end of reinforcement learning, and we are explicit about that. The MMM loop has the defining structure of an RL problem, an action that determines what you get to observe next, and we use two standard bandit rules alongside a Bayesian-experimental-design variant. What we do not do is train a neural policy or learn a value function over long horizons. One decision per week for a year is a short horizon, and the interesting difficulty is in the measurement, not the search.

### Did you benchmark against other MMM methods on public data?

No, and that is deliberate. Measuring whether a policy taught the model something true requires knowing what was true, which no public MMM dataset provides: you see spend and revenue, never the underlying saturation curve. That is why the contribution is a simulation where ground truth is known by construction. Every number in this post is a simulation output, and none of it is a claim to outperform a published method.

### Does this mean I should stop optimizing my media mix model?

No. In a calm market where the model is already roughly right, pure optimization is nearly free, giving up about **0.8%** of annual revenue against a perfectly informed allocation **[1]**. The problem is that it cannot tell you when you have left that market. Keep the optimizer, and keep a small always-on exploration floor as an early warning system.

### How much budget do I have to move to keep an MMM learning?

A slice of **10%** to **25%** of a single week's budget, about one week in ten, with total spend held constant. That sits inside the tolerance most teams already accept between plan and actual, and it priced out near one point of annual revenue **[1]**. Both dials can be set from your own model's posterior before the quarter starts.

### How do I tell whether my media mix model has stopped learning?

Check whether the uncertainty intervals on your saturation estimates are still shrinking quarter on quarter. If they have flattened while data keeps accumulating, the loop is starving the model. A second free check: if the recommended split keeps moving materially at every re-fit, you are already getting useful variation for nothing.

### Why not just use Thompson sampling, the textbook answer?

Because moves aimed at revenue go where they cost least, which is also where they teach least. Given the identical coin and menu of moves, Thompson sampling was the best earner among the explorers and ended the year with wider uncertainty than directed exploration in **18 of 20 runs [3][4]**. It took the larger, more informative slice on only **4%** of its moves **[1]**. In a classic bandit the reward is the thing you want to learn about, so this gap does not arise; in a budget loop it does.

### Does deliberate variation do anything beyond sharpening the curves?

Yes, and this is the underrated benefit. Every exploratory move is made at random with its probability written down, so each one is a tiny controlled experiment, and a log full of them supports genuinely [causal](https://www.pymc-labs.com/blog-posts/causal-inference-in-pymc) questions a greedy history never can. It is the same reason platforms hold back a control group. In the paper we score a rule the loop never ran and recover its value closely from the exploration log alone **[7][8]**.

## Keep the Loop Learning

A media mix model in a loop is a reinforcement learning system whether or not anyone designed it as one, and the policy it usually runs, spend the recommendation, is the one policy that guarantees it stops learning. Seen that way, the fix is not a better optimizer. It is accepting that the budget is also an experiment, and spending a small slice accordingly: about one week in ten, aimed at what the model is least sure about, total spend unchanged.

What that buys depends entirely on the environment you are in. In a calm, roughly-right market it is insurance, costing about a third of a revenue point a year and roughly halving the model's uncertainty. In a market where the model is wrong, or one that moves, the same small budget is how the loop finds revenue that pure optimization never sees. You do not get to know in advance which market you are in, which is the entire case for keeping a little aimed exploration on, always.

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

- **Meta description:** A media mix model in a loop is a reinforcement learning problem. See why budget optimization starves the model, and what aimed exploration buys in different markets.
- **Primary keyword:** reinforcement learning media mix model
- **Secondary keywords:** media mix model budget optimization, exploration exploitation marketing budget, MMM saturation curves, Bayesian MMM uncertainty, adaptive budget experiments, contextual bandit marketing
- **Suggested slug:** /reinforcement-learning-media-mix-model-budget-optimization
- **Estimated read time:** 14 min read
