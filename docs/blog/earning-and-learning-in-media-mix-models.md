# Earning and Learning in Media Mix Models

**How budget decisions shape what your model can learn, and what a small exploration budget buys.**

## Media Mix Models in One Page

*If you build these for a living, skip to the next section.*

A **media mix model (MMM)** answers the question a marketing team is asked every planning cycle: of the revenue we booked, how much did each channel cause, and where should the next dollar go? It works from aggregate history, one row per week, one column per channel holding what you spent there, columns for what you do not control, and one column for revenue. It never follows a person, which is why it survived the collapse of user-level tracking, and it starts from the revenue number finance recognises rather than from platform reports that overlap and sum to more than the company sold.

Four moving parts do the work. **Baseline** is what you would have sold with no advertising at all, usually the largest single piece. **Carryover**, or adstock, spreads each week's spend forward, because a TV flight running on Monday is still selling a fortnight later. **Controls and seasonality** credit a December spike to December rather than to whichever channel was spending. And **saturation** is the piece that matters here: within a week a channel's returns bend, so the first slice of budget works hardest and the last works least. The Bayesian treatment of those last two components, and the identification problems that come with them, are set out in the standard references **[12][13]**.

**What a curve is.** Put one channel's weekly spend on the horizontal axis and the revenue it returns on the vertical. The line climbs steeply, then flattens. Brand-term search is the everyday version: the first slice reaches people already looking for you and looks spectacular, and past some point you are paying more for the same people. That flatness is the useful finding, because it is what says the money should go elsewhere. The shape, one per channel, is a **saturation curve**, and a **budget optimizer** reads the fitted curves and puts each dollar where it still works hardest, within a fixed total and a floor and cap per channel. That is [Bayesian media mix modeling](https://www.pymc-labs.com/blog-posts/bayesian-media-mix-modeling-for-marketing-optimization) in one sentence. One number summarises where a curve bends: the **half-saturation point**, the weekly spend at which a channel has delivered half of everything it could ever deliver. Getting it wrong is what misprices a channel, which is why it is the number every result here is measured on.

**Why a curve comes back as a range.** Nobody randomised your spend, you get about one data point a week, and channels move together because they are planned together. More than one set of curves fits the same history, so a Bayesian MMM does not return one curve per channel. It returns the whole set consistent with the data, called the **posterior**, and reports each quantity as a range, usually the interval covering the middle 94% of it. **The width of that range is the model's own statement of how much it does not know**, and a budget policy either narrows it or leaves it alone.

**What we are trying to fix.** Almost nobody fits an MMM once. It runs in a loop: fit, optimize, spend, re-fit, most often once a quarter. Every turn looks like a chance for the system to get smarter. Usually it is not.

## The Argument in Brief

**Earning and learning pull in opposite directions.** The budget split that returns the most revenue this week is, by construction, the one that keeps every channel at the spend level you already understand. A curve cannot be traced from a single operating point, so the better the split earns, the less the next re-fit has to work with. Nothing is broken when this happens, which is why it goes unnoticed: the optimizer is doing exactly its job.

**Where you move the budget matters more than how much.** Deliberately varying spend is the fix, but the interesting part is that a small move aimed at the thing the model is least certain about does far more for the next fit than a larger move chosen at random or chosen to chase revenue. That reframes exploration from a budget line into a targeting problem.

**What we contribute is a framing and an instrument, not an algorithm.** The decision rules we compare are textbook. What is new is treating the budget loop as a sequential decision problem, and building a market whose true curves we know so that "did this policy teach the model something *true*?" becomes a question with an answer. Real MMM data cannot answer it, because it never reveals the curve.

Everything quantitative below comes from that simulated market, so read it as the size and direction of a mechanism rather than as a live advertiser's results. Derivations, per-configuration tables and appendices live in the paper **[1]**.

## Saturation Curves: Why One Operating Point Is Not Enough

Once the split is set, each channel sits at a single point on its own curve, week after week, and **a curve cannot be traced from one point.** Think of working out how a car's fuel economy varies with speed when you have only ever driven at 60 miles an hour: you will know your consumption at 60 with tremendous precision, and nothing about the shape of the relationship.

Figure 1 makes that geometry explicit. On the left, many differently bent curves pass through the same well-observed operating point and fit the data equally well, so the data cannot tell them apart. On the right, two probes away from the usual level prune the family down to curves near the truth.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626696/blog/mmm-loop-curve_probe_schematic-f46539e2.png"
    alt="Two panels of saturation curves: on the left many differently bent curves pass through one shared operating point, on the right two probes away from that point prune the family down to curves near the truth"
  />
  <figcaption><strong>Figure 1.</strong> Why one operating point is not enough: many differently bent saturation curves fit the same well-observed spend level, and only spend at other levels separates them. An illustrative schematic drawn to show the geometry, not output from the simulation described below.</figcaption>
</figure>

So each week of spend is a small experiment, and spending the same amount as always is one you have already run a hundred times. The weeks that would teach the model something spend *differently* from the plan, which makes them exactly the weeks the optimizer, left alone, will never order.

## How We Studied This: A Controlled Simulation

That claim about the weeks the optimizer will never order is a claim about cause and effect between a budget rule and what a model can learn, so we ran controlled experiments to test it. Everything from here on is a finding from those experiments.

**The market is simulated on purpose.** We build a six-channel market and write down its true saturation curves ourselves, then generate two years of weekly history from them with realistic carryover, seasonality and noise, and fit that history with the open-source [PyMC-Marketing](https://www.pymc-marketing.io/) package a real team would use **[2]**. A synthetic market is the only place the question can be settled: with real data you can see how confident a model became, but never whether it became *right*, because the curve is not observable. Here it is written down, so every estimate can be graded against an answer key. The price of that is real: the numbers describe a world of our choosing. Treat them as the size and sign of an effect under stated conditions, not as a measurement of your own account.

**Then we run the loop, not just the fit.** From the end of that history, each simulated week the model is re-fit on all data so far, a budget rule sets the coming week's spend, the market responds, and the new week joins the dataset. Weekly re-fitting is faster than most teams work, and it is the choice that makes the study conservative rather than flattering: it gives every rule, greedy included, the maximum chance to learn from what it sees. Slow the loop down and the trap gets worse, not better, because the same stale data sits in front of the model for longer. That runs for a simulated year, and the whole year is repeated 20 times from different random seeds, so every number below is a median across 20 re-runs with its spread reported rather than a single lucky run. We compare each rule against an **oracle**, the allocation a decision-maker who knew the true curves would choose; the revenue a real rule gives up against the oracle is its **regret**.

**Why eight rules, and not one proposal.** We are not putting forward a method, so there is nothing to be shown winning. The point is to separate two things that are tangled in practice, how much budget you vary and where you aim it, and that takes a set of rules chosen to span the possibilities rather than a champion. So the eight cover four families.

Each rule has one name, and the short label in backticks after it is how that rule is labelled in every chart legend and table.

*The two extremes that bracket everything else.* **Greedy** (`greedy`) always puts money exactly where the model currently sees the highest return: pure optimization, and what almost every team does today. **Constant rotation** (labelled `spread` in the charts) ignores the recommendation and keeps every channel's spend moving all year. It is nobody's plan, since it gives up real revenue, and it is in the set to mark the ceiling, how fast the model *could* learn if earning did not matter at all.

*A shared skeleton, so aim can be isolated from amount.* Five of the eight are identical except for one decision: re-fit, ask the optimizer for the recommended split, then about one week in ten move a slice of **10%** or **25%** of the weekly budget between a pair of channels, total spend unchanged and guardrails respected. Only the rule choosing *which* move differs, so any difference in what the model learns is attributable to aim rather than to how much budget moved.

*Aimed at learning, versus aimed at revenue, versus aimed at nothing.* **Random shifts** (`eps-greedy 0.10`), the textbook epsilon-greedy rule, picks a move at random, so the data varies but nobody chose what to learn about. **Directed exploration** (`directed 0.10`) takes the move the model's own plausible curves *disagree* about most, like a diagnostician ordering the one test whose result would most change the diagnosis; scoring it needs nothing beyond the fitted posterior **[9][10]**. Against those we put the two rules a machine learning team would reach for first, both of which aim at revenue: **matched Thompson** (`thompson matched`) draws one plausible version of the world and plays what would be best if it were true, the workhorse for web-experiment traffic **[3][4]**, and **optimistic UCB** (`ucb matched`), the upper confidence bound rule, gives the benefit of the doubt to the option it knows least about **[5][6]**. *Matched* in both names means they are held to the same move budget as directed exploration, which is the only way to tell a difference of aim from a difference of activity.

*Two settings that test the obvious objections.* **Annealed directed** (`annealed directed`) explores often early and tapers off as curves sharpen, since early variation should be worth more. **Aggressive Thompson** (`thompson aggressive`) drops the cap on how much a single move may shift, trading a bounded downside for speed of reallocation, which is what you would want if the market can move under you.

That is the eight: greedy, constant rotation, random shifts, directed exploration, annealed directed, matched Thompson, aggressive Thompson, and optimistic UCB. Two of them, directed exploration and annealed directed, are the ones aimed at learning; together they are the **aimed explorers**.

## Two Years of History, and the Curves Are Still Blurry

Before any loop runs, the static fit sets the scale. Two years of clean weekly data in this market recovers the big picture and still leaves the bands wide, roughly **five times wider** on the blurriest channel than on the sharpest, even though every channel gets a similar budget **[1][2]**. What separates them is not how much they were funded but where that funding sat on the curve. A channel parked far out on the flat part returns nearly the same revenue every week, so its results blend into the background and the data cannot say where its curve bends; a channel spending lower down, on the visibly bending part, is measured far more sharply from the very same number of weeks. That blur has a price: handed to the optimizer, the fitted allocation captured **94.5%** of what the oracle allocation would earn, so **5.5%** went missing, or **$2.8 million a year** of regret if you scale it to a $50 million advertiser **[1]**.

Two years is not a threshold, and we are not claiming every MMM needs more history than that. How blurry a given curve comes back depends on how much the channel's spend has actually varied, how correlated the channels are, how strong the signal is against the noise, and how much the priors are carrying. What this run does show is that history alone does not resolve a curve: this market got a generous, clean two years, and the width that mattered stayed wide because the spend pattern never gave the model the contrast it needed. What resolves a curve is variation in spend, not volume of history.

## The Trap: Optimized Budgets Stop Teaching the Model

If the loop were self-improving, uncertainty would shrink steadily as data accumulated. Figure 2 tracks all eight rules week by week and shows that it does not. We follow the **flagship channel**, the biggest line in the plan and the one the optimizer keeps funding, since it is where a wrong curve costs the most. Under greedy, uncertainty about its bend point falls early and then stops falling: in these runs it had gone flat within the first couple of months and stayed flat for the remaining ten, while the unfunded channel never left the starting gate. The two months is this market's timing, not a rule of thumb, and it would arrive sooner or later in yours depending on how quickly the recommended split settles. The shape is the part that travels: once spend stops varying, the curve stops being identified, and more weeks of the same week do not help. Constant rotation, which never stops moving spend, ended the simulated year on the identical number of weekly observations with about **35% less uncertainty** than greedy **[1]**. The difference is not the amount of data. It is the variety in it.

Figure 2 does not split neatly into greedy against everybody else, though. Two of the seven exploring rules, matched Thompson and optimistic UCB, spend the second half of the year sitting on top of greedy rather than pulling away from it, even though both move a slice on exactly the same schedule as the rules that do pull away. So moving spend is necessary and not sufficient. What separates the lines that keep falling from the two that stall is where the money is aimed.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626697/blog/mmm-loop-policy_comparison-c98bc879.png"
    alt="Line chart of uncertainty about the flagship channel's half-saturation point over 52 weeks for all eight budget policies, with greedy flattening high above every policy that keeps spend moving"
  />
  <figcaption><strong>Figure 2.</strong> Uncertainty about the flagship channel's half-saturation point week by week, median across 20 re-runs of the simulated year, for all eight budget policies. The legend carries the short labels introduced above, so constant rotation appears as <code>spread</code>, random shifts as <code>eps-greedy 0.10</code> and directed exploration as <code>directed 0.10</code>. Greedy stops improving early and then holds flat. Constant rotation falls fastest and the aimed explorers are close behind, while <code>thompson matched</code> and <code>ucb matched</code> end the year up with greedy despite moving the same slice on the same schedule. Table 2 gives the final-week ranking.</figcaption>
</figure>

This is not an MMM curiosity. It shows up wherever a decision rule also controls the data it will be judged on. **Credit scoring** is the cleanest case: a lender only observes repayment from applicants it approved, so its belief that the rejected ones were bad risks is never tested and can stay wrong indefinitely, which is why that field has its own family of fixes, *reject inference*. The parallel with a channel the optimizer never funds is exact, and the same structure is why recommenders inject items they are unsure about and why adaptive clinical trials spread patients across doses on purpose. The naive policy scores well on its own scorecard while going blind.

## Earning and Learning: Naming the Problem

The trap is structural, and that becomes clear once you name the kind of problem an MMM loop is. It is not a forecasting problem. It is a sequential decision problem, the subject **reinforcement learning (RL)** studies: decisions that change the information you will have later. An agent acts in an environment, receives rewards, updates what it believes, and only ever learns about the actions it actually takes **[11]**. Table 1 translates the three words that do the work here into an MMM loop and into a decision everyone has made.

<table>
  <caption><strong>Table 1.</strong> The RL vocabulary, translated into an MMM loop and into a decision everyone has made.</caption>
  <colgroup>
    <col style="width: 20%" />
    <col style="width: 46%" />
    <col style="width: 34%" />
  </colgroup>
  <thead>
    <tr>
      <th>Concept</th>
      <th>In an MMM loop</th>
      <th>A familiar version</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Action</strong></td>
      <td>This week's budget split across channels</td>
      <td>Which dish to order at a restaurant you visit weekly</td>
    </tr>
    <tr>
      <td><strong>Policy</strong></td>
      <td>The rule turning beliefs into a budget, usually "spend what the optimizer recommends"</td>
      <td>"Order the best thing I have tried so far"</td>
    </tr>
    <tr>
      <td><strong>Exploration vs exploitation</strong></td>
      <td>Spending against the recommendation to learn, versus spending where the model already sees the highest return</td>
      <td>Ordering the unfamiliar dish, versus ordering your usual</td>
    </tr>
  </tbody>
</table>

The restaurant rows carry the argument: order only the best dish you have tried and you will eat well and never discover that the third item on the menu is better, and eating more meals does not fix it. One difference from the toy case is good news. Total spend is held constant here, so an exploratory move is a reallocation rather than extra money, and the downside is bounded by construction.

Figure 3 draws the loop with those labels attached, on the quarterly cadence most teams actually run.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786696378/blog/mmm-loop-rl-cycle-c9538fbf.png"
    alt="Diagram of the MMM loop drawn as a reinforcement learning (RL) cycle: market as environment, spend and revenue data, re-fit model as state, optimizer as policy, budget split as action, with a note that exploitation-only removes the variation the next re-fit needs"
  />
  <figcaption><strong>Figure 3.</strong> The MMM loop on a team's usual quarterly cadence, drawn with the RL labels of Table 1; our simulation turns the same loop weekly. The budget split is the action, and an action here does double duty: it earns this week's revenue and it determines what the next re-fit is able to teach.</figcaption>
</figure>

The label needs two limits attached. This is the bandit and sequential-experimental-design corner of RL, not deep RL with a learned value function. And the decision rules are textbook with one exception, the variant that scores candidate moves by how much the model's own plausible curves disagree about them, which is an application of Bayesian experimental design **[9][10]**.

## Paying a Little to Keep Learning: Aim Beats Amount

If steady budgets are the problem, the fix is to vary spend on purpose, and **where** you move the budget matters more than **how much**. The five rules sharing the skeleton move the same slice at the same rate, so the only thing separating them is aim.

Note where the two bandit rules sit. Both aim at *revenue*, taking moves that might turn out profitable, and only directed exploration aims at *learning*. That distinction is invisible in the standard bandit setting, where earning and learning point the same way, and it is decisive here, because aiming at revenue means preferring the least disruptive move available, which is also the least informative one. The logs show it before any result arrives: directed exploration took the larger **25%** slice on **97%** of its explore weeks, against **4%** for matched Thompson and none at all for optimistic UCB **[1]**.

The results follow the aim, and Table 2 ranks them. Across 20 re-runs, directed moves of the same size and frequency as random ones ended the year sharper in **18 of 20 runs**, by about **21%** at the median, and directed exploration sent **36%** of its moves into the channel the loop otherwise leaves dark, against random shifts' even-handed **14%**. Same slice, same count of moves. The only difference is the address.

<table>
  <caption><strong>Table 2.</strong> Final-week 94% interval width on the flagship channel's half-saturation point, median and inter-quartile range (IQR) across 20 re-runs. Lower is sharper. All eight policies, ordered blurriest to sharpest. Simulation outputs, not a benchmark ranking.</caption>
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
      <td>Greedy (<code>greedy</code>, pure optimization)</td>
      <td>79.3 [75.8, 87.2]</td>
    </tr>
    <tr>
      <td>Matched Thompson (<code>thompson matched</code>)</td>
      <td>77.4 [65.7, 83.7]</td>
    </tr>
    <tr>
      <td>Optimistic UCB (<code>ucb matched</code>)</td>
      <td>72.4 [67.2, 85.1]</td>
    </tr>
    <tr>
      <td>Random shifts (<code>eps-greedy 0.10</code>)</td>
      <td>68.4 [57.5, 75.9]</td>
    </tr>
    <tr>
      <td>Aggressive Thompson (<code>thompson aggressive</code>, uncapped)</td>
      <td>58.4 [54.5, 64.9]</td>
    </tr>
    <tr>
      <td>Annealed directed (<code>annealed directed</code>)</td>
      <td>57.2 [50.3, 72.6]</td>
    </tr>
    <tr>
      <td>Directed exploration (<code>directed 0.10</code>)</td>
      <td>54.6 [46.6, 58.7]</td>
    </tr>
    <tr>
      <td>Constant rotation (<code>spread</code>, measurement ceiling)</td>
      <td>48.9 [42.6, 55.5]</td>
    </tr>
  </tbody>
</table>

The two extra settings land where their aim predicts. Annealed directed rides the fixed directed line, ending a shade wider at the median and sharper in 9 of 20 runs but cheaper in 17, which is about what its lower average exploration rate would buy; a market that never changes gives a front-loaded schedule little to do, and its real test is the drifting one later. Aggressive Thompson gets close to the aimed explorers on learning, but by re-planning the whole budget every week rather than by aiming, so it pays for the sharpness in revenue and in plan churn.

Neither textbook bandit rescues greedy on learning, because optimism and Thompson both tilt spend toward the channels they *hope* are strong, close to what greedy already does. That is the case against importing bandit algorithms unmodified: they are optimal when the reward *is* what you want to learn about, and here it is a curve shape that revenue reveals only indirectly. The paper's Thompson sampling appendix works the puzzle through.

## What Does Exploration Cost in Dollars?

In this market, about a third of one revenue point a year. At the median across the 20 runs, greedy gave up **0.8%** of annual revenue against the oracle, the capped exploration policies between **0.9%** and **1.2%**, the uncapped aggressive Thompson variant about **1.4%**, and constant rotation about **17%** **[1]**. These are percentages of revenue in a simulated market, so read them as an order of magnitude for the trade rather than a quote: keeping the loop learning costs a fraction of a revenue point, not several. Read Figure 4's two axes together and directed exploration is the bargain: of every policy a team would run, it buys the most identification per point of revenue conceded.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626699/blog/mmm-loop-regret_tradeoff-651b34e4.png"
    alt="Scatter plot of revenue given up against remaining model uncertainty for eight budget policies across 20 simulation runs, with directed exploration furthest down-left among usable policies"
  />
  <figcaption><strong>Figure 4.</strong> Each policy's year in two numbers: revenue given up against remaining uncertainty, across 20 re-runs. Small dots are individual runs and diamonds are medians. Down-left is better on both counts. Note the horizontal axis is logarithmic, so constant rotation's 17% sits much closer to the pack than its cost warrants.</figcaption>
</figure>

Those percentages become easier to argue about with a revenue anchor attached, so take an illustrative advertiser with **$50 million** in annual revenue, remembering that the percentages are the simulation's and the dollars are only that arithmetic: just optimizing gives up about **$411k** a year and removes about **30%** of the saturation blur, while directed exploration gives up about **$584k** and removes about **52%**. So the trade is about **$178k a year** to halve the blur instead of cutting it by under a third, against the **$2.8 million** that blur leaves on the table. What it buys is a defensible number for the return on the next dollar in each channel. The paper's *What it costs in dollars* section has the full per-policy ledger.

## When Does Exploration Stop Being a Cost and Start Being Revenue?

The moment the model is wrong about a channel. Everything above lived in one regime, where the model's beliefs started roughly right and the market never moved, which is exactly where a revenue-maximizing budget is already near-optimal and exploration can only read as an insurance premium.

So we changed the market in one way. The channel the loop leaves dark is in truth the most efficient in the mix, and a perfectly informed budget sends it just over a quarter of total spend, but the model starts convinced it is weak and, because the team has barely funded it, deeply unsure. That is the ordinary situation of a channel a team underrates and therefore never tests: the connected-TV line nobody will defend in a planning meeting, the podcast buy cut three years ago on one bad quarter.

Figure 5 shows what each policy then spends there, and it inverts the calm-market picture. Greedy funds the channel at essentially zero all year, **never once** across 20 runs, and nothing corrects the mistake because greedy only gathers data on the channels it already funds. It is the rejected credit applicant who never gets a loan and so never proves the model wrong.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626700/blog/mmm-loop-gem_spend-f8f22044.png"
    alt="Weekly spend on the under-rated channel by policy, showing greedy flat at zero all year while exploring policies discover the channel and climb toward the oracle level"
  />
  <figcaption><strong>Figure 5.</strong> Weekly spend on the under-rated channel, median across 20 re-runs, all eight policies. The dashed line is the spend an informed budget would give it, just over a quarter of the total. Greedy never funds it and stays trapped at zero; the aimed explorers and aggressive Thompson find it within a few weeks and push past the informed level, matched Thompson climbs slowly, and random shifts stumbles onto it late.</figcaption>
</figure>

Greedy gave up about **34%** of achievable revenue at the median, pure uncorrected misallocation rather than a measurement cost. The four policies that aim a move at something and get there fast recover almost all of that gap, giving up between **3.4%** and **4.0%**: annealed directed, aggressive Thompson, optimistic UCB and directed exploration, in that order **[1]**. But the recovery is not automatic, and the two policies that lag say why. Matched Thompson probes on the same schedule as directed exploration yet still gave up **14.2%**, funding the channel in only 15 of 20 runs, because a slice aimed at revenue is slow to reach a channel the model has already written off. Random shifts is worse, finding the channel in only **10 of 20 runs** and so landing near greedy at about **33%** at the median. Moving budget is not enough and moving it at random is not enough. The move has to be aimed at what the model does not know.

Figure 6 puts that in money on the same $50 million advertiser. In the calm regime directed exploration *cost* about **$178k** a year over greedy. In this misjudged-channel regime it *earns* about **$14.9 million**. Annealed directed and aggressive Thompson earn about **$15.2M** each and optimistic UCB about **$15.0M**, so here the two revenue-aimed fast movers land alongside the learning-aimed ones rather than behind them: once a probe reaches the channel at all, what pays is reallocating onto it. The stragglers are the two that arrive late. Matched Thompson earns about **$9.9M**, and constant rotation about **$11.5M** by blundering onto the channel on its fixed schedule while forfeiting revenue everywhere else all year. Random shifts earns only about **$1.1 million**, because half the time it never finds the channel. These are 20-seed medians rather than one lucky draw: directed exploration and optimistic UCB beat greedy in 19 of 20 runs, annealed directed and aggressive Thompson in all 20, and matched Thompson in 17, while greedy funds the channel in none **[1]**. Same six channels, same loop, same small capped moves. Opposite sign on the bottom line.

<figure>
  <img
    src="https://res.cloudinary.com/dx3t8udaw/image/upload/v1786626701/blog/mmm-loop-dollars_bar-4a1f8ae1.png"
    alt="Bar chart of annual dollars earned over greedy by each exploring policy on a $50M revenue anchor, with the aimed explorers each recovering about $15 million"
  />
  <figcaption><strong>Figure 6.</strong> What each of the seven non-greedy policies earns over pure optimization when the model starts out wrong, on the $50M anchor, as 20-seed medians. The four that reach the channel quickly cluster near $15M; matched Thompson and constant rotation arrive late or expensively, and random shifts often never arrives.</figcaption>
</figure>

The *magnitude* of that flip is ours by construction, since we chose one large fully misjudged channel to make the mechanism unmissable. The *direction* is general: wherever the model is wrong about a channel a revenue-maximizing budget will not probe, the error persists because greedy never gathers the data that would fix it.

A moving market traps the loop the same way. We made the under-rated channel surge at a mid-year shock and changed nothing else: greedy gave up about **37%** of the moving oracle, captured the surge in **0 of 20 runs**, and worse than missing it, could not see anything had changed **[1]**. Here the fastest reallocators lead rather than the uncertainty-aimed one, since a sudden surge rewards pouring budget in the instant it is found, so aggressive Thompson and optimistic UCB each earned about **$14.8 million** over greedy against **$12.3M** for directed exploration **[1]**. Different regime, different best policy, which matters for any team whose channels drift as [marketing effectiveness changes over time](https://www.pymc-labs.com/blog-posts/modelling-changes-marketing-effectiveness-over-time).

A separate sweep maps where the win disappears, and one mechanism organizes the map, **endogenous blindness**: a policy only learns about what it funds. Exploration pays only where greedy is genuinely blind *and* the loop is live. Freeze the fit rather than re-estimating it and no policy wins, because none can learn, which is a practical warning for teams who re-fit annually. And with twelve channels rather than six, only optimistic UCB captures the weak tail, because a move aimed at raw uncertainty spreads too thin to land on the channel that matters. The right rule is regime-matched rather than maximal; the paper's boundary-condition sweep gives the full grid **[1]**.

## How Do You Set the Two Dials?

Exploration has two dials, how far to move and how often, and both can be set from your own fitted model rather than from ours: for each candidate slice size, score the best available move by posterior disagreement, price that same move at the posterior mean, and read off where the learning curve flattens while the cost curve is still bending upward. No answer key required. On our posterior after one quarter, a **10%** slice bought about a sixth of the information available at any size for **1.3%** of that week's revenue, a **25%** slice about three quarters of it for **14%** **[1]**.

Two free monitors keep the dials honest: if your saturation intervals have stopped shrinking quarter on quarter the loop has gone blind, and if the recommended split keeps moving materially at every re-fit you are already getting variation for nothing. Cap the slice per channel, hold total spend constant, and the downside is bounded. Table 3 matches a policy to a situation.

<table>
  <caption><strong>Table 3.</strong> A starting guide to matching a budget exploration policy to your actual risk. The paper's <em>Which policy, when</em> section has the longer version.</caption>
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
      <td>Need to defend the efficiency numbers, or suspect the model is wrong about an under-funded channel</td>
      <td>Directed or annealed directed</td>
      <td>Most identification per point of revenue given up, and it aims the probe at what the model is least sure about, so it finds a mispriced channel fastest</td>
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
  </tbody>
</table>

## Why Uncertainty Is the Deliverable

Every warning sign here lives in the model's uncertainty rather than in its best guess. A model reporting each curve as a single number would have looked equally confident all year while quietly staying wrong, and directed exploration would have had nothing to aim at. That is why we work with [Bayesian models](https://www.pymc-labs.com/blog-posts/pymc-marketing-a-bayesian-approach-to-marketing-data-science) that carry their uncertainty, and treat [optimization under uncertainty](https://www.pymc-labs.com/blog-posts/probabilistic-forecasting-optimization-under-uncertainty) as a different exercise from optimization on a point estimate. The exploration log is a second deliverable, with one condition attached. A move made at random with its probability written down is a tiny controlled experiment, and a log full of them supports [causal](https://www.pymc-labs.com/blog-posts/causal-inference-in-pymc) questions a greedy history never can **[7][8]**. Directed exploration does not by itself produce such a log, because its pick is determined by the posterior rather than drawn at random, and a deterministic choice cannot be re-weighted into an answer about a rule you did not run. So if that reuse matters to you, keep a genuinely random slice running alongside the aimed one. In the paper we recover the value of an unrun budget rule from the random explorer's log alone, to within a fraction of a percent. Two limitations beyond the simulation caveat: our markets are static outside the shock case, and the full gap between policies takes a year of weekly re-fits to appear, which is the measurement window rather than the payback period.

## Keep the Loop Learning

An MMM in a loop is a learning system whether or not anyone designed it as one, and the policy it usually runs, spend the recommendation, is the one policy that guarantees it stops learning. The fix is not a better optimizer. It is accepting that the budget is also an experiment, and spending a small slice accordingly: about one week in ten, aimed at what the model is least sure about, total spend unchanged. In a calm market that is insurance. Where the model is wrong, or the market moves, it is how the loop finds revenue pure optimization never sees, and you do not get to know in advance which regime you are in.

So run the free check: pull the last four quarters of your saturation intervals and see whether they are still narrowing. If they have flattened, the loop has gone blind. The full study, including the boundary-condition sweep and the off-policy evaluation (OPE) appendix, is in the paper **[1]**.

> **PyMC Labs:** We develop PyMC-Marketing and work with marketing teams on exactly this kind of measurement design, from [budget optimization](https://www.pymc-labs.com/blog-posts/reducing-customer-acquisition-costs-how-we-helped-optimizing-hellofreshs-marketing-budget) to exploration policy and lift test calibration. [Get in touch](https://www.pymc-labs.com/contact) if you want to know whether your own loop is still learning.

## Sources

1. Orduz, J. and De Rosa, R., "Earning and Learning in Media Mix Models," PyMC Labs, 2026. https://arxiv.org/abs/PLACEHOLDER *(swap in the real arXiv ID once live)*
2. PyMC-Marketing documentation. https://www.pymc-marketing.io/
3. Thompson, W. R., "On the Likelihood that One Unknown Probability Exceeds Another," Biometrika, 1933.
4. Russo, D. et al., "A Tutorial on Thompson Sampling," 2018. https://arxiv.org/abs/1707.02038
5. Lai, T. L. and Robbins, H., "Asymptotically Efficient Adaptive Allocation Rules," 1985.
6. Auer, P., Cesa-Bianchi, N., and Fischer, P., "Finite-time Analysis of the Multiarmed Bandit Problem," 2002.
7. Dudík, M., Langford, J., and Li, L., "Doubly Robust Policy Evaluation and Learning," 2011. https://arxiv.org/abs/1103.4601
8. Bottou, L. et al., "Counterfactual Reasoning and Learning Systems," [JMLR](https://jmlr.org/papers/v14/bottou13a.html), 2013.
9. Lindley, D. V., "On a Measure of the Information Provided by an Experiment," 1956.
10. Chaloner, K. and Verdinelli, I., "Bayesian Experimental Design: A Review," 1995.
11. Sutton, R. S. and Barto, A. G., *Reinforcement Learning: An Introduction*, 2nd ed., 2018. http://incompleteideas.net/book/the-book.html
12. Jin, Y., Wang, Y., Sun, Y., Chan, D., and Koehler, J., "[Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects](https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/)," Google Research, 2017.
13. Chan, D. and Perry, M., "[Challenges and Opportunities in Media Mix Modeling](https://research.google/pubs/challenges-and-opportunities-in-media-mix-modeling/)," Google Research, 2017.

## SEO Metadata

- **Title tag:** Earning and Learning in Media Mix Models: What Budget Optimization Costs Your Model
- **Meta description:** The budget that earns most this week teaches your media mix model least. See why MMM budget optimization stops the loop learning, and what a small exploration budget buys.
- **Primary keyword:** media mix model budget optimization
- **Secondary keywords:** reinforcement learning media mix model, exploration exploitation marketing budget, MMM saturation curves, Bayesian MMM uncertainty, adaptive budget experiments, MMM learning loop, what is a media mix model, media mix model components
- **Suggested slug:** /earning-and-learning-in-media-mix-models
- **Estimated read time:** 24 min read
