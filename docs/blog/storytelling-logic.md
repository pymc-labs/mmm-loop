# Storytelling logic for the short blog version

Working note for the blog adaptation of *Earning and Learning in Media Mix Models*. This
records the narrative spine, what each beat has to accomplish, which idea or number carries
it, and what gets cut. The long version keeps every caveat; the blog keeps the argument.

## The one-sentence thesis

The budget split that earns the most this week is the one that teaches the model the least, so
an MMM in a loop quietly stops improving unless a small slice of spend is deliberately aimed
against the recommendation.

The post keeps the paper's own title, subtitle and running order. Its additions are
clarifications and worked examples layered into that arc, not a new spine.

## What the post claims as new, and what it does not

Stated explicitly in the post rather than left to inference, but placed where the paper's own
logic reaches it: inside the section that names the loop as a sequential decision problem,
after the trap has been demonstrated. Leading with it displaced the paper's opening beat.

**Claimed as the contribution.** The framing (the MMM re-fit loop is a sequential decision
problem, so the budget is an experimental design and not only a spending plan); the
instrument (a simulated market with known true saturation curves, which is what makes
learning measurable at all); and the map (where deliberate exploration pays, where it does
not, and which flavor suits which environment).

**Explicitly not claimed.** A new algorithm: the decision rules are textbook apart from a
standard Bayesian-experimental-design variant. And a benchmark win: there is no
public-dataset comparison, and the post says why one would be meaningless here, since real
MMM data never reveals the true curve, so you cannot distinguish a model that got sharper
from one that got more confidently wrong.

That second point does more work than it looks. It converts the absence of a benchmark from a
weakness a reviewer might raise into the reason the simulation exists. Every number in the
post is then labelled as a simulation output illustrating a mechanism.

## How numbers are allowed to be used

A standing rule for this post, since without a public benchmark to beat, a confidently stated
number is the fastest way to lose a reader who knows the field. Three constraints follow.

The opening summary carries **no numbers at all**. It is the one place a skimmer takes a claim
purely on trust, and a dollar figure read out of context there would be read as a measured
result. So the summary states the three ideas conceptually and ends by scoping every number
that follows.

**No result appears before the experiment that produced it has been described.** That is why
the simulation design now sits ahead of the first finding rather than being folded into it: a
reader meets the answer key, the weekly re-fit loop and the 20 seeds before the first
percentage.

**A number's scope is stated next to the number, not once in a caveat paragraph.** Percentages
are the simulation's; dollar figures are those percentages multiplied by a stated $50M anchor
and are labelled as arithmetic on an illustrative advertiser. Where a timing or a magnitude is
a property of the market we built rather than of the mechanism, the post says so on the spot:
the two-month flatline is this market's timing, and the size of the sign flip is ours by
construction while its direction is general.

## Why that thesis is a good story

It is counter-intuitive (optimizing harder makes the model worse). The villain is a tool
nobody suspects, doing exactly its job. The remedy is cheap and concrete. And the RL framing
gives the reader a vocabulary that makes the failure feel inevitable in hindsight rather than
surprising, which is what makes an argument stick.

The paper's real structural asset is the **sign flip**. The first half prices exploration as a
cost. The second half runs the same machinery in a market the model is wrong about and the
same spend turns into millions recovered. A blog that gives away the sign flip too early has
no second act; a blog that never reaches it reads as an argument for paying to be less
profitable. So the flip is the hinge, and it lands at roughly the 60% mark.

## The spine, beat by beat

| Beat | Job it does | What carries it | In the paper |
|:--|:--|:--|:--|
| 1. Media mix models in one page | Make the whole post readable to a non-specialist before any claim is made: the four components, what a curve is, what an optimizer does, why an estimate is a range, and what the loop is | Baseline, adstock, saturation, controls; overlapping platform dashboards vs one revenue number; brand search as the curve anchor | Blog addition (paper assumes it) |
| 2. The argument in brief | Give the skimmer the whole argument conceptually, with no numbers to take on trust, and state the scope of every number that follows | Three ideas: earning and learning oppose each other, aim beats amount, the contribution is a framing plus an instrument | Opening |
| 3. Saturation curves: why one operating point is not enough | Make the mechanism physical: one point cannot trace a curve | The car at 60 mph; the probe schematic | What your MMM is really estimating |
| 4. How we studied this: a controlled simulation | Establish that everything following is a controlled experiment, say why the market has to be synthetic and what that costs, describe the loop and the 20 seeds, and motivate the eight rules by what each family is there to test | Known true curves as the answer key; re-fit weekly for a simulated year, 20 seeds; four families of rule; the shared skeleton that isolates aim from amount | Simulation design + policy roster, merged and moved ahead of the first finding |
| 5. Two years of history, still blurry | Give the first finding, and refuse the general claim that MMMs need more than two years | 94.5% captured, 5.5% = $2.8M/yr; then what the width actually depends on | Same section |
| 6. The trap | Name the failure: uncertainty flatlines under greedy | ~35% less uncertainty from rotating spend | The trap |
| 7. The same trap under other names | Prove the mechanism is not an MMM curiosity | Reject inference (in full), recommenders and dose finding (one clause each) | Blog addition |
| 8. Earning and learning: naming the problem | Give the reader the vocabulary, then scope the claim | Cycle diagram, concept table, the restaurant, what is and is not new | Blog addition (paper's framing, made explicit) |
| 9. Aim beats amount | The sharpest single finding, and what separates us from off-the-shelf bandits | directed sharper than random in 18/20 runs | Paying a little to keep learning |
| 10. What it costs | Answer the CMO question honestly, in dollars | $178k/yr premium on $50M; blur 52% vs 30% | What it costs in dollars |
| 11. **The sign flip** | Reverse the ledger: wrong model, then moving market | $14.9M/yr over greedy; greedy funds it 0/20 | A harder regime |
| 12. Where the line falls | Earn credibility by naming when exploration loses | frozen-fit: nobody wins; 12-channel: only UCB. One paragraph inside beat 11, no longer its own section | Boundary-condition sweep |
| 13. Two dials and two free monitors | Convert the argument into something to do Monday | 10% slice = 1/6 of the information; 25% = 3/4 | Two dials |
| 14. Which policy when | Let the reader self-select by environment | the guide table | Which policy, when |

Three beats are blog additions. Beat 1 is a soft refresher the paper does not need: it names the
four components, says what a saturation curve and a budget optimizer are, ends on the reason a
saturation estimate is a range rather than a number, which is the quantity every later beat moves,
and closes by naming the loop the post is about. It sits ahead of the summary rather
than after it, because the summary already assumes the optimizer, the curve and the
uncertainty width, so a non-specialist meeting them cold has nothing to hang them on. It is
explicitly skippable for readers who build these models, and the deeper saturation material stays
in beat 3 rather than being pulled forward. Beats 7 and 8 are placed after the trap rather than
before it.
Beat 7 shows the failure is structural by pointing at fields where it is documented. Beat 8
supplies the vocabulary and sets the terms of the claim, so a reader reaches the results already
knowing the budget is an experimental design and that none of the numbers is a benchmark score.
The one ordering deviation from the paper is the two dials, which the paper places before the
harder regime and the post places after it, so practical guidance lands last.

## Concept coverage

Every borrowed term is defined on first use and anchored to something the reader has actually
done or seen. This is deliberate: the post is aimed one notch broader than the paper, and the
RL vocabulary is the main barrier to entry.

Acronyms follow one rule: expand once on first use with the short form in parentheses, then use
the short form throughout to keep the prose tight. That covers MMM, RL, UCB, eps-greedy, IQR and
OPE. Nothing is introduced by acronym alone.

Policy names follow a second rule, and it is a hard one because the reader has to match prose to
chart legends: each policy has exactly one name in the post, and the roster gives that name
together with the short label the figures use, so a legend entry can be traced back to the
paragraph that introduced it. Any future edit must keep both columns in step.

| Name in the post | Label in the figures and tables |
|:--|:--|
| greedy | `greedy` |
| constant rotation | `spread` |
| random shifts | `eps-greedy 0.10` |
| directed exploration | `directed 0.10` |
| annealed directed | `annealed directed` |
| matched Thompson | `thompson matched` |
| aggressive Thompson | `thompson aggressive` |
| optimistic UCB | `ucb matched` |

Only one pair diverges, constant rotation against `spread`, so the post flags that one explicitly
in the roster and again in the caption of the first chart that draws it. *The aimed explorers* is
defined once, in the roster, as directed exploration and annealed directed.

| Concept | Real-world anchor used |
|:--|:--|
| What an MMM decomposes | Baseline as the sales you would have made anyway; adstock as a TV flight still selling a fortnight later |
| Why an MMM rather than platform reporting | Platform-reported conversions overlap and sum to more than the company sold |
| Why the estimate is a range | Nobody randomised the spend, and channels are planned together, so several curve sets fit one history |
| Exploration vs exploitation | Ordering at a restaurant you visit weekly |
| Environment, action, reward, state, policy | The concept table, each row with an everyday column |
| Saturation curve | Brand search bidding, where the flat part is the finding |
| One operating point cannot identify a curve | Only ever having driven the car at 60 mph |
| Endogenous blindness | Reject inference in credit scoring; recommender feedback loops |
| Why variety beats volume of data | Clinical dose finding; drilling only where oil was already found |
| Regret and the oracle | Judging a fund against the best hindsight portfolio |
| Thompson sampling | Traffic routing in web experiments, and its 1933 origin |
| UCB / optimism | Benefit of the doubt to the least-known option |
| Directed (information-aimed) exploration | The diagnostician ordering the most decisive test |
| Delayed reward and credit assignment | A brand campaign showing up in sales a month later |
| Off-policy evaluation | Why platforms hold back a control group |

## Editorial decisions

**Kept.** The mechanism, the aimed-versus-unaimed result, the dollar translation on the $50M
anchor, both harder environments, the two necessary conditions for exploration to pay, the
two monitors, and the policy guide.

**Compressed.** All eight policies are named and defined, each introduced with its
real-world reference rather than its formula, and all eight appear in Table 2 and in the
per-policy charts. The harder-regime dollar figures stay per policy
as the paper reports them, since those numbers are one of the paper's insights, but the prose
around them says the top four are a near-tie rather than ranking them.

**Cut, and pointed at the paper instead.** The Thompson-versus-UCB puzzle in full, the
off-policy evaluation appendix, the reproducibility conventions, the paired-seed and
common-random-numbers machinery, the exact grid-posterior appendix, and the
boundary-condition sweep's per-configuration tables.

**The honest caveats stay in.** The gem gap's *magnitude* is a construction of ours and only
its direction generalizes; most simulated markets are static; the full policy separation takes
a year of weekly re-fits. Added to these is the scope limit on the whole exercise, that every
number is a simulation output and nothing is a benchmark result.

## Tone and register

Technical practitioner, aimed one notch broader: a marketing analytics lead or a data science
manager who owns an MMM and has to defend its numbers in a planning meeting. Concepts get
explained; nothing gets dumbed down. The reader should finish with a vocabulary, two checks
they can run on their own live model this quarter, and no impression that we claimed a
benchmark win.

## Framing choices worth flagging for review

1. **The title and running order are the paper's.** The H1 is the paper's title and the deck
   is its subtitle, which costs SEO: neither carries the primary keyword. The keyword sits in
   the title tag, the meta description and the section headings instead.
2. **"Reinforcement learning" is scoped, not claimed loosely.** The post says plainly that
   this is the bandit and sequential-experimental-design corner of RL, not deep RL with a
   learned value function. Overclaiming here is the fastest way to lose a technical reader,
   and the honest version is still the novelty.
3. **"Greedy" is not the enemy.** The post says twice that in a calm, well-understood market
   greedy is nearly free. The failure is that greedy cannot tell you when you have left that
   market.
4. **Exploration is priced as insurance, not as growth,** right up to the sign flip. That
   ordering is what makes the flip land.
5. **The answer is deliberately not a single ROI number.** "It depends on the environment" is
   the finding, and the post repeats it at each regime change rather than smoothing it into an
   average.
6. **The Bayesian point is made through the mechanism.** Directed exploration needs a
   posterior to aim at, so a point-estimate model could not run this policy at all.
7. **The arXiv link is a placeholder.** Marked so it can be swapped once the preprint has an
   ID.

## Figure and table references

Every figure and table is numbered and called out by number in the prose *before* it appears, in
the section that discusses it: Figure 1 in the saturation section, Figure 2 in the trap, Table 1
then Figure 3 when the problem is named, Table 2 with the aim-beats-amount ranking, Figure 4 with
the cost, Figures 5 and 6 in the sign flip, Table 3 with the policy guide. The captions carry
their own "Figure 3." prefix because the CMS does not number floats; the review renderer strips
that prefix and lets LaTeX number them, so the printed numbers still match the prose.

## Nothing is shown before it is defined

A float may not display a name, an algorithm or a quantity the reader has not met yet. Two
consequences shape the post:

1. **Table 1 comes before Figure 3, not after.** The diagram is labelled with the RL vocabulary,
   so the table that translates that vocabulary has to be read first.
2. **The full eight-policy roster comes before the trap section, not after it.** Every chart in
   the post draws all eight policies, so the roster is a section of its own, *Eight ways to set
   next week's budget*, placed between the two-years-of-data beat and the trap. This is one
   deliberate deviation from the paper, which demonstrates the trap before naming the fix: the
   define-before-showing rule wins, because the paper's eight-line `policy_comparison` figure is
   the trap's evidence and it carries all eight names in its legend. The trap section keeps its
   force anyway, since the roster describes the rules without reporting a single result.

Terms defined at or before first use, in order: MMM, baseline, carryover/adstock, controls and
seasonality, saturation, saturation curve, budget optimizer, half-saturation point, posterior,
the loop, oracle, regret, greedy, constant rotation, flagship channel, RL, action, policy,
exploration vs exploitation, eps-greedy, directed exploration, Thompson sampling, UCB, annealed
directed, aggressive Thompson, matched, IQR, endogenous blindness, OPE. Acronyms are expanded once
and used short thereafter.

## No meta-commentary

No sentence's subject is the post itself, its structure, or a drafting choice. Two things are
exempt, because they orient a reader rather than talk about the writing: figure and table
references ("Figure 2 tracks all eight rules"), and the scoping of where a number came from
("everything quantitative below comes from that simulated market").

Everything else states the substance instead. Not "three findings carry this post" but the
findings; not "and it is what the rest of this post moves" but what a budget policy does to that
width; not "be honest about what generalizes" but which part generalizes; not "the sign flip is the
whole point" but the flip, with the reader left to judge its weight. A sentence defending a section
against a rejected earlier draft is the worst case of this, since it is an argument with the author
rather than with the reader.

The one navigational aid kept is the primer's *if you build these for a living, skip to the next
section*, which saves a practitioner a page.

## Length

Roughly 4,370 words including table text, or 4,030 of running prose, plus six figures and three
tables. That is after three trims, from about 6,950, then 4,590, then this pass. All six figures
and all three tables survive, and every beat survives, but the trims did cost content rather than
only redundancy: the boundary-condition section became a paragraph, the "problem in one sentence"
paragraph went, Table 1 lost two rows (state and regret, both defined in prose), Table 3 merges two situations, and the
cross-domain examples are one paragraph rather than four sentences.

The FAQ block is gone as of this pass, both entries. That is an SEO loss rather than an argument
loss, since the first entry's point survives in Table 3's opening row and in the closing section,
and the second entry's causal-log point moved into *Why Uncertainty Is the Deliverable*. It was
cut for length: the definitions this pass added, which are the point of the pass, cost more space
than the trims recovered. Restoring the FAQ costs about half a printed page.

Depth a reader might want instead is pointed at the paper by name of section: *What the simulated
loop is allowed to know*, *What it costs in dollars*, the boundary-condition sweep, *Which policy,
when*, the Thompson sampling appendix and the exploration-log appendix.

The print PDF is 8 pages. It is figure-bound rather than word-bound, so word cuts move it slowly:
the six figures and three tables occupy roughly a quarter of the printed pages. Two render fixes
did as much as the prose cuts. The SEO metadata block had never actually been stripped from the
PDF, costing nearly a page, and floats were pinned with `[H]`, which leaves a band of white space
whenever a float does not fit the remaining page. Floats now settle at the top or bottom of the
same spread. Below about 3,500 words the next cut is a figure or an insight.
