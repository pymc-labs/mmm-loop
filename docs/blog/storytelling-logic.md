# Storytelling logic for the short blog version

Working note for the blog adaptation of *Earning and Learning in Media Mix Models*. This
records the narrative spine, what each beat has to accomplish, which idea or number carries
it, and what gets cut. The long version keeps every caveat; the blog keeps the argument.

## The one-sentence thesis

A media mix model used in a loop is a reinforcement learning problem, and the policy almost
every team runs, spend whatever the optimizer recommends, is the one policy that guarantees
the loop stops learning.

## What the post claims as new, and what it does not

This is the framing decision that governs everything else, so it is stated explicitly in the
post itself, in its own early section, rather than left for the reader to infer.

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

| Beat | Job it does | What carries it |
|:--|:--|:--|
| 1. The loop looks self-improving | Establish the shared setup, then put a crack in it | The re-fit loop every reader already runs |
| 2. What is new here, and what is not | Set the terms of the claim before any result | Why no public benchmark can measure learning |
| 3. The loop is an RL problem | Give the reader the vocabulary that makes the failure legible | The concept table, the cycle diagram, the restaurant |
| 4. The same trap under other names | Prove the mechanism is not an MMM curiosity | Reject inference, recommenders, dose finding, drilling |
| 5. What an MMM actually estimates | Make the mechanism physical: curves, one operating point | Brand search saturation; the car at 60 mph |
| 6. Two years of clean data, still blurry | Prove the problem exists before any loop runs | 94.5% captured, 5.5% = $2.8M/yr |
| 7. The trap | Name the failure: uncertainty flatlines under greedy | ~35% less uncertainty from rotating spend |
| 8. Aim beats amount | The sharpest single finding, and what separates us from off-the-shelf bandits | directed sharper than random in 18/20 runs |
| 9. What it costs | Answer the CMO question honestly, in dollars | $178k/yr premium on $50M; blur 52% vs 30% |
| 10. **The sign flip** | Reverse the ledger: wrong model, then moving market | ~$15M/yr over greedy; greedy funds it 0/20 |
| 11. Where the line falls | Earn credibility by naming when exploration loses | frozen-fit: nobody wins; 12-channel: only UCB |
| 12. Two dials and two free monitors | Convert the argument into something to do Monday | 10% slice = 1/6 of the information; 25% = 3/4 |
| 13. Which policy when | Let the reader self-select by environment | the guide table |

Beats 2, 3 and 4 are the ones that carry the novelty, and they come before any result. A
reader who has not accepted that the budget is an experimental design will read every number
that follows as a benchmark claim.

## Concept coverage

Every borrowed term is defined on first use and anchored to something the reader has actually
done or seen. This is deliberate: the post is aimed one notch broader than the paper, and the
RL vocabulary is the main barrier to entry.

| Concept | Real-world anchor used |
|:--|:--|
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

**Compressed.** The eight policies become six named characters, each introduced with its
real-world reference rather than its formula. Per-policy dollar tables in the harder regimes
collapse to "on the order of $15 million", since the ranking there is a near-tie and the
precise ordering is a paper-level detail.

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

1. **"Reinforcement learning" is scoped, not claimed loosely.** The post says plainly that
   this is the bandit and sequential-experimental-design corner of RL, not deep RL with a
   learned value function. Overclaiming here is the fastest way to lose a technical reader,
   and the honest version is still the novelty.
2. **"Greedy" is not the enemy.** The post says twice that in a calm, well-understood market
   greedy is nearly free. The failure is that greedy cannot tell you when you have left that
   market.
3. **Exploration is priced as insurance, not as growth,** right up to the sign flip. That
   ordering is what makes the flip land.
4. **The answer is deliberately not a single ROI number.** "It depends on the environment" is
   the finding, and the post repeats it at each regime change rather than smoothing it into an
   average.
5. **The Bayesian point is made through the mechanism.** Directed exploration needs a
   posterior to aim at, so a point-estimate model could not run this policy at all.
6. **The arXiv link is a placeholder.** Marked so it can be swapped once the preprint has an
   ID.

## Length

Roughly 5,500 words plus six figures and three tables, up from about 3,600 in the first draft.
The whole increase is the novelty section, the RL correspondence, the cross-domain examples,
and per-concept definitions. It was paid for partly by thinning the numeric density in the
cost and results sections, which is the trade the new framing asks for: fewer numbers
presented as results, more concepts explained.

Page count depends on the medium and is not a useful target. Judge the length by word count;
the print PDF runs longer than the CMS page because six full-width figures and three tables
consume vertical space a web page absorbs differently.
