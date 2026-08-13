# Storytelling logic for the short blog version

Working note for the blog adaptation of *Earning and Learning in Media Mix Models*. This
records the narrative spine, what each beat has to accomplish, which number carries it, and
what gets cut. The long version keeps every caveat; the blog keeps the argument.

## The one-sentence thesis

The budget split that earns the most this week is also the one that teaches the model the
least, so a media mix model used in a loop quietly stops improving unless you deliberately
spend a small slice against the recommendation.

## Why that thesis is a good story

It has the three properties a blog argument needs. It is counter-intuitive (optimizing
harder makes the model worse). It has a villain that nobody suspects (the optimizer, doing
exactly its job). And it has a cheap, concrete remedy with a price tag a CMO can sign off
(about a third of one revenue point a year).

The paper's real structural asset is the **sign flip**. The first half prices exploration as
a cost. The second half runs the same machinery in a market the model is wrong about and the
same spend turns into millions recovered. A blog that gives away the sign flip too early has
no second act; a blog that never reaches it reads as an argument for paying to be less
profitable. So the flip is the hinge, and it lands at roughly the 60% mark.

## The spine, beat by beat

| Beat | Job it does | Load-bearing number |
|:--|:--|:--|
| 1. The loop looks self-improving | Establish the shared setup, then put a crack in it | — |
| 2. What an MMM actually estimates | Make the mechanism physical: curves, one operating point | 5x uncertainty spread across channels |
| 3. Two years of clean data, still blurry | Prove the problem exists before any loop runs | 94.5% captured, 5.5% = $2.8M/yr |
| 4. The trap | Name the failure: uncertainty flatlines under greedy | ~35% less uncertainty from rotating spend |
| 5. Aim beats amount | The paper's sharpest single finding | directed sharper than random in 18/20 runs, ~21% |
| 6. What it costs | Answer the CMO question honestly, in dollars | $178k/yr premium on $50M; blur 52% vs 30% |
| 7. **The sign flip** | Reverse the ledger: wrong model, then moving market | $14.9M/yr over greedy; greedy funds the gem 0/20 |
| 8. Where the line falls | Earn credibility by naming when exploration loses | fit-once rows: nobody wins; 12-channel: only UCB |
| 9. Two dials and two free monitors | Convert the argument into something to do Monday | 10% slice = 1/6 of the information; 25% = 3/4 |
| 10. Which policy when | Let the reader self-select | the guide table |

## Editorial decisions

**Kept.** The mechanism (a curve cannot be traced from one point), the aimed-versus-unaimed
result, the dollar translation on the $50M anchor, both harder regimes, the two necessary
conditions for exploration to pay, the two monitors, and the policy guide. These are the
beats a reader can act on.

**Compressed.** The eight policies become four named characters plus a measurement ceiling.
Greedy, random shifts, directed, and the two textbook bandits (Thompson, UCB) carry the
argument; the annealed variant and aggressive Thompson appear only where they change a
conclusion. The final-week uncertainty table survives because the ordering *is* the finding.

**Cut, and pointed at the paper instead.** The Thompson-versus-UCB puzzle in full, the
off-policy evaluation appendix, the reproducibility conventions, the paired-seed and
common-random-numbers machinery, the exact grid-posterior appendix, and the boundary-condition
sweep's per-configuration tables. Each cut gets one sentence in the blog and a link.

**The honest caveats stay in.** Three of them, and they are not buried: the gem gap's
*magnitude* is a construction of ours (only its direction generalizes), most of the simulated
markets are static, and the full policy separation takes a year of weekly re-fits to develop.
Dropping these would make the post less persuasive to exactly the reader we want, and the
paper's own credibility rests on naming them.

## Tone and register

Technical practitioner, aimed one notch broader: a marketing analytics lead or a data science
manager who owns an MMM and has to defend its numbers in a planning meeting. Every claim
carries a number. No hedging stacks, no "it's worth noting". The reader should finish with two
checks they can run on their own live model this quarter.

## Framing choices worth flagging for review

1. **"Greedy" is not the enemy.** The post says twice that in a calm, well-understood market
   greedy is nearly free. The failure is that greedy cannot tell you when you have left that
   market. This framing keeps the post from reading as an attack on optimization.
2. **Exploration is priced as insurance, not as growth,** right up to the sign flip. That
   ordering is what makes the flip land.
3. **The Bayesian point is made through the mechanism, not asserted.** Every warning sign in
   the study lives in the model's uncertainty, not in its best guess, which is why a point
   estimate would have looked equally confident all year while staying wrong.
4. **The arXiv link is a placeholder.** Every instance is marked so it can be swapped once
   the preprint has an ID.

## Length

Roughly 4,200 words plus five figures and two tables. The paper is around 13,100 words, so
the blog is under a third of it and forwards the rest.

Page count depends entirely on the medium and is not a useful target here. The same file is
about seven CMS screens, and ten pages when converted to a print PDF, because five
full-width figures and two tables consume vertical space that a web page absorbs
differently. Judge the length by word count.
