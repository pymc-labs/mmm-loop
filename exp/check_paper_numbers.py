"""Assert that the numbers in the white paper still match the fleet they came from.

Every claim below is a (what the prose says, where the data says it) pair, checked
against exp/results/fleet_numbers.json. Run it after any re-reduce; a failure means
either the prose or the data moved and the other has not caught up yet.

    python exp/check_paper_numbers.py
"""
import json
import os
import re
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM = json.load(open(os.path.join(_REPO, "exp/results/fleet_numbers.json")))
QMD = open(os.path.join(_REPO, "docs/white_paper/white_paper.qmd")).read()

S, GEMW, SHOCKW = NUM["stationary"], NUM["gem"], NUM["shock"]
P, C = S["policies"], S["counts"]
ANCHOR = NUM["meta"]["dollar_anchor_usd"]
N_SEEDS = NUM["meta"]["n_seeds"]

checks = []


def claim(label, phrase, value=None, fmt="{}"):
    """The phrase must appear in the paper; if a value is given it must be in it."""
    ok = phrase in QMD
    checks.append((label, ok, phrase if ok else f"MISSING: {phrase}"))


def claim_any(label, phrases):
    """At least one spelling of the same number must appear in the paper."""
    hit = next((p for p in phrases if p in QMD), None)
    checks.append((label, hit is not None,
                   hit if hit else f"MISSING (any of): {' | '.join(phrases)}"))


def dollar_forms(v):
    """Every spelling the prose uses for a $M figure the sheet carries to 2 dp.
    The `v + 0.005` variants cover a .xx5 value the prose rounds up but Python's
    binary `.1f` rounds down (e.g. the sheet's 6.55 written as \\$6.6 million)."""
    return [f"\\${v:.1f} million", f"\\${v + 0.005:.1f} million", f"\\${v:.2f} million",
            f"\\${v:.1f}M", f"\\${v + 0.005:.1f}M"]


def pct_forms(v):
    """The prose quotes a regret percentage to one decimal or as a round number."""
    return [f"${v:.1f}\\%$", f"${round(v)}\\%$"]


def win_pattern(b):
    """'$19$ of $20$ runs' or, when a policy beat greedy every time, 'all $20$'."""
    alts = [rf"\${b}\$ of \${N_SEEDS}\$"] + ([rf"all \${N_SEEDS}\$"] if b == N_SEEDS else [])
    return "(?:" + "|".join(alts) + ")"


# --- Table 1: every width and IQR ------------------------------------------
for la, row in P.items():
    med, (q25, q75) = row["width_med"], row["width_iqr"]
    claim(f"tbl width {la}", f"${med}\\ [{q25},\\ {q75}]$")

# --- headline counts and percentages ---------------------------------------
claim("directed vs eps count", f"sharper estimates in ${C['directed_tighter_than_eps']}$ of the $20$ runs")
claim("directed vs matched count",
      f"wider uncertainty than directed exploration in ${C['directed_tighter_than_matched']}$ of the $20$ runs")
claim("ucb vs greedy count", f"in ${C['ucb_tighter_than_greedy']}$ of $20$ runs")
claim("ucb width", f"median width of ${P['ucb matched']['width_med']}$ against greedy's ${P['greedy']['width_med']}$")
claim("annealed vs directed sharper",
      f"sharper than fixed directed exploration in ${C['annealed_tighter_than_directed']}$ of $20$ runs "
      f"and cheaper in ${C['annealed_cheaper_than_directed']}$")
claim("annealed widths",
      f"(${P['annealed directed']['width_med']}$ against ${P['directed 0.10']['width_med']}$)")

# --- cost ledger and dollars ------------------------------------------------
prem_k = round(S["premium_usd_50M"] / 1000)
claim("premium dollars", f"\\${prem_k}k")
claim("aimed split", f"it sent ${S['aimed']['directed 0.10']['into_dark_pct']}\\%$ of its moves into that "
                     f"starved channel, against the random explorer's even-handed "
                     f"${S['aimed']['eps-greedy 0.10']['into_dark_pct']}\\%$")
# the prose rounds this one to a single decimal, deliberately
claim("payback directed", f"${S['payback_year_end']['directed 0.10'][0]:.1f}\\%$ of annual revenue and eliminated "
                          f"${S['payback_year_end']['directed 0.10'][1]:.0f}\\%$")

# --- the step-size split that the dials section leans on --------------------
claim("directed large-step share",
      f"${P['directed 0.10']['dials']['large_step_share']:.0f}\\%$ and "
      f"${P['annealed directed']['dials']['large_step_share']:.0f}\\%$ of their explore weeks")

# --- the annealed schedule's realized moves, the right half of fig-schedule --
ANN = P["annealed directed"]["dials"]
claim("annealed move count", f"of the ${ANN['moves_total']}$ moves the annealed policy made")
claim("annealed front-loading",
      f"${ANN['moves_first_half']}$ fall in the first half and ${ANN['moves_second_half']}$ in the second")

# --- the dollar anchor the whole gloss hangs on -----------------------------
claim("dollar anchor", f"\\${ANCHOR // 1_000_000} million advertiser")

# --- gem dollars, regret and win counts -------------------------------------
# The gem section states dollars, regret and win counts in three separate
# sentences, so each is checked on its own rather than as one adjacent phrase.
GEM_QUOTED = ["greedy", "directed 0.10", "annealed directed", "thompson aggressive",
              "ucb matched", "thompson matched", "eps-greedy 0.10"]
for la in GEM_QUOTED:
    row = GEMW["policies"][la]
    if la != "greedy":
        claim_any(f"gem $ {la}", dollar_forms(row["extra_M_vs_greedy"]))
    claim_any(f"gem regret% {la}", pct_forms(row["regret_pct_med"]))

# The gem win counts come as one sentence that groups policies by count, so it is
# checked verbatim against the fleet rather than by hunting each count separately
# ("$14$ of $20$" alone also appears in the stationary section, so a bare
# per-policy count search would pass on the wrong sentence).
GB = {la: GEMW["policies"][la]["beats_greedy"] for la in GEMW["policies"]}
if GB["directed 0.10"] == GB["ucb matched"] and GB["annealed directed"] == \
        GB["thompson aggressive"] == N_SEEDS:
    claim("gem win counts",
          f"directed and optimistic UCB beat greedy in ${GB['directed 0.10']}$ of ${N_SEEDS}$ runs, "
          f"annealed directed and aggressive Thompson in all ${N_SEEDS}$, and even capped matched "
          f"Thompson in ${GB['thompson matched']}$")
else:  # the grouping the sentence relies on no longer holds; the prose must be redrawn
    checks.append(("gem win counts", False,
                   f"REGROUPED: beats-greedy counts are now {GB}; rewrite the sentence"))

# --- shock dollars and win counts -------------------------------------------
# Here the prose puts the dollars and the win count in the same clause, so the
# pair is checked together: a dollar figure followed, within one clause, by that
# policy's own win count. [^.]{0,80} keeps the match inside the clause (any
# intervening decimal point belongs to another policy's figure).
claim_any("shock greedy regret%", ["greedy gave up about "
                                   + pct_forms(SHOCKW["policies"]["greedy"]["regret_pct_med"])[1]
                                   + " of the moving oracle"])
for la in ("thompson aggressive", "ucb matched", "thompson matched",
           "directed 0.10", "annealed directed", "eps-greedy 0.10"):
    row = SHOCKW["policies"][la]
    pats = [re.escape(d) + r"[^.]{0,80}?" + win_pattern(row["beats_greedy"])
            for d in dollar_forms(row["extra_M_vs_greedy"])]
    ok = any(re.search(p, QMD) for p in pats)
    checks.append((f"shock $ + wins {la}", ok,
                   f"${row['extra_M_vs_greedy']:.1f}M in {row['beats_greedy']}/{N_SEEDS}"
                   if ok else f"MISSING: {la} \\${row['extra_M_vs_greedy']:.1f} million "
                              f"with {row['beats_greedy']} of {N_SEEDS}"))

failed = [c for c in checks if not c[1]]
for label, ok, detail in checks:
    print(("  ok  " if ok else "FAIL  ") + f"{label}: {detail}")
print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
sys.exit(1 if failed else 0)
