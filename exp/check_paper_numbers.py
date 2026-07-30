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

checks = []


def claim(label, phrase, value=None, fmt="{}"):
    """The phrase must appear in the paper; if a value is given it must be in it."""
    ok = phrase in QMD
    checks.append((label, ok, phrase if ok else f"MISSING: {phrase}"))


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

# --- gem / shock dollars ----------------------------------------------------
for la, want in (("directed 0.10", "directed exploration"), ("thompson matched", "matched Thompson")):
    v = GEMW["policies"][la]["extra_M_vs_greedy"]
    checks.append((f"gem $ {la}", f"\\${v:.1f} million" in QMD or f"\\${v:.2f} million" in QMD
                   or f"\\${v:.1f}M" in QMD, f"gem extra {v}"))

failed = [c for c in checks if not c[1]]
for label, ok, detail in checks:
    print(("  ok  " if ok else "FAIL  ") + f"{label}: {detail}")
print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
sys.exit(1 if failed else 0)
