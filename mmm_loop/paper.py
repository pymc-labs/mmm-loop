"""The white paper claims guard: prose numbers must match the frozen data.

Every quantitative claim the paper makes from the fleet or the BAU fit is
registered here as (section anchor, expected phrase), where the phrase is
BUILT from the committed number sheets (``data/fleet/fleet_numbers.json`` and
``data/bau_numbers.json``) in the exact formatting the prose uses. A claim
passes only if its phrase occurs in its own section of the qmd, so a number
cannot silently drift from its source and a matching digit elsewhere in the
document cannot mask a moved or deleted claim.

Out of scope by design: the boundary-condition sweep tables (``tbl-drift``,
``tbl-cp``, ``tbl-guide``), which are hand-typed from an archived exploratory
campaign (see the paper's provenance footnote), and the purely illustrative
appendix schematics.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmm_loop.names import (
    Aimed,
    BauKey,
    Count,
    Dial,
    Dir,
    File,
    FleetKey,
    MoveSizeKey,
    OpeKey,
    Pct,
    PolicyLabel,
    PolicyStat,
    RegimeName,
    Section,
)


@dataclass(frozen=True)
class Claim:
    """One checked claim: a phrase expected inside one section of the qmd."""

    label: str
    section: str
    phrase: str
    ok: bool
    detail: str


def split_sections(qmd_text: str) -> dict[str, str]:
    """Split a qmd document into ``{heading: body}`` blocks.

    Parameters
    ----------
    qmd_text : str
        The full document text.

    Returns
    -------
    dict
        Body text per ``##``/``###`` heading (the preamble is keyed ``""``);
        each body runs to the next heading of any level. If the YAML header
        carries an ``abstract: |`` block, its text is also keyed ``"Abstract"``
        so the abstract's numbers can be anchored like any section's.
    """
    sections: dict[str, str] = {}
    abstract = extract_abstract(qmd_text)
    if abstract is not None:
        sections[Section.ABSTRACT] = abstract
    current = ""
    body: list[str] = []
    for line in qmd_text.splitlines():
        match = re.match(r"^#{2,3}\s+(.*)$", line)
        if match:
            sections[current] = "\n".join(body)
            current = match.group(1).strip()
            body = []
        else:
            body.append(line)
    sections[current] = "\n".join(body)
    return sections


def extract_abstract(qmd_text: str) -> str | None:
    """Return the ``abstract: |`` block of the qmd's YAML header, dedented.

    Parameters
    ----------
    qmd_text : str
        The full document text.

    Returns
    -------
    str or None
        The abstract text, or ``None`` when the header has no such block.
    """
    header = re.match(r"\A---\n(.*?)\n---\n", qmd_text, flags=re.DOTALL)
    if not header:
        return None
    block = re.search(
        r"^abstract: \|\n((?:[ \t]+\S.*\n?)+)",
        header.group(1) + "\n",
        flags=re.MULTILINE,
    )
    if not block:
        return None
    lines = block.group(1).splitlines()
    indent = min(len(line) - len(line.lstrip()) for line in lines)
    return "\n".join(line[indent:] for line in lines).strip()


def _pct(value: float | int, decimals: int = 1) -> str:
    return rf"${value:.{decimals}f}\%$"


def _pct_int(value: float | int) -> str:
    return rf"${round(value)}\%$"


def _million(value: float | int, decimals: int = 1) -> str:
    return rf"\${value:.{decimals}f} million"


def _m_short(value: float | int) -> str:
    return rf"\${value:.1f}M"


def _k(value_usd: float | int) -> str:
    return rf"\${round(value_usd / 1e3)}k"


_RATIO_WORDS = {
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def _times_word(value: float | int) -> str:
    """The prose form of a rounded ratio, e.g. ``5.3`` becomes ``five``."""
    rounded = round(value)
    if rounded not in _RATIO_WORDS:
        raise ValueError(
            f"no prose word for a ratio of {value}; extend _RATIO_WORDS and "
            "reword the paper"
        )
    return _RATIO_WORDS[rounded]


def build_claims(
    fleet: dict[str, Any], bau: dict[str, Any], ope: dict[str, Any]
) -> list[tuple[str, str, str]]:
    """Build the registry of (label, section anchor, expected phrase).

    Parameters
    ----------
    fleet, bau, ope : dict
        The committed ``fleet_numbers.json``, ``bau_numbers.json`` and
        ``ope_numbers.json`` payloads.

    Returns
    -------
    list of tuple
        One entry per claim.
    """
    stat = fleet[RegimeName.STATIONARY]
    pol = stat[FleetKey.POLICIES]
    counts = stat[FleetKey.COUNTS]
    pcts = stat[FleetKey.PCTS]
    gem = fleet[RegimeName.GEM][FleetKey.POLICIES]
    shock = fleet[RegimeName.SHOCK][FleetKey.POLICIES]
    payback = stat[FleetKey.PAYBACK_YEAR_END]
    payback_usd = stat[FleetKey.PAYBACK_YEAR_END_USD_K]
    move = fleet[FleetKey.META][FleetKey.MOVE_SIZE_PANEL]
    if move is None:
        raise ValueError(
            "fleet_numbers.json carries a null move_size_panel; regenerate "
            "with 'pixi run report'"
        )
    if stat[FleetKey.DECISION_OK_WORST_PCT] != 100.0:
        raise ValueError(
            "the paper claims every week of every re-run stayed within 5% of "
            f"the oracle, but decision_ok_worst_pct is "
            f"{stat[FleetKey.DECISION_OK_WORST_PCT]}; reword the decision-quality "
            "passages"
        )
    anchor = fleet[FleetKey.META][FleetKey.DOLLAR_ANCHOR_USD]
    greedy = PolicyLabel.GREEDY
    spread = PolicyLabel.SPREAD
    eps = PolicyLabel.EPS_GREEDY
    directed = PolicyLabel.DIRECTED
    annealed = PolicyLabel.ANNEALED_DIRECTED
    matched = PolicyLabel.THOMPSON_MATCHED
    aggressive = PolicyLabel.THOMPSON_AGGRESSIVE
    ucb_matched = PolicyLabel.UCB_MATCHED
    regret = PolicyStat.REGRET_PCT_MED
    extra = PolicyStat.EXTRA_M_VS_GREEDY
    beats = PolicyStat.BEATS_GREEDY
    blur = PolicyStat.BLUR_REMOVED_PCT
    dials = PolicyStat.DIALS
    funds = fleet[RegimeName.GEM][FleetKey.FUNDS_GEM]

    claims: list[tuple[str, str, str]] = [
        # ---- the abstract (YAML header, keyed "Abstract") ---------------
        (
            "abstract payback pct",
            Section.ABSTRACT,
            rf"gives up ${payback[directed][0]:.1f}\%$ of annual revenue "
            rf"against greedy's ${payback[greedy][0]:.1f}\%$",
        ),
        (
            "abstract blur",
            Section.ABSTRACT,
            rf"eliminates ${payback[directed][1]:.0f}\%$ of the starting "
            rf"uncertainty against greedy's ${payback[greedy][1]:.0f}\%$",
        ),
        (
            "abstract gem greedy",
            Section.ABSTRACT,
            "gives up about " + _pct_int(gem[greedy][regret]),
        ),
        (
            "abstract gem directed",
            Section.ABSTRACT,
            "gives up "
            + _pct(gem[directed][regret])
            + " and recovers about "
            + _million(gem[directed][extra]),
        ),
        # ---- the two-year BAU fit --------------------------------------
        ("bau capture", "Two Years of Data", _pct(bau[BauKey.ORACLE_CAPTURE_PCT])),
        ("bau missing", "Two Years of Data", _pct(bau[BauKey.MISSING_PCT])),
        (
            "bau blur ratio",
            "Two Years of Data",
            f"roughly {_times_word(bau[BauKey.WIDTH_RATIO_WORST_BEST])} times",
        ),
        (
            "bau missing dollars",
            "Cost in Dollars",
            _million(bau[BauKey.MISSING_USD_M]),
        ),
        (
            "bau capture repeated",
            "Key Findings",
            _pct(bau[BauKey.ORACLE_CAPTURE_PCT]),
        ),
        # ---- the trap ---------------------------------------------------
        (
            "trap spread tighter",
            "The Greedy Loop",
            f"about {_pct_int(pcts[Pct.SPREAD_VS_GREEDY_PCT_TIGHTER])} less uncertainty",
        ),
        # ---- stationary identification race ----------------------------
        (
            "directed tighter than eps",
            "Uncertainty by Policy",
            f"${counts[Count.DIRECTED_TIGHTER_THAN_EPS]}$ of the $20$ runs, "
            f"by about {_pct_int(pcts[Pct.DIRECTED_VS_EPS_PCT_TIGHTER])}",
        ),
        (
            "directed tighter than matched",
            "Uncertainty by Policy",
            f"${counts[Count.DIRECTED_TIGHTER_THAN_MATCHED]}$ of the $20$ runs, "
            f"by about {_pct_int(pcts[Pct.DIRECTED_VS_MATCHED_PCT_TIGHTER])}",
        ),
        (
            "ucb tighter count",
            "Uncertainty by Policy",
            f"${counts[Count.UCB_TIGHTER_THAN_GREEDY]}$ of $20$",
        ),
        (
            "directed and eps vs greedy counts",
            "Uncertainty by Policy",
            f"${counts[Count.DIRECTED_TIGHTER_THAN_GREEDY]}$ and "
            f"${counts[Count.EPS_TIGHTER_THAN_GREEDY]}$ of $20$",
        ),
        # ---- tbl-uncert rows -------------------------------------------
        *[
            (
                f"tbl-uncert {la}",
                "Uncertainty by Policy",
                rf"${pol[la][PolicyStat.WIDTH_MED]}\ [{pol[la][PolicyStat.WIDTH_IQR][0]},\ {pol[la][PolicyStat.WIDTH_IQR][1]}]$",
            )
            for la in pol
        ],
        # ---- where the moves landed ------------------------------------
        (
            "aimed dark shares",
            "Uncertainty by Policy",
            rf"sent ${stat[FleetKey.AIMED][directed][Aimed.INTO_DARK_PCT]}\%$ of its moves "
            "into that starved channel, against the random explorer's even-handed "
            rf"${stat[FleetKey.AIMED][eps][Aimed.INTO_DARK_PCT]}\%$",
        ),
        # ---- costs and payback -----------------------------------------
        (
            "greedy payback",
            "Revenue Cost",
            f"${payback[greedy][0]:.1f}" + r"\%$",
        ),
        (
            "directed payback",
            "Revenue Cost",
            rf"${payback[directed][0]:.1f}\%$ of annual revenue and eliminated "
            rf"${payback[directed][1]:.0f}\%$",
        ),
        (
            "payback dollars",
            "Revenue Cost",
            rf"about $\${payback_usd[directed]}$k and greedy about "
            rf"$\${payback_usd[greedy]}$k",
        ),
        # The "every week of every re-run" wording of the next two claims is
        # gated above on decision_ok_worst_pct being exactly 100. The datum is
        # stationary-only (greedy fails the 5% bar in ~all gem/shock weeks by
        # design), so both phrases must carry the stationary qualifier.
        (
            "decision quality",
            "Revenue Cost",
            r"within $5\%$ of the best achievable revenue in every week of "
            "every re-run in this stationary market",
        ),
        (
            "decision quality repeated",
            "Key Findings",
            r"within $5\%$ of the best split in every week of every re-run "
            "of the stationary market",
        ),
        ("premium", "Cost in Dollars", _k(stat[FleetKey.PREMIUM_USD_50M])),
        (
            "greedy dollars",
            "Cost in Dollars",
            rf"roughly \${payback_usd[greedy]}k a year",
        ),
        (
            "directed dollars",
            "Cost in Dollars",
            rf"roughly \${payback_usd[directed]}k",
        ),
        (
            "greedy pct in dollars section",
            "Cost in Dollars",
            f"about ${payback[greedy][0]:.1f}" + r"\%$ of annual revenue",
        ),
        (
            "directed pct in dollars section",
            "Cost in Dollars",
            f"about ${payback[directed][0]:.1f}" + r"\%$",
        ),
        (
            "greedy blur",
            "Cost in Dollars",
            f"${pol[greedy][blur]:.0f}" + r"\%$",
        ),
        (
            "directed blur",
            "Cost in Dollars",
            f"${pol[directed][blur]:.0f}" + r"\%$ of the blur",
        ),
        (
            "matched cost",
            "Cost in Dollars",
            _k(pol[matched][PolicyStat.DOLLARS_GIVEN_UP_M] * 1e6),
        ),
        (
            "matched blur",
            "Cost in Dollars",
            f"removes ${pol[matched][blur]:.0f}" + r"\%$ of the blur",
        ),
        (
            "rotation dollars",
            "Cost in Dollars",
            _million(pol[spread][regret] / 100 * anchor / 1e6),
        ),
        # The ladder must scale the UNROUNDED premium (premium_usd_50M), not
        # the display-rounded premium_pts: figures.dollars_payback labels its
        # right panel from the unrounded value, and prose and figure must agree.
        (
            "premium at 10M",
            "Cost in Dollars",
            _k(stat[FleetKey.PREMIUM_USD_50M] / 5),
        ),
        (
            "premium at 200M",
            "Cost in Dollars",
            _k(stat[FleetKey.PREMIUM_USD_50M] * 4),
        ),
        # ---- the two dials ---------------------------------------------
        (
            "small step cost",
            "Choosing the Settings",
            _pct(
                move[MoveSizeKey.STEPS][MoveSizeKey.SMALL_STEP][
                    MoveSizeKey.WEEKLY_COST_PCT
                ],
                1,
            ),
        ),
        (
            "large step cost",
            "Choosing the Settings",
            _pct_int(
                move[MoveSizeKey.STEPS][MoveSizeKey.LARGE_STEP][
                    MoveSizeKey.WEEKLY_COST_PCT
                ]
            ),
        ),
        (
            "annealed moves split",
            "Step Size and Frequency",
            f"${pol[annealed][dials][Dial.MOVES_TOTAL]}$ moves the annealed policy "
            f"made all year, ${pol[annealed][dials][Dial.MOVES_FIRST_HALF]}$ fall in "
            f"the first half and ${pol[annealed][dials][Dial.MOVES_SECOND_HALF]}$",
        ),
        (
            "annealed large share",
            "Step Size and Frequency",
            _pct_int(pol[annealed][dials][Dial.LARGE_STEP_SHARE]),
        ),
        (
            "directed large share",
            "Exploration Policies",
            _pct_int(pol[directed][dials][Dial.LARGE_STEP_SHARE]),
        ),
        (
            "annealed vs directed counts",
            "Step Size and Frequency",
            f"${counts[Count.ANNEALED_TIGHTER_THAN_DIRECTED]}$ of $20$ runs and cheaper in "
            f"${counts[Count.ANNEALED_CHEAPER_THAN_DIRECTED]}$",
        ),
        (
            "annealed explore rate",
            "Step Size and Frequency",
            "explored in about "
            f"{_pct_int(100 * pol[annealed][dials][Dial.EXPLORE_RATE])} of weeks",
        ),
        # ---- gem regime -------------------------------------------------
        (
            "gem greedy",
            "A Misjudged Channel",
            _pct_int(gem[greedy][regret]),
        ),
        (
            "gem directed",
            "A Misjudged Channel",
            _pct(gem[directed][regret]),
        ),
        (
            "gem annealed",
            "A Misjudged Channel",
            _pct(gem[annealed][regret]),
        ),
        (
            "gem aggressive",
            "A Misjudged Channel",
            _pct(gem[aggressive][regret]),
        ),
        (
            "gem ucb",
            "A Misjudged Channel",
            _pct(gem[ucb_matched][regret]),
        ),
        (
            "gem matched",
            "A Misjudged Channel",
            _pct(gem[matched][regret]),
        ),
        (
            "gem spread",
            "A Misjudged Channel",
            _pct(gem[spread][regret]),
        ),
        (
            "gem directed dollars",
            "A Misjudged Channel",
            _million(gem[directed][extra]),
        ),
        (
            "gem matched dollars",
            "A Misjudged Channel",
            _million(gem[matched][extra]),
        ),
        (
            "gem spread dollars",
            "A Misjudged Channel",
            _million(gem[spread][extra]),
        ),
        (
            "gem eps dollars",
            "A Misjudged Channel",
            _million(gem[eps][extra]),
        ),
        (
            "gem win counts",
            "A Misjudged Channel",
            f"directed and optimistic UCB beat greedy in ${gem[directed][beats]}$ "
            f"of $20$ runs, annealed directed and aggressive Thompson in all "
            f"${gem[aggressive][beats]}$, and even capped matched Thompson "
            f"in ${gem[matched][beats]}$",
        ),
        (
            "gem funds counts",
            "A Misjudged Channel",
            f"${funds[matched]}$ of $20$ runs",
        ),
        (
            "gem greedy never funds",
            "A Misjudged Channel",
            f"never once funded the gem (${funds[greedy]}$ of $20$ runs)",
        ),
        (
            "gem eps stumbles",
            "A Misjudged Channel",
            f"in only ${funds[eps]}$ of the $20$ runs",
        ),
        (
            "gem short dollars trio",
            "A Misjudged Channel",
            f"annealed directed ({_m_short(gem[annealed][extra])}), "
            f"aggressive Thompson ({_m_short(gem[aggressive][extra])}) "
            f"and optimistic UCB ({_m_short(gem[ucb_matched][extra])})",
        ),
        (
            "gem greedy share",
            "A Misjudged Channel",
            f"near ${gem[greedy][PolicyStat.FINAL_SHARE_PCT]:.0f}" + r"\%$",
        ),
        (
            "gem oracle spend",
            "A Misjudged Channel",
            f"${fleet[FleetKey.META][FleetKey.GEM_ORACLE_SPEND]:.0f}$ per week",
        ),
        # ---- shock regime ----------------------------------------------
        (
            "shock greedy",
            "A Market Shock",
            _pct_int(shock[greedy][regret]),
        ),
        (
            "shock aggressive",
            "A Market Shock",
            _million(shock[aggressive][extra])
            + f" a year over greedy (${shock[aggressive][beats]}$ of $20$",
        ),
        (
            "shock matched",
            "A Market Shock",
            _million(shock[matched][extra]),
        ),
        (
            "shock directed",
            "A Market Shock",
            _million(shock[directed][extra]),
        ),
        (
            "shock annealed",
            "A Market Shock",
            _million(shock[annealed][extra]),
        ),
        (
            "shock eps",
            "A Market Shock",
            _million(shock[eps][extra]),
        ),
        (
            "shock ucb",
            "A Market Shock",
            _million(shock[ucb_matched][extra])
            + f" (${shock[ucb_matched][beats]}$ of $20$",
        ),
        (
            "shock surge count",
            "A Market Shock",
            f"captured the surge in ${fleet[RegimeName.SHOCK][FleetKey.FUNDS_GEM][greedy]}$ "
            "of $20$ runs",
        ),
        # ---- takeaways and appendix ------------------------------------
        (
            "family sharpest",
            "Key Findings",
            f"ended sharpest in ${counts[Count.DIRECTED_FAMILY_SHARPEST_OF_ACTIVE]}$ of $20$ runs, "
            f"and the greedy loop ended blurriest of all seven in "
            f"${counts[Count.GREEDY_BLURRIEST_OF_ACTIVE]}$",
        ),
        (
            "aggressive earns puzzle",
            "Thompson Sampling and UCB",
            f"only ${counts[Count.AGGRESSIVE_EARNS_MORE_THAN_EPS]}$ of $20$ runs",
        ),
        (
            "matched earns count",
            "Thompson Sampling and UCB",
            f"${counts[Count.MATCHED_EARNS_MORE_THAN_DIRECTED]}$ of $20$ runs",
        ),
        (
            "matched premium",
            "Thompson Sampling and UCB",
            f"about ${pol[matched][regret] - pol[greedy][regret]:.2f}$ points",
        ),
        # ---- reproducibility -------------------------------------------
        (
            "fleet shape",
            "Reproducibility",
            f"${fleet[FleetKey.META][FleetKey.N_SEEDS]}$ seeds times $8$ policies times $3$ worlds",
        ),
        # ---- the off-policy appendix ------------------------------------
        (
            "ope ips",
            "Reusing the Exploration Log",
            rf"${ope[OpeKey.IPS_MEAN]:.1f} \pm {ope[OpeKey.IPS_STD]:.1f}$ against a true "
            rf"${ope[OpeKey.TRUE_VALUE]:.1f}$",
        ),
        (
            "ope dr",
            "Reusing the Exploration Log",
            rf"${ope[OpeKey.DR_MEAN]:.1f} \pm {ope[OpeKey.DR_STD]:.1f}$",
        ),
        (
            "ope spread ratio",
            "Reusing the Exploration Log",
            rf"${ope[OpeKey.SPREAD_RATIO]:.1f}$ times steadier",
        ),
        (
            "ope error",
            "Reusing the Exploration Log",
            rf"${ope[OpeKey.DR_ERROR_PCT]:.1f}\%$",
        ),
        (
            "ope zero matches",
            "Reusing the Exploration Log",
            f"${ope[OpeKey.ZERO_MATCH_RUNS]}$ of the ${ope[OpeKey.N_REPLICATIONS]}$ replications",
        ),
    ]
    return claims


def check_claims(
    qmd_path: Path, fleet_json: Path, bau_json: Path, ope_json: Path
) -> list[Claim]:
    """Check every registered claim of the paper against the frozen numbers.

    Parameters
    ----------
    qmd_path : pathlib.Path
        The white paper source.
    fleet_json, bau_json, ope_json : pathlib.Path
        The committed number sheets.

    Returns
    -------
    list of Claim
        One result per registered claim; ``ok`` is False when the expected
        phrase is missing from its section (or the section is missing).
    """
    qmd_text = qmd_path.read_text()
    fleet = json.loads(fleet_json.read_text())
    bau = json.loads(bau_json.read_text())
    ope = json.loads(ope_json.read_text())
    sections = split_sections(qmd_text)
    results = []
    for label, section_anchor, phrase in build_claims(fleet, bau, ope):
        matching = [
            title for title in sections if section_anchor.lower() in title.lower()
        ]
        if not matching:
            results.append(
                Claim(
                    label,
                    section_anchor,
                    phrase,
                    False,
                    f"no section matches {section_anchor!r}",
                )
            )
            continue
        # Collapse whitespace so a line break inside a phrase cannot fail it:
        # the guard checks wording, not where the source wraps.
        body = " ".join("\n".join(sections[title] for title in matching).split())
        ok = " ".join(phrase.split()) in body
        detail = "ok" if ok else f"phrase not found in section(s) {matching!r}"
        results.append(Claim(label, section_anchor, phrase, ok, detail))
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI: check the paper's claims and report failures.

    Parameters
    ----------
    argv : list of str, optional
        Unused; present for symmetry with the other CLIs.

    Returns
    -------
    int
        0 when every claim passes, 1 otherwise.
    """
    from mmm_loop.artifacts import REPO_ROOT

    results = check_claims(
        REPO_ROOT / Dir.DOCS / Dir.WHITE_PAPER / "white_paper.qmd",
        REPO_ROOT / Dir.DATA / Dir.FLEET / File.FLEET_NUMBERS_JSON,
        REPO_ROOT / Dir.DATA / File.BAU_NUMBERS_JSON,
        REPO_ROOT / Dir.DATA / Dir.OPE / File.OPE_NUMBERS_JSON,
    )
    failures = [c for c in results if not c.ok]
    for claim in results:
        status = "ok " if claim.ok else "FAIL"
        print(f"[{status}] {claim.label:32s} {claim.phrase!r}")
    print(f"\n{len(results) - len(failures)}/{len(results)} claims pass")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
