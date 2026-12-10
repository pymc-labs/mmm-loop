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
        sections["Abstract"] = abstract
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
    fleet, bau : dict
        The committed ``fleet_numbers.json`` and ``bau_numbers.json`` payloads.

    Returns
    -------
    list of tuple
        One entry per claim.
    """
    stat = fleet["stationary"]
    pol = stat["policies"]
    counts = stat["counts"]
    pcts = stat["pcts"]
    gem = fleet["gem"]["policies"]
    shock = fleet["shock"]["policies"]
    payback = stat["payback_year_end"]
    payback_usd = stat["payback_year_end_usd_k"]
    move = fleet["meta"]["move_size_panel"]
    if move is None:
        raise ValueError(
            "fleet_numbers.json carries a null move_size_panel; regenerate "
            "with 'pixi run report'"
        )
    if stat["decision_ok_worst_pct"] != 100.0:
        raise ValueError(
            "the paper claims every week of every re-run stayed within 5% of "
            f"the oracle, but decision_ok_worst_pct is "
            f"{stat['decision_ok_worst_pct']}; reword the decision-quality "
            "passages"
        )
    anchor = fleet["meta"]["dollar_anchor_usd"]

    claims: list[tuple[str, str, str]] = [
        # ---- the abstract (YAML header, keyed "Abstract") ---------------
        (
            "abstract payback pct",
            "Abstract",
            rf"gives up ${payback['directed 0.10'][0]:.1f}\%$ of annual revenue "
            rf"against greedy's ${payback['greedy'][0]:.1f}\%$",
        ),
        (
            "abstract blur",
            "Abstract",
            rf"eliminates ${payback['directed 0.10'][1]:.0f}\%$ of the starting "
            rf"uncertainty against greedy's ${payback['greedy'][1]:.0f}\%$",
        ),
        (
            "abstract gem greedy",
            "Abstract",
            "gives up about " + _pct_int(gem["greedy"]["regret_pct_med"]),
        ),
        (
            "abstract gem directed",
            "Abstract",
            "gives up "
            + _pct(gem["directed 0.10"]["regret_pct_med"])
            + " and recovers about "
            + _million(gem["directed 0.10"]["extra_M_vs_greedy"]),
        ),
        # ---- the two-year BAU fit --------------------------------------
        ("bau capture", "Two Years of Data", _pct(bau["oracle_capture_pct"])),
        ("bau missing", "Two Years of Data", _pct(bau["missing_pct"])),
        (
            "bau blur ratio",
            "Two Years of Data",
            f"roughly {_times_word(bau['width_ratio_worst_best'])} times",
        ),
        (
            "bau missing dollars",
            "Cost in Dollars",
            _million(bau["missing_usd_M"]),
        ),
        (
            "bau capture repeated",
            "Key Findings",
            _pct(bau["oracle_capture_pct"]),
        ),
        # ---- the trap ---------------------------------------------------
        (
            "trap spread tighter",
            "The Greedy Loop",
            f"about {_pct_int(pcts['spread_vs_greedy_pct_tighter'])} less uncertainty",
        ),
        # ---- stationary identification race ----------------------------
        (
            "directed tighter than eps",
            "Uncertainty by Policy",
            f"${counts['directed_tighter_than_eps']}$ of the $20$ runs, "
            f"by about {_pct_int(pcts['directed_vs_eps_pct_tighter'])}",
        ),
        (
            "directed tighter than matched",
            "Uncertainty by Policy",
            f"${counts['directed_tighter_than_matched']}$ of the $20$ runs, "
            f"by about {_pct_int(pcts['directed_vs_matched_pct_tighter'])}",
        ),
        (
            "ucb tighter count",
            "Uncertainty by Policy",
            f"${counts['ucb_tighter_than_greedy']}$ of $20$",
        ),
        (
            "directed and eps vs greedy counts",
            "Uncertainty by Policy",
            f"${counts['directed_tighter_than_greedy']}$ and "
            f"${counts['eps_tighter_than_greedy']}$ of $20$",
        ),
        # ---- tbl-uncert rows -------------------------------------------
        *[
            (
                f"tbl-uncert {la}",
                "Uncertainty by Policy",
                rf"${pol[la]['width_med']}\ [{pol[la]['width_iqr'][0]},\ {pol[la]['width_iqr'][1]}]$",
            )
            for la in pol
        ],
        # ---- where the moves landed ------------------------------------
        (
            "aimed dark shares",
            "Uncertainty by Policy",
            rf"sent ${stat['aimed']['directed 0.10']['into_dark_pct']}\%$ of its moves "
            "into that starved channel, against the random explorer's even-handed "
            rf"${stat['aimed']['eps-greedy 0.10']['into_dark_pct']}\%$",
        ),
        # ---- costs and payback -----------------------------------------
        (
            "greedy payback",
            "Revenue Cost",
            f"${payback['greedy'][0]:.1f}" + r"\%$",
        ),
        (
            "directed payback",
            "Revenue Cost",
            rf"${payback['directed 0.10'][0]:.1f}\%$ of annual revenue and eliminated "
            rf"${payback['directed 0.10'][1]:.0f}\%$",
        ),
        (
            "payback dollars",
            "Revenue Cost",
            rf"about $\${payback_usd['directed 0.10']}$k and greedy about "
            rf"$\${payback_usd['greedy']}$k",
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
        ("premium", "Cost in Dollars", _k(stat["premium_usd_50M"])),
        (
            "greedy dollars",
            "Cost in Dollars",
            rf"roughly \${payback_usd['greedy']}k a year",
        ),
        (
            "directed dollars",
            "Cost in Dollars",
            rf"roughly \${payback_usd['directed 0.10']}k",
        ),
        (
            "greedy pct in dollars section",
            "Cost in Dollars",
            f"about ${payback['greedy'][0]:.1f}" + r"\%$ of annual revenue",
        ),
        (
            "directed pct in dollars section",
            "Cost in Dollars",
            f"about ${payback['directed 0.10'][0]:.1f}" + r"\%$",
        ),
        (
            "greedy blur",
            "Cost in Dollars",
            f"${pol['greedy']['blur_removed_pct']:.0f}" + r"\%$",
        ),
        (
            "directed blur",
            "Cost in Dollars",
            f"${pol['directed 0.10']['blur_removed_pct']:.0f}" + r"\%$ of the blur",
        ),
        (
            "matched cost",
            "Cost in Dollars",
            _k(pol["thompson matched"]["dollars_given_up_M"] * 1e6),
        ),
        (
            "matched blur",
            "Cost in Dollars",
            f"removes ${pol['thompson matched']['blur_removed_pct']:.0f}"
            + r"\%$ of the blur",
        ),
        (
            "rotation dollars",
            "Cost in Dollars",
            _million(pol["spread"]["regret_pct_med"] / 100 * anchor / 1e6),
        ),
        # The ladder must scale the UNROUNDED premium (premium_usd_50M), not
        # the display-rounded premium_pts: figures.dollars_payback labels its
        # right panel from the unrounded value, and prose and figure must agree.
        (
            "premium at 10M",
            "Cost in Dollars",
            _k(stat["premium_usd_50M"] / 5),
        ),
        (
            "premium at 200M",
            "Cost in Dollars",
            _k(stat["premium_usd_50M"] * 4),
        ),
        # ---- the two dials ---------------------------------------------
        (
            "small step cost",
            "Choosing the Settings",
            _pct(move["steps"]["0.10"]["weekly_cost_pct"], 1),
        ),
        (
            "large step cost",
            "Choosing the Settings",
            _pct_int(move["steps"]["0.25"]["weekly_cost_pct"]),
        ),
        (
            "annealed moves split",
            "Step Size and Frequency",
            f"${pol['annealed directed']['dials']['moves_total']}$ moves the annealed policy "
            f"made all year, ${pol['annealed directed']['dials']['moves_first_half']}$ fall in "
            f"the first half and ${pol['annealed directed']['dials']['moves_second_half']}$",
        ),
        (
            "annealed large share",
            "Step Size and Frequency",
            _pct_int(pol["annealed directed"]["dials"]["large_step_share"]),
        ),
        (
            "directed large share",
            "Exploration Policies",
            _pct_int(pol["directed 0.10"]["dials"]["large_step_share"]),
        ),
        (
            "annealed vs directed counts",
            "Step Size and Frequency",
            f"${counts['annealed_tighter_than_directed']}$ of $20$ runs and cheaper in "
            f"${counts['annealed_cheaper_than_directed']}$",
        ),
        (
            "annealed explore rate",
            "Step Size and Frequency",
            "explored in about "
            f"{_pct_int(100 * pol['annealed directed']['dials']['explore_rate'])} of weeks",
        ),
        # ---- gem regime -------------------------------------------------
        (
            "gem greedy",
            "A Misjudged Channel",
            _pct_int(gem["greedy"]["regret_pct_med"]),
        ),
        (
            "gem directed",
            "A Misjudged Channel",
            _pct(gem["directed 0.10"]["regret_pct_med"]),
        ),
        (
            "gem annealed",
            "A Misjudged Channel",
            _pct(gem["annealed directed"]["regret_pct_med"]),
        ),
        (
            "gem aggressive",
            "A Misjudged Channel",
            _pct(gem["thompson aggressive"]["regret_pct_med"]),
        ),
        (
            "gem ucb",
            "A Misjudged Channel",
            _pct(gem["ucb matched"]["regret_pct_med"]),
        ),
        (
            "gem matched",
            "A Misjudged Channel",
            _pct(gem["thompson matched"]["regret_pct_med"]),
        ),
        (
            "gem spread",
            "A Misjudged Channel",
            _pct(gem["spread"]["regret_pct_med"]),
        ),
        (
            "gem directed dollars",
            "A Misjudged Channel",
            _million(gem["directed 0.10"]["extra_M_vs_greedy"]),
        ),
        (
            "gem matched dollars",
            "A Misjudged Channel",
            _million(gem["thompson matched"]["extra_M_vs_greedy"]),
        ),
        (
            "gem spread dollars",
            "A Misjudged Channel",
            _million(gem["spread"]["extra_M_vs_greedy"]),
        ),
        (
            "gem eps dollars",
            "A Misjudged Channel",
            _million(gem["eps-greedy 0.10"]["extra_M_vs_greedy"]),
        ),
        (
            "gem win counts",
            "A Misjudged Channel",
            f"directed and optimistic UCB beat greedy in ${gem['directed 0.10']['beats_greedy']}$ "
            f"of $20$ runs, annealed directed and aggressive Thompson in all "
            f"${gem['thompson aggressive']['beats_greedy']}$, and even capped matched Thompson "
            f"in ${gem['thompson matched']['beats_greedy']}$",
        ),
        (
            "gem funds counts",
            "A Misjudged Channel",
            f"${fleet['gem']['funds_gem']['thompson matched']}$ of $20$ runs",
        ),
        (
            "gem greedy never funds",
            "A Misjudged Channel",
            f"never once funded the gem (${fleet['gem']['funds_gem']['greedy']}$ "
            "of $20$ runs)",
        ),
        (
            "gem eps stumbles",
            "A Misjudged Channel",
            f"in only ${fleet['gem']['funds_gem']['eps-greedy 0.10']}$ of the $20$ runs",
        ),
        (
            "gem short dollars trio",
            "A Misjudged Channel",
            f"annealed directed ({_m_short(gem['annealed directed']['extra_M_vs_greedy'])}), "
            f"aggressive Thompson ({_m_short(gem['thompson aggressive']['extra_M_vs_greedy'])}) "
            f"and optimistic UCB ({_m_short(gem['ucb matched']['extra_M_vs_greedy'])})",
        ),
        (
            "gem greedy share",
            "A Misjudged Channel",
            f"near ${fleet['gem']['policies']['greedy']['final_share_pct']:.0f}"
            + r"\%$",
        ),
        (
            "gem oracle spend",
            "A Misjudged Channel",
            f"${fleet['meta']['gem_oracle_spend']:.0f}$ per week",
        ),
        # ---- shock regime ----------------------------------------------
        (
            "shock greedy",
            "A Market Shock",
            _pct_int(shock["greedy"]["regret_pct_med"]),
        ),
        (
            "shock aggressive",
            "A Market Shock",
            _million(shock["thompson aggressive"]["extra_M_vs_greedy"])
            + f" a year over greedy (${shock['thompson aggressive']['beats_greedy']}$ of $20$",
        ),
        (
            "shock matched",
            "A Market Shock",
            _million(shock["thompson matched"]["extra_M_vs_greedy"]),
        ),
        (
            "shock directed",
            "A Market Shock",
            _million(shock["directed 0.10"]["extra_M_vs_greedy"]),
        ),
        (
            "shock annealed",
            "A Market Shock",
            _million(shock["annealed directed"]["extra_M_vs_greedy"]),
        ),
        (
            "shock eps",
            "A Market Shock",
            _million(shock["eps-greedy 0.10"]["extra_M_vs_greedy"]),
        ),
        (
            "shock ucb",
            "A Market Shock",
            _million(shock["ucb matched"]["extra_M_vs_greedy"])
            + f" (${shock['ucb matched']['beats_greedy']}$ of $20$",
        ),
        (
            "shock surge count",
            "A Market Shock",
            f"captured the surge in ${fleet['shock']['funds_gem']['greedy']}$ "
            "of $20$ runs",
        ),
        # ---- takeaways and appendix ------------------------------------
        (
            "family sharpest",
            "Key Findings",
            f"ended sharpest in ${counts['directed_family_sharpest_of_active']}$ of $20$ runs, "
            f"and the greedy loop ended blurriest of all seven in "
            f"${counts['greedy_blurriest_of_active']}$",
        ),
        (
            "aggressive earns puzzle",
            "Thompson Sampling and UCB",
            f"only ${counts['aggressive_earns_more_than_eps']}$ of $20$ runs",
        ),
        (
            "matched earns count",
            "Thompson Sampling and UCB",
            f"${counts['matched_earns_more_than_directed']}$ of $20$ runs",
        ),
        (
            "matched premium",
            "Thompson Sampling and UCB",
            f"about ${pol['thompson matched']['regret_pct_med'] - pol['greedy']['regret_pct_med']:.2f}$ points",
        ),
        # ---- reproducibility -------------------------------------------
        (
            "fleet shape",
            "Reproducibility",
            f"${fleet['meta']['n_seeds']}$ seeds times $8$ policies times $3$ worlds",
        ),
        # ---- the off-policy appendix ------------------------------------
        (
            "ope ips",
            "Reusing the Exploration Log",
            rf"${ope['ips_mean']:.1f} \pm {ope['ips_std']:.1f}$ against a true "
            rf"${ope['true_value']:.1f}$",
        ),
        (
            "ope dr",
            "Reusing the Exploration Log",
            rf"${ope['dr_mean']:.1f} \pm {ope['dr_std']:.1f}$",
        ),
        (
            "ope spread ratio",
            "Reusing the Exploration Log",
            rf"${ope['spread_ratio']:.1f}$ times steadier",
        ),
        (
            "ope error",
            "Reusing the Exploration Log",
            rf"${ope['dr_error_pct']:.1f}\%$",
        ),
        (
            "ope zero matches",
            "Reusing the Exploration Log",
            f"${ope['zero_match_runs']}$ of the ${ope['n_replications']}$ replications",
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
        REPO_ROOT / "docs" / "white_paper" / "white_paper.qmd",
        REPO_ROOT / "data" / "fleet" / "fleet_numbers.json",
        REPO_ROOT / "data" / "bau_numbers.json",
        REPO_ROOT / "data" / "ope" / "ope_numbers.json",
    )
    failures = [c for c in results if not c.ok]
    for claim in results:
        status = "ok " if claim.ok else "FAIL"
        print(f"[{status}] {claim.label:32s} {claim.phrase!r}")
    print(f"\n{len(results) - len(failures)}/{len(results)} claims pass")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
