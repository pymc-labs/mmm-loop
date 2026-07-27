"""Short paper: When does adaptive exploration beat greedy in sequential MMM budgeting?
Builds all figures from verified 20-seed sweep numbers and emits exploration-mmm-paper.pdf.
Numbers baked in below are read off the sweeps on Fly app mmm-153c2c80:
  baseline  -> /home/appuser/sweep20/*/sweep_summary.json
  extra     -> /home/appuser/sweep_extra/combined_sweep_extra.json
  param     -> /home/appuser/sweep_params/combined_params.json
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak, HRFlowable)
from reportlab.lib.enums import TA_LEFT

INK = colors.HexColor("#22382F")
MUTE = colors.HexColor("#5B6B63")
LINE = colors.HexColor("#D7DED9")
BG = colors.HexColor("#F3F6F4")
GOLD = colors.HexColor("#C9A227")
GREEN = colors.HexColor("#7FA594")
RUST = colors.HexColor("#B4542E")
INK_H, MUTE_H, GOLD_H, GREEN_H, RUST_H = "#22382F", "#5B6B63", "#C9A227", "#7FA594", "#B4542E"

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#22382F",
                     "text.color": "#22382F", "axes.labelcolor": "#22382F",
                     "xtick.color": "#22382F", "ytick.color": "#22382F"})

# ============================================================ FIGURE 1: win map
fig, ax = plt.subplots(figsize=(6.8, 3.2))
labels = ["q13_lo05\n(mild drift)", "cp_q13\n(change-pt,\nqtrly)",
          "cp_weekly\n(change-pt,\nweekly)", "many12\n(12 chan)", "fit1_lo05\n(loop dead)"]
best_dollar = [0.06, 1.66, 0.84, -0.58, -0.04]
best_win = [15, 15, 17, 0, 9]
cols = [GOLD_H if d > 0 else RUST_H for d in best_dollar]
x = np.arange(len(labels))
ax.bar(x, best_dollar, 0.6, color=cols)
for i, (d, w) in enumerate(zip(best_dollar, best_win)):
    ax.annotate(f"{w}/20", xy=(i, d), xytext=(0, 6 if d >= 0 else -14),
                textcoords="offset points", ha="center", fontsize=8, color=INK_H)
ax.axhline(0, color=INK_H, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.3)
ax.set_ylabel("median extra $M vs greedy\n(best aim-driven explorer)", fontsize=8.5)
ax.set_title("Exploration pays only where greedy is self-blinded and the loop stays live",
             fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("pp_winmap.png", dpi=160); plt.close(fig)

# ============================================================ FIGURE 2: blindness
fig, ax = plt.subplots(figsize=(6.8, 2.7))
cfgs = ["q13_lo35", "q13_lo05", "cp_q13", "cp_weekly", "many12", "fit1_lo05"]
spend = [358, 217, 65, 289, 0, 33]
wins = [False, True, True, True, False, False]
barc = [GREEN_H if w else MUTE_H for w in wins]
ax.barh(range(len(cfgs)), spend, color=barc)
ax.axvline(300, color=MUTE_H, ls=":", lw=0.8)
ax.set_yticks(range(len(cfgs))); ax.set_yticklabels(cfgs, fontsize=8)
ax.set_xlabel("greedy terminal spend on the drifting channel (of 600)", fontsize=9)
ax.set_title("Blindness is necessary but not sufficient: many12 starves greedy to 0, yet aim-exploration still loses",
             fontsize=8.3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("pp_blind.png", dpi=160); plt.close(fig)

# ============================================================ FIGURE 3: tradeoff frontier
eps_lbl = ["eps.10", "eps.20", "eps.40", "dir.10", "dir.20", "dir.40", "ucb1.5", "ucb3.0"]
cpw_cap = [23, 17.5, 8.5, 23, 22.5, 22, 22, 20]
cpw_dol = [0.21, 0.55, 0.72, 0.01, 0.27, 0.29, -2.14, -2.67]
q13_dol = [-0.10, -0.26, -0.44, 0.04, 0.09, -0.12, 0.16, 0.05]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 3.0))
a1.scatter(cpw_cap, cpw_dol, s=42, color=INK_H, zorder=3)
for l, cx, cy in zip(eps_lbl, cpw_cap, cpw_dol):
    a1.annotate(l, (cx, cy), fontsize=6.4, xytext=(3, 3), textcoords="offset points",
                color=MUTE_H)
a1.axhline(0, color=MUTE_H, lw=0.6, ls=":")
a1.set_xlabel("weeks to capture change", fontsize=8)
a1.set_ylabel("extra $M vs greedy", fontsize=8)
a1.set_title("cp_weekly: faster capture pays", fontsize=8.5)
a1.spines[["top", "right"]].set_visible(False)
a1.invert_xaxis()
xx = np.arange(len(eps_lbl))
a2.bar(xx, q13_dol, 0.6, color=[GOLD_H if d >= 0 else RUST_H for d in q13_dol])
a2.axhline(0, color=INK_H, lw=0.7)
a2.set_xticks(xx); a2.set_xticklabels(eps_lbl, fontsize=6.2, rotation=45, ha="right")
a2.set_ylabel("extra $M vs greedy", fontsize=8)
a2.set_title("mild drift: same aggression taxes", fontsize=8.5)
a2.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("pp_frontier.png", dpi=160); plt.close(fig)

# ================================================================ DOCUMENT
doc = SimpleDocTemplate("exploration-mmm-paper.pdf", pagesize=A4,
                        leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm)
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], textColor=INK, fontSize=18,
                    spaceAfter=4, alignment=TA_LEFT, leading=21)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], textColor=MUTE, fontSize=10,
                     spaceAfter=12, leading=13)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=INK, fontSize=13,
                    spaceBefore=13, spaceAfter=5, leading=15)
BODY = ParagraphStyle("BODY", parent=ss["Normal"], textColor=INK, fontSize=10,
                      leading=14.5, spaceAfter=7, alignment=TA_LEFT)
LEAD = ParagraphStyle("LEAD", parent=BODY, textColor=INK, fontSize=10.5,
                      leading=15, backColor=BG, borderPadding=8, spaceAfter=10)
CAP = ParagraphStyle("CAP", parent=ss["Normal"], textColor=MUTE, fontSize=8.5,
                     leading=10.5, spaceAfter=12)


def p(t, s=BODY): return Paragraph(t, s)


def tbl(head, rows, colw, bold_col=1):
    t = Table([head] + rows, hAlign="LEFT", colWidths=colw)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.0),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (bold_col, 1), (bold_col, -1), "Helvetica-Bold"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    t.setStyle(TableStyle(style))
    return t


story = []
story.append(p("When does adaptive exploration beat greedy in sequential MMM budgeting?", H1))
story.append(p("A boundary-condition study across drift, change-point, many-channel, and "
               "exploration-intensity regimes. Prepared for Rocco, 2026-07-27. All figures "
               "from 20-seed sweeps.", SUB))

story.append(p(
    "<b>Abstract.</b> A greedy budgeter that re-fits its MMM on a fixed cadence is a strong, "
    "cheap baseline. We ask when adaptive exploration &mdash; Thompson sampling, a directed "
    "information-seeking policy, UCB, &epsilon;-greedy &mdash; earns its keep over it. Across "
    "20-seed sweeps we find a sharp boundary. Exploration wins <b>only</b> when greedy is "
    "blinded by its own allocation (it stops funding a channel, so it stops observing it) "
    "<b>while the learning loop stays live</b> (the model still re-fits on fresh data). "
    "Its cleanest win is a change-point on an abandoned channel: Thompson beats greedy in "
    "<b>17/20</b> seeds (weekly re-fit) and <b>15/20</b> (quarterly), the realistic cadence. "
    "Two negative results bracket the win and sharpen the claim: freezing the fit blinds "
    "every policy equally (no one wins), and merely adding channels is not enough &mdash; with "
    "12 channels greedy goes fully blind yet only optimism-based UCB captures the tail, while "
    "the aim-driven explorers our thesis centers on lose. A parameter sweep turns the knob "
    "into a frontier: more aggressive exploration captures changes faster but pays a standing "
    "tax on quiet weeks, so the right rate is regime-matched, not maximal.", LEAD))

story.append(p("1. Setup", H2))
story.append(p(
    "A simulated advertiser allocates a fixed weekly budget (600 units) across 6 channels "
    "over 52 weeks, against $50M annual revenue. Each channel has a saturating response with "
    "a true response coefficient &beta; and saturation &kappa; that we can drift over time. "
    "Every week each policy re-fits an MMM on the data it has collected and re-allocates. "
    "<b>Every policy re-fits on the same schedule</b>; cadence is a controlled variable, not "
    "what separates the policies. What differs is the data each policy feeds its fit, because "
    "a policy only observes channels it spends on. We report terminal regret as a percent of "
    "the oracle (perfect-information) plan, extra earnings vs greedy in dollars, and the "
    "seed-level win-rate against greedy. Six policies run per config: greedy, UCB, Thompson, "
    "a directed information-seeking policy, &epsilon;-greedy, and a naive uniform-spread "
    "explorer as a floor.", BODY))

story.append(p("2. The mechanism", H2))
story.append(p(
    "The whole story is <b>endogenous blindness</b>. A policy only learns about channels it "
    "funds. If greedy puts ~0 budget on a channel, it collects ~0 observations there, so its "
    "next re-fit sees no fresh signal and its estimate for that channel never moves. Greedy's "
    "own choices starve it of the information it would need to change its mind. Exploration "
    "can only help when it buys observations greedy would never collect <i>and</i> the model "
    "is still allowed to update on them. That yields two necessary conditions, and violating "
    "either kills the win:", BODY))
story.append(p(
    "<b>(a) Greedy must be blind.</b> If the change happens at a channel greedy already funds, "
    "greedy observes it every week and its re-fit tracks it. Exploration buys nothing. "
    "<b>(b) The loop must be live.</b> If the fit is frozen, the samples exploration pays to "
    "collect are never turned into a better allocation. Exploration pays the cost and reaps "
    "nothing.", BODY))

story.append(p("3. Smooth drift: a knife-edge, not a rout", H2))
story.append(p(
    "We first drift a single channel smoothly and vary two levers: re-fit cadence (quarterly "
    "q13 vs fit-once) and how far the drifting channel is starved early (floor 0.35&times; vs "
    "0.05&times;). At 20 seeds the picture is a knife-edge. Only in <b>q13_lo05_both</b> &mdash; "
    "deep starvation (0.05 floor) with the loop still live (quarterly re-fit) &mdash; does an "
    "explorer win: the directed policy beats greedy in <b>15/20</b> seeds for a median "
    "<b>+$58k</b>. Where the floor is shallow (greedy funds the channel and tracks it) or the "
    "fit is frozen (nobody can learn), greedy wins or ties on the median.", BODY))
head = ["config", "greedy", "directed", "eps.10", "thompson", "spread"]
rows = [
    ["q13_lo35_both", "1.07", "1.55", "1.57", "2.47", "14.56"],
    ["q13_lo05_both", "2.97", "2.68 &starf;", "3.21", "3.41", "15.10"],
    ["fit1_lo35_both", "4.45", "4.66", "4.52", "5.33", "14.56"],
    ["fit1_lo05_both", "14.20", "14.24", "14.14", "15.54", "15.10"],
    ["fit1_desat_lam", "0.36", "0.78", "0.50", "1.28", "11.19"],
]
story.append(tbl(head, rows, [3.5 * cm] + [2.1 * cm] * 5))
story.append(p("Table 1 &mdash; median terminal regret (% of oracle, lower better), 20 seeds. "
               "greedy in bold-face column. &starf; marks the one config where an explorer "
               "(directed) beats greedy on median dollars (15/20 seeds, +$58k). fit1 = fit "
               "once, q13 = re-fit every 13 weeks; lo05/lo35 = drift-channel floor 0.05&times; / "
               "0.35&times;. fit1_lo05 starves greedy (14.2% regret) but freezes every model, "
               "so no one wins. spread is the naive-exploration floor.", CAP))
story.append(p(
    "The correction worth stating plainly: on single seeds this grid read as \"greedy wins "
    "everywhere.\" At 20 seeds that was too strong &mdash; q13_lo05 is a real, if slim, "
    "exploration win. But it is a knife-edge, and the smooth-ramp design is exactly why: a "
    "channel that ramps slowly from a low floor is one greedy either starts funding early "
    "(no blindness) or the loop is too frozen to exploit (fit-once). The clean win needs the "
    "change to land where greedy is not looking, while it can still learn. That is a "
    "change-point.", BODY))

story.append(PageBreak())

story.append(p("4. Change-point: the clean win", H2))
story.append(p(
    "We make the drifting channel start as the genuinely weakest arm (&beta; &asymp; 25, so "
    "greedy abandons it) and jump abruptly at week 18 &mdash; up to the strongest channel "
    "(&beta; &asymp; 1485) with de-saturation headroom opening. This is the \"change happens "
    "where greedy isn't looking\" case, motivated directly by the combinatorial-bandit + "
    "change-point line in the adaptive-MMM literature. We run it under weekly re-fit (the "
    "clean mechanism test) and quarterly re-fit (the realistic cadence).", BODY))
head = ["config (20 seeds)", "policy", "regret %", "extra $M", "wins/20", "greedy blind?"]
rows = [
    ["cp_weekly_lo05", "thompson", "8.70", "+0.84", "17/20", "289/600"],
    ["", "eps-greedy .10", "9.51", "+0.24", "12/20", ""],
    ["", "directed .10", "9.91", "+0.01", "10/20", ""],
    ["", "ucb k1.5", "13.52", "&minus;1.81", "3/20", ""],
    ["cp_q13_lo05", "thompson", "25.33", "+1.66", "15/20", "65/600"],
    ["", "eps-greedy .10", "27.24", "+1.34", "11/20", ""],
    ["", "directed .10", "26.97", "+0.51", "12/20", ""],
    ["", "ucb k1.5", "29.58", "&minus;1.48", "6/20", ""],
]
story.append(tbl(head, rows, [3.4 * cm, 2.9 * cm, 2.0 * cm, 2.0 * cm, 1.9 * cm, 2.2 * cm],
                 bold_col=1))
story.append(p("Table 2 &mdash; change-point results (greedy regret: 10.03% weekly, 29.27% "
               "quarterly). Thompson is the clear winner in both cadences, and the win is "
               "<i>larger</i> under quarterly re-fit (+$1.66M, 15/20), so it is not a "
               "weekly-only artifact. UCB loses badly here: at low &kappa; it over-funds "
               "high-variance channels the wrong way. \"greedy blind?\" is greedy's terminal "
               "spend on the drift channel of 600 &mdash; 65/600 under quarterly means it is "
               "nearly fully blind.", CAP))
story.append(Image("pp_winmap.png", width=15.2 * cm, height=7.1 * cm))
story.append(p("Figure 1 &mdash; best aim-driven explorer (Thompson, or directed in q13_lo05) "
               "vs greedy across settings; label is seed win-rate. Positive and green exactly "
               "where greedy is self-blinded and the loop is live (q13_lo05, both change-points); "
               "negative where the loop is dead (fit1_lo05) or blindness alone is not enough "
               "(many12, next section).", CAP))

story.append(p("5. Many channels: blindness is necessary, not sufficient", H2))
story.append(p(
    "The intuition that more channels means a bigger blind tail for greedy, hence more room "
    "for exploration, is testable. We scale to 12 channels with a weak tail channel (ch9, the "
    "weakest arm) drifting up under the standard smooth ramp. Greedy does go <b>fully blind</b> "
    "&mdash; 0/600 terminal spend on the drift channel &mdash; so the blind tail is real. But "
    "the result is a clean negative for the aim-driven explorers: only optimism-based "
    "<b>UCB</b> captures the tail (19/20, +$0.2M). Thompson wins <b>0/20</b> and the directed "
    "policy <b>1/20</b>.", BODY))
story.append(Image("pp_blind.png", width=15.2 * cm, height=6.0 * cm))
story.append(p("Figure 2 &mdash; greedy's terminal spend on the drifting channel (of 600) "
               "against whether an aim-driven explorer wins. many12 starves greedy to 0 yet "
               "aim-exploration loses, so self-blindness is necessary but not sufficient. The "
               "change must also be large and abrupt enough that a probe pays for itself; a "
               "slow ramp on 1 of 12 arms spreads probe budget too thin for a posterior-shaped "
               "policy to lock on, while UCB's blunt optimism still visits it.", CAP))
story.append(p(
    "This is worth stating as a result rather than hiding: <i>adding arms did not help the "
    "policies our thesis promotes.</i> The blind tail is necessary but the change on it has to "
    "be sharp enough to repay a probe. It also flags a real UCB-vs-Thompson split &mdash; the "
    "two disagree by regime (UCB loses the abrupt-jump change-point, wins the many-arm slow "
    "tail), which is itself a finding, not noise.", BODY))

story.append(PageBreak())

story.append(p("6. How hard to explore: a frontier, not a magic number", H2))
story.append(p(
    "If aggressive exploration captures changes faster, why not always crank it? Because the "
    "cost is paid every week, including quiet ones. We sweep exploration intensity &mdash; "
    "&epsilon; &isin; {.10, .20, .40}, directed rate &isin; {.10, .20, .40}, UCB &kappa; &isin; "
    "{1.5, 3.0} &mdash; on the change-point config (where speed pays) and on mild drift "
    "q13_lo05 (where it taxes).", BODY))
head = ["cp_weekly", "eps.10", "eps.20", "eps.40", "dir.10", "dir.20", "dir.40", "ucb1.5"]
rows = [
    ["extra $M", "+0.21", "+0.55", "+0.72", "+0.01", "+0.27", "+0.29", "&minus;2.14"],
    ["wks-to-capture", "23", "17.5", "8.5", "23", "22.5", "22", "22"],
    ["wins/20", "12", "14", "13", "10", "14", "11", "2"],
]
story.append(tbl(head, rows, [3.0 * cm] + [1.75 * cm] * 7, bold_col=0))
story.append(p("Table 3 &mdash; parameter sweep on cp_weekly (greedy baseline). Raising "
               "&epsilon; from .10 to .40 cuts weeks-to-capture from 23 to 8.5 and lifts extra "
               "earnings to +$0.72M. On mild drift q13_lo05 the same &epsilon;.40 goes the "
               "other way (&minus;$0.44M): the standing exploration tax on quiet weeks swamps "
               "the rare fast capture. The efficient middle is a moderate directed rate "
               "(dir.20: +$0.27M on cp_weekly, +$0.09M on mild drift &mdash; the only setting "
               "positive in both).", CAP))
story.append(Image("pp_frontier.png", width=15.2 * cm, height=6.6 * cm))
story.append(p("Figure 3 &mdash; left: on the change-point, faster capture (right on the "
               "reversed x-axis) buys more dollars. Right: on mild drift the same intensities "
               "mostly lose money. One honest surprise vs our prior: raw &epsilon;.40 beats "
               "the directed regret-cap on the change-point config, so \"aim dominates "
               "magnitude\" is not universal &mdash; it holds on mild drift, not on abrupt "
               "jumps. The defensible recommendation is a regime-matched rate (or a "
               "detect-and-burst trigger), not a single maximal &epsilon;.", CAP))

story.append(p("7. The precise claim", H2))
story.append(p(
    "<b>Adaptive exploration beats a re-fitting greedy budgeter exactly when greedy is denied "
    "the observations it would need to see a change coming &mdash; because it stopped funding "
    "the channel &mdash; while the learning loop stays live so exploration can act on what it "
    "collects, and the change is sharp enough that a probe repays its cost.</b> Three failure "
    "modes bound the win: greedy not blind (it funds and tracks the channel), loop dead "
    "(fit-once freezes everyone), and change too diffuse (many12 &mdash; blind tail, but the "
    "ramp is too gentle for a targeted probe to pay). The change-point on an abandoned channel "
    "sits squarely inside all three conditions, which is why it is the clean win.", LEAD))

story.append(p("8. Recommendations", H2))
story.append(p(
    "<b>1.</b> Lead with the change-point result: Thompson beats greedy 15/20 under the "
    "realistic quarterly cadence (+$1.66M), the strongest and most defensible win. "
    "<b>2.</b> Keep the two negatives in the paper, not the drawer &mdash; the fit-once freeze "
    "and the many-channel null both sharpen the boundary and pre-empt the obvious reviewer "
    "objections. "
    "<b>3.</b> Report exploration intensity as a frontier (Table 3) and recommend a "
    "regime-matched or detect-and-burst rate; do not tune a single &epsilon; to the "
    "config where it wins. "
    "<b>4.</b> Flag the UCB-vs-Thompson regime split as future work: a change-point detector "
    "(CUSUM / posterior-shift trigger) that bursts exploration only on detected breaks is the "
    "principled unifier and the natural next experiment.", BODY))
story.append(HRFlowable(width="100%", color=LINE, spaceBefore=8, spaceAfter=8))
story.append(p(
    "<i>Provenance.</i> All numbers are 20-seed medians from sweeps on Fly app "
    "mmm-153c2c80: baseline /home/appuser/sweep20, change-point + many-channel "
    "/home/appuser/sweep_extra, intensity frontier /home/appuser/sweep_params. Simulator and "
    "sweep drivers are committed alongside this document. Horizon was held at 52 weeks by "
    "design &mdash; a longer horizon amortizes exploration's upfront cost but only keeps paying "
    "under recurring change, so a 104-week recurring-change-point variant is the recommended "
    "follow-up rather than a longer single ramp.", CAP))

doc.build(story)
print("wrote exploration-mmm-paper.pdf")
