"""Regenerate gem dollars_bar.png from VERIFIED 20-seed medians (not the single
featured run). Matches the committed harder-regime figure style: plain white bg,
C0/C1/C3 bars, bold $ labels on top."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("/home/appuser/results_gem/sweep_summary.json"))
agg = d["agg"]
pols = ["thompson", "eps-greedy 0.10", "directed 0.10"]
labels = ["thompson", "eps-greedy 0.10", "directed 0.10"]
vals = [agg[p]["median_extra_vs_greedy_usd"] / 1e6 for p in pols]
cols = ["C0", "C1", "C3"]

fig, ax = plt.subplots(figsize=(10, 5.6))
bars = ax.bar(labels, vals, color=cols)
for b, v in zip(bars, vals):
    ax.annotate(f"$+{v:.2f}M", xy=(b.get_x() + b.get_width() / 2, v),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("extra revenue vs greedy, $M/yr", fontsize=12)
ax.set_title("Dollars: what exploration earns over greedy in the trapped regime "
             "(20-seed medians)", fontsize=14, fontweight="bold")
ax.set_ylim(0, max(vals) * 1.12)
fig.tight_layout()
fig.savefig("/home/appuser/results_gem/dollars_bar.png", dpi=110)
print("wrote dollars_bar.png  vals(M):", {p: round(v, 2) for p, v in zip(pols, vals)})
