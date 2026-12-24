"""Static figures from the stored results. Palette: validated reference order, light surface."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from churn_retention.ranking import BANDS, CAPACITIES
from churn_retention.segmentation import NAMES, ORDER

ROOT = Path(__file__).parents[1]
R, T, F = ROOT / "results" / "cross_validation", ROOT / "results" / "final_test", ROOT / "figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLUES = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0})
REF = dict(color=INK2, lw=1.5, ls=(0, (4, 2.7)))
def save(fig, name, title, y=1.0):
    fig.suptitle(title, x=0.01, y=y, ha="left", va="bottom", fontsize=13, fontweight="bold"); fig.savefig(F / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)

m = pd.read_csv(R / "capacity_metrics.csv"); test = pd.read_csv(T / "capacity_metrics.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True); x = np.arange(4)
show = ["Risk model", "Rule B (lookup table)", "Rule A (contract, tenure)"]
for a, src, t in zip(ax, (m, test), ("Cross-validation, 5,634 customers", "Held-out test, 1,409 customers")):
    for j, k in enumerate(show):
        d = src[src.method == k].sort_values("capacity"); p = x + (j - 1) * .16
        a.vlines(p, d.precision_lo * 100, d.precision_hi * 100, color=S[j], lw=2); a.plot(p, d.precision * 100, "o", ms=8, color=S[j], mec="white", mew=1.5, label=k)
        if j == 0:
            for u, v, h in zip(p, d.precision * 100, d.precision_hi * 100): a.text(u, h + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=9)
    a.plot(x, src[src.method == "Random"].sort_values("capacity").precision * 100, **REF, label="Random contact"); a.set_xticks(x, [f"{c:.0%}" for c in CAPACITIES]); a.set_ylim(0, 100); a.yaxis.set_major_formatter("{x:.0f}%"); a.set_title(t); a.set_xlabel("Contact capacity (share of customers)"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Contacted customers who churned")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
save(fig, "capacity", "At 20% capacity the risk model beats a strong lookup table; at 33% they are level")

z = pd.read_csv(R / "matrix_segment_band.csv"); fig, a = plt.subplots(figsize=(8.6, 3.9), layout="constrained"); a.grid(False)
for i, s in enumerate(ORDER):
    for j, b in enumerate(BANDS):
        c = z[(z.segment == s) & (z.band == b)].iloc[0]; ok = c.interpret
        a.add_patch(plt.Rectangle((j + .015, i + .02), .97, .96, fc=BLUES(c.churn_rate / .8) if ok else "#f2f2f2", ec="none"))
        ink = "white" if ok and c.churn_rate > .3 else INK
        a.text(j + .5, i + .42, f"{c.churn_rate:.0%}" if ok else "too few", ha="center", va="center", color=ink, fontsize=13 if ok else 10, fontweight="bold" if ok else None)
        a.text(j + .5, i + .74, f"{c.customers:,} customers", ha="center", va="center", color=ink, fontsize=8.5)
a.set(xlim=(0, 4), ylim=(4, 0)); a.set_xticks(np.arange(4) + .5, BANDS); a.set_yticks(np.arange(4) + .5, [NAMES[s] for s in ORDER]); a.set_xlabel("Risk score band"); [v.set_visible(False) for v in a.spines.values()]
save(fig, "risk_segment_matrix", "Observed churn rate by segment and risk band (cross-validation)")

k = ["Segment churn rate only", "Rule A (contract, tenure)", "Rule B (lookup table)", "Diagnostic: 3 clustering variables", "Risk model", "Diagnostic: risk model + segment"]
d = m[m.capacity == .20].set_index("method").loc[k]; fig, a = plt.subplots(figsize=(8.6, 3.7), layout="constrained"); y = np.arange(len(k))
a.barh(y, d.recall * 100, height=.5, color=[S[0] if q == "Risk model" else "#9dc8f7" for q in k]); a.hlines(y, d.recall_lo * 100, d.recall_hi * 100, color=INK, lw=1.5)
for i, (v, h) in enumerate(zip(d.recall * 100, d.recall_hi * 100)): a.text(h + .8, i, f"{v:.0f}%", va="center")
a.axvline(20, **REF); a.text(20.5, len(k) - .45, "Random: 20%", color=INK2, fontsize=9, va="center"); a.set_yticks(y, k); a.set_ylim(-.5, len(k) - .2); a.set_xlim(0, 62); a.xaxis.set_major_formatter("{x:.0f}%"); a.grid(axis="y", visible=False); a.set_xlabel("Churners reached when contacting 20% of customers (95% interval)")
save(fig, "supervised_vs_unsupervised", "Segments alone find fewer churners, and do not improve the risk ranking")

g = pd.read_csv(R / "segment_summary.csv").set_index("segment"); fig, a = plt.subplots(figsize=(8.6, 3.3), layout="constrained"); a.grid(False); labs = ["All customers"] + [f"Top {c:.0%}" for c in CAPACITIES[::-1]]
left = np.zeros(5)
for j, s in enumerate(ORDER):
    v = np.array([g.share[s]] + [g[f"list_share@{c:g}"][s] for c in CAPACITIES[::-1]]) * 100
    a.barh(range(5), v, left=left, height=.55, color=S[j], ec="white", lw=2, label=NAMES[s])
    for i, q in enumerate(v):
        if q >= 6: a.text(left[i] + q / 2, i, f"{q:.0f}%", ha="center", va="center", color="#0b0b0b" if j else "white", fontsize=9)
    left += v
a.set_yticks(range(5), labs); a.invert_yaxis(); a.set_xticks([]); [v.set_visible(False) for v in a.spines.values()]; fig.legend(loc="outside lower center", ncol=2)
save(fig, "list_composition", "The shorter the list, the more it concentrates in one segment")

e = pd.read_csv(R / "feature_groups.csv").iloc[::-1]; fig, a = plt.subplots(figsize=(8.6, 4), layout="constrained"); y = np.arange(len(e))
for off, col, lab, c in ((.19, "permutation_auc_drop", "Group shuffled in held-out data", S[0]), (-.19, "refit_auc_drop", "Group removed and model refitted", S[1])):
    a.barh(y + off, e[col], height=.34, color=c, label=lab)
    for i, v in enumerate(e[col]): a.text(v + .001, i + off, f"{v:.3f}", va="center", fontsize=9)
a.set_yticks(y, e.group); a.grid(axis="y", visible=False); a.set_xlabel("Loss in ROC-AUC"); a.set_xlim(0, .09); a.legend(loc="lower right")
save(fig, "feature_groups", "Tenure matters most; related groups can partly replace each other")

c = pd.read_csv(R / "calibration_deciles.csv") ; fig, a = plt.subplots(figsize=(5.4, 5), layout="constrained")
a.plot([0, 80], [0, 80], **REF); a.text(44, 39, "Perfect calibration", color=INK2, fontsize=9, rotation=45, rotation_mode="anchor", va="top")
a.vlines(c.predicted * 100, c.lo * 100, c.hi * 100, color=S[0], lw=2); a.plot(c.predicted * 100, c.observed * 100, "o", ms=8, color=S[0], mec="white", mew=1.5)
a.set(xlim=(0, 82), ylim=(0, 82), aspect="equal", xlabel="Mean predicted risk in decile", ylabel="Observed churn rate (95% interval)"); a.xaxis.set_major_formatter("{x:.0f}%"); a.yaxis.set_major_formatter("{x:.0f}%")
save(fig, "calibration", "Risk is understated in the top two deciles")
