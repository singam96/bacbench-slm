"""Slide-only figure: macro AUROC / AUPRC with larger fonts than the paper figure.

Usage (from the repo root): python presentation/make_slide_figs.py results presentation
Writes presentation/macro_slide.pdf (Beamer) and presentation/img/macro_slide.png (pptx).
The paper's own figure (paper/figures/macro_metrics_v3.pdf) is left untouched.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

res, out = sys.argv[1:3]
seeds10 = json.load(open(f"{res}/v3/seeds_summary.json"))
v2 = json.load(open(f"{res}/v2/summary/summary.json"))["macro"]
fus = json.load(open(f"{res}/v3/fusion/summary_card_logreg.json"))
PALE, BLUE, ORANGE, GREEN = "#9ecae1", "#1f77b4", "#ff7f0e", "#2ca02c"
rows = [
    ("Mean pooling \u2020", PALE, lambda k, m: v2[f"{k}/mean"][f"test_{m}"]),
    ("BiLSTM \u2020", PALE, lambda k, m: v2[f"{k}/bilstm"][f"test_{m}"]),
    ("Transformer \u2020", PALE, lambda k, m: v2[f"{k}/transformer"][f"test_{m}"]),
    ("Attention, tuned", BLUE, lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["attn"]),
    ("1D CNN, tuned", BLUE, lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["cnn"]),
    ("Presence/absence", ORANGE, lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["exact"]),
    ("CARD genes", ORANGE, lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["card_logreg"]),
    ("Presence/absence + CARD", GREEN, lambda k, m: fus[f"{k}/exact"]["fused_tuned"][m]),
]
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, kind, title in zip(axes, ("random", "lineage"), ("Random split", "Lineage-aware split")):
    for off, metric in ((0.2, "auroc"), (-0.2, "auprc")):
        vals = [r[2](kind, metric) for r in rows]
        ax.barh(y + off, [v[0] for v in vals], height=0.38, xerr=[v[1] for v in vals], color=[r[1] for r in rows],
                alpha=1.0 if metric == "auroc" else 0.55, error_kw=dict(lw=0.9, capsize=2), edgecolor="white", linewidth=0.3)
        for yi, v in zip(y, vals):
            ax.text(v[0] + v[1] + 0.008, yi + off, f"{v[0]:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0.4, 1.09)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Macro test score (dark bar AUROC, light bar AUPRC)", fontsize=10)
    ax.tick_params(axis="x", labelsize=10)
axes[0].set_yticks(y)
axes[0].set_yticklabels([r[0] for r in rows], fontsize=11)
fig.text(0.01, 0.005, "\u2020 original training budget, 3 seeds; all other rows 10 seeds. Error bars: standard deviation over seeds.", fontsize=9, color="#555555")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{out}/macro_slide.pdf")
fig.savefig(f"{out}/img/macro_slide.png", dpi=190)
print("ok", fig.get_size_inches())
