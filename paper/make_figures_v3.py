"""Macro AUROC / AUPRC figure for the ten-seed protocol.

Heads trained with the tuned configuration and ten seeds (attention, CNN), gene-content baselines (ten seeds), their fusion, and
the heads that were not retuned (original 30-epoch budget, three seeds, hatched).
Usage: python paper/make_figures_v3.py results paper/figures
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res, out = sys.argv[1:3]
slide = len(sys.argv) > 3 and sys.argv[3] == "slide"
seeds10 = json.load(open(f"{res}/v3/seeds_summary.json"))
v2 = json.load(open(f"{res}/v2/summary/summary.json"))["macro"]
fus = json.load(open(f"{res}/v3/fusion/summary_card_logreg.json"))
rows = [  # label, colour, hatch, getter(kind, metric) -> (mean, sd)
    ("Mean pooling (3 seeds, original budget)", "#9ecae1", "//", lambda k, m: v2[f"{k}/mean"][f"test_{m}"]),
    ("BiLSTM (3 seeds, original budget)", "#9ecae1", "//", lambda k, m: v2[f"{k}/bilstm"][f"test_{m}"]),
    ("Transformer (3 seeds, original budget)", "#9ecae1", "//", lambda k, m: v2[f"{k}/transformer"][f"test_{m}"]),
    ("Attention, tuned (10 seeds)", "#1f77b4", "", lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["attn"]),
    ("1D CNN, tuned (10 seeds)", "#1f77b4", "", lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["cnn"]),
    ("Presence/absence (10 seeds)", "#ff7f0e", "", lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["exact"]),
    ("CARD genes (10 seeds)", "#ff7f0e", "", lambda k, m: seeds10[f"{k}/{m}"]["mean_sd"]["card_logreg"]),
    ("Presence/absence + CARD genes (10 seeds)", "#2ca02c", "", lambda k, m: fus[f"{k}/exact"]["fused_tuned"][m]),
]
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.5) if slide else (7.4, 3.5), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, kind, title in zip(axes, ("random", "lineage"), ("Random split", "Lineage-aware split")):
    for off, metric, name in ((0.2, "auroc", "AUROC"), (-0.2, "auprc", "AUPRC")):
        vals = [r[3](kind, metric) for r in rows]
        ax.barh(y + off, [v[0] for v in vals], height=0.38, xerr=[v[1] for v in vals], color=[r[1] for r in rows], hatch=None,
                alpha=1.0 if metric == "auroc" else 0.55, error_kw=dict(lw=0.8, capsize=1.5), edgecolor="white", linewidth=0.3)
        for yi, v, r in zip(y, vals, rows):
            ax.text(v[0] + v[1] + 0.006, yi + off, f"{v[0]:.2f}", va="center", fontsize=6)
    ax.set_xlim(0.4, 1.02)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Macro test score (dark AUROC, light AUPRC)", fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
axes[0].set_yticks(y)
axes[0].set_yticklabels([r[0] for r in rows], fontsize=6.8)
fig.tight_layout()
fig.savefig(f"{out}/macro_metrics_v3.pdf")
if slide:
    fig.savefig(f"{out}/macro_metrics_v3.png", dpi=190)
print("ok")
