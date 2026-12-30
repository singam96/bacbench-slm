"""Figures for the revised paper: label prevalence (all labelled genomes) and attention-vs-CARD hit rates."""
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, no Type 3 fonts (IEEE PDF eXpress)
matplotlib.rcParams["ps.fonttype"] = 42
import numpy as np

labels_csv, names_npz, summary_dir, out_dir = sys.argv[1:5]
names = set(np.load(names_npz, allow_pickle=False)["names"])
rows = [r for r in csv.DictReader(open(labels_csv, encoding="utf8")) if r["genome_name"] in names]
abx = [c for c in rows[0] if c != "genome_name"]
stats = []
for c in abx:
    v = [r[c] for r in rows if r[c] != ""]
    if len(v) >= 100:
        n_r = sum(float(x) == 1 for x in v)
        stats.append((c, len(v), n_r, n_r / len(v)))
stats.sort(key=lambda s: -s[3])
fig, ax = plt.subplots(figsize=(6.4, 5.2))
y = np.arange(len(stats))[::-1]
cols = ["#1f77b4" if s[2] >= 50 else "#999999" for s in stats]
ax.barh(y, [s[3] for s in stats], color=cols)
ax.set_yticks(y)
ax.set_yticklabels([f"{s[0]} (n={s[1]})" for s in stats], fontsize=7.5)
ax.set_xlabel("Resistant fraction among tested genomes", fontsize=8.5)
ax.set_xlim(0, 1)
ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
fig.savefig(f"{out_dir}/label_prevalence_v2.pdf")
plt.close(fig)

att = json.load(open(f"{summary_dir}/attention_per_antibiotic.json"))
att = [a for a in att if a["runs"] >= 3]
att.sort(key=lambda a: -a["top10"])
fig, ax = plt.subplots(figsize=(6.4, 4.6))
y = np.arange(len(att))[::-1]
ax.barh(y, [a["top10"] for a in att], color="#2ca02c", label="Attention head: top-10 proteins contain a matching CARD gene")
ax.scatter([a["chance10"] for a in att], y, color="black", marker="|", s=90, label="Chance (random ranking)", zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([f"{a['antibiotic']} ({a['genomes']:.0f})" for a in att], fontsize=7.5)
ax.set_xlim(0, 1)
ax.set_xlabel("Fraction of resistant test genomes", fontsize=8.5)
ax.legend(fontsize=7, loc="lower right")
ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
fig.savefig(f"{out_dir}/attention_vs_card.pdf")
plt.close(fig)
print([(s[0], s[1], int(s[2])) for s in stats])
print(len(att), "antibiotics in attention figure")
