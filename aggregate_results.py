"""Collect the v2 experiments (3 seeds x random / lineage-aware split x 5 heads + baselines) into tables and figures.

Reads  <root>/{random,lineage}_seed{N}/amr_metrics_esm2_35m_<head>.json   (amr_embed.py; test = held-out genomes)
       <root>/baselines/{kind}_seed{N}_{exact,card_logreg,card_rule}.json  (amr_baseline.py)
       <root>/attention/{kind}_seed{N}.json                                (amr_attention.py)
Writes <root>/summary/: summary.json, macro_table.tex, per_antibiotic_table.tex, macro_metrics_v2.pdf,
       per_antibiotic_heatmap_v2.pdf, and prints a short report.

Reported numbers are test-set means +/- standard deviation over seeds. For every run the test genomes were scored
once, with the weights of the epoch that was best on the validation genomes.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

HEADS = ["attn", "cnn", "transformer", "bilstm", "mean"]
HEAD_LABEL = {"attn": "Attention (gated MIL)", "cnn": "1D CNN", "transformer": "Transformer", "bilstm": "BiLSTM",
              "mean": "Mean pooling", "exact": "Presence/absence (exact proteins), logistic regression",
              "card_logreg": "CARD genes, logistic regression", "card_rule": "CARD gene lookup (rule, no training)"}
BASELINES = ["exact", "card_logreg", "card_rule"]
KINDS = ["random", "lineage"]


def load(root):
    runs = {}
    for kind in KINDS:
        for path in sorted(glob.glob(f"{root}/{kind}_seed*")):
            if not os.path.isdir(path) or path.endswith("baselines"):
                continue
            seed = int(path.rsplit("seed", 1)[1])
            for h in HEADS:
                f = f"{path}/amr_metrics_esm2_35m_{h}.json"
                if os.path.exists(f):
                    runs[(kind, seed, h)] = json.load(open(f))
    for f in sorted(glob.glob(f"{root}/baselines/*.json")):
        kind, rest = os.path.basename(f)[:-5].split("_seed")
        seed, feat = rest.split("_", 1)
        runs[(kind, int(seed), feat)] = json.load(open(f))
    return runs


def ms(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def bootstrap_half_width(scores, y, antibiotics, min_pos, n_boot=300, seed=0):
    """95% bootstrap half-width of the macro AUROC / AUPRC, resampling test genomes."""
    from amr_baseline import auroc, average_precision
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {"auroc": [], "auprc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, p = [], []
        for j in range(len(antibiotics)):
            t, s = y[idx, j], scores[idx, j]
            m = t >= 0
            t, s = t[m], s[m]
            if t.sum() >= min_pos and t.sum() < len(t):
                a.append(auroc(t, s))
                p.append(average_precision(t, s))
        if a:
            out["auroc"].append(np.mean(a))
            out["auprc"].append(np.mean(p))
    return {k: float((np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--emb", default=None, help="folder with genomes.npz (for bootstrap CIs)")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--splits", default=None)
    a = ap.parse_args()
    out_dir = f"{a.root}/summary"
    os.makedirs(out_dir, exist_ok=True)
    runs = load(a.root)
    methods = HEADS + BASELINES
    summary = {"macro": {}, "paired_vs_attention": {}, "val_vs_test": {}, "n_seeds": {}}

    for kind in KINDS:
        for m in methods:
            seeds = sorted(s for (k, s, mm) in runs if k == kind and mm == m)
            if not seeds:
                continue
            te = [runs[(kind, s, m)].get("test_macro", runs[(kind, s, m)].get("macro")) for s in seeds]
            va = [runs[(kind, s, m)].get("val_macro", runs[(kind, s, m)].get("macro")) for s in seeds]
            summary["macro"][f"{kind}/{m}"] = {
                "test_auroc": ms([t["auroc"] for t in te]), "test_auprc": ms([t["auprc"] for t in te]),
                "val_auroc": ms([v["auroc"] for v in va]), "val_auprc": ms([v["auprc"] for v in va]),
                "n_antibiotics": float(np.mean([t["n_evaluated"] for t in te])), "seeds": seeds,
                "best_epoch": [runs[(kind, s, m)].get("epoch") for s in seeds]}
            summary["val_vs_test"][f"{kind}/{m}"] = {
                "auprc_val_minus_test": ms([v["auprc"] - t["auprc"] for v, t in zip(va, te)])}
        base = {s: runs[(kind, s, "attn")]["test_macro"] for (k, s, mm) in runs if k == kind and mm == "attn"}
        for m in methods:
            if m == "attn":
                continue
            seeds = sorted(s for s in base if (kind, s, m) in runs)
            if not seeds:
                continue
            d = {k: [runs[(kind, s, m)].get("test_macro", runs[(kind, s, m)].get("macro"))[k] - base[s][k] for s in seeds]
                 for k in ("auroc", "auprc")}
            summary["paired_vs_attention"][f"{kind}/{m}"] = {
                k: {"mean_diff": ms(v)[0], "sd": ms(v)[1], "seeds_where_better_than_attention": int(sum(x > 0 for x in v)),
                    "n_seeds": len(v)} for k, v in d.items()}

    if a.emb and a.labels and a.splits:              # bootstrap half-widths from saved test scores
        z = np.load(f"{a.emb}/genomes.npz", allow_pickle=False)
        names = list(z["names"])
        table = {r["genome_name"]: r for r in csv.DictReader(open(a.labels, encoding="utf8"))}
        pos = {n: i for i, n in enumerate(names)}
        hw = {}
        for (kind, seed, h), r in runs.items():
            f = f"{a.root}/{kind}_seed{seed}/test_scores_esm2_35m_{h}.npy"
            if h not in HEADS or not os.path.exists(f):
                continue
            sp = json.load(open(f"{a.splits}/{kind}_seed{seed}.json"))
            ab = sp["antibiotics"]
            y = np.array([[float(table[n][c]) if table[n][c] != "" else -1.0 for c in ab] for n in sp["test"]])
            hw.setdefault(f"{kind}/{h}", []).append(bootstrap_half_width(np.load(f), y, ab, 10))
        summary["bootstrap_95_half_width"] = {k: {m: float(np.mean([x[m] for x in v])) for m in ("auroc", "auprc")}
                                              for k, v in hw.items()}

    att = {}
    att_rows = {}
    for tag, folder in (("all_card_genes", "attention"), ("variable_card_genes", "attention_variable")):
        for kind in KINDS:
            fs = sorted(glob.glob(f"{a.root}/{folder}/{kind}_seed*.json"))
            if not fs:
                continue
            rs = [json.load(open(f)) for f in fs]
            att[f"{tag}/{kind}"] = {
                "class_matching": {k: ms([r["class_matching"]["macro"][k] for r in rs]) for k in rs[0]["class_matching"]["macro"]},
                "any_card_hit": {k: ms([r["any_card_hit"]["macro"][k] for r in rs]) for k in rs[0]["any_card_hit"]["macro"]},
                "n_runs": len(rs)}
            if tag == "variable_card_genes":
                for r in rs:
                    for x in r["class_matching"]["per_antibiotic"]:
                        att_rows.setdefault(x["antibiotic"], []).append(x)
    if att_rows:
        out = []
        for ab, xs in att_rows.items():
            out.append({"antibiotic": ab, "runs": len(xs), "genomes": float(np.mean([x["n_genomes"] for x in xs])),
                        "top10": float(np.mean([x["top10"] for x in xs])), "chance10": float(np.mean([x["chance10"] for x in xs])),
                        "median_best_rank_pct": float(np.mean([x["median_best_rank_percentile"] for x in xs]))})
        out.sort(key=lambda r: -r["top10"])
        json.dump(out, open(f"{out_dir}/attention_per_antibiotic.json", "w"), indent=1)
    summary["attention_vs_card"] = att
    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=1)

    # ---- LaTeX: macro table ----
    def cell(x):
        return f"{x[0]:.3f}\\,$\\pm$\\,{x[1]:.3f}"
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "& \\multicolumn{2}{c}{Random split} & \\multicolumn{2}{c}{Lineage-aware split} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Method & AUROC & AUPRC & AUROC & AUPRC \\\\", "\\midrule"]
    for m in methods:
        if m == "exact":
            lines.append("\\midrule")
        cells = []
        for kind in KINDS:
            r = summary["macro"].get(f"{kind}/{m}")
            cells += [cell(r["test_auroc"]), cell(r["test_auprc"])] if r else ["--", "--"]
        lines.append(f"{HEAD_LABEL[m]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(f"{out_dir}/macro_table.tex", "w").write("\n".join(lines) + "\n")

    # ---- LaTeX: per-antibiotic table (random split, test, mean over seeds) ----
    per = {}
    for (kind, seed, m), r in runs.items():
        if kind != "random" or m not in methods:
            continue
        for row in r.get("test_per_antibiotic", []):
            if row.get("auroc") is not None:
                per.setdefault(row["antibiotic"], {}).setdefault(m, []).append(row["auroc"])
                per[row["antibiotic"]].setdefault("n", []).append(row["n"]) if m == "attn" else None
                per[row["antibiotic"]].setdefault("nR", []).append(row["n_resistant"]) if m == "attn" else None
    rows = [(ab, d) for ab, d in per.items() if d.get("nR") and np.mean(d["nR"]) >= 10]
    rows.sort(key=lambda r: -np.mean(r[1]["nR"]))
    show = HEADS + ["exact", "card_rule"]
    t = ["\\begin{tabular}{lrr" + "c" * len(show) + "}", "\\toprule",
         "Antibiotic & $n$ & $n_R$ & Attn & CNN & Transf. & BiLSTM & Mean & Pres./abs. & CARD rule \\\\", "\\midrule"]
    for ab, d in rows:
        vals = {m: np.mean(d[m]) if m in d else None for m in show}
        best = max(v for m, v in vals.items() if v is not None and m in HEADS)
        cells = []
        for m in show:
            v = vals[m]
            s = "--" if v is None else (f"\\textbf{{{v:.3f}}}" if m in HEADS and abs(v - best) < 1e-12 else f"{v:.3f}")
            cells.append(s)
        t.append(f"{ab} & {np.mean(d['n']):.0f} & {np.mean(d['nR']):.0f} & " + " & ".join(cells) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    open(f"{out_dir}/per_antibiotic_table.tex", "w").write("\n".join(t) + "\n")
    json.dump({ab: {m: float(np.mean(v)) for m, v in d.items()} for ab, d in per.items()},
              open(f"{out_dir}/per_antibiotic_mean_auroc.json", "w"), indent=1)

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
    colors = {"auroc": "#1f77b4", "auprc": "#ff7f0e"}
    for ax, kind in zip(axes, KINDS):
        ms_ = [m for m in methods if f"{kind}/{m}" in summary["macro"]]
        ypos = np.arange(len(ms_))[::-1]
        for off, metric in ((0.2, "auroc"), (-0.2, "auprc")):
            vals = [summary["macro"][f"{kind}/{m}"][f"test_{metric}"] for m in ms_]
            ax.barh(ypos + off, [v[0] for v in vals], height=0.38, xerr=[v[1] for v in vals], color=colors[metric],
                    label=metric.upper(), error_kw={"elinewidth": 0.8, "capsize": 2})
        ax.set_yticks(ypos)
        ax.set_yticklabels([{"exact": "Pres./abs. logreg", "card_logreg": "CARD logreg", "card_rule": "CARD rule"}.get(m, HEAD_LABEL[m]) for m in ms_],
                           fontsize=7.5)
        ax.set_title({"random": "Random split", "lineage": "Lineage-aware split"}[kind], fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Macro score on held-out test genomes (mean $\\pm$ sd, 3 seeds)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out_dir}/macro_metrics_v2.pdf")
    plt.close(fig)

    # ---- report ----
    print(f"{'method':<58}{'split':<9}{'test AUROC':>16}{'test AUPRC':>16}{'val AUPRC':>16}{'n_ab':>6}")
    for kind in KINDS:
        for m in methods:
            r = summary["macro"].get(f"{kind}/{m}")
            if r:
                print(f"{HEAD_LABEL[m]:<58}{kind:<9}{cell(r['test_auroc']).replace(chr(92) + ',', '').replace('$' + chr(92) + 'pm$', '+-'):>16}"
                      f"{cell(r['test_auprc']).replace(chr(92) + ',', '').replace('$' + chr(92) + 'pm$', '+-'):>16}"
                      f"{r['val_auprc'][0]:>16.3f}{r['n_antibiotics']:>6.1f}")
    print("\npaired vs attention:", json.dumps(summary["paired_vs_attention"], indent=1))
    print("\nattention vs CARD:", json.dumps(att, indent=1))


if __name__ == "__main__":
    main()
