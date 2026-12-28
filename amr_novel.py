"""Where could embeddings beat exact-match gene content? Resistant test genomes whose resistance proteins were never seen in training.

For each resistant test genome and antibiotic we look at the genome's CARD-annotated proteins of a matching drug class
(`amr_baseline.DRUG_CLASSES`). The pair is
Exact-match presence/absence has no feature for a novel protein; a model that reads the protein sequence in principle could
recognise it. For each model we fix the threshold on validation genomes (95% specificity among susceptible genomes) and report
the share of resistant test genomes called resistant (sensitivity) in each group, plus the AUROC of the group against all
susceptible test genomes. Numpy only; scores come from amr_head_scores.py (heads) and amr_baseline.py (`*_scores.npz`).

A CARD gene counts as a resistance determinant here only if it is carried (in any version) by at most half of all genomes; this drops
the near-universal efflux genes whose many sequence variants would otherwise make every genome look "familiar". A pair is
  novel     - it has at least one determinant protein, and none of them occurs in any training genome
  rare      - the best-known determinant protein occurs in 1 or 2 training genomes
  familiar  - at least one determinant protein occurs in 3 or more training genomes
  no_card   - no determinant protein at all (mutation-driven resistance, other genes)

Usage: python amr_novel.py --emb emb_dir --labels binary_labels.csv --card card_hits.tsv --splits results/v2/splits \
           --heads results/v2/head_scores --baselines results/v2/baselines --out results/v2/novel
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from amr_baseline import DRUG_CLASSES, auroc

MODELS = {"attn": ("head", "attn"), "cnn": ("head", "cnn"),
          "exact": ("base", "exact"), "card_logreg": ("base", "card_logreg")}
SPEC = 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--card", required=True)
    ap.add_argument("--splits", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--baselines", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-gene-frac", type=float, default=0.5); ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = np.load(f"{a.emb}/genomes.npz", allow_pickle=False)
    names, off, flat = list(z["names"]), z["offsets"], z["flat"]
    n_prot = int(flat.max()) + 1
    table = {r["genome_name"]: r for r in csv.DictReader(open(a.labels, encoding="utf8"))}
    classes, aro_of = {}, {}
    for r in csv.DictReader(open(a.card, encoding="utf8"), delimiter="\t"):
        classes[int(r["protein_id"])] = {c.strip() for c in r["drug_classes"].split(";")}
        aro_of[int(r["protein_id"])] = r["aro"]
    aros = sorted(set(aro_of.values())); aidx = {x: i for i, x in enumerate(aros)}
    amap = np.full(n_prot, -1, dtype=np.int32)
    for p, x in aro_of.items():
        amap[p] = aidx[x]
    carried = np.zeros(len(aros))
    for g in range(len(names)):
        v = amap[flat[off[g]:off[g + 1]]]
        carried[np.unique(v[v >= 0])] += 1
    variable = (carried / len(names)) <= a.max_gene_frac
    drug_mask = {}
    for ab, want in DRUG_CLASSES.items():
        m = np.zeros(n_prot, dtype=bool)
        for p, cs in classes.items():
            if cs & set(want) and variable[amap[p]]:
                m[p] = True
        drug_mask[ab] = m
    pos = {n: i for i, n in enumerate(names)}
    results, records = {}, []
    for kind in ("random", "lineage"):
        for seed in [int(x) for x in a.seeds.split(',')]:
            split = json.load(open(f"{a.splits}/{kind}_seed{seed}.json")); abx = split["antibiotics"]
            tr = [pos[n] for n in split["train"]]
            count = np.zeros(n_prot, dtype=np.int32)
            for g in tr:
                count[flat[off[g]:off[g + 1]]] += 1
            val = np.array([pos[n] for n in split["val"]]); test = [pos[n] for n in split["test"]]
            y = lambda idx, j: np.array([float(table[names[g]][abx[j]]) if table[names[g]][abx[j]] != "" else -1.0 for g in idx])
            sc = {}
            for m, (src, tag) in MODELS.items():
                d = np.load(f"{a.heads}/{kind}_seed{seed}_{tag}.npz") if src == "head" else np.load(f"{a.baselines}/{kind}_seed{seed}_{tag}_scores.npz")
                sc[m] = (d["val"], d["test"])
            for j, ab in enumerate(abx):
                if ab not in drug_mask:
                    continue
                yv, yt = y(val, j), y(test, j)
                if (yv == 0).sum() < 20 or (yv == 1).sum() < 5:
                    continue
                grp = np.full(len(test), "", dtype=object)
                for i, g in enumerate(test):
                    if yt[i] != 1:
                        continue
                    ids = flat[off[g]:off[g + 1]]
                    rel = ids[drug_mask[ab][ids]]
                    grp[i] = "no_card" if len(rel) == 0 else ("novel" if count[rel].max() == 0 else ("rare" if count[rel].max() <= 2 else "familiar"))
                for i in np.flatnonzero(grp != ""):
                    records.append({"kind": kind, "seed": seed, "antibiotic": ab, "genome": names[test[i]], "group": str(grp[i]),
                                    **{f"hit_{m}": (None if np.isnan(sc[m][0][:, j]).any() else bool(sc[m][1][i, j] > np.quantile(sc[m][0][:, j][yv == 0], SPEC)))
                                       for m in MODELS}})
                for m in MODELS:
                    sv, st = sc[m][0][:, j], sc[m][1][:, j]
                    if np.isnan(sv).any() or np.isnan(st).any():
                        continue
                    thr = np.quantile(sv[yv == 0], SPEC)
                    neg = st[yt == 0]
                    rec = results.setdefault((kind, m), {"spec": [], "per": {}})
                    rec["spec"].append(float((neg <= thr).mean()))
                    for gname in ("novel", "rare", "familiar", "no_card"):
                        sel = grp == gname
                        if sel.sum() == 0:
                            continue
                        p = rec["per"].setdefault(gname, {"hit": 0, "n": 0, "auc": [], "auc_w": [], "by_seed": {}})
                        p["hit"] += int((st[sel] > thr).sum()); p["n"] += int(sel.sum())
                        p["by_seed"].setdefault(seed, [0, 0]); p["by_seed"][seed][0] += int((st[sel] > thr).sum()); p["by_seed"][seed][1] += int(sel.sum())
                        if sel.sum() >= 5 and len(neg) >= 5:
                            p["auc"].append(auroc(np.r_[np.ones(sel.sum()), np.zeros(len(neg))], np.r_[st[sel], neg])); p["auc_w"].append(int(sel.sum()))
    out = {}
    for (kind, m), rec in results.items():
        o = {"mean_specificity": float(np.mean(rec["spec"]))}
        for g, p in rec["per"].items():
            o[g] = {"n": p["n"], "sensitivity": p["hit"] / max(p["n"], 1),
                    "by_seed": {s: v[0] / v[1] for s, v in p["by_seed"].items() if v[1]},
                    "auroc": float(np.average(p["auc"], weights=p["auc_w"])) if p["auc"] else None, "n_auroc_antibiotics": len(p["auc"])}
        out[f"{kind}/{m}"] = o
    json.dump(out, open(f"{a.out}/novel_summary.json", "w"), indent=1)
    json.dump(records, open(f"{a.out}/novel_records.json", "w"))
    for kind in ("random", "lineage"):
        print(f"== {kind} split (pooled over seeds; threshold = {int(SPEC*100)}% specificity on validation)")
        for m in MODELS:
            o = out.get(f"{kind}/{m}")
            if o:
                print(f"{m:12s} spec {o['mean_specificity']:.3f} | " + " | ".join(
                    f"{g} n={o[g]['n']:4d} sens {o[g]['sensitivity']:.3f} auc {o[g]['auroc'] if o[g]['auroc'] is None else round(o[g]['auroc'],3)}" for g in ("familiar", "rare", "novel", "no_card") if g in o))


if __name__ == "__main__":
    main()
