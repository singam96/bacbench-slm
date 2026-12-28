"""Three-way late fusion: does an embedding head add anything on top of the two gene-content models?

s = a*z_exact + b*z_card + c*z_head, with (a, b, c) on the simplex in steps of 0.25 (15 combinations), z-scored with validation
statistics. Two selections on validation macro AUPRC: the best mixture with c = 0 (gene content only) and the best overall.
Test is scored once for each. Output JSON per split/seed/head.
"""
import argparse
import csv
import itertools
import json

import numpy as np

from amr_fusion import macro, zscore

GRID = [(a / 4, b / 4, (4 - a - b) / 4) for a, b in itertools.product(range(5), repeat=2) if a + b <= 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--head-scores", required=True); ap.add_argument("--exact-scores", required=True); ap.add_argument("--card-scores", required=True)
    ap.add_argument("--mode", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = list(np.load(f"{a.emb}/genomes.npz", allow_pickle=False)["names"])
    split = json.load(open(a.split)); antibiotics = split["antibiotics"]
    table = {r["genome_name"]: r for r in csv.DictReader(open(a.labels, encoding="utf8"))}
    labels = np.array([[float(table[n][c]) if table[n][c] != "" else -1.0 for c in antibiotics] for n in names])
    pos = {n: i for i, n in enumerate(names)}
    val, test = (np.array([pos[n] for n in split[k]]) for k in ("val", "test"))
    zs = {}
    for key, f in (("exact", a.exact_scores), ("card", a.card_scores), ("head", a.head_scores)):
        d = np.load(f)
        zs[key] = (zscore(d["val"], d["val"]), zscore(d["val"], d["test"]))
    res = {}
    for w in GRID:
        sv = sum(wi * zs[k][0] for wi, k in zip(w, ("exact", "card", "head")))
        st = sum(wi * zs[k][1] for wi, k in zip(w, ("exact", "card", "head")))
        res[w] = (macro(sv, labels, val), macro(st, labels, test))
    two = [w for w in GRID if w[2] == 0.0]
    b2 = max(two, key=lambda w: res[w][0][1]); b3 = max(GRID, key=lambda w: res[w][0][1])
    out = {"mode": a.mode, "best_gene_only": list(b2), "best_three": list(b3),
           "gene_only_test": res[b2][1], "three_way_test": res[b3][1]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(a.mode, "gene-only", [round(x, 3) for x in res[b2][1][:2]], "three-way", [round(x, 3) for x in res[b3][1][:2]], b3)


if __name__ == "__main__":
    main()
