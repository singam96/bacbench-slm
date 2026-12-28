"""Late fusion of a trained embedding head with a gene-content logistic regression (numpy only).

For one split/seed: loads the head's val/test logits (`amr_head_scores.py`) and the baseline's val/test scores
(`amr_baseline.py` writes `*_scores.npz`), standardises both per antibiotic with validation statistics, and mixes them
    fused = w * z_head + (1 - w) * z_baseline,   w in {0, .25, .5, .75, 1}
w is chosen on validation macro AUPRC; the test set is scored once. Also reports the fixed w = 0.5.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from amr_baseline import auroc, average_precision

WS = [0.0, 0.25, 0.5, 0.75, 1.0]


def macro(scores, labels, idx, min_pos=10):
    ra, rp = [], []
    for j in range(scores.shape[1]):
        y = labels[idx, j]
        ok = y >= 0
        y, s = y[ok], scores[ok, j]
        if y.sum() >= min_pos and (1 - y).sum() > 0 and not np.isnan(s).any():
            ra.append(auroc(y, s)); rp.append(average_precision(y, s))
    return float(np.mean(ra)), float(np.mean(rp)), len(ra)


def zscore(ref, x):
    mu, sd = np.nanmean(ref, 0), np.nanstd(ref, 0)
    return (x - mu) / np.where(sd > 1e-9, sd, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="folder with genomes.npz (genome order)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head-scores", required=True, help="npz from amr_head_scores.py")
    ap.add_argument("--baseline-scores", required=True, help="npz from amr_baseline.py")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(f"{a.emb}/genomes.npz", allow_pickle=False)
    names = list(z["names"])
    split = json.load(open(a.split)); antibiotics = split["antibiotics"]
    table = {r["genome_name"]: r for r in csv.DictReader(open(a.labels, encoding="utf8"))}
    labels = np.array([[float(table[n][c]) if table[n][c] != "" else -1.0 for c in antibiotics] for n in names])
    pos = {n: i for i, n in enumerate(names)}
    val, test = (np.array([pos[n] for n in split[k]]) for k in ("val", "test"))
    h, b = np.load(a.head_scores), np.load(a.baseline_scores)
    hv, ht, bv, bt = h["val"], h["test"], b["val"], b["test"]
    hz_v, hz_t = zscore(hv, hv), zscore(hv, ht)
    bz_v, bz_t = zscore(bv, bv), zscore(bv, bt)
    res = {}
    for w in WS:
        res[w] = {"val": macro(w * hz_v + (1 - w) * bz_v, labels, val), "test": macro(w * hz_t + (1 - w) * bz_t, labels, test)}
    best = max(WS, key=lambda w: res[w]["val"][1])
    out = {"mode": a.mode, "best_w": best, "by_w": {str(w): res[w] for w in WS},
           "fused_tuned": res[best]["test"], "fused_half": res[0.5]["test"], "head_only": res[1.0]["test"], "baseline_only": res[0.0]["test"]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{a.mode} best w={best}: head {res[1.0]['test'][:2]} base {res[0.0]['test'][:2]} fused {res[best]['test'][:2]} half {res[0.5]['test'][:2]}", flush=True)


if __name__ == "__main__":
    main()
