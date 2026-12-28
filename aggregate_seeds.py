"""Ten-seed comparison of the (tuned) embedding heads with the gene-content baselines, paired by split/seed.

Reads head metrics from <heads_root>/<kind>_seed<s>/amr_metrics_esm2_35m_<head>.json and baseline metrics from
<base_root>/<kind>_seed<s>_<exact|card_logreg>.json (test macro AUROC / AUPRC, one value per seed).
Prints mean +- sd over seeds, and for each head vs each baseline the mean paired difference, the number of seeds where the head is
better, and a paired t-test p-value. Writes <out>.

Usage: python aggregate_seeds.py results/v3/seeds results/v2/baselines results/v3/seeds_summary.json [label]
"""
import json
import os
import sys

import numpy as np
from scipy import stats

heads_root, base_root, out_path = sys.argv[1:4]
HEADS = ["attn", "cnn"]
BASES = ["exact", "card_logreg"]
SEEDS = range(10)


def head_val(kind, s, h, m):
    f = f"{heads_root}/{kind}_seed{s}/amr_metrics_esm2_35m_{h}.json"
    return json.load(open(f))["test_macro"][m] if os.path.exists(f) else None


def base_val(kind, s, b, m):
    f = f"{base_root}/{kind}_seed{s}_{b}.json"
    return json.load(open(f))["test_macro"][m] if os.path.exists(f) else None


res = {}
for kind in ("random", "lineage"):
    for m in ("auroc", "auprc"):
        vals = {}
        for s in SEEDS:
            row = {h: head_val(kind, s, h, m) for h in HEADS}
            row.update({b: base_val(kind, s, b, m) for b in BASES})
            if all(v is not None for v in row.values()):
                vals[s] = row
        seeds = sorted(vals)
        r = {"seeds": seeds, "mean_sd": {}, "paired": {}}
        for k in HEADS + BASES:
            x = np.array([vals[s][k] for s in seeds])
            r["mean_sd"][k] = [float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0]
        for h in HEADS:
            for b in BASES:
                d = np.array([vals[s][h] - vals[s][b] for s in seeds])
                p = float(stats.ttest_1samp(d, 0.0).pvalue) if len(d) > 2 else None
                r["paired"][f"{h}-{b}"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                                           "head_better_in": int((d > 0).sum()), "n": len(d), "p_ttest": p}
        res[f"{kind}/{m}"] = r
json.dump(res, open(out_path, "w"), indent=1)
for key, r in res.items():
    print(f"== {key} ({len(r['seeds'])} seeds)  " + "  ".join(f"{k} {v[0]:.3f}+-{v[1]:.3f}" for k, v in r["mean_sd"].items()))
    for k, v in r["paired"].items():
        print(f"   {k:22s} diff {v['mean']:+.3f} (sd {v['sd']:.3f})  head better in {v['head_better_in']}/{v['n']}  p={v['p_ttest'] if v['p_ttest'] is None else round(v['p_ttest'], 4)}")
