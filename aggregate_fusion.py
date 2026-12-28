"""Summarise results/v2/fusion/*.json: mean ± sd over seeds for head, baseline and fused scores, plus paired gains."""
import glob
import json
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results/v2"
base = sys.argv[2] if len(sys.argv) > 2 else "card_logreg"
out = {}
for kind in ("random", "lineage"):
    for m in ("attn", "transformer", "cnn", "exact"):
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/fusion/{kind}_seed*_{m}_{base}.json"))]
        if not runs:
            continue
        g = lambda key, i: np.array([r[key][i] for r in runs])
        row = {"n_seeds": len(runs), "best_w": [r["best_w"] for r in runs]}
        for key in ("head_only", "baseline_only", "fused_tuned", "fused_half"):
            row[key] = {"auroc": [float(g(key, 0).mean()), float(g(key, 0).std(ddof=1))],
                        "auprc": [float(g(key, 1).mean()), float(g(key, 1).std(ddof=1))]}
        for key in ("fused_tuned", "fused_half"):
            for i, name in ((0, "auroc"), (1, "auprc")):
                d = g(key, i) - g("baseline_only", i)
                row[f"{key}_minus_baseline_{name}"] = {"mean": float(d.mean()), "seeds_better": int((d > 0).sum())}
        out[f"{kind}/{m}"] = row
json.dump(out, open(f"{root}/fusion/summary_{base}.json", "w"), indent=1)
for k, r in out.items():
    f = lambda key: f"{r[key]['auroc'][0]:.3f}/{r[key]['auprc'][0]:.3f}"
    print(f"{k:22s} head {f('head_only')}  {base} {f('baseline_only')}  fused(tuned) {f('fused_tuned')}  fused(0.5) {f('fused_half')}  "
          f"dAUROC {r['fused_tuned_minus_baseline_auroc']['mean']:+.3f} ({r['fused_tuned_minus_baseline_auroc']['seeds_better']}/{r['n_seeds']})  "
          f"dAUPRC {r['fused_tuned_minus_baseline_auprc']['mean']:+.3f} ({r['fused_tuned_minus_baseline_auprc']['seeds_better']}/{r['n_seeds']})  w={r['best_w']}")
