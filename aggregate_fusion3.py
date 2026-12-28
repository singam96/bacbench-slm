"""Summarise results/v2/fusion3: gene-content-only fusion vs the same plus an embedding head (test macro scores)."""
import glob
import json
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results/v2"
out = {}
for kind in ("random", "lineage"):
    for m in ("attn", "transformer", "cnn"):
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/fusion3/{kind}_seed*_{m}.json"))]
        if not runs:
            continue
        g, t = np.array([r["gene_only_test"][:2] for r in runs]), np.array([r["three_way_test"][:2] for r in runs])
        out[f"{kind}/{m}"] = {
            "gene_only": {"auroc": [g[:, 0].mean(), g[:, 0].std(ddof=1)], "auprc": [g[:, 1].mean(), g[:, 1].std(ddof=1)]},
            "three_way": {"auroc": [t[:, 0].mean(), t[:, 0].std(ddof=1)], "auprc": [t[:, 1].mean(), t[:, 1].std(ddof=1)]},
            "diff_auroc": {"mean": float((t[:, 0] - g[:, 0]).mean()), "seeds_better": int(((t[:, 0] - g[:, 0]) > 1e-9).sum())},
            "diff_auprc": {"mean": float((t[:, 1] - g[:, 1]).mean()), "seeds_better": int(((t[:, 1] - g[:, 1]) > 1e-9).sum())},
            "head_weight_used": [r["best_three"][2] for r in runs],
        }
json.dump(out, open(f"{root}/fusion3/summary.json", "w"), indent=1, default=float)
for k, r in out.items():
    print(f"{k:20s} gene-only {r['gene_only']['auroc'][0]:.3f}/{r['gene_only']['auprc'][0]:.3f}  +head {r['three_way']['auroc'][0]:.3f}/{r['three_way']['auprc'][0]:.3f}  "
          f"dAUROC {r['diff_auroc']['mean']:+.4f} ({r['diff_auroc']['seeds_better']}/{len(r['head_weight_used'])})  dAUPRC {r['diff_auprc']['mean']:+.4f} ({r['diff_auprc']['seeds_better']}/{len(r['head_weight_used'])})  head weights {r['head_weight_used']}")
