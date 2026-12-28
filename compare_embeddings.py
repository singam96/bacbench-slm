"""Same heads, same seeds, different embeddings: paired comparison of test macro AUROC / AUPRC.

The first folder is the reference (ESM-2 35M, 512-residue window, 10 seeds); each other folder is compared with it on the seeds
the two share (seeds 0-2). The checklists are reported on the same seeds. Writes results/v3/embeddings_summary.json.

Usage: python compare_embeddings.py results/v3/seeds results/v3/long35 [results/v3/emb150]
"""
import json
import os
import sys

import numpy as np

roots = sys.argv[1:]
base = "results/v2/baselines"
out = {}
for kind in ("random", "lineage"):
    for head in ("attn", "cnn"):
        for m in ("auroc", "auprc"):
            vals = {}
            for root in roots:
                v = {}
                for s in range(10):
                    f = f"{root}/{kind}_seed{s}/amr_metrics_esm2_35m_{head}.json"
                    if os.path.exists(f):
                        v[s] = json.load(open(f))["test_macro"][m]
                vals[os.path.basename(root)] = v
            ref_name = os.path.basename(roots[0])
            row = {}
            for name, v in vals.items():
                common = sorted(set(v) & set(vals[ref_name]) & {0, 1, 2}) if name != ref_name else [0, 1, 2]
                common = [s for s in common if s in v]
                if not common:
                    continue
                x = np.array([v[s] for s in common])
                e = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "n": len(x)}
                if name != ref_name:
                    r = np.array([vals[ref_name][s] for s in common])
                    e["diff_vs_ref"] = float((x - r).mean())
                    e["seeds_better"] = int((x > r).sum())
                row[name] = e
            for b in ("exact", "card_logreg"):
                bx = np.array([json.load(open(f"{base}/{kind}_seed{s}_{b}.json"))["test_macro"][m] for s in (0, 1, 2)])
                row[b] = {"mean": float(bx.mean()), "sd": float(bx.std(ddof=1)), "n": 3}
            out[f"{kind}/{head}/{m}"] = row
            print(f"{kind:8s} {head:5s} {m:5s} " + " | ".join(
                f"{k} {v['mean']:.3f}" + (f" ({v['diff_vs_ref']:+.3f}, {v['seeds_better']}/{v['n']} better)" if 'diff_vs_ref' in v else "") for k, v in row.items()))
json.dump(out, open("results/v3/embeddings_summary.json", "w"), indent=1)
