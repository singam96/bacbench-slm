"""Pick each head's configuration on validation only, then report its test score.

Reads <root>/<config>/<kind>_seed0/amr_metrics_esm2_35m_<head>.json. For every head, the configuration with the highest mean
validation macro AUPRC over the random and lineage-aware split is selected; test scores are printed afterwards for information.

Usage: python aggregate_tuning.py results/v3/tune
"""
import glob
import json
import os
import sys

root = sys.argv[1]
heads = ("attn", "transformer", "cnn")
res = {}
for cfg in sorted(os.listdir(root)):
    for h in heads:
        row = {}
        for kind in ("random", "lineage"):
            f = f"{root}/{cfg}/{kind}_seed0/amr_metrics_esm2_35m_{h}.json"
            if os.path.exists(f):
                j = json.load(open(f))
                row[kind] = {"val_auprc": j["val_macro"]["auprc"], "val_auroc": j["val_macro"]["auroc"], "test_auprc": j["test_macro"]["auprc"],
                             "test_auroc": j["test_macro"]["auroc"], "epoch": j["epoch"]}
        if len(row) == 2:
            res[(h, cfg)] = row
out = {}
for h in heads:
    cands = {cfg: r for (hh, cfg), r in res.items() if hh == h}
    if not cands:
        continue
    score = {c: (r["random"]["val_auprc"] + r["lineage"]["val_auprc"]) / 2 for c, r in cands.items()}
    best = max(score, key=score.get)
    print(f"== {h}: selected {best} (mean val AUPRC {score[best]:.3f})")
    for c, r in sorted(cands.items()):
        print(f"   {c}{' *' if c == best else '  '} val AUPRC {r['random']['val_auprc']:.3f}/{r['lineage']['val_auprc']:.3f}  "
              f"test AUROC {r['random']['test_auroc']:.3f}/{r['lineage']['test_auroc']:.3f}  test AUPRC {r['random']['test_auprc']:.3f}/{r['lineage']['test_auprc']:.3f}  best epoch {r['random']['epoch']}/{r['lineage']['epoch']}")
    out[h] = {"selected": best, "candidates": {c: r for c, r in cands.items()}, "mean_val_auprc": score}
json.dump(out, open(f"{root}/tuning_summary.json", "w"), indent=1)
