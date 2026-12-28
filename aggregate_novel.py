"""Bootstrap summary of amr_novel.py's per-genome records: share of resistant test genomes caught (at 95% validation specificity)
by group (novel / rare / familiar determinant protein) and model, with 95% intervals from resampling genomes (a genome can
contribute several antibiotics and seeds, so whole genomes are resampled together).

Usage: python aggregate_novel.py results/v3/novel      -> <dir>/novel_ci.json
"""
import json
import sys

import numpy as np

root = sys.argv[1]
R = json.load(open(f"{root}/novel_records.json"))
M = ["attn", "cnn", "exact", "card_logreg"]
rng = np.random.default_rng(0)
out = {}
for kind in ("random", "lineage"):
    for groups in (("novel",), ("novel", "rare"), ("familiar",), ("no_card",)):
        sub = [r for r in R if r["kind"] == kind and r["group"] in groups and all(r[f"hit_{m}"] is not None for m in M)]
        gen = sorted({r["genome"] for r in sub})
        gi = {g: i for i, g in enumerate(gen)}
        H = np.array([[float(r[f"hit_{m}"]) for m in M] for r in sub])
        G = np.array([gi[r["genome"]] for r in sub])
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(gen), len(gen))
            w = np.bincount(pick, minlength=len(gen))[G]
            bs.append((H * w[:, None]).sum(0) / w.sum())
        bs = np.array(bs)
        ent = {"pairs": len(sub), "genomes": len(gen), "sensitivity": {m: float(H[:, i].mean()) for i, m in enumerate(M)}, "diff": {}}
        for a in ("attn", "cnn"):
            for b in ("exact", "card_logreg"):
                dd = bs[:, M.index(a)] - bs[:, M.index(b)]
                ent["diff"][f"{a}-{b}"] = {"mean": float(dd.mean()), "lo": float(np.percentile(dd, 2.5)), "hi": float(np.percentile(dd, 97.5))}
        out[f"{kind}/{'+'.join(groups)}"] = ent
json.dump(out, open(f"{root}/novel_ci.json", "w"), indent=1)
for k, v in out.items():
    d = v["diff"]["attn-exact"]
    print(f"{k:22s} pairs {v['pairs']:5d} genomes {v['genomes']:5d} attn {v['sensitivity']['attn']:.3f} exact {v['sensitivity']['exact']:.3f} attn-exact {d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]")
