"""Score val and test genomes with a saved head and store the logits (needs torch; a GPU is optional).

Output: <out>.npz with val and test logits, shape (n_genomes, n_antibiotics), in the split's val/test order.
Used by amr_fusion.py, which needs only numpy.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

try:
    from amr_embed import MILHead, SeqHead
except ImportError:                       # amr.py (lightning, sklearn) is not needed just to run a head: stub it
    import sys
    import types
    sys.modules["amr"] = types.SimpleNamespace(amr_metrics=None, load_amr_labels=None)
    from amr_embed import MILHead, SeqHead


def head_scores(mode, path, emb, offsets, flat, order, idx, n_out, dev):
    head = MILHead(480, n_out, mode=mode) if mode in ("attn", "mean") else SeqHead(480, n_out, mode)
    head.load_state_dict(torch.load(path, map_location=dev))
    head.to(dev).eval()
    offs, fl = order if mode in ("cnn", "bilstm") else (offsets, flat)
    out = []
    with torch.no_grad():
        for i in idx:
            ids = fl[offs[i]:offs[i + 1]]
            x = torch.from_numpy(emb[ids].astype(np.float32))[None].to(dev)
            m = torch.ones(1, len(ids), dtype=torch.bool, device=dev)
            out.append(head(x, m)[0].cpu().numpy())
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(f"{a.emb}/genomes.npz", allow_pickle=False)
    names, offsets, flat = list(z["names"]), z["offsets"].astype(np.int64), z["flat"].astype(np.int64)
    order = None
    if a.mode in ("cnn", "bilstm"):
        od = np.load(f"{a.emb}/genome_order.npz", allow_pickle=False)
        assert list(od["names"]) == names
        order = (od["offsets"].astype(np.int64), od["flat"].astype(np.int64))
    meta = json.load(open(f"{a.emb}/meta.json"))
    emb = np.fromfile(f"{a.emb}/emb.f16", dtype=np.float16).reshape(meta["n_proteins"], meta["dim"])
    split = json.load(open(a.split))
    pos = {n: i for i, n in enumerate(names)}
    val, test = (np.array([pos[n] for n in split[k]]) for k in ("val", "test"))
    n_out = len(split["antibiotics"])
    np.savez_compressed(a.out, val=head_scores(a.mode, a.head, emb, offsets, flat, order, val, n_out, dev),
                        test=head_scores(a.mode, a.head, emb, offsets, flat, order, test, n_out, dev))
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
