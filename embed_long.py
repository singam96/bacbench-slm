"""Truncation ablation: re-embed only the proteins longer than 512 residues with a 1,024-residue window.

embed.py truncates every protein to 512 residues (18.8% of the unique proteins are longer, and 42% of the
confident CARD resistance-gene hits are). This script copies emb.f16 to a new folder and overwrites the rows of
the long proteins with embeddings computed from up to 1,024 residues (ESM-2's maximum), so a head can be retrained
on the new folder and compared with the 512-residue result. Short proteins keep their original vectors.

Usage: python embed_long.py --emb emb --out emb_long [--max-len 1024]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import time

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--short", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--token-budget", type=int, default=16384)
    a = ap.parse_args()
    from transformers import AutoTokenizer, EsmModel

    os.makedirs(a.out, exist_ok=True)
    for f in ("genomes.npz", "genome_order.npz", "meta.json"):
        if os.path.exists(os.path.join(a.emb, f)):
            shutil.copy(os.path.join(a.emb, f), os.path.join(a.out, f))
    shutil.copy(os.path.join(a.emb, "emb.f16"), os.path.join(a.out, "emb.f16"))
    seqs = pickle.load(open(os.path.join(a.emb, "seqs.pkl"), "rb"))
    meta = json.load(open(os.path.join(a.emb, "meta.json")))
    mm = np.memmap(os.path.join(a.out, "emb.f16"), dtype=np.float16, mode="r+", shape=(meta["n_proteins"], meta["dim"]))

    long_ids = [i for i, s in enumerate(seqs) if len(s) > a.short]
    print(f"{len(long_ids):,} proteins longer than {a.short} residues; re-embedding with a {a.max_len}-residue window", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = EsmModel.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    pad_id, cls_id, eos_id, unk_id = tok.pad_token_id, tok.cls_token_id, tok.eos_token_id, tok.unk_token_id
    lut = np.full(256, unk_id, dtype=np.int64)
    for t, i in tok.get_vocab().items():
        if len(t) == 1:
            lut[ord(t)] = i

    order = sorted(long_ids, key=lambda i: min(len(seqs[i]), a.max_len))
    batches, cur, cur_max = [], [], 0
    for idx in order:
        L = min(len(seqs[idx]), a.max_len) + 2
        if cur and max(cur_max, L) * (len(cur) + 1) > a.token_budget:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(idx)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    t0 = time.time()
    with torch.inference_mode():
        for b, ids in enumerate(batches):
            Lmax = max(min(len(seqs[i]), a.max_len) for i in ids) + 2
            x = np.full((len(ids), Lmax), pad_id, dtype=np.int64)
            for r, i in enumerate(ids):
                body = lut[np.frombuffer(seqs[i][:a.max_len].encode("ascii", "ignore"), dtype=np.uint8)]
                x[r, 0] = cls_id
                x[r, 1:1 + len(body)] = body
                x[r, 1 + len(body)] = eos_id
            x = torch.from_numpy(x).cuda()
            attn = x != pad_id
            h = model(input_ids=x, attention_mask=attn.long()).last_hidden_state.float()
            m = attn.clone()
            m[:, 0] = False
            m[torch.arange(len(ids), device=m.device), attn.sum(1) - 1] = False
            m = m.unsqueeze(-1).float()
            emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
            mm[np.array(ids)] = emb.half().cpu().numpy()
            if (b + 1) % 100 == 0 or b == len(batches) - 1:
                print(f"batch {b + 1}/{len(batches)} [{time.time() - t0:.0f}s]", flush=True)
    mm.flush()
    json.dump({"re_embedded": len(long_ids), "short": a.short, "max_len": a.max_len}, open(os.path.join(a.out, "long_meta.json"), "w"))
    open(os.path.join(a.out, "LONG_DONE"), "w").write("ok")
    print("done", flush=True)


if __name__ == "__main__":
    main()
