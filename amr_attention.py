"""Do the proteins the attention head weighs most match known resistance genes (CARD)?

For every antibiotic and every held-out genome that is resistant to it and carries at least one CARD gene of a
matching drug class, rank the genome's ~4,700 proteins by the attention head's weight for that antibiotic and ask
whether a matching CARD protein is among the top-k. The chance level is computed exactly (hypergeometric) from how
many matching proteins the genome carries, so the numbers are comparable between antibiotics and genomes.

Usage: python amr_attention.py --emb emb --labels binary_labels.csv --split splits/random_seed0.json \
           --head results/v2/random_seed0/head_esm2_35m_attn.pt --card card --out attention_random_seed0.json
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch

from amr_baseline import DRUG_CLASSES
from amr_embed import MILHead


def p_at_least_one_in_topk(n: int, m: int, k: int) -> float:
    """P(at least one of m special items lands in k positions drawn from n) = 1 - C(n-m,k)/C(n,k)."""
    if m <= 0:
        return 0.0
    if m >= n - k + 1:
        return 1.0
    return float(1.0 - np.prod((n - m - np.arange(k)) / (n - np.arange(k))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--card", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", default="10,50")
    ap.add_argument("--min-genomes", type=int, default=5, help="skip antibiotics with fewer usable genomes")
    ap.add_argument("--max-freq", type=float, default=1.0,
                    help="only count CARD genes (any version) carried by at most this fraction of all genomes (0.5 drops near-universal efflux genes)")
    a = ap.parse_args()
    ks = [int(k) for k in a.topk.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    z = np.load(f"{a.emb}/genomes.npz", allow_pickle=False)
    names, offsets, flat = list(z["names"]), z["offsets"].astype(np.int64), z["flat"].astype(np.int64)
    split = json.load(open(a.split))
    antibiotics = split["antibiotics"]
    table = {r["genome_name"]: r for r in csv.DictReader(open(a.labels, encoding="utf8"))}
    labels = np.array([[float(table[n][c]) if table[n][c] != "" else -1.0 for c in antibiotics] for n in names])
    pos = {n: i for i, n in enumerate(names)}
    test = np.array([pos[n] for n in split["test"]])
    meta = json.load(open(f"{a.emb}/meta.json"))
    E = torch.from_numpy(np.ascontiguousarray(
        np.memmap(f"{a.emb}/emb.f16", dtype=np.float16, mode="r", shape=(meta["n_proteins"], meta["dim"])))).to(dev)

    n_prot = meta["n_proteins"]
    classes = {}                                         # protein id -> set of CARD drug classes
    hits = list(csv.DictReader(open(f"{a.card}/card_hits.tsv"), delimiter="\t"))
    aro_of = np.full(meta["n_proteins"], -1, dtype=np.int64)
    aro_ids = {}
    for h in hits:
        aro_of[int(h["protein_id"])] = aro_ids.setdefault(h["aro"], len(aro_ids))
    aro_freq = np.zeros(len(aro_ids))                    # fraction of genomes carrying any version of each CARD gene
    for g in range(len(names)):
        aros = aro_of[flat[offsets[g]:offsets[g + 1]]]
        aro_freq[np.unique(aros[aros >= 0])] += 1
    aro_freq /= len(names)
    for h in hits:
        if aro_freq[aro_ids[h["aro"]]] > a.max_freq:    # near-universal genes (core efflux pumps etc.) carry no signal
            continue
        classes[int(h["protein_id"])] = set(c for c in h["drug_classes"].split(";") if c)
    is_card = np.zeros(n_prot, dtype=bool)
    for p in classes:
        is_card[p] = True
    match = {}
    for j, ab in enumerate(antibiotics):
        want = set(DRUG_CLASSES.get(ab, []))
        arr = np.zeros(n_prot, dtype=bool)
        for p, c in classes.items():
            if c & want:
                arr[p] = True
        match[j] = arr

    model = MILHead(meta["dim"], len(antibiotics), mode="attn").to(dev)
    model.load_state_dict(torch.load(a.head, map_location=dev))
    model.eval()
    stats = {j: {f"top{k}": [] for k in ks} | {**{f"chance{k}": [] for k in ks}, "best_rank_pct": [], "n_match": []}
             for j in range(len(antibiotics))}
    stats_any = {j: {f"top{k}": [] for k in ks} | {f"chance{k}": [] for k in ks} for j in range(len(antibiotics))}
    with torch.no_grad():
        for g in test:
            prot = torch.from_numpy(flat[offsets[g]:offsets[g + 1]]).to(dev)
            h = model.proj(E[prot].float().unsqueeze(0))
            s = model.w(torch.tanh(model.V(h)) * torch.sigmoid(model.U(h)))[0]      # (N, A)
            order = torch.argsort(s, dim=0, descending=True).cpu().numpy()           # (N, A): protein positions, best first
            pid = prot.cpu().numpy()
            n = len(pid)
            for j in range(len(antibiotics)):
                if labels[g, j] != 1:
                    continue
                ranked = pid[order[:, j]]
                for st, mask in ((stats[j], match[j]), (stats_any[j], is_card)):
                    m_all = mask[pid]
                    m = int(m_all.sum())
                    if m == 0:
                        continue
                    flags = mask[ranked]
                    for k in ks:
                        st[f"top{k}"].append(float(flags[:k].any()))
                        st[f"chance{k}"].append(p_at_least_one_in_topk(n, m, k))
                    if "best_rank_pct" in st:
                        st["best_rank_pct"].append(float(np.argmax(flags)) / n)
                        st["n_match"].append(m)

    def summarise(S):
        rows = []
        for j, ab in enumerate(antibiotics):
            n_g = len(S[j][f"top{ks[0]}"])
            if n_g < a.min_genomes:
                continue
            r = {"antibiotic": ab, "n_genomes": n_g}
            for k in ks:
                r[f"top{k}"] = float(np.mean(S[j][f"top{k}"]))
                r[f"chance{k}"] = float(np.mean(S[j][f"chance{k}"]))
            if S[j].get("best_rank_pct"):
                r["median_best_rank_percentile"] = float(np.median(S[j]["best_rank_pct"]))
                r["mean_matching_proteins"] = float(np.mean(S[j]["n_match"]))
            rows.append(r)
        macro = {f"top{k}": float(np.mean([r[f"top{k}"] for r in rows])) for k in ks} if rows else {}
        macro.update({f"chance{k}": float(np.mean([r[f"chance{k}"] for r in rows])) for k in ks} if rows else {})
        macro["n_antibiotics"] = len(rows)
        return rows, macro

    rows_c, macro_c = summarise(stats)
    rows_a, macro_a = summarise(stats_any)
    json.dump({"split": a.split, "head": a.head, "topk": ks, "class_matching": {"macro": macro_c, "per_antibiotic": rows_c},
               "any_card_hit": {"macro": macro_a, "per_antibiotic": rows_a}}, open(a.out, "w"), indent=1)
    print("class-matching CARD protein in top-k (macro, vs chance):", {k: round(v, 3) for k, v in macro_c.items()})


if __name__ == "__main__":
    main()
