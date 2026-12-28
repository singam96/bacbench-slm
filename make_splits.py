"""Train / validation / test splits of the labelled E. coli genomes, random and lineage-aware.

Lineage-aware: genomes are clustered by how many of their exact protein sequences they share
(Jaccard distance on the non-core proteins, average-linkage hierarchical clustering), and whole
clusters are assigned to one split, so close relatives never sit on both sides. The cut height is the
largest one that keeps the biggest cluster at or below --max-cluster of the genomes.

Outputs one JSON per split in --out: {random,lineage}_seed{N}.json with train/val/test genome names,
plus split_summary.json (cluster sizes, split sizes, resistant counts per antibiotic and split).

Usage: python make_splits.py --emb <dir with genomes.npz> --labels binary_labels.csv --out splits
CPU only; needs numpy, scipy.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def load(emb: str, labels_path: str):
    z = np.load(os.path.join(emb, "genomes.npz"), allow_pickle=False)
    names, offsets, flat = list(z["names"]), z["offsets"].astype(np.int64), z["flat"].astype(np.int64)
    table = {r["genome_name"]: r for r in csv.DictReader(open(labels_path, encoding="utf8"))}
    antibiotics = [c for c in next(iter(table.values())).keys() if c != "genome_name"]
    y = np.array([[float(table[n][c]) if table[n][c] != "" else -1.0 for c in antibiotics] for n in names])
    return names, offsets, flat, antibiotics, y


def cluster_genomes(offsets, flat, max_cluster: float, min_carry: int):
    n = len(offsets) - 1
    x = sparse.csr_matrix((np.ones(len(flat), dtype=np.float32), flat, offsets), shape=(n, int(flat.max()) + 1))
    x.sum_duplicates()
    x.data[:] = 1.0
    carry = np.asarray(x.sum(axis=0)).ravel()
    keep = np.nonzero((carry >= min_carry) & (carry <= n // 2))[0]        # drop core and ultra-rare proteins
    x = x[:, keep].tocsr()
    print(f"clustering on {x.shape[1]:,} non-core protein sequences ({x.nnz:,} non-zeros)", flush=True)
    inter = (x @ x.T).toarray().astype(np.float32)
    size = np.diag(inter).copy()
    union = size[:, None] + size[None, :] - inter
    dist = 1.0 - inter / np.maximum(union, 1.0)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2, 0, None)
    link = linkage(squareform(dist, checks=False), method="average")
    best = None
    for t in np.arange(0.02, 0.9, 0.02):
        lab = fcluster(link, t, criterion="distance")
        biggest = np.bincount(lab).max() / n
        if biggest <= max_cluster:
            best = (float(t), lab)
        else:
            break
    if best is None:
        raise SystemExit("no cut height keeps the biggest cluster small enough")
    t, lab = best
    print(f"cut height {t:.2f}: {lab.max()} clusters, biggest {np.bincount(lab).max() / n:.1%}", flush=True)
    return lab, t, link


def lineage_split(lab: np.ndarray, rng: np.random.Generator, frac=(0.8, 0.1, 0.1), tol=0.03):
    n = len(lab)
    ids = np.unique(lab)
    sizes = {c: int((lab == c).sum()) for c in ids}
    for _ in range(5000):
        order = rng.permutation(ids)
        got = [0, 0, 0]
        assign = {}
        for c in order:                                   # put the cluster in the split furthest below its target
            deficit = [frac[k] * n - got[k] for k in range(3)]
            k = int(np.argmax(deficit))
            assign[c] = k
            got[k] += sizes[c]
        if all(abs(got[k] / n - frac[k]) <= tol for k in range(3)):
            return np.array([assign[c] for c in lab])
    raise SystemExit("could not find a lineage split with the requested proportions")


def random_split(n: int, rng: np.random.Generator, frac=(0.8, 0.1, 0.1)):
    perm = rng.permutation(n)
    a, b = int(round(frac[0] * n)), int(round((frac[0] + frac[1]) * n))
    out = np.zeros(n, dtype=int)
    out[perm[a:b]] = 1
    out[perm[b:]] = 2
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-cluster", type=float, default=0.15)
    ap.add_argument("--min-carry", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    names, offsets, flat, antibiotics, y = load(a.emb, a.labels)
    n = len(names)
    print(f"{n} genomes, {len(antibiotics)} antibiotics", flush=True)
    lab, cut, _ = cluster_genomes(offsets, flat, a.max_cluster, a.min_carry)
    names_a = np.array(names)
    summary = {"n_genomes": n, "cut_height": cut, "n_clusters": int(lab.max()),
               "cluster_sizes_top10": sorted(np.bincount(lab)[1:].tolist(), reverse=True)[:10], "splits": {}}
    for kind in ("random", "lineage"):
        for seed in [int(s) for s in a.seeds.split(",")]:
            rng = np.random.default_rng(1000 * seed + (7 if kind == "lineage" else 3))
            part = random_split(n, rng) if kind == "random" else lineage_split(lab, rng)
            d = {k: names_a[part == i].tolist() for i, k in enumerate(("train", "val", "test"))}
            d["antibiotics"] = antibiotics
            d["kind"], d["seed"] = kind, seed
            json.dump(d, open(os.path.join(a.out, f"{kind}_seed{seed}.json"), "w"))
            res = {k: {antibiotics[j]: int((y[part == i, j] == 1).sum()) for j in range(len(antibiotics))}
                   for i, k in enumerate(("train", "val", "test"))}
            ev = {k: int(sum(v >= 10 for v in res[k].values())) for k in res}
            shared = len({lab[i] for i in np.nonzero(part == 2)[0]} & {lab[i] for i in np.nonzero(part == 0)[0]})
            summary["splits"][f"{kind}_seed{seed}"] = {
                "sizes": {k: int((part == i).sum()) for i, k in enumerate(("train", "val", "test"))},
                "antibiotics_with_10_resistant": ev, "clusters_shared_by_train_and_test": shared,
                "resistant_per_antibiotic": res}
            print(f"{kind} seed {seed}: sizes {[int((part == i).sum()) for i in range(3)]}, "
                  f">=10 resistant (train/val/test) {ev['train']}/{ev['val']}/{ev['test']}, "
                  f"clusters in both train and test: {shared}  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(summary, open(os.path.join(a.out, "split_summary.json"), "w"), indent=1)
    np.save(os.path.join(a.out, "genome_clusters.npy"), lab)


if __name__ == "__main__":
    main()
