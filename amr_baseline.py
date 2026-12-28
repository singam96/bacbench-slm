"""Simple, interpretable baselines for genome-level AMR prediction, scored like the neural heads.

  exact       presence/absence of every exact protein sequence (embed.py's genomes.npz) -> L2 logistic regression
              per antibiotic. A point mutation makes a different exact sequence, so this also sees allele changes.
  card_logreg presence/absence of CARD resistance-gene models (amr_card.py hits) -> logistic regression
  card_rule   no training: score = number of CARD models in the genome whose drug class matches the antibiotic
              (what a gene-lookup tool such as CARD RGI / AMRFinder reports)

Same genomes, labels, positive weights, split files (train/val/test from make_splits.py) and metrics as amr_embed.py.
The regularisation strength is chosen on the validation genomes; the test genomes are scored once.

Usage:
    python amr_baseline.py --features exact --emb emb --labels binary_labels.csv --split splits/random_seed0.json
    python amr_baseline.py --features card_rule --emb emb --labels binary_labels.csv --split ... --card card
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

# Antibiotic -> CARD drug classes (CARD's own vocabulary) used by the rule baseline.
DRUG_CLASSES = {
    "amikacin": ["aminoglycoside antibiotic"], "gentamicin": ["aminoglycoside antibiotic"],
    "tobramycin": ["aminoglycoside antibiotic"], "streptomycin": ["aminoglycoside antibiotic"],
    "kanamycin": ["aminoglycoside antibiotic"],
    "ampicillin": ["penicillin beta-lactam"], "penicillin": ["penicillin beta-lactam"], "oxacillin": ["penicillin beta-lactam"],
    "amoxicillin-clavulanic acid": ["penicillin beta-lactam"], "ampicillin-sulbactam": ["penicillin beta-lactam"],
    "piperacillin-tazobactam": ["penicillin beta-lactam"],
    "cefazolin": ["cephalosporin"], "cefepime": ["cephalosporin"], "ceftriaxone": ["cephalosporin"],
    "ceftazidime": ["cephalosporin"], "cefotaxime": ["cephalosporin"], "ceftiofur": ["cephalosporin"],
    "cefoxitin": ["cephalosporin", "cephamycin"],   # CARD files cephamycins under cephalosporin
    "meropenem": ["carbapenem"], "ertapenem": ["carbapenem"], "imipenem": ["carbapenem"], "doripenem": ["carbapenem"],
    "aztreonam": ["monobactam"],
    "ciprofloxacin": ["fluoroquinolone antibiotic"], "levofloxacin": ["fluoroquinolone antibiotic"],
    "nalidixic acid": ["fluoroquinolone antibiotic"],
    "tetracycline": ["tetracycline antibiotic"],
    "trimethoprim-sulfamethoxazole": ["diaminopyrimidine antibiotic", "sulfonamide antibiotic"],
    "sulfamethoxazole": ["sulfonamide antibiotic"], "sulfisoxazole": ["sulfonamide antibiotic"],
    "chloramphenicol": ["phenicol antibiotic"],
    "azithromycin": ["macrolide antibiotic"], "erythromycin": ["macrolide antibiotic"],
    "telithromycin": ["macrolide antibiotic"],
    "clindamycin": ["lincosamide antibiotic"], "colistin": ["peptide antibiotic"],
    "nitrofurantoin": ["nitrofuran antibiotic"],
}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((rankdata(s)[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Same definition as sklearn.metrics.average_precision_score (tied scores grouped)."""
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    precision = tp / (last + 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def fit(x: sparse.csr_matrix, y: np.ndarray, lam: float, max_weight: float):
    n_pos = y.sum()
    weight = np.where(y == 1, np.clip((len(y) - n_pos) / max(n_pos, 1), 1.0, max_weight), 1.0)
    xt = x.T.tocsr()

    def loss_grad(p):
        w, b = p[:-1], p[-1]
        z = x @ w + b
        loss = np.sum(weight * (np.logaddexp(0, z) - y * z)) + 0.5 * lam * w @ w
        r = weight * (expit(z) - y)
        return loss, np.r_[xt @ r + lam * w, r.sum()]

    res = minimize(loss_grad, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:-1], res.x[-1]


def score_rows(scores: np.ndarray, labels: np.ndarray, idx: np.ndarray, antibiotics, min_pos: int):
    """scores: [len(idx), n_antibiotics] (NaN = no score). Returns per-antibiotic rows and the macro average."""
    rows = []
    for j, name in enumerate(antibiotics):
        m = labels[idx, j] >= 0
        t, s = labels[idx, j][m], scores[m, j]
        row = {"antibiotic": name, "n": int(m.sum()), "n_resistant": int(t.sum()), "auroc": None, "auprc": None}
        if 0 < t.sum() < len(t) and not np.isnan(s).any():
            row["auroc"], row["auprc"] = auroc(t, s), average_precision(t, s)
        rows.append(row)
    ok = [r for r in rows if r["auroc"] is not None and r["n_resistant"] >= min_pos]
    macro = {k: float(np.mean([r[k] for r in ok])) if ok else 0.0 for k in ("auroc", "auprc")}
    macro["n_evaluated"] = len(ok)
    return rows, macro


_G = {}


def _init(x, labels, train, evals, max_weight):
    _G.update(x=x, labels=labels, train=train, evals=evals, max_weight=max_weight)


def _fit_one(args):
    j, lams = args
    x, labels, train, evals, max_weight = _G["x"], _G["labels"], _G["train"], _G["evals"], _G["max_weight"]
    tr = train[labels[train, j] >= 0]
    ytr = labels[tr, j]
    out = {lam: {k: np.full(len(idx), np.nan) for k, idx in evals.items()} for lam in lams}
    if 0 < ytr.sum() < len(ytr):
        for lam in lams:
            w, b = fit(x[tr], ytr, lam, max_weight)
            for k, idx in evals.items():
                out[lam][k] = x[idx] @ w + b
    return j, out


def run_logreg(x, labels, train, val, test, antibiotics, lams, min_pos, max_weight, procs):
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(procs, initializer=_init, initargs=(x, labels, train, {"val": val, "test": test}, max_weight)) as pool:
        res = dict(pool.imap_unordered(_fit_one, [(j, lams) for j in range(len(antibiotics))]))
    best, per_lam = None, {}
    for lam in lams:
        sv = np.stack([res[j][lam]["val"] for j in range(len(antibiotics))], axis=1)
        _, macro = score_rows(sv, labels, val, antibiotics, min_pos)
        per_lam[lam] = macro["auprc"]
        if best is None or macro["auprc"] > per_lam[best]:
            best = lam
    out = {}
    run_logreg.scores = {}
    for k, idx in (("val", val), ("test", test)):
        s = np.stack([res[j][best][k] for j in range(len(antibiotics))], axis=1)
        run_logreg.scores[k] = s
        out[k] = score_rows(s, labels, idx, antibiotics, min_pos)
    return out, best, per_lam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["exact", "card_logreg", "card_rule"], required=True)
    ap.add_argument("--emb", required=True, help="folder with genomes.npz")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--card", default=None, help="folder with card_hits.tsv (amr_card.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-genomes", type=int, default=6, help="exact: drop proteins carried by (or missing from) fewer training genomes")
    ap.add_argument("--min-positives-eval", type=int, default=10)
    ap.add_argument("--max-pos-weight", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()

    z = np.load(f"{a.emb}/genomes.npz", allow_pickle=False)
    names, offsets, flat = list(z["names"]), z["offsets"].astype(np.int64), z["flat"].astype(np.int64)
    split = json.load(open(a.split))
    antibiotics = split["antibiotics"]
    table = {r["genome_name"]: r for r in csv.DictReader(open(a.labels, encoding="utf8"))}
    labels = np.array([[float(table[n][c]) if table[n][c] != "" else -1.0 for c in antibiotics] for n in names])
    pos = {n: i for i, n in enumerate(names)}
    train, val, test = (np.array([pos[n] for n in split[k]]) for k in ("train", "val", "test"))
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))

    x = sparse.csr_matrix((np.ones(len(flat), dtype=np.float64), flat, offsets), shape=(len(names), int(flat.max()) + 1))
    x.sum_duplicates()
    x.data[:] = 1.0
    result = {"features": a.features, "split": a.split}
    if a.features == "exact":
        carried = np.asarray(x[train].sum(axis=0)).ravel()
        keep = np.nonzero((carried >= a.min_genomes) & (carried <= len(train) - a.min_genomes))[0]
        x = x[:, keep].tocsr()
        print(f"{x.shape[0]} genomes, {x.shape[1]:,} exact-protein features, {x.nnz:,} non-zeros", flush=True)
    else:
        hits = list(csv.DictReader(open(f"{a.card}/card_hits.tsv"), delimiter="\t"))
        aro_ids = sorted({h["aro"] for h in hits})
        col = {p: i for i, p in enumerate(aro_ids)}
        by_protein = {}
        for h in hits:
            by_protein.setdefault(int(h["protein_id"]), []).append(h)
        rows_i, cols_i = [], []
        for g in range(len(names)):
            for p in flat[offsets[g]:offsets[g + 1]]:
                for h in by_protein.get(int(p), ()):
                    rows_i.append(g)
                    cols_i.append(col[h["aro"]])
        x = sparse.csr_matrix((np.ones(len(rows_i)), (rows_i, cols_i)), shape=(len(names), len(aro_ids)))
        x.sum_duplicates()
        x.data[:] = 1.0
        print(f"{len(aro_ids)} CARD models present among genomes; mean {x.sum(1).mean():.1f} per genome", flush=True)
        if a.features == "card_rule":
            cls_of = {}
            for h in hits:
                cls_of[h["aro"]] = set(c for c in h["drug_classes"].split(";") if c)
            scores = np.zeros((len(names), len(antibiotics)))
            for j, ab in enumerate(antibiotics):
                want = set(DRUG_CLASSES.get(ab, []))
                cols = [col[p] for p in aro_ids if cls_of[p] & want]
                scores[:, j] = np.asarray(x[:, cols].sum(axis=1)).ravel() if cols else 0.0
            out = {k: score_rows(scores[idx], labels, idx, antibiotics, a.min_positives_eval)
                   for k, idx in (("val", val), ("test", test))}
            lam, per_lam = None, {}
    if a.features != "card_rule":
        lams = [1.0, 10.0, 100.0] if a.features == "exact" else [0.1, 1.0, 10.0]
        out, lam, per_lam = run_logreg(x, labels, train, val, test, antibiotics, lams, a.min_positives_eval,
                                       a.max_pos_weight, a.procs)
        np.savez_compressed(a.out.replace(".json", "_scores.npz"), val=run_logreg.scores["val"], test=run_logreg.scores["test"])
        result.update({"lambda": lam, "val_auprc_by_lambda": {str(k): v for k, v in per_lam.items()},
                       "n_features": int(x.shape[1])})
    for k in ("val", "test"):
        rows, macro = out[k]
        result[f"{k}_macro"], result[f"{k}_per_antibiotic"] = macro, rows
    json.dump(result, open(a.out, "w"), indent=1)
    print(f"DONE {a.features}: val AUPRC {result['val_macro']['auprc']:.4f}  test AUROC {result['test_macro']['auroc']:.4f} "
          f"AUPRC {result['test_macro']['auprc']:.4f} over {result['test_macro']['n_evaluated']} antibiotics "
          f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
