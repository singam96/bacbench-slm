"""Find CARD resistance-gene homologs among the unique proteins of the labelled E. coli genomes.

Searches every unique protein (seqs.pkl from embed.py) against the CARD protein homolog models with
DIAMOND, keeps confident hits, and writes
    card_hits.tsv      protein_id, aro, aro_name, drug_classes, pident, qcov, scov, protein_length
    card_summary.json  counts, thresholds and how many hits are longer than the 512-residue ESM-2 window

The point is an interpretable reference: "does this genome carry a gene that CARD lists for this drug class?".
The homolog models cover acquired genes (beta-lactamases, aminoglycoside enzymes, efflux pumps, ...). They do not
include resistance caused by point mutations in housekeeping genes (gyrA/parC for quinolones, for example).

Usage: python amr_card.py --seqs emb/seqs.pkl --card card_dir --diamond diamond --out card --threads 8
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import subprocess


def read_aro_index(path: str):
    """ARO accession -> (name, [drug classes]) from CARD's aro_index.tsv."""
    info = {}
    with open(path, encoding="utf8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            acc = r["ARO Accession"].strip()
            classes = [c.strip() for c in r["Drug Class"].split(";") if c.strip()]
            info[acc] = (r["ARO Name"].strip(), classes)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--card", required=True, help="folder with the extracted CARD download")
    ap.add_argument("--diamond", default="diamond")
    ap.add_argument("--out", default="card")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min-identity", type=float, default=80.0)
    ap.add_argument("--min-coverage", type=float, default=80.0, help="query AND subject coverage, percent")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    seqs = pickle.load(open(a.seqs, "rb"))
    fasta = os.path.join(a.out, "proteins.fa")
    with open(fasta, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">{i}\n{s}\n")
    ref = os.path.join(a.card, "protein_fasta_protein_homolog_model.fasta")
    subprocess.run([a.diamond, "makedb", "--in", ref, "-d", os.path.join(a.out, "card")], check=True)
    raw = os.path.join(a.out, "diamond_raw.tsv")
    subprocess.run([a.diamond, "blastp", "-d", os.path.join(a.out, "card"), "-q", fasta, "-o", raw,
                    "--outfmt", "6", "qseqid", "sseqid", "pident", "length", "qcovhsp", "scovhsp", "evalue", "bitscore",
                    "--max-target-seqs", "5", "--threads", str(a.threads), "--evalue", "1e-10", "--query-cover", "50"],
                   check=True)

    info = read_aro_index(os.path.join(a.card, "aro_index.tsv"))
    best = {}
    with open(raw) as f:
        for line in f:
            q, s, pid, _, qc, sc, _, bit = line.rstrip("\n").split("\t")
            m = re.search(r"ARO:(\d+)", s)
            if not m:
                continue
            row = (float(bit), int(q), "ARO:" + m.group(1), float(pid), float(qc), float(sc))
            if int(q) not in best or row[0] > best[int(q)][0]:
                best[int(q)] = row
    kept = [r for r in best.values() if r[3] >= a.min_identity and min(r[4], r[5]) >= a.min_coverage]
    with open(os.path.join(a.out, "card_hits.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["protein_id", "aro", "aro_name", "drug_classes", "pident", "qcov", "scov", "protein_length"])
        for _, q, aro, pid, qc, sc in sorted(kept, key=lambda r: r[1]):
            name, classes = info.get(aro, ("?", []))
            w.writerow([q, aro, name, ";".join(classes), pid, qc, sc, len(seqs[q])])
    lens = [len(seqs[r[1]]) for r in kept]
    summary = {"n_unique_proteins": len(seqs), "n_with_any_hit": len(best), "n_confident_hits": len(kept),
               "min_identity": a.min_identity, "min_coverage": a.min_coverage,
               "n_aro_models_hit": len({r[2] for r in kept}),
               "confident_hits_longer_than_512": int(sum(l > 512 for l in lens)),
               "fraction_confident_hits_longer_than_512": (sum(l > 512 for l in lens) / max(len(lens), 1)),
               "fraction_all_proteins_longer_than_512": sum(len(s) > 512 for s in seqs) / len(seqs)}
    json.dump(summary, open(os.path.join(a.out, "card_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
