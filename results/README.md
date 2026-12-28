# AMR results

## Latest: `results/v3/` (ten seeds, tuned heads, fair-test checks; Dec 2026)

Follow-up to v2 that asks whether the comparison was unfair to the embeddings. Everything below uses the v2 splits
(seeds 0 to 9; `make_splits.py`, seeds 0 to 2 are byte-identical to v2) and the v2 baselines extended to ten seeds
(`results/v2/baselines/*_seed[3-9]_*`).

* `v3/tune/`: 4-configuration grid for attention and CNN on seed 0 of both splits (60-epoch cap, patience 10);
  chosen by mean validation AUPRC (`aggregate_tuning.py`). Attention: lr 1e-3, hidden 128. CNN: lr 3e-4, hidden 128.
  The Transformer was not retuned (about 80 minutes and 15 GB per run).
* `v3/seeds/`: tuned attention and CNN, seeds 0 to 9, both splits; `seeds_summary.json` (`aggregate_seeds.py`).
* `v3/long35/`: same heads on ESM-2 35M embeddings with a 1,024-residue window, seeds 0 to 2.
* `v3/emb150/`: same heads on ESM-2 150M embeddings (1,024 window), seeds 0 to 2. `embeddings_summary.json`
  (`compare_embeddings.py`). `.pt` weights are not kept.
* `v3/head_scores/`, `v3/fusion/`, `v3/fusion3/`: head logits, late fusion with each gene-content model, and the
  three-way fusion (`amr_head_scores.py`, `amr_fusion.py`, `amr_fusion3.py`, `aggregate_fusion*.py`).
* `v3/novel/`: unseen-variant analysis (`amr_novel.py`, `aggregate_novel.py`).

Macro test, ten seeds (mean ± sd):

| Method | Random AUROC | Random AUPRC | Lineage AUROC | Lineage AUPRC |
|---|---|---|---|---|
| Attention, tuned | 0.942 ± 0.013 | 0.827 ± 0.033 | 0.875 ± 0.045 | 0.703 ± 0.040 |
| 1D CNN, tuned | 0.935 ± 0.009 | 0.809 ± 0.031 | 0.895 ± 0.031 | 0.724 ± 0.035 |
| Presence/absence | 0.957 ± 0.008 | 0.881 ± 0.024 | 0.921 ± 0.030 | 0.795 ± 0.042 |
| CARD genes | 0.948 ± 0.007 | 0.876 ± 0.020 | 0.923 ± 0.017 | 0.828 ± 0.044 |

Tuning (mostly the longer 60-epoch cap) lifted attention from 0.918 to 0.942 random AUROC and made it statistically level
with the CARD model there (p=0.28, better in 4 of 10 seeds). It is still behind presence/absence in AUROC, behind both in AUPRC in
10/10 seeds, and behind both on the lineage-aware split in 10/10 seeds. A 1,024-residue window and ESM-2 150M give no clear gain.
Presence/absence + CARD fused: 0.973 / 0.950 AUROC; adding a head changes it by at most +0.001. On unseen resistance-protein
variants the heads match presence/absence (about 0 to -6 points of sensitivity, intervals include zero) but do not beat it.
Ten seeds share genomes across test sets, so p-values are indicative only.

## Protocol v2: `results/v2/` (three seeds, original budget)

Protocol (July-style review fixes, run Dec 2026): 3-way 80/10/10 splits (train/val/test), **random** and
**lineage-aware** (accessory-proteome Jaccard clusters, whole clusters per partition), 3 seeds each
(`make_splits.py`). All five heads get the same budget (max 30 epochs, patience 8, AdamW 1e-3, early
stopping on validation macro AUPRC); the test set is scored once. Baselines: exact-protein
presence/absence logistic regression, CARD-gene logistic regression, untrained CARD rule
(`amr_baseline.py`, `amr_card.py`). Attention-vs-CARD analysis: `amr_attention.py`.
Macro = mean over antibiotics with >= 10 resistant test genomes (19 to 21 per run); mean ± sd over 3 seeds.

| Method | Random AUROC | Random AUPRC | Lineage AUROC | Lineage AUPRC |
|---|---|---|---|---|
| Attention (gated MIL) | 0.918 ± 0.007 | 0.773 ± 0.052 | 0.862 ± 0.063 | 0.702 ± 0.043 |
| 1D CNN | 0.911 ± 0.024 | 0.746 ± 0.065 | 0.835 ± 0.069 | 0.660 ± 0.045 |
| Transformer | 0.920 ± 0.012 | 0.759 ± 0.055 | 0.870 ± 0.035 | 0.700 ± 0.010 |
| BiLSTM | 0.876 ± 0.005 | 0.669 ± 0.028 | 0.779 ± 0.050 | 0.600 ± 0.025 |
| Mean pooling | 0.815 ± 0.008 | 0.578 ± 0.043 | 0.733 ± 0.089 | 0.529 ± 0.060 |
| Presence/absence, exact proteins (logistic regression) | 0.954 ± 0.014 | 0.872 ± 0.040 | 0.890 ± 0.025 | 0.781 ± 0.022 |
| CARD genes (logistic regression) | 0.951 ± 0.004 | 0.874 ± 0.026 | 0.907 ± 0.017 | 0.819 ± 0.029 |
| CARD rule (no training) | 0.825 ± 0.010 | 0.593 ± 0.033 | 0.828 ± 0.021 | 0.638 ± 0.022 |

Take-aways: attention, Transformer and CNN are indistinguishable; gene-content logistic regression beats
every embedding head on both splits; all learned heads drop on the lineage-aware split. The attention
head ranks CARD aminoglycoside genes in its top 10 (gentamicin 98%, tobramycin 69%, streptomycin 65%;
chance <1%) but not genes of other drug classes (0% in all runs).

Layout: `v2/{random,lineage}_seed{0,1,2}/` (metrics JSON, `head_*.pt`, `test_scores_*.npy`, logs),
`v2/baselines/`, `v2/splits/`, `v2/card/` (`card_hits.tsv`, `card_summary.json`), `v2/attention/` and
`v2/attention_variable/` (CARD genes carried by <= 50% of genomes), `v2/summary/` (`summary.json`, tables,
figures, `report.txt`; regenerate with `aggregate_results.py --root results/v2 ...`).
`run_experiments.sh` runs the heads. Embeddings were regenerated in about 1 hour on an RTX A5000 (not stored).

Caveats: several random-split runs reach the 30-epoch cap; the lineage split is a proxy for phylogeny;
CARD homolog models miss point mutations; proteins are truncated at 512 aa (`embed_long.py`, a 1,024-aa
re-embedding script, was written but not run).

## Fusion tests (does an embedding head add to gene content?)

Late fusion (`amr_head_scores.py` -> `amr_fusion.py`, `amr_fusion3.py`; summaries via `aggregate_fusion.py`, `aggregate_fusion3.py`):
per-antibiotic z-scored scores mixed linearly, weights picked on validation macro AUPRC, test scored once.
Head logits are in `v2/head_scores/`, baseline scores in `v2/baselines/*_scores.npz`, fusion outputs in `v2/fusion/` and `v2/fusion3/`.

| Test macro (mean of 3 seeds) | Random AUROC / AUPRC | Lineage AUROC / AUPRC |
|---|---|---|
| Presence/absence alone | 0.954 / 0.872 | 0.890 / 0.781 |
| Presence/absence + CARD genes (no embeddings) | 0.972 / 0.923 | 0.930 / 0.841 |
| Attention + CARD genes | 0.964 / 0.896 | 0.930 / 0.834 |

Finding: head + one gene-content model beats that model alone, but fusing the two gene-content models gains as much, and adding a head
to the two gene-content models changes AUROC by -0.001 to +0.005 (better in 3 of 18 seed-by-head comparisons). No reliable gain from embeddings.

## Superseded: the original single-seed run (files directly in `results/`)

Kept for history. It used one random split with early stopping and reporting on the same 605 validation
genomes, a single seed and extra BiLSTM epochs, and no baseline. Do not cite these numbers.


Genome-level resistance prediction for **37 antibiotics** on **6,055 labelled E. coli genomes**
(taxid 562). Each genome is a set of ~4,700 unique proteins; every protein is embedded once with
`facebook/esm2_t12_35M_UR50D` (mean-pooled, 480 dims) and a small trained head reads all of them.
Code: `embed.py`, `order.py`, `amr_embed.py`. Raw-sequence baseline: `amr.py`.

## Results (superseded)

Macro over the 21 antibiotics with at least 10 resistant validation genomes. 605 validation
genomes (`split.json`: 5,450 train / 605 val, random, seed 42).

| Head | AUROC | AUPRC | Best epoch |
|---|---|---|---|
| attn (gated attention over proteins, per antibiotic) | 0.931 | 0.786 | 30 |
| cnn (1D conv along the genome) | 0.925 | 0.798 | 23 |
| transformer (self-attention over proteins) | 0.923 | 0.772 | 23 |
| bilstm (after 10 more epochs, `cont10`) | 0.912 | 0.753 | +10 |
| bilstm (30 epochs) | 0.904 | 0.740 | 30 |
| mean (mean over proteins + linear) | 0.843 | 0.621 | 30 |
| *raw-sequence CNN, 64 random proteins per genome* | *0.59* | *0.34* | *8* |

## Read this before citing the numbers

- **Single runs, one seed each.** Differences of about 0.01 between heads are within noise.
- **No held-out test set.** The best epoch was chosen on the same validation genomes the scores
  are reported on, so the scores are slightly optimistic.
- **Random split, not lineage-aware.** Near-identical strains can sit on both sides of the split.
- bilstm, attn and mean were still improving at the 30-epoch cap.
- No gene presence/absence (or other simple) baseline has been run yet.

## Files

| File | What |
|---|---|
| `head_esm2_35m_{transformer,cnn,bilstm,attn,mean}.pt` | Best-epoch head weights (state dicts) |
| `head_esm2_35m_cont10_bilstm.pt` | BiLSTM after 10 more epochs |
| `amr_metrics_esm2_35m_*.json` | Macro and per-antibiotic AUROC / AUPRC for each head |
| `amr_metrics_rawseq_cnn_64proteins.json` | Raw-sequence CNN baseline |
| `amr_summary_esm2_35m.json` | Macro metrics for the five heads |
| `heads_training_log.txt`, `bilstm_cont.log` | Per-epoch training logs |
| `split.json` | Train/val genome names and the antibiotic order (output index = this order) |

Not included: the embeddings (`emb.f16`, 1.3 GB; regenerate with `embed.py`, about 30 min on an
A10) and the ESM-2 weights (public on Hugging Face).

## Loading a head

```python
import json, torch
from amr_embed import SeqHead, MILHead

antibiotics = json.load(open("results/split.json"))["antibiotics"]   # 37 outputs, in this order
head = SeqHead(480, len(antibiotics), "cnn")        # or "transformer", "bilstm"
# head = MILHead(480, len(antibiotics), mode="attn")  # or mode="mean"
head.load_state_dict(torch.load("results/head_esm2_35m_cnn.pt", map_location="cpu"))
head.eval()
# input: x (B, N, 480) ESM-2 embeddings of a genome's proteins, mask (B, N) bool
# probs = torch.sigmoid(head(x, mask))   # (B, 37) probability of resistance
```

`cnn` and `bilstm` expect proteins in genome order (`order.py`); `transformer`, `attn` and `mean`
treat the genome as a set.
