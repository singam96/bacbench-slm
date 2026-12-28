# Handoff — BacBench-SLM

Last updated: 2026-12-28 · Branch `main`

## What this project is

A research benchmark on the Hugging Face BacBench antibiotic-resistance corpus
(`macwiatrak/bacbench-antibiotic-resistance-protein-sequences`), E. coli only (taxid 562). It now
has two tasks:

| Task | What is predicted | Status |
|---|---|---|
| **AMR (new, main)** | resistant / susceptible for 37 antibiotics, per **genome** | working, results in `results/` |
| Gene function (original) | the `product` label of a single **protein** (top-15 strings) | working, but weak framing (see Known issues) |

The original project was titled "AMR prediction" but only predicted gene function and never loaded
resistance labels. That gap is now closed by the AMR task.

## Latest (2026-12-29): protocol v3 follow-up

Tuned attention/CNN, ten seeds, longer window, ESM-2 150M, unseen variants: see the top of `results/README.md`. Headline: tuned attention 0.942 / 0.875 AUROC (random / lineage) vs presence/absence 0.957 / 0.921 and CARD genes 0.948 / 0.923; fusion and fair-test checks do not change the conclusion. Papers and slides are updated to v3; the v2 table below is the original three-seed protocol.

## Protocol v2 results (2026-12)

Held-out test genomes, three seeds, equal budget for all heads, random and lineage-aware splits; see
`results/README.md` for the protocol and file layout. Macro over antibiotics with >= 10 resistant test
genomes, mean ± sd over seeds.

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

Reading it: attention / Transformer / CNN cannot be separated; learned aggregation beats mean pooling;
every head drops on the lineage-aware split; **logistic regression on gene presence/absence beats every
embedding head**. Attention finds aminoglycoside CARD genes (top-10 hit rate 0.98 / 0.69 / 0.65 for
gentamicin / tobramycin / streptomycin vs chance <0.01) but not other classes. The paper, slides and
`results/v2/summary/` all derive from `results/v2/summary/summary.json`. The old single-seed numbers
(0.931 attention etc.) came from a protocol that reported on the early-stopping set; do not quote them.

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

## How the AMR pipeline works

```
protein sequences --embed.py--> unique proteins (1.35M of 29M occurrences) --ESM-2 35M--> 480-d vectors
                                   |
genome = set of ~4,700 vectors --amr_embed.py (Transformer / CNN / BiLSTM / attention / mean head)--> 37 probabilities
```

- Labels: `binary_labels.csv` in the dataset repo (`genome_name` join, 1 = resistant, 0 = susceptible,
  blank = not tested; blanks are masked out of the loss). 37 antibiotics, 6,055 of the 7,211 E. coli
  genomes have at least one label.
- Loss: masked BCE with per-antibiotic `pos_weight` (capped at 10). Metric: per-antibiotic AUROC/AUPRC.
- Why embeddings: encoding all ~4,700 proteins per genome end to end is too expensive (the 64-protein
  cap in `amr.py` hid most resistance genes). De-duplicating cuts the work ~20x.
- `cnn` and `bilstm` heads read proteins in genome order (`order.py`); `transformer`, `attn`, `mean`
  treat the genome as a set.

## Repository map

| File | Purpose |
|---|---|
| `config.py` | Single `CONFIG` dict. New `amr` section (labels file, batch size, pooling, ...) |
| `amr.py` | AMR end-to-end baseline: genome dataset, `GenomeAMRClassifier`, `LitAMR`, genome-level k-mer Random Forest, `run_amr()` |
| `embed.py` | De-duplicate proteins, embed each unique one with ESM-2 → `emb.f16` memmap (resumable) |
| `order.py` | Per-genome protein ids in genome order → `genome_order.npz` |
| `amr_embed.py` | The five heads over cached embeddings; `--resume` / `--save-tag` to continue training |
| `train.py` | Entry point. `--task gene_function` (default, original) or `--task amr` (+ `--models`, `--epochs`, `--proteins`, `--batch-size`, `--limit-batches`, ...) |
| `dataset.py`, `data_module.py`, `model.py`, `lit_module.py` | Original gene-function pipeline; `model.py` encoders are reused by `amr.py` |
| `create_report.py`, `create_html_report.py` | Reports for the **gene-function** task only (do not read AMR metrics) |
| `inspect_labels.py`, `inspect_ds.py`, `count_ecoli.py`, `dataset_sample.json`, `label_out.txt` | Dataset inspection helpers / outputs |
| `Dockerfile`, `run.bat` | Local CUDA 12.8 image (Windows host); not used for the Vast.ai runs |
| `results/` | Head weights (`*.pt`), metrics JSON, logs, `split.json`, README, PDF report |
| `requirements.txt` | Now includes `transformers` (needed by `embed.py`) |

Not in git: embeddings (`emb.f16` 1.3 GB, `genomes.npz`, `genome_order.npz`, `meta.json`) — saved
locally at `D:\Projects\Python\bacbench-slm-data\emb\`; `.gitignore` ignores `emb/`, `*.f16`, `*.npz`,
`*.pkl`, `checkpoints_amr/`, and `*.pt` except `results/*.pt`.

## How to reproduce (one GPU, ~22 GB is enough)

Local machine has no GPU workflow; runs were done on Vast.ai (below). On any CUDA box with
`pip install -r requirements.txt`:

```bash
export HF_HOME=/workspace/.hf_home            # dataset cache is ~70 GB (32 GB download + 38 GB arrow)
python train.py --task amr --models cnn --test   # smoke test (writes checkpoints_amr/test_run/)
python train.py --task amr --models cnn          # raw-sequence baseline; also writes checkpoints_amr/split.json
python embed.py --stage all                      # count + embed, ~32 min on an A10 -> /workspace/emb
python order.py                                  # genome-order ids
python amr_embed.py --modes transformer,cnn,bilstm,attn,mean   # ~35 min total on an A10
# continue a head: python amr_embed.py --modes bilstm --resume --epochs 10 --lr 5e-4 --save-tag esm2_35m_cont10
```

**Gotcha:** `amr_embed.py` reads `<out>/split.json` (written by `amr.py`'s `run_amr`). On a fresh
checkout copy `results/split.json` to `checkpoints_amr/split.json` first, or the head script fails.

Measured on an A10 (22 GB): raw-seq CNN 110 s/epoch (0.6 GiB peak); ESM-2 35M embedding of 1.35M
proteins in 32 min; heads (30 epochs): Transformer ~10 min, CNN ~2 min, BiLSTM ~18 min, attn ~3.5 min,
mean ~2 min. For the raw-seq BiLSTM and Transformer only a 60-batch probe exists (23 s / 31 s, peak
3.8 / 7.5 GiB at 2 genomes x 64 proteins); the ~10 / ~13 min per epoch figures are extrapolated from it.

## Vast.ai notes (what cost time)

- Whole AMR effort used ~$1 of GPU time (A10, $0.274/hr, ~3.3 h). **No instance is running.** Credit
  was $7.07 at last check. SSH key: `~/.ssh/vast_key`.
- Template "PyTorch (Vast) CUDA 12"; python is `/venv/main/bin/python` (system python has no torch).
  Install: `pytorch-lightning datasets scikit-learn pandas pyarrow matplotlib tabulate transformers`.
- The public repo can be `git clone`d on the instance; copy uncommitted files with `scp`.
- Image pulls can take 15+ minutes on slow hosts. One RTX 3090 sat on one layer for 25+ minutes and was
  destroyed; pick hosts with fast network (the Illinois A10, ~900 Mbps, was running in ~4 min).
- Launch long jobs with `(setsid nohup cmd > log 2>&1 < /dev/null &)`. `ssh host 'cmd &'` keeps the ssh
  session attached. Never `pkill -f "<text in your own ssh command>"` — it kills its own shell.
- Disk: dataset cache is 70 GB of the 100 GB default disk; 30 GB free.

## Dataset facts (verified)

- 26,052 genomes in total (one row each), 403 distinct taxids. Actual download is **32 GB** (the
  dataset viewer's 4.6 GB figure covers a partial index only).
- taxid 562: **7,211** genomes. Another 42 genomes sit under per-strain "Escherichia coli ..." taxids
  and are *not* included by the exact-match filter (<1%); 33 Shigella genomes are also excluded.
- 29.0M protein occurrences in the 6,055 labelled genomes, 1.35M unique sequences, ~4,758 unique
  proteins per genome on average, longest genome 5,818. 18.8% of proteins exceed 512 aa and are
  truncated to 512 for embedding.
- Label table: ampicillin (43.8% resistant) and tetracycline (40.3%) are best balanced; meropenem,
  amikacin, azithromycin have <50 resistant genomes and are not averaged.

## Known issues / open items

1. Lineage split is a proxy (accessory-proteome clusters), not a phylogenetic tree.
2. Random-split runs often hit the 30-epoch cap (heads may be slightly under-trained).
3. Proteins are truncated at 512 aa; 42% of confident CARD hits are longer (vs 19% of all proteins).
   `embed_long.py` (1,024-aa re-embedding) exists but was never run, so a longer window is untested.
4. CARD baselines use homolog models only (no point mutations such as gyrA/parC).
5. The old end-to-end raw-sequence CNN (`amr.py`) was not re-run under protocol v2 and is no longer reported.
6. `amr.py` pulls in sklearn / pytorch-lightning; `amr_embed.py` imports it. A local CPU run of `amr_attention.py`
   needs those packages (or stub the `amr` module).
7. 42 E. coli strain taxids are missed by the species filter (see Dataset facts).
8. **Gene-function task** (unchanged): see earlier notes in git history.
9. No tests, no CI, no linter config.

## Recommended next steps

| Step | Why |
|---|---|
| Re-embed with a 1,024-aa window (`embed_long.py`) and retrain the heads | tests whether truncation hurts resistance genes |
| Jointly trained combined model (embeddings + gene features) | late fusion showed no reliable gain from the heads; a joint model might still differ |
| Phylogeny-based split, other species | stronger generalisation test |

## Verification commands

```bash
python -m py_compile amr.py embed.py order.py amr_embed.py train.py config.py
python -c "import json; d=json.load(open('results/amr_summary_esm2_35m.json')); print({k: round(v['auroc'],3) for k,v in d.items()})"
python -c "import json; print(len(json.load(open('results/split.json'))['antibiotics']))"   # 37
git log --oneline -4          # fb11352 ... eaf7606 (AMR code) ... 8f64a78
```
