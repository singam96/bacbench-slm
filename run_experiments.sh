#!/bin/bash
# Train every head for every split (random / lineage-aware x 3 seeds) with one budget and one stopping rule.
# Several heads run at once on the one GPU (they are small). Skips finished jobs, so it can be restarted.
# Usage (on the GPU machine):  bash run_experiments.sh [parallel_jobs]
cd "$(dirname "$0")"
PY=${PY:-/venv/main/bin/python}
EMB=${EMB:-/workspace/emb}
SPLITS=${SPLITS:-/workspace/splits}
OUT=${OUT:-/workspace/results/v2}
export PY EMB SPLITS OUT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"

run() {
  kind=$1; seed=$2; head=$3
  d="$OUT/${kind}_seed${seed}"; mkdir -p "$d"
  [ -f "$d/amr_metrics_esm2_35m_${head}.json" ] && exit 0
  "$PY" -u amr_embed.py --emb "$EMB" --out "$d" --modes "$head" --epochs 30 --patience 8 --seed "$seed" \
        --split-file "$SPLITS/${kind}_seed${seed}.json" > "$d/log_${head}.txt" 2>&1
}
export -f run

# fast heads first for every split; the slow Transformer and BiLSTM go seed by seed (seed 0 of both splits finishes first)
{
  for head in mean cnn attn; do
    for seed in 0 1 2; do for kind in random lineage; do echo "$kind $seed $head"; done; done
  done
  for seed in 0 1 2; do for kind in random lineage; do for head in transformer bilstm; do echo "$kind $seed $head"; done; done; done
} | xargs -P "${1:-3}" -L 1 bash -c 'run $0 $1 $2'
touch "$OUT/ALL_DONE"
