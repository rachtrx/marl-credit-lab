#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

EPISODES="${LBF_EPISODES:-20000}"
SEEDS="${LBF_SEEDS:-0 1 2 3 4}"
OUT="${LBF_OUTPUT_DIR:-results/lbf_credit_stress}"
mkdir -p "$OUT/logs"

for seed in $SEEDS; do
  for mode in terminal uniform oracle_progress; do
    log="$OUT/logs/${mode}_seed${seed}.log"
    echo "[$(date -Is)] starting mode=$mode seed=$seed" | tee "$log"
    python experiments/lbf_credit_stress_test.py \
      --mode "$mode" --seed "$seed" --episodes "$EPISODES" \
      --output-dir "$OUT" 2>&1 | tee -a "$log"
  done
done

python experiments/summarize_lbf_credit.py --input-dir "$OUT" --output "$OUT/summary.csv"
echo "[$(date -Is)] all LBF credit experiments completed"
