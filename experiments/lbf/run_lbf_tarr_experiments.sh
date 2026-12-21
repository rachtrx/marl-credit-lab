#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
EPISODES="${LBF_TARR_EPISODES:-30000}"
OUT="${LBF_TARR_OUTPUT_DIR:-results/lbf_tarr}"
SEED="${LBF_TARR_SEED:-0}"
AMBIGUOUS="${LBF_TARR_AMBIGUOUS:---ambiguous}"
mkdir -p "$OUT/logs"

for mode in terminal uniform tarr; do
  python experiments/lbf_tarr_runner.py --mode "$mode" --seed "$SEED" \
    --episodes "$EPISODES" --output-dir "$OUT" $AMBIGUOUS \
    2>&1 | tee "$OUT/logs/${mode}_seed${SEED}.log"
done
