#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
EPISODES="${LBF_MAPPO_EPISODES:-401000}"
OUT="${LBF_MAPPO_OUTPUT_DIR:-results/lbf_mappo_tarr}"
SEED="${LBF_MAPPO_SEED:-0}"
AMBIGUOUS="${LBF_MAPPO_AMBIGUOUS:---ambiguous}"
PROFILE="${LBF_MAPPO_PROFILE:-mixed}"
DEVICE="${LBF_MAPPO_DEVICE:-cuda}"
mkdir -p "$OUT/logs"
for mode in terminal uniform tarr; do
  python experiments/lbf_mappo_tarr_runner.py --mode "$mode" --episodes "$EPISODES" --seed "$SEED" --device "$DEVICE" --ambiguity "$PROFILE" --output-dir "$OUT" $AMBIGUOUS 2>&1 | tee "$OUT/logs/${mode}_seed${SEED}.log"
done
