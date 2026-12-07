#!/usr/bin/env bash
# Stage G: pre-specified final configuration (k06_05 + test-time shift averaging), seeds 42-46.
# Combine afterwards with foodpref.cnn_v2_report --ensemble. Failed seeds are retried once, then skipped.
#   PY=/path/to/python bash scripts/run_cnn_v2_k06_G.sh
set -u
PY="${PY:-python}"
SEEDS="${SEEDS:-42 43 44 45 46}"
export PYTHONPATH=src
source scripts/_cnn_v2_common.sh
for seed in $SEEDS; do
  name="k06_07_full_G_tta_seed${seed}"
  run_one "$name" "$PY" -m foodpref.cnn_v2 --config configs/cnn_v2/k06_07_full_G_tta.json --seed "$seed" --run-name "$name"
done
echo "=== stage G finished $(date '+%F %T')"
