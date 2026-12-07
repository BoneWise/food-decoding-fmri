#!/usr/bin/env bash
# Pre-specified k=6 ablation (configs/cnn_v2/k06_00 ... k06_06), run one after another.
# A failed configuration is retried once and then skipped (see outputs/cnn_v2/logs/status.tsv).
# Run from the repository root:
#   PY=/path/to/python bash scripts/run_cnn_v2_k06_ablation.sh            # all
#   PY=/path/to/python START=03 bash scripts/run_cnn_v2_k06_ablation.sh   # resume from k06_03
set -u
PY="${PY:-python}"
START="${START:-00}"
export PYTHONPATH=src
source scripts/_cnn_v2_common.sh
for cfg in configs/cnn_v2/k06_0[0-6]_*.json; do
  name=$(basename "$cfg" .json)
  idx=${name:4:2}
  if [[ "$idx" < "$START" ]]; then continue; fi
  run_one "$name" "$PY" -m foodpref.cnn_v2 --config "$cfg"
done
echo "=== ablation finished $(date '+%F %T')"
