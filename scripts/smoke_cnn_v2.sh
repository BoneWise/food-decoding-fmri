#!/usr/bin/env bash
# Quick check that every k=6 configuration runs on this machine: fold 1, 2 epochs each.
# Writes to outputs/cnn_v2/smoke/ (not the real runs). Does not stop on a failure;
# results are listed in outputs/cnn_v2/logs/smoke_status.tsv. About 15 minutes.
#   PY=/path/to/python bash scripts/smoke_cnn_v2.sh
set -u
PY="${PY:-python}"
export PYTHONPATH=src
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
mkdir -p outputs/cnn_v2/logs
SMOKE_STATUS="outputs/cnn_v2/logs/smoke_status.tsv"
printf 'time\tname\tresult\tlog\n' > "$SMOKE_STATUS"
for cfg in configs/cnn_v2/k06_0[0-7]_*.json; do
  name=$(basename "$cfg" .json)
  log="outputs/cnn_v2/logs/smoke_${name}_$(date +%Y%m%d_%H%M%S).log"
  echo "=== smoke $name  $(date '+%F %T')"
  if "$PY" -m foodpref.cnn_v2 --config "$cfg" --only-folds 1 --epochs 2 --swa-start-epoch 2 \
       --save-root outputs/cnn_v2/smoke --run-name "smoke_${name}" > "$log" 2>&1; then
    printf '%s\t%s\tok\t%s\n' "$(date '+%F %T')" "$name" "$log" >> "$SMOKE_STATUS"
  else
    printf '%s\t%s\tFAILED\t%s\n' "$(date '+%F %T')" "$name" "$log" >> "$SMOKE_STATUS"
  fi
  tail -n 4 "$log"
done
echo "=== smoke done $(date '+%F %T')"
cat "$SMOKE_STATUS"
