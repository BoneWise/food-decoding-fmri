#!/usr/bin/env bash
# k=3 and k=1 runs of the k06_05 configuration (same model and recipe; only inputs, folds and sample count differ).
# A failed run is retried once and then skipped (see outputs/cnn_v2/logs/status.tsv).
# Run from the repository root:
#   PY=/path/to/python bash scripts/run_cnn_v2_k03_k01_05.sh
#   PY=/path/to/python ONLY=k01 bash scripts/run_cnn_v2_k03_k01_05.sh   # only one of k03 / k01
set -u
PY="${PY:-python}"
ONLY="${ONLY:-}"
export PYTHONPATH=src
source scripts/_cnn_v2_common.sh
echo "=== k03/k01 (k06_05 configuration) start $(date '+%F %T') | PY=$PY | pid $$"
"$PY" -c "import torch; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available())"
echo "other cnn_v2 processes at start:"; pgrep -fl "foodpref.cnn_v2" || echo "  none"
for name in k03_05_ABDEF_wide k01_05_ABDEF_wide; do
  if [ -n "$ONLY" ] && [ "${name:0:3}" != "$ONLY" ]; then continue; fi
  run_one "$name" "$PY" -m foodpref.cnn_v2 --config "configs/cnn_v2/$name.json"
done
echo "=== k03/k01 finished $(date '+%F %T')"
