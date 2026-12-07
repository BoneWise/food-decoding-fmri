#!/usr/bin/env bash
# Unattended run: smoke test -> k06_00..06 -> rerun failed -> stage G (seeds 42-46) -> rerun failed.
# Never stops on a failure: each failed configuration is retried once and skipped; configurations
# that still have not succeeded get one more round after each stage (so a code fix made in the
# meantime is picked up). Results per configuration: outputs/cnn_v2/logs/status.tsv.
# Start from the repository root, in the background, keeping the Mac and its disks awake:
#   mkdir -p outputs/cnn_v2/logs
#   nohup caffeinate -ims env PY=/path/to/python bash scripts/run_cnn_v2_k06_overnight.sh \
#       > outputs/cnn_v2/logs/overnight_master.log 2>&1 &
# RUN_SMOKE=0 skips the smoke test; RUN_G=0 skips stage G. Expected: ~15 min + ~15 h + ~16 h.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export PY PYTHONPATH=src
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"  # unsupported MPS ops run on CPU instead of crashing
source scripts/_cnn_v2_common.sh
echo "=== overnight start $(date '+%F %T') | PY=$PY | pid $$"
"$PY" -c "import torch; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available())"
if [ "${RUN_SMOKE:-1}" = 1 ]; then bash scripts/smoke_cnn_v2.sh; fi
bash scripts/run_cnn_v2_k06_ablation.sh
rerun_failed
if [ "${RUN_G:-1}" = 1 ]; then
  bash scripts/run_cnn_v2_k06_G.sh
  rerun_failed
fi
echo "=== overnight finished $(date '+%F %T')"
cat "$STATUS"
