# Shared helpers for the cnn_v2 run scripts (sourced, not executed).
# A failed configuration is retried once and then skipped; the batch never aborts.
LOGDIR="outputs/cnn_v2/logs"
STATUS="${STATUS:-$LOGDIR/status.tsv}"
mkdir -p "$LOGDIR"
[ -f "$STATUS" ] || printf 'time\tname\tresult\tattempt\tlog\n' > "$STATUS"

wait_for_data() {  # wait up to 30 min for the inputs (external drive) to be reachable
  local i
  for i in $(seq 1 30); do
    if [ -f data/derived/merged/k06_seed42/beta_index.csv ] && [ -d data/derived/cache/masks ]; then
      return 0
    fi
    echo "  waiting for data (masks under data/derived/cache/masks, k=6 index) ... $i/30  $(date '+%T')"
    sleep 60
  done
  echo "  data still not reachable; trying anyway"
}

run_one() {  # run_one NAME COMMAND...  (two attempts, never returns failure)
  local name="$1"; shift
  local attempt log
  for attempt in 1 2; do
    wait_for_data
    log="$LOGDIR/${name}_try${attempt}_$(date +%Y%m%d_%H%M%S).log"
    echo "=== $name  attempt $attempt  $(date '+%F %T')  log: $log"
    if "$@" > "$log" 2>&1; then
      printf '%s\t%s\tok\t%s\t%s\n' "$(date '+%F %T')" "$name" "$attempt" "$log" >> "$STATUS"
      tail -n 3 "$log"
      return 0
    fi
    printf '%s\t%s\tFAILED\t%s\t%s\n' "$(date '+%F %T')" "$name" "$attempt" "$log" >> "$STATUS"
    echo "  !! $name failed (attempt $attempt); last lines:"
    tail -n 8 "$log"
    sleep "${RETRY_SLEEP:-30}"
  done
  echo "  !! $name skipped after two failed attempts; continuing"
  return 0
}

failed_names() {  # configurations whose attempts so far all failed
  awk -F'\t' 'NR>1 {seen[$2]=1; if ($3=="ok") ok[$2]=1} END {for (n in seen) if (!(n in ok)) print n}' "$STATUS" | sort
}

rerun_failed() {  # one more round for configurations that have not succeeded yet (e.g. after a code fix)
  local name seed
  for name in $(failed_names); do
    echo "=== rerun of previously failed $name  $(date '+%F %T')"
    case "$name" in
      k06_07_full_G_tta_seed*)
        seed=${name##*seed}
        run_one "$name" "$PY" -m foodpref.cnn_v2 --config configs/cnn_v2/k06_07_full_G_tta.json --seed "$seed" --run-name "$name" ;;
      k06_0*)
        if [ -f "configs/cnn_v2/${name}.json" ]; then
          run_one "$name" "$PY" -m foodpref.cnn_v2 --config "configs/cnn_v2/${name}.json"
        fi ;;
    esac
  done
}
