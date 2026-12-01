#!/usr/bin/env bash
# Fixed workload target: 8 x 12K padded prompts, >=200 aggregate wall tok/s.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
mode="${1:-screen}"
action="${2:---plan}"
candidate="${3:-p72-200}"
[[ $# -le 3 && ( "$action" == --plan || "$action" == --execute ) ]] || {
  echo "Usage: $0 [screen|confirm|profile|trace] [--plan|--execute] [candidate]" >&2; exit 2; }
export PERF_STREAMS=8 PERF_PADS=12000 PERF_CACHE_MODE=replay PERF_TOKENS=8192 PERF_BUDGET=1024 PERF_EFFORT=0.2 PERF_WORKLOAD=code
export PERF_PREFILL_TOKENS="${PERF_PREFILL_TOKENS:-4096}" PERF_SEED="${PERF_SEED:-1234}"
case "$mode" in
  screen)
    export PERF_REPS="${PERF_REPS:-1}"
    profiles=(p72-ref p72-dspark-head p72-dspark-absorb p72-dspark p72-wide-v3 p72-persistent p72-200 p72-200-adaptive p72-200-plus)
    ;;
  confirm)
    export PERF_REPS="${PERF_REPS:-3}"
    [[ "$PERF_REPS" =~ ^[1-9][0-9]*$ ]] && (( PERF_REPS >= 3 )) || { echo "confirm requires at least 3 reps/session" >&2; exit 2; }
    case "$candidate" in
      p72-dspark-head|p72-dspark-absorb|p72-dspark|p72-wide-v3|p72-persistent|p72-lru|p72-pair|p72-fused|p72-bf16x|p72-200|p72-200-plus|p72-200-adaptive|p72-200-covered|p72-200-calibrated) ;;
      *) echo "unknown performance candidate: $candidate" >&2; exit 2 ;;
    esac
    profiles=(p72-ref "$candidate" "$candidate" p72-ref)
    ;;
  profile)
    export PERF_REPS=1 PERF_TOKENS=512 PERF_BUDGET=128
    profiles=(kprof-p72-ref-verify kprof-p72-verify kprof-p72-ref-hold kprof-p72-hold kprof-p72-ref-absorb kprof-p72-absorb)
    ;;
  trace)
    export PERF_STREAMS=1,2,4,8 PERF_PADS=0,12000,32000 PERF_REPS="${PERF_REPS:-1}" PERF_TOKENS=512 PERF_BUDGET=128
    for depth in 1 3 5 7 0; do
      PERF_CAL_DEPTH="$depth" scripts/perf-run.sh trace-v3-fcfs-p72 "$action"
    done
    exit 0
    ;;
  *) echo "unknown campaign: $mode" >&2; exit 2 ;;
esac
# Do not touch any manifest in plan mode. Preserve partial evidence on failure.
if [[ "$action" == --execute && ( "$mode" == screen || "$mode" == confirm ) ]]; then
  mkdir -p validation/perf
  export PERF_RESULT_MANIFEST
  PERF_RESULT_MANIFEST="$(mktemp "$PWD/validation/perf/p72-$mode-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.list")"
  echo "Completed reports will be listed in $PERF_RESULT_MANIFEST"
else
  unset PERF_RESULT_MANIFEST
fi
for profile in "${profiles[@]}"; do
  scripts/perf-run.sh "$profile" "$action"
done
if [[ "$action" == --execute && ( "$mode" == screen || "$mode" == confirm ) ]]; then
  mapfile -t reports < "$PERF_RESULT_MANIFEST"
  python3 tools/perf_goal.py "$mode" "${reports[@]}" --target "${PERF_TARGET_TPS:-200}" --output "${PERF_RESULT_MANIFEST%.list}.goal.json"
fi
