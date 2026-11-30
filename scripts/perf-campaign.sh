#!/usr/bin/env bash
# Explicit long-context and verification-width campaign, plan by default.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
campaign="${1:-long}"
action="${2:---plan}"
[[ $# -le 2 && ( "$action" == --plan || "$action" == --execute ) ]] || { echo "Usage: $0 [long|trace|pricing|p2] [--plan|--execute]" >&2; exit 2; }
export PERF_PREFILL_TOKENS="${PERF_PREFILL_TOKENS:-4096}"
case "$campaign" in
  long)
    # 128K at two streams is the first sustained long-context test; avoid
    # conflating nominal 256K context with eight full-window reservations.
    export PERF_REPS="${PERF_REPS:-1}" PERF_TOKENS="${PERF_TOKENS:-8192}" PERF_BUDGET="${PERF_BUDGET:-1024}"
    for spec in "32000:1,4,8" "64000:1,4,8" "128000:1,2"; do
      export PERF_PADS="${spec%%:*}" PERF_STREAMS="${spec#*:}"
      for profile in v3-fp8-fcfs v3-fp8-fcfs-shared-costs; do
        scripts/perf-run.sh "$profile" "$action"
      done
    done ;;
  trace)
    # Measure child hold/verify timing for the actual combined compute+FCFS
    # profile. Caps probe different widths; a cap is NOT a forced width.
    export PERF_REPS="${PERF_REPS:-2}" PERF_TOKENS="${PERF_TOKENS:-512}" PERF_BUDGET="${PERF_BUDGET:-128}"
    export PERF_STREAMS="${PERF_STREAMS:-1,2,4,8}" PERF_PADS="${PERF_PADS:-0,12000,32000}"
    for depth in ${PERF_CAL_DEPTHS:-1 3 5 7 0}; do
      PERF_CAL_DEPTH="$depth" scripts/perf-run.sh trace-v3-fcfs-depth "$action"
    done ;;
  pricing)
    export PERF_REPS="${PERF_REPS:-3}" PERF_STREAMS="${PERF_STREAMS:-1,4,8}" PERF_PADS="${PERF_PADS:-0,12000}"
    export PERF_TOKENS="${PERF_TOKENS:-8192}" PERF_BUDGET="${PERF_BUDGET:-1024}"
    # Counterbalanced against FCFS baseline, not the historical stock scheduler.
    for profile in v3-fp8-fcfs v3-fp8-fcfs-shared-costs v3-fp8-fcfs-adaptive v3-fp8-fcfs-adaptive v3-fp8-fcfs-shared-costs v3-fp8-fcfs; do
      scripts/perf-run.sh "$profile" "$action"
    done ;;
  p2)
    export PERF_REPS="${PERF_REPS:-1}" PERF_TOKENS="${PERF_TOKENS:-8192}" PERF_BUDGET="${PERF_BUDGET:-1024}"
    export PERF_STREAMS="${PERF_STREAMS:-1,4,8}" PERF_PADS="${PERF_PADS:-0,12000,32000}"
    for profile in v3-fp8-fcfs v3-fp8-fcfs-compact-scales v3-fp8-fcfs-context-moe; do
      scripts/perf-run.sh "$profile" "$action"
    done
    # A different sampling workload: only compare these two arms.
    for profile in v3-fp8-fcfs-bv-baseline v3-fp8-fcfs-bv-shadow; do
      scripts/perf-run.sh "$profile" "$action"
    done ;;
  *) echo "Unknown campaign: $campaign" >&2; exit 2 ;;
esac
