#!/usr/bin/env bash
# Explicit, isolated performance experiments. Plan mode does not start/stop anything.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
profile="${1:-baseline}"
execute="${2:---plan}"
[[ $# -le 2 && ( "$execute" == --plan || "$execute" == --execute ) ]] || { echo "Usage: $0 PROFILE [--plan|--execute]" >&2; exit 2; }
export PERF_PROFILE="$profile"
export IMAGE=tensorfold-inkling2-perf:c4-dc2ca8a-p72-v3 CONTAINER_NAME=inkling2-mini-perf
export STATE_DIR="${PERF_STATE_DIR:-$HOME/.local/state/inkling2-mini-perf}"
export HOST=127.0.0.1 PORT="${PERF_PORT:-8889}"
export MODEL_VARIANT=unbound HF_REVISION=14d5c3e1ced6140d2f150feb74e4c60f65be7bf5 MODEL_FETCH=0 DRAFTER_FETCH=0
export VALIDATE_ON_START=0 CONTEXT=262144 PARALLEL=8 MAX_TOKENS=16384
export DRAFTS=1 DRAFTER=hybrid KV_DTYPE=bf16 SHARED_KV=1 PROMPT_CACHE_GIB=20
export VISION=1 VISION_URLS=0 THINKING=1 REASONING_EFFORT=0.20 THINKING_BUDGET=1024
export TEMPERATURE=0.6 TOP_P=1.0 TOP_K=0 TF_REASONING_FIELD=both TF_TOOL_CALL_GUARD=1
export TF_INKLING2_DRAFT_KEEP=1 TF_INKLING2_DRAFT_STASH_MIB=512 TF_INKLING2_DRAFT_PAGES=1
export TENSORFOLD_PREFILL_SHORT_ROWS=1024 TENSORFOLD_PREFILL_SHORT_BURST=2
# Reset scheduler state across every experiment, including shell/.env carryover.
# stock is a recipe sentinel: config.sh consumes it after loading .env,
# leaving the engine's default prefill policy UNSET (not the string stock).
export TENSORFOLD_PREFILL_POLICY=stock TENSORFOLD_PREFILL_TOKENS=2048
export TENSORFOLD_MEMORY_RESERVE_GIB=12 MEM_FLOOR_GIB=12 MEM_CHECK=1
export TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 TF_INKLING2_ATTN_FP8_TC=1
export TF_INKLING2_WIDE_GRAPHS=1 TF_INKLING2_GRAPHS=1 TF_INKLING2_DECODE_KV_CONV_PREP=1
export TF_INKLING2_LONE_COSTS=1 TF_INKLING2_SHARED_COSTS=0 TF_INKLING2_DFLASH2_CHANCES_SHARED=0
export TF_INKLING2_DFLASH2_MAX_PROMPT=2048 TF_INKLING2_DFLASH2_FOLLOW_MAX=4096
export TF_INKLING2_PERF_ADAPTIVE=0 TF_INKLING2_PERF_LEARN_ROWS=0 TF_INKLING2_PERF_GRAPH_LRU=0 TF_INKLING2_PERF_TRACE=0
export TF_INKLING2_PERF_SHARED_DEPTH=0 TF_INKLING2_VERIFY_TRACE=0 TF_SHARED_PRICE_LOG=0 TF_KPROF=0
export TF_INKLING2_PDL=0 NATIVE_FP_DECODE=1
export TF_INKLING2_PERF_FP8_PAGES=0 TF_INKLING2_PERF_FP8_ATTN_PAIR=0 TF_INKLING2_PERF_MOE_CONV_FUSED=0
export TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS=0 TF_INKLING2_PERF_MXFP8_TC_MIN_ROWS=0
export TF_INKLING2_PERF_CONTEXT_MS="" TF_INKLING2_PERF_CONTEXT_STRICT=0 TF_INKLING2_PERF_CONTEXT_TRACE=0 TF_KPROF_PHASE=all
# Keep these isolated so a prior calibration cannot silently contaminate baseline.
export TF_INKLING2_PERF_VERIFY_MS="" TF_INKLING2_PERF_DFLASH_HOLD_MS="" TF_INKLING2_PERF_DSPARK_HOLD_MS=""
source ./scripts/v3-config.sh
v3_reset
case "$profile" in
  baseline) ;;
  p51-compat) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 ;;
  v3-prefill|v3-decode|v3-bf16x|v3-hotvocab|v3-fp8-hybrid|v3-fp8-fcfs|v3-fp8-fcfs-shared-costs|v3-fp8-fcfs-adaptive|v3-fp8-fcfs-adaptive-covered|v3-fp8-fcfs-adaptive-calibrated|v3-fp8-fcfs-depth|v3-fp8-fcfs-compact-scales|v3-fp8-fcfs-bv-baseline|v3-fp8-fcfs-bv-shadow|v3-fp8-fcfs-context-moe|trace-v3-fcfs-compact-scales|trace-v3-fcfs|trace-v3-fcfs-adaptive|trace-v3-fcfs-depth|v3-fp8-shared-costs|v3-fp8-adaptive|v3-full)
    export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1
    case "$profile" in
      v3-prefill) v3_enable_prefill ;;
      v3-decode) v3_enable_decode ;;
      v3-bf16x) export TF_INKLING2_HEAD_BF16X=1 ;;
      v3-hotvocab) export TF_INKLING2_DFLASH2_HOTVOCAB=1 ;;
      *)
        v3_enable_prefill
        v3_enable_decode
        if [[ "$profile" == v3-full ]]; then
          export TF_INKLING2_HEAD_BF16X=1 TF_INKLING2_DFLASH2_HOTVOCAB=1
        fi
        if [[ "$profile" == v3-fp8-fcfs* || "$profile" == trace-v3-fcfs* ]]; then
          export TENSORFOLD_PREFILL_POLICY=fcfs TENSORFOLD_PREFILL_TOKENS="${PERF_PREFILL_TOKENS:-4096}"
          [[ "$TENSORFOLD_PREFILL_TOKENS" =~ ^(512|1024|2048|4096|8192)$ ]] || { echo "invalid v3 FCFS chunk size" >&2; exit 2; }
        fi
        case "$profile" in
          v3-fp8-shared-costs|v3-fp8-adaptive|v3-fp8-fcfs-shared-costs|v3-fp8-fcfs-adaptive*|v3-fp8-fcfs-depth|trace-v3-fcfs*) export TF_INKLING2_SHARED_COSTS=1 ;;
        esac
        case "$profile" in
          v3-fp8-adaptive|v3-fp8-fcfs-adaptive*|trace-v3-fcfs-adaptive) export TF_INKLING2_PERF_ADAPTIVE=1 ;;
        esac
        case "$profile" in
          trace-v3-fcfs*) export TF_INKLING2_PERF_TRACE=1 TF_INKLING2_VERIFY_TRACE=1 TF_SHARED_PRICE_LOG=1 ;;
        esac
        case "$profile" in
          v3-fp8-fcfs-compact-scales|trace-v3-fcfs-compact-scales)
            export TF_INKLING2_PERF_COMPACT_SCALES=1
            if [[ "$profile" == trace-* ]]; then export TF_INKLING2_PERF_SCALE_TRACE=1; fi ;;
          v3-fp8-fcfs-bv-baseline|v3-fp8-fcfs-bv-shadow)
            export TOP_K=20 TF_INKLING2_COPY_DRAFTS=0 TF_INKLING2_DRAFT_KEYED=1
            if [[ "$profile" == *shadow ]]; then
              export TF_INKLING2_DFLASH2_BV_STATS=1 TF_INKLING2_PERF_HYBRID_BV_SHADOW=1
            fi ;;
          v3-fp8-fcfs-context-moe)
            export TF_INKLING2_PERF_MOE_V3_MIN_POS="${PERF_MOE_V3_MIN_POS:-8192}" ;;
        esac
        case "$profile" in
          v3-fp8-fcfs-depth|trace-v3-fcfs-depth)
            : "${PERF_CAL_DEPTH:?Set PERF_CAL_DEPTH (0=uncapped or 1..7)}"
            [[ "$PERF_CAL_DEPTH" =~ ^[0-7]$ ]] || { echo "PERF_CAL_DEPTH must be 0..7" >&2; exit 2; }
            export TF_INKLING2_PERF_SHARED_DEPTH="$PERF_CAL_DEPTH" ;;
        esac ;;

    esac ;;
  p72-ref|p72-dspark-head|p72-dspark-absorb|p72-dspark|p72-wide-v3|p72-persistent|p72-lru|p72-pair|p72-fused|p72-bf16x|p72-200|p72-200-plus|p72-200-adaptive|p72-200-covered|p72-200-calibrated|trace-v3-fcfs-p72|kprof-p72-ref-verify|kprof-p72-ref-hold|kprof-p72-ref-absorb|kprof-p72-verify|kprof-p72-hold|kprof-p72-absorb)
    export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 TF_INKLING2_SHARED_COSTS=1
    export TENSORFOLD_PREFILL_POLICY=fcfs TENSORFOLD_PREFILL_TOKENS="${PERF_PREFILL_TOKENS:-4096}"
    [[ "$TENSORFOLD_PREFILL_TOKENS" =~ ^(512|1024|2048|4096|8192)$ ]] || { echo "invalid p72 FCFS chunk size" >&2; exit 2; }
    v3_enable_prefill
    v3_enable_decode
    case "$profile" in
      p72-dspark-head|p72-dspark|p72-200*|trace-v3-fcfs-p72|kprof-p72-verify|kprof-p72-hold|kprof-p72-absorb)
        export TF_INKLING2_PERF_DSPARK_HEAD_COMPACT=1 TF_INKLING2_PERF_DSPARK_SKIP_INACTIVE=1 ;;
    esac
    case "$profile" in
      p72-dspark-absorb|p72-dspark|p72-200*|trace-v3-fcfs-p72|kprof-p72-verify|kprof-p72-hold|kprof-p72-absorb)
        export TF_INKLING2_PERF_DSPARK_ABSORB_BATCH=1 ;;
    esac
    case "$profile" in
      p72-wide-v3|p72-persistent|p72-200*|trace-v3-fcfs-p72|kprof-p72-verify|kprof-p72-hold|kprof-p72-absorb)
        export TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS="${PERF_VERIFY_MOE_MIN_ROWS:-32}"
        [[ "$TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS" =~ ^(1[6-9]|[2-5][0-9]|6[0-4])$ ]] || { echo "invalid p72 verify V3 threshold" >&2; exit 2; } ;;
    esac
    case "$profile" in
      p72-persistent|p72-200*|trace-v3-fcfs-p72|kprof-p72-verify|kprof-p72-hold|kprof-p72-absorb)
        export TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS="${PERF_VERIFY_MOE_CTAS:-384}" ;;
    esac
    case "$profile" in
      p72-lru) export TF_INKLING2_PERF_GRAPH_LRU=1 ;;
      p72-pair) export TF_INKLING2_PERF_FP8_ATTN_PAIR=1 ;;
      p72-fused) export TF_INKLING2_PERF_MOE_CONV_FUSED=1 ;;
      p72-bf16x) export TF_INKLING2_HEAD_BF16X=1 ;;
      p72-200-plus) export TF_INKLING2_PERF_GRAPH_LRU=1 TF_INKLING2_PERF_FP8_ATTN_PAIR=1 TF_INKLING2_PERF_MOE_CONV_FUSED=1 ;;
      p72-200-adaptive|p72-200-covered|p72-200-calibrated) export TF_INKLING2_PERF_ADAPTIVE=1 ;;
      trace-v3-fcfs-p72)
        export TF_INKLING2_PERF_TRACE=1 TF_INKLING2_VERIFY_TRACE=1 TF_SHARED_PRICE_LOG=1
        export TF_INKLING2_PERF_SHARED_DEPTH="${PERF_CAL_DEPTH:-0}"
        [[ "$TF_INKLING2_PERF_SHARED_DEPTH" =~ ^[0-7]$ ]] || { echo "invalid p72 depth cap" >&2; exit 2; } ;;
      kprof-p72-*)
        export TF_KPROF=1 TF_KPROF_EVERY="${PERF_KPROF_EVERY:-10000}" TF_INKLING2_GRAPHS=0 TF_INKLING2_WIDE_GRAPHS=0
        case "$profile" in
          *-verify) export TF_KPROF_PHASE=verify ;;
          *-hold) export TF_KPROF_PHASE=draft_hold ;;
          *-absorb) export TF_KPROF_PHASE=draft_absorb ;;
        esac ;;
    esac ;;
  v3-dflash-base|v3-dflash-vcap|v3-dflash-bv|v3-dflash-bv-full|v3-dflash-pricing|v3-fp8-expand-fixed)
    export CONTEXT=32768 DRAFTER=dflash2 KV_DTYPE=fp8 SHARED_KV=0 TF_INKLING2_DRAFT_PAGES=0
    case "$profile" in
      v3-dflash-vcap) export TF_INKLING2_DFLASH2_VCAP=1 ;;
      v3-dflash-bv) export TF_INKLING2_DFLASH2_VCAP=1 TF_INKLING2_DFLASH2_BV=1 TOP_K=20 ;;
      v3-dflash-bv-full) export TF_INKLING2_DFLASH2_VCAP=1 TF_INKLING2_DFLASH2_BV=1 TF_INKLING2_DFLASH2_BV_FULL=1 TF_INKLING2_SAMPLED_TAIL_V2=1 ;;
      v3-dflash-pricing) export TF_INKLING2_DFLASH2_VCAP=1 TF_INKLING2_DFLASH2_HOTVOCAB=1 TF_INKLING2_DFLASH2_PRICING_V2=1 ;;
      v3-fp8-expand-fixed) v3_enable_prefill; export TF_INKLING2_FA2_KV8_EXPAND=1 ;;
    esac ;;
  shared-costs) export TF_INKLING2_SHARED_COSTS=1 ;;
  learn) export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_LEARN_ROWS=1 ;;
  adaptive) export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_ADAPTIVE=1 ;;
  adaptive-learn) export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_ADAPTIVE=1 TF_INKLING2_PERF_LEARN_ROWS=1 ;;
  adaptive-context|adaptive-context-covered|trace-context|fp8-adaptive-context|fp8-adaptive-context-covered|trace-fp8-context)
    : "${PERF_CONTEXT_MS:?Set reviewed PERF_CONTEXT_MS from new contextual trace report for this KV/kernel profile}"
    export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_ADAPTIVE=1 TF_INKLING2_PERF_CONTEXT_MS="$PERF_CONTEXT_MS"
    case "$profile" in *covered) export TF_INKLING2_PERF_CONTEXT_STRICT=1 ;; esac
    case "$profile" in fp8-*|trace-fp8-*) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 ;; esac
    case "$profile" in trace-*) export TF_INKLING2_PERF_CONTEXT_TRACE=1 TF_INKLING2_PERF_TRACE=1 TF_INKLING2_VERIFY_TRACE=1 TF_SHARED_PRICE_LOG=1 ;; esac ;;
  adaptive-calibrated)
    export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_ADAPTIVE=1
    export TF_INKLING2_PERF_VERIFY_MS="${PERF_VERIFY_MS:-}"
    export TF_INKLING2_PERF_DFLASH_HOLD_MS="${PERF_DFLASH_HOLD_MS:-}"
    export TF_INKLING2_PERF_DSPARK_HOLD_MS="${PERF_DSPARK_HOLD_MS:-}" ;;
  adaptive-lru) export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_ADAPTIVE=1 TF_INKLING2_PERF_LEARN_ROWS=1 TF_INKLING2_PERF_GRAPH_LRU=1 ;;
  lru) export TF_INKLING2_PERF_GRAPH_LRU=1 ;;
  depth-3) export TF_INKLING2_PERF_SHARED_DEPTH=3 ;;
  depth-5) export TF_INKLING2_PERF_SHARED_DEPTH=5 ;;
  dflash2) export DRAFTER=dflash2 ;;
  dspark) export DRAFTER=dspark ;;
  route-4k) export TF_INKLING2_DFLASH2_MAX_PROMPT=4096 TF_INKLING2_DFLASH2_FOLLOW_MAX=8192 ;;
  route-8k) export TF_INKLING2_DFLASH2_MAX_PROMPT=8192 TF_INKLING2_DFLASH2_FOLLOW_MAX=16384 ;;
  bf16-fixed) export CONTEXT=32768 KV_DTYPE=bf16 SHARED_KV=0 TF_INKLING2_DRAFT_PAGES=0 ;;
  fp8-fixed) export CONTEXT=32768 KV_DTYPE=fp8 SHARED_KV=0 TF_INKLING2_DRAFT_PAGES=0 ;;
  bf16-shared-32k) export CONTEXT=32768 ;;
  fp8-shared-32k) export CONTEXT=32768 KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 ;;
  fp8-shared) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 ;;
  fp8-shared-costs) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 TF_INKLING2_SHARED_COSTS=1 ;;
  fp8-adaptive) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_ADAPTIVE=1 ;;
  fp8-shared-pair-256k) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 TF_INKLING2_PERF_FP8_ATTN_PAIR=1 ;;
  prefill-fcfs|fp8-prefill-fcfs)
    export TENSORFOLD_PREFILL_POLICY=fcfs TENSORFOLD_PREFILL_TOKENS="${PERF_PREFILL_TOKENS:-2048}"
    [[ "$TENSORFOLD_PREFILL_TOKENS" =~ ^(512|1024|2048|4096|8192)$ ]] || { echo "PERF_PREFILL_TOKENS must be 512,1024,2048,4096 or 8192" >&2; exit 2; }
    if [[ "$profile" == fp8-* ]]; then export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1; fi ;;
  prefill-short)
    export TENSORFOLD_PREFILL_SHORT_ROWS="${PERF_PREFILL_SHORT_ROWS:-2048}" TENSORFOLD_PREFILL_SHORT_BURST="${PERF_PREFILL_SHORT_BURST:-2}"
    [[ "$TENSORFOLD_PREFILL_SHORT_ROWS" =~ ^(256|512|1024|2048|4096|8192)$ && "$TENSORFOLD_PREFILL_SHORT_BURST" =~ ^[1-8]$ ]] || { echo "Invalid prefill short rows or burst" >&2; exit 2; } ;;
  fp8-fixed-pair) export CONTEXT=32768 KV_DTYPE=fp8 SHARED_KV=0 TF_INKLING2_DRAFT_PAGES=0 TF_INKLING2_PERF_FP8_ATTN_PAIR=1 ;;
  fp8-shared-pair) export CONTEXT=32768 KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 TF_INKLING2_PERF_FP8_ATTN_PAIR=1 ;;
  wide-nvfp4) export TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS="${PERF_TC_MIN_ROWS:-32}" ;;
  wide-mxfp8) export TF_INKLING2_PERF_MXFP8_TC_MIN_ROWS="${PERF_TC_MIN_ROWS:-32}" ;;
  wide-tc) export TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS="${PERF_TC_MIN_ROWS:-32}" TF_INKLING2_PERF_MXFP8_TC_MIN_ROWS="${PERF_TC_MIN_ROWS:-32}" ;;
  fused-moe) export TF_INKLING2_PERF_MOE_CONV_FUSED=1 ;;
  wide-tc-fused) export TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS="${PERF_TC_MIN_ROWS:-32}" TF_INKLING2_PERF_MXFP8_TC_MIN_ROWS="${PERF_TC_MIN_ROWS:-32}" TF_INKLING2_PERF_MOE_CONV_FUSED=1 ;;
  kernel-unfused) export TF_INKLING2_DECODE_KV_CONV_PREP=0 ;;
  kernel-pdl) export TF_INKLING2_PDL=1 ;;
  kernel-generic) export NATIVE_FP_DECODE=0 ;;
  trace|trace-adaptive|trace-fp8|trace-fp8-adaptive)
    export TF_INKLING2_SHARED_COSTS=1 TF_INKLING2_PERF_TRACE=1 TF_INKLING2_VERIFY_TRACE=1 TF_SHARED_PRICE_LOG=1
    case "$profile" in *adaptive) export TF_INKLING2_PERF_ADAPTIVE=1 ;; esac
    case "$profile" in trace-fp8*) export KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 ;; esac ;;
  kprof|kprof-verify|kprof-prefill|kprof-hold|kprof-absorb|kprof-read|kprof-rollback)
    export TF_KPROF=1 TF_KPROF_EVERY="${PERF_KPROF_EVERY:-10000}" TF_INKLING2_GRAPHS=0 TF_INKLING2_WIDE_GRAPHS=0
    case "$profile" in
      kprof-verify) export TF_KPROF_PHASE=verify ;;
      kprof-prefill) export TF_KPROF_PHASE=prefill ;;
      kprof-hold) export TF_KPROF_PHASE=draft_hold ;;
      kprof-absorb) export TF_KPROF_PHASE=draft_absorb ;;
      kprof-read) export TF_KPROF_PHASE=draft_read ;;
      kprof-rollback) export TF_KPROF_PHASE=rollback ;;
    esac ;;
  *) echo "Unknown profile: $profile" >&2; exit 2 ;;
esac
v3_validate || exit 2
# Calibrated profiles accept only a reviewed, provenance-bound JSON report.
# Never source a candidate env file or execute strings extracted from JSON.
case "$profile" in
  v3-fp8-fcfs-adaptive-covered|v3-fp8-fcfs-adaptive-calibrated|p72-200-covered|p72-200-calibrated)
    : "${PERF_CALIBRATION_JSON:?Set PERF_CALIBRATION_JSON from tools/perf_v3_calibrate.py fit}"
    _cal_mode=context
    [[ "$profile" != *calibrated ]] || _cal_mode=holds
    # Resolve defaults and dotenv exactly as start.sh does. For execution the
    # currently installed image must also match the trace image, not merely its tag.
    _cal_values=$(
      source ./scripts/config.sh
      _cal_args=()
      if [[ "$execute" == --execute ]]; then
        _image_id=$(docker image inspect -f '{{.Id}}' "$IMAGE") || exit 1
        _cal_args+=(--image-id "$_image_id")
      fi
      python3 tools/perf_v3_calibrate.py load "$PERF_CALIBRATION_JSON" --mode "$_cal_mode" --patch-hash "$(image_hash)" --revision "$HF_REVISION" "${_cal_args[@]}"
    ) || { echo "Calibration provenance/coverage check failed" >&2; exit 2; }
    while IFS='=' read -r key value; do
      case "$key" in
        TF_INKLING2_PERF_CONTEXT_MS|TF_INKLING2_PERF_DFLASH_HOLD_MS|TF_INKLING2_PERF_DSPARK_HOLD_MS) export "$key=$value" ;;
        *) echo "Unexpected calibration key" >&2; exit 2 ;;
      esac
    done <<< "$_cal_values"
    if [[ "$_cal_mode" == context ]]; then
      export TF_INKLING2_PERF_CONTEXT_STRICT=1
    fi
    unset _cal_values _cal_mode key value ;;
esac
# TF_INKLING2_VERIFY_TRACE historically tests the leading byte, but the
# kernel and draft profilers may test presence, not value. Do not pass off keys.
[[ "$TF_INKLING2_VERIFY_TRACE" == 1 ]] || unset TF_INKLING2_VERIFY_TRACE
[[ "$TF_KPROF" == 1 ]] || unset TF_KPROF TF_KPROF_PHASE TF_KPROF_EVERY
[[ "$TF_SHARED_PRICE_LOG" == 1 ]] || unset TF_SHARED_PRICE_LOG
export API_URL="http://127.0.0.1:$PORT"
streams="${PERF_STREAMS:-1,4,8}"; pads="${PERF_PADS:-0,12000}"; reps="${PERF_REPS:-2}"; tokens="${PERF_TOKENS:-8192}"
diagnostic=0
case "$profile" in trace|trace-*|kprof*) diagnostic=1 ;; esac
if (( diagnostic )); then
  streams="${PERF_STREAMS:-4,8}"; pads="${PERF_PADS:-0,12000}"; reps="${PERF_REPS:-1}"; tokens="${PERF_TOKENS:-512}"
fi
# Fixed caps keep short profiling requests legal.
budget="${PERF_BUDGET:-1024}"
if (( diagnostic )); then budget="${PERF_BUDGET:-128}"; fi
cache_mode="${PERF_CACHE_MODE:-replay}"; effort="${PERF_EFFORT:-0.2}"; seed="${PERF_SEED:-1234}"; workload="${PERF_WORKLOAD:-code}"
case "$cache_mode" in cold|warm|both|replay) ;; *) echo "Invalid PERF_CACHE_MODE" >&2; exit 2 ;; esac
case "$workload" in code|prose) ;; *) echo "Invalid PERF_WORKLOAD" >&2; exit 2 ;; esac
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid PERF_SEED" >&2; exit 2; }
echo "Profile=$profile  container=$CONTAINER_NAME  image=$IMAGE  endpoint=$API_URL"
echo "Drafter=$DRAFTER top_k=$TOP_K"
echo "Depth cap=$TF_INKLING2_PERF_SHARED_DEPTH calibration=${PERF_CALIBRATION_JSON:-none}"
echo "P2: compact_scales=$TF_INKLING2_PERF_COMPACT_SCALES shadow_bv=$TF_INKLING2_PERF_HYBRID_BV_SHADOW moe_v3_min_pos=$TF_INKLING2_PERF_MOE_V3_MIN_POS"
v3_print
echo "P72: head_compact=$TF_INKLING2_PERF_DSPARK_HEAD_COMPACT skip_inactive=$TF_INKLING2_PERF_DSPARK_SKIP_INACTIVE absorb_batch=$TF_INKLING2_PERF_DSPARK_ABSORB_BATCH verify_v3_min=$TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS persistent_ctas=$TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS"
echo "Workload streams=$streams pads=$pads reps=$reps tokens=$tokens budget=$budget cache=$cache_mode effort=$effort seed=$seed workload=$workload"
echo "Context=$CONTEXT KV=$KV_DTYPE shared=$SHARED_KV NVTC=$TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS MXTC=$TF_INKLING2_PERF_MXFP8_TC_MIN_ROWS fused=$TF_INKLING2_PERF_MOE_CONV_FUSED phase=${TF_KPROF_PHASE:-none}"
echo "Pricing shared=$TF_INKLING2_SHARED_COSTS adaptive=$TF_INKLING2_PERF_ADAPTIVE strict=$TF_INKLING2_PERF_CONTEXT_STRICT pair=$TF_INKLING2_PERF_FP8_ATTN_PAIR diagnostic=$diagnostic prefill=${TENSORFOLD_PREFILL_POLICY:-stock}/${TENSORFOLD_PREFILL_TOKENS:-default} short=$TENSORFOLD_PREFILL_SHORT_ROWS/$TENSORFOLD_PREFILL_SHORT_BURST"
if [[ "$execute" == --plan ]]; then
  echo "Plan only. Stop the qualified server manually after its benchmark finishes, then use --execute."
  exit 0
fi
if [[ "$(docker inspect --type container -f '{{.State.Running}}' inkling2-mini-tf 2>/dev/null || true)" == true ]]; then
  echo "Qualified server is running. Refusing to compete for the Spark or stop it." >&2; exit 1
fi
stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
out="validation/perf/$profile-$stamp"
mkdir -p "$(dirname "$out")"
./start.sh restart
# Capture only allowlisted tuning variables, not the container's secret environment.
{
  printf 'repo_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'image_id=%s\n' "$(docker inspect -f '{{.Image}}' "$CONTAINER_NAME")"
  env | LC_ALL=C sort | grep -E '^(PERF_PROFILE|MODEL_VARIANT|HF_REVISION|CONTEXT|PARALLEL|MAX_TOKENS|DRAFTER|KV_DTYPE|SHARED_KV|PROMPT_CACHE_GIB|TF_INKLING2_[A-Z0-9_]+|TF_KPROF(_[A-Z0-9_]+)?|TF_SHARED_PRICE_LOG|TENSORFOLD_PREFILL_[A-Z0-9_]+|TF_QMMF_[A-Z0-9_]+|TF_CK8_[A-Z0-9_]+|TOP_K|NATIVE_FP_DECODE)='
} > "$out.profile"
docker logs "$CONTAINER_NAME" > "$out.startup.log" 2>&1
# Record effective settings from the actual container, not only requested shell exports.
python3 tools/perf_v3_calibrate.py capture --container "$CONTAINER_NAME" --profile "$profile" --output "$out.settings.json"
set +e
python3 tools/bench_agents.py --streams "$streams" --pad "$pads" --reps "$reps" \
  --tokens "$tokens" --thinking-budget "$budget" --effort "$effort" --seed "$seed" \
  --cache-mode "$cache_mode" --workload "$workload" --top-k "$TOP_K" --json-out "$out.json"
rc=$?
set -e
docker logs "$CONTAINER_NAME" > "$out.log" 2>&1
if (( rc != 0 )); then exit "$rc"; fi
python3 tools/perf_report.py "$out.json" --json-out "$out.summary.json"
echo "Report: $out.json; trace: $out.log"
echo "The isolated performance server remains running; stop it with ./stop.sh from this worktree."
# Diagnostics deliberately truncate; performance experiments must complete.
if (( ! diagnostic )); then
  python3 - "$out.summary.json" <<'PY'
import json, sys
rows=json.load(open(sys.argv[1]))["reports"][0]["cells"]
if not rows or any(c["requests"] <= 0 or c["completed"] != c["requests"] or c["budget_ok"] != c["requests"] or c["decode_coverage"] != c["requests"] for c in rows):
    print("Performance workload did not pass completion/budget/telemetry gates", file=sys.stderr)
    sys.exit(1)
PY
fi

# A campaign records only successfully completed runner invocations. Diagnostic
# files are excluded from the performance-goal manifest.
if (( ! diagnostic )) && [[ -n "${PERF_RESULT_MANIFEST:-}" ]]; then
  printf '%s\n' "$out.json" >> "$PERF_RESULT_MANIFEST"
fi
