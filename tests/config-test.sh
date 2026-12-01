#!/usr/bin/env bash
# CPU-only regression tests; never load the model or run Docker.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/home"
cd "$tmp"
cfg="$root/scripts/config.sh"
for script in "$root/start.sh" "$root/stop.sh" "$root"/scripts/*.sh; do bash -n "$script"; done
check() {
  local expected=$1
  shift
  local got
  got=$(env -i PATH="$PATH" HOME="$tmp/home" "$@" bash -eu -c 'source "$1"; printf "%s|%s|%s|%s|%s|%s" "$MODEL_VARIANT" "$MODEL_LABEL" "$MODEL_FETCH" "$REASONING_EFFORT" "$TEMPERATURE" "${TF_REASONING_FIELD:-}"' _ "$cfg")
  [[ "$got" == "$expected" ]] || { printf 'expected %s\nactual   %s\n' "$expected" "$got" >&2; exit 1; }
}
check 'stock|Inkling-2-Mini|1||1.0|'
check 'derisked|Inkling-2-Mini-Derisked|0||1.0|both' RERISKED=1
check 'derisked|Inkling-2-Mini-Derisked|0||1.0|both' DERISKED=1
check 'unbound|Inkling-2-Mini-Unbound|1|low|0.6|both' MODEL_VARIANT=unbound
check 'unbound|Inkling-2-Mini-Unbound|1|low|0.6|both' MODEL_VARIANT=unbound RERISKED=1
check 'stock|Inkling-2-Mini|1||1.0|' MODEL_VARIANT=stock RERISKED=1
check 'unbound|Inkling-2-Mini-Unbound|0|medium|0.7|both' MODEL_VARIANT=unbound MODEL_FETCH=0 REASONING_EFFORT=medium TEMPERATURE=0.7
if env -i PATH="$PATH" HOME="$tmp/home" MODEL_VARIANT=wrong bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo 'invalid model selector accepted' >&2; exit 1
fi
# Verify latest-ref defaults, shared manifest and that a partial download is not considered ready.
env -i PATH="$PATH" HOME="$tmp/home" MODEL_VARIANT=unbound bash -eu -c '
  source "$1"
  [[ "$HF_REPO" == nokeepai/Inkling-2-Mini-Unbound ]]
  [[ "$HF_REVISION" == main ]]
  [[ -z "$SHARD_SHA256" ]]
  [[ "$UNBOUND_MODEL_ROOT" == "$HOME/models/hf/Inkling-2-Mini-Unbound" ]]
  if model_files_ready; then exit 1; fi
  for f in "${MODEL_FILES[@]}"; do mkdir -p "$(dirname "$MODEL_DIR/$f")"; printf x > "$MODEL_DIR/$f"; done
  model_files_ready
  stamp=$(weights_stamp)
  SHARD_SHA256=changed
  [[ "$stamp" != "$(weights_stamp)" ]]
' _ "$cfg"
cp "$root/.env.example" .env
check 'unbound|Inkling-2-Mini-Unbound|1|low|0.6|both'
check 'stock|Inkling-2-Mini|1|low|0.6|both' MODEL_VARIANT=stock
echo 'PASS: syntax, model selection, legacy aliases, env precedence, latest ref and manifest'
python3 "$root/tests/unbound-sync-test.py"

# PR #2 configuration regression: mode wiring and memory estimator.
rm -f "$tmp/.env"
env -i PATH="$PATH" HOME="$tmp/home" MODEL_VARIANT=unbound bash -eu -c '
  source "$1"
  [[ "$DRAFTER" == dflash2 && "$DFLASH2" == 1 && "$DSPARK" == 0 ]]
  [[ "$SHARED_KV" == 0 && "$KV_DTYPE" == fp8 ]]
  [[ "$IMAGE" == tensorfold-inkling2-perf:* && "$CONTAINER_NAME" == inkling2-mini-perf && "$PORT" == 8889 ]]
  [[ "$(mem_need_gib)" == 80 ]]
' _ "$cfg"
env -i PATH="$PATH" HOME="$tmp/home" MODEL_VARIANT=unbound DRAFTER=hybrid KV_DTYPE=bf16 SHARED_KV=1 PROMPT_CACHE_GIB=20 bash -eu -c '
  source "$1"
  [[ "$DFLASH2" == 1 && "$DSPARK" == 1 && "$WEIGHTS_GIB" == 29 ]]
  [[ "$TF_INKLING2_DSPARK_DIR" == "$MODEL_MOUNT" ]]
  [[ "$TF_INKLING2_SHARED_KV" == 1 && "$TF_INKLING2_DRAFT_PAGES" == 1 ]]
  [[ "$TF_INKLING2_LONE_COSTS" == 1 && "$TF_INKLING2_SHARED_COSTS" == 0 ]]
  [[ "$PROMPT_CACHE_GIB" == 20 ]]
  [[ "$(mem_need_gib)" == $((WEIGHTS_GIB + $(kv_gib "$CONTEXT") + 4 + MEM_FLOOR_GIB)) ]]
' _ "$cfg"
env -i PATH="$PATH" HOME="$tmp/home" DRAFTER=hybrid DRAFTS=0 bash -eu -c '
  source "$1"
  [[ "$DFLASH2" == 0 && "$DSPARK" == 0 && "$(drafts_label)" == off ]]
' _ "$cfg"
if env -i PATH="$PATH" HOME="$tmp/home" KV_DTYPE=fp8 SHARED_KV=1 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo 'shared FP8 KV incorrectly accepted' >&2; exit 1
fi
env -i PATH="$PATH" HOME="$tmp/home" KV_DTYPE=fp8 SHARED_KV=1 TF_INKLING2_PERF_FP8_PAGES=1 DRAFTER=hybrid bash -eu -c '
  source "$1"
  [[ "$TF_INKLING2_SHARED_KV" == 1 && "$TF_INKLING2_PERF_FP8_PAGES" == 1 && "$TF_INKLING2_DRAFT_PAGES" == 1 ]]
  [[ "$IMAGE" == *-p72-v3 ]]
' _ "$cfg"
if env -i PATH="$PATH" HOME="$tmp/home" TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS=8 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo 'Invalid wide TC threshold incorrectly accepted' >&2; exit 1
fi
if env -i PATH="$PATH" HOME="$tmp/home" TF_INKLING2_PERF_CONTEXT_MS=8:16384:1:40:130 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo 'Context curve without adaptive pricing incorrectly accepted' >&2; exit 1
fi
cp "$root/.env.hybrid.example" .env
env -i PATH="$PATH" HOME="$tmp/home" bash -eu -c '
  source "$1"
  [[ "$MODEL_VARIANT" == unbound && "$DRAFTER" == hybrid && "$KV_DTYPE" == bf16 && "$SHARED_KV" == 1 ]]
  [[ "$PROMPT_CACHE_GIB" == 20 && "$VISION" == 1 && "$MEM_CHECK" == 1 ]]
' _ "$cfg"
echo 'PASS: PR #2 profiles, hybrid wiring, paging validation and memory estimation'

env -i PATH="$PATH" HOME="$tmp/home" bash -eu -c '
  source "$1"
  [[ "$REASONING_EFFORT" == 0.20 && "$THINKING_BUDGET" == 1024 ]]
  [[ "$HF_REVISION" == 14d5c3e1ced6140d2f150feb74e4c60f65be7bf5 ]]
  [[ "$RECLAIM_CHECKPOINT_CACHE" == 1 && "$CUDA_PREFLIGHT" == 1 && "$VALIDATE_ON_START" == quick ]]
' _ "$cfg"
python3 "$root/tests/tooling-test.py"
python3 "$root/tests/perf-test.py"

# Perf runner plan mode must not touch Docker; pin the profile matrix and diagnostic classification.
# Profiles take PROFILE before --plan; explicit calls keep this independent of the host environment.
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" fp8-adaptive --plan)
[[ "$out" == *"Context=262144 KV=fp8 shared=1"* && "$out" == *"adaptive=1 strict=0 pair=0 diagnostic=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" trace-fp8-adaptive --plan)
[[ "$out" == *"KV=fp8"* && "$out" == *"tokens=512 budget=128"* && "$out" == *"diagnostic=1"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" PERF_CONTEXT_MS=8:16384:1:8:80,8:16384:1:32:110,8:16384:1:64:150 bash "$root/scripts/perf-run.sh" adaptive-context-covered --plan)
[[ "$out" == *"adaptive=1 strict=1"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" PERF_CACHE_MODE=cold PERF_PREFILL_TOKENS=4096 bash "$root/scripts/perf-run.sh" prefill-fcfs --plan)
[[ "$out" == *"cache=cold"* && "$out" == *"prefill=fcfs/4096"* ]]
if env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" adaptive-context-covered --plan >/dev/null 2>&1; then
  echo "Context profile accepted absent calibration" >&2; exit 1
fi
echo "PASS: p51 profile plans, context gate, FP8 adaptive, diagnostic and prefill controls"

# v3's planner and scratch restrictions are deliberate; inherited flags must
# not change a reproducible baseline or leak into a different profile.
rm -f .env
env -i PATH="$PATH" HOME="$tmp/home" bash -eu -c '
  source "$1"
  for k in "${V3_FLAGS[@]}"; do [[ "${!k}" == 0 ]]; done
' _ "$cfg"
for key in TF_INKLING2_DFLASH2_VCAP TF_INKLING2_DFLASH2_BV TF_INKLING2_DFLASH2_PRICING_V2 TF_INKLING2_FA2_KV8_EXPAND; do
  if env -i PATH="$PATH" HOME="$tmp/home" DRAFTER=hybrid SHARED_KV=1 KV_DTYPE=fp8 TF_INKLING2_PERF_FP8_PAGES=1 "$key=1" bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
    echo "unsafe hybrid/shared v3 setting accepted: $key" >&2; exit 1
  fi
done
out=$(env -i PATH="$PATH" HOME="$tmp/home" TF_INKLING2_DFLASH2_BV=1 TF_QMMF_BN64_NAT_E4M3=1 bash "$root/scripts/perf-run.sh" p51-compat --plan)
[[ "$out" == *$'V3:\n'* && "$out" == *"Context=262144 KV=fp8 shared=1"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-prefill --plan)
[[ "$out" == *"TF_INKLING2_PROMPT_ATTN_FA2"* && "$out" == *"TF_CK8_3STAGE"* && "$out" == *"TF_INKLING2_PROMPT_MOE_V3"* && "$out" != *"TF_INKLING2_DFLASH2_BV"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-fp8-fcfs --plan)
[[ "$out" == *"prefill=fcfs/4096"* && "$out" == *"Drafter=hybrid top_k=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-dflash-bv --plan)
[[ "$out" == *"Drafter=dflash2 top_k=20"* && "$out" == *"TF_INKLING2_DFLASH2_BV"* && "$out" == *"Context=32768 KV=fp8 shared=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-dflash-bv-full --plan)
[[ "$out" == *"Drafter=dflash2 top_k=0"* && "$out" == *"TF_INKLING2_DFLASH2_BV_FULL"* ]]
echo "PASS: v3 compatibility isolation, prefill/decode profiles, BV and scratch guards"

# TensorFold's CLI rejects literal "stock". The sentinel must override .env
# but be removed from the exported environment before Docker launch.
rm -f .env
env -i PATH="$PATH" HOME="$tmp/home" TENSORFOLD_PREFILL_POLICY=stock bash -eu -c '
  source "$1"
  [[ ! -v TENSORFOLD_PREFILL_POLICY ]]
' _ "$cfg"
printf '%s\n' 'TENSORFOLD_PREFILL_POLICY=fcfs' 'TENSORFOLD_PREFILL_TOKENS=4096' > .env
env -i PATH="$PATH" HOME="$tmp/home" TENSORFOLD_PREFILL_POLICY=stock TENSORFOLD_PREFILL_TOKENS=2048 bash -eu -c '
  source "$1"
  [[ ! -v TENSORFOLD_PREFILL_POLICY && "$TENSORFOLD_PREFILL_TOKENS" == 2048 ]]
' _ "$cfg"
env -i PATH="$PATH" HOME="$tmp/home" bash -eu -c '
  source "$1"
  [[ "$TENSORFOLD_PREFILL_POLICY" == fcfs && "$TENSORFOLD_PREFILL_TOKENS" == 4096 ]]
' _ "$cfg"
env -i PATH="$PATH" HOME="$tmp/home" TENSORFOLD_PREFILL_POLICY=fcfs TENSORFOLD_PREFILL_TOKENS=1024 bash -eu -c '
  source "$1"
  [[ "$TENSORFOLD_PREFILL_POLICY" == fcfs && "$TENSORFOLD_PREFILL_TOKENS" == 1024 ]]
' _ "$cfg"
env -i PATH="$PATH" HOME="$tmp/home" TENSORFOLD_PREFILL_POLICY= bash -eu -c '
  source "$1"
  [[ ! -v TENSORFOLD_PREFILL_POLICY ]]
' _ "$cfg"
if env -i PATH="$PATH" HOME="$tmp/home" TENSORFOLD_PREFILL_POLICY=invalid bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo "Invalid prefill policy accepted" >&2; exit 1
fi
rm -f .env
echo "PASS: stock prefill sentinel normalized after .env, FCFS preserved, invalid policy rejected"

# Combined profiles and calibration probes (no Docker interaction in plan).
for profile in v3-fp8-fcfs-shared-costs v3-fp8-fcfs-adaptive; do
  out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" "$profile" --plan)
  [[ "$out" == *"prefill=fcfs/4096"* && "$out" == *"Pricing shared=1"* && "$out" == *"KV=fp8"* ]]
done
[[ "$out" == *"adaptive=1"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" PERF_CAL_DEPTH=3 bash "$root/scripts/perf-run.sh" trace-v3-fcfs-depth --plan)
[[ "$out" == *"Depth cap=3"* && "$out" == *"diagnostic=1"* && "$out" == *"tokens=512 budget=128"* ]]
if env -i PATH="$PATH" HOME="$tmp/home" PERF_CAL_DEPTH=8 bash "$root/scripts/perf-run.sh" trace-v3-fcfs-depth --plan >/dev/null 2>&1; then
  echo "Invalid depth cap accepted" >&2; exit 1
fi
if env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-fp8-fcfs-adaptive-covered --plan >/dev/null 2>&1; then
  echo "Missing calibration accepted" >&2; exit 1
fi
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-campaign.sh" long --plan)
[[ "$out" == *"pads=128000"* && "$out" == *"streams=1,2"* ]]
echo "PASS: combined FCFS pricing, trace depths, long-context campaign"

out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-fp8-fcfs-compact-scales --plan)
[[ "$out" == *"compact_scales=1 shadow_bv=0"* && "$out" == *"prefill=fcfs/4096"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" PERF_MOE_V3_MIN_POS=16384 bash "$root/scripts/perf-run.sh" v3-fp8-fcfs-context-moe --plan)
[[ "$out" == *"moe_v3_min_pos=16384"* && "$out" == *"compact_scales=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" v3-fp8-fcfs-bv-shadow --plan)
[[ "$out" == *"Drafter=hybrid top_k=20"* && "$out" == *"shadow_bv=1"* && "$out" == *"TF_INKLING2_DFLASH2_BV_STATS"* ]]
if env -i PATH="$PATH" HOME="$tmp/home" DRAFTER=hybrid TF_INKLING2_PERF_COMPACT_SCALES=1 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo "compact scales accepted without leased FP8 pages" >&2; exit 1
fi
if env -i PATH="$PATH" HOME="$tmp/home" DRAFTER=hybrid TOP_K=20 TF_INKLING2_DFLASH2_BV=1 TF_INKLING2_DFLASH2_BV_STATS=1 TF_INKLING2_PERF_HYBRID_BV_SHADOW=1 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo "active hybrid BV accepted" >&2; exit 1
fi
if env -i PATH="$PATH" HOME="$tmp/home" TF_INKLING2_PERF_MOE_V3_MIN_POS=8192 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo "context MoE accepted without v2/v3 kernels" >&2; exit 1
fi
echo "PASS: p71 compact scale, BV shadow, context MoE plan and fail-closed guards"

# The old profiles must clear inherited p72 controls. The new arms isolate
# head compaction, batched absorb and persistent verification.
out=$(env -i PATH="$PATH" HOME="$tmp/home" TF_INKLING2_PERF_DSPARK_HEAD_COMPACT=1 TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS=384 bash "$root/scripts/perf-run.sh" p72-ref --plan)
[[ "$out" == *"P72: head_compact=0 skip_inactive=0 absorb_batch=0 verify_v3_min=0 persistent_ctas=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" p72-dspark-absorb --plan)
[[ "$out" == *"head_compact=0 skip_inactive=0 absorb_batch=1 verify_v3_min=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-run.sh" p72-200 --plan)
[[ "$out" == *"head_compact=1 skip_inactive=1 absorb_batch=1 verify_v3_min=32 persistent_ctas=384"* && "$out" == *"Pricing shared=1 adaptive=0"* ]]
out=$(env -i PATH="$PATH" HOME="$tmp/home" PERF_VERIFY_MOE_MIN_ROWS=24 PERF_VERIFY_MOE_CTAS=192 bash "$root/scripts/perf-run.sh" p72-persistent --plan)
[[ "$out" == *"verify_v3_min=24 persistent_ctas=192"* ]]
if env -i PATH="$PATH" HOME="$tmp/home" PERF_VERIFY_MOE_CTAS=8 bash "$root/scripts/perf-run.sh" p72-200 --plan >/dev/null 2>&1; then
  echo "invalid p72 CTA cap accepted" >&2; exit 1
fi
if env -i PATH="$PATH" HOME="$tmp/home" PERF_VERIFY_MOE_MIN_ROWS=12 bash "$root/scripts/perf-run.sh" p72-200 --plan >/dev/null 2>&1; then
  echo "invalid p72 row threshold accepted" >&2; exit 1
fi
if env -i PATH="$PATH" HOME="$tmp/home" TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS=384 bash -eu -c 'source "$1"' _ "$cfg" 2>/dev/null; then
  echo "persistent verify without V3 accepted" >&2; exit 1
fi
out=$(env -i PATH="$PATH" HOME="$tmp/home" bash "$root/scripts/perf-200.sh" confirm --plan p72-dspark)
[[ "$out" == *"streams=8 pads=12000 reps=3 tokens=8192 budget=1024"* ]]
[[ "$(grep -c '^Profile=p72-ref ' <<< "$out")" == 2 && "$(grep -c '^Profile=p72-dspark ' <<< "$out")" == 2 ]]
python3 "$root/tests/perf-goal-test.py"
echo "PASS: p72 opt-in controls, target campaign and sustained-throughput gate"
