# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
# Settings marked PROVISIONAL follow the engine build in patches/ and change when it is re-measured.
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# The runner uses "stock" as a recipe-side override of any inherited FCFS
# setting (including .env). TensorFold's serve CLI only accepts "fcfs" or
# an absent policy, so normalize AFTER reading .env and before forwarding.
case "${TENSORFOLD_PREFILL_POLICY:-}" in
  ""|stock) unset TENSORFOLD_PREFILL_POLICY ;;
  fcfs) export TENSORFOLD_PREFILL_POLICY ;;
  *) echo "TENSORFOLD_PREFILL_POLICY must be fcfs, stock (recipe default), or unset" >&2; exit 1 ;;
esac

# Select a checkpoint before resolving the remaining server settings.
source "$(dirname "${BASH_SOURCE[0]}")/model-config.sh"
SHARD_NAME="model-00001-of-00001.safetensors"
MTP_NAME="mtp.safetensors"
MTP_SHA256="${MTP_SHA256:-7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2}"
MODEL_MOUNT=/models/ink
QUANT_LABEL="ModelOpt NVFP4 experts, MXFP8 layers 20-23, bf16 MTP"
CKPT_GIB=20
# Runtime files shared by stock and Unbound. README/training assets are not required.
MODEL_FILES=(config.json generation_config.json hf_quant_config.json chat_template.jinja processor_config.json
             special_tokens_map.json tokenizer.json tokenizer_config.json tiktoken/tokenizer.model
             model.safetensors.index.json "$MTP_NAME" "$SHARD_NAME")
model_files_ready() {
  local f
  for f in "${MODEL_FILES[@]}"; do [[ -s "$MODEL_DIR/$f" ]] || return 1; done
}

# The engine: TensorFold's Zig engine at Jürgen Schmied's Inkling 2 Mini CUDA head (TensorFold PR #4441, "C4"),
# plus this recipe's patches/*.patch. The commit is reachable as refs/pull/4441/head on ashhart/TensorFold and as
# the branch inkling2-mini-c4 on jschmied/TensorFold; the fork is fetched because a PR ref is not a branch.
TF_REPO="${TF_REPO:-https://github.com/jschmied/TensorFold.git}"
TF_REF="${TF_REF:-dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568}"   # PR #4441 head (C4), on main 1587c8caee
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
# libtfgrammar.so (xgrammar: structured output, required tool calls) is built from the patched tree over xgrammar at
# TensorFold's pinned release, checked by commit. Patch 0013 turns xgrammar's own compile cache off (a v0.2.8 bug).
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
# -Dnative-fp-decode: the FP4/FP8 expert and projection kernels (qmmf, prompt16, fp8_experts) decode their codes
# with PTX ISA 9.2's native cvt instructions on sm_121a (nvcc 13.2+). NATIVE_FP_DECODE=0 builds the generic decode.
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"
TF_TAG="c4-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-inkling2-perf:${TF_TAG}-p70-v3}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF native-fp-$NATIVE_FP_DECODE"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-inkling2-mini-perf}"
# Never accidentally rebuild or stop the qualified image/container from this branch.
[[ "$CONTAINER_NAME" != inkling2-mini-tf && "$IMAGE" != tensorfold-inkling2-next:* ]] || { echo "unbound-perf requires a separate container and image tag" >&2; exit 1; }

SERVED_NAME="${SERVED_NAME:-$MODEL_LABEL}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8889}"
CONTEXT="${CONTEXT:-262144}"
# 8 full windows at fp8 KV for both checkpoints. (The Derisked kit's vLLM command leaves its KV cache at "auto", bf16:
# KV_DTYPE=bf16 PARALLEL=4 serves that; fp8 is this deployment's choice.)
PARALLEL="${PARALLEL:-8}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# DRAFTS=1 drafts with DRAFTER; 0 passes --no-drafts.
DRAFTS="${DRAFTS:-1}"
# DRAFTER=dflash2 (default): incoai/Inkling-2-Mini-DFlash2 (Apache-2.0), a block-diffusion draft model at a pinned
# revision, fetched into DRAFTER_DIR by scripts/fetch.sh and SHA-256 checked, mounted read-only at /models/draft.
# DRAFTER=dspark: the checkpoint's own DSpark head (mtp.safetensors), as before.
# DRAFTER=hybrid (patch 0040): DFlash2 for prompts shorter than TF_INKLING2_DFLASH2_MAX_PROMPT (default 2,048) tokens and
# the DSpark head from there; DSpark's global layer sees the whole context, so it drafts long grounded prompts better.
DRAFTER="${DRAFTER:-dflash2}"
[[ "$DRAFTER" =~ ^(dflash2|dspark|hybrid)$ ]] || { echo "DRAFTER is dflash2, dspark or hybrid, not $DRAFTER" >&2; exit 1; }
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Inkling-2-Mini-DFlash2}"
DRAFTER_REPO="${DRAFTER_REPO:-incoai/Inkling-2-Mini-DFlash2}"
DRAFTER_REV="${DRAFTER_REV:-4f9088ea66c21f2b99ed657d1941c306b03e84d2}"
DRAFTER_NAME="model.safetensors"
DRAFTER_SHA256="${DRAFTER_SHA256:-217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee}"
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh drafter when the folder is incomplete
DFLASH2=0; [[ "$DRAFTS" == 1 && ( "$DRAFTER" == dflash2 || "$DRAFTER" == hybrid ) ]] && DFLASH2=1
DSPARK=0; [[ "$DRAFTS" == 1 && ( "$DRAFTER" == dspark || "$DRAFTER" == hybrid ) ]] && DSPARK=1
# hybrid: the checkpoint folder is the DSpark head's (mini_hybrid.zig reads TF_INKLING2_DSPARK_DIR)
if [[ "$DRAFTS" == 1 && "$DRAFTER" == hybrid ]]; then
  export TF_INKLING2_DSPARK_DIR="${TF_INKLING2_DSPARK_DIR:-$MODEL_MOUNT}"
else
  unset TF_INKLING2_DSPARK_DIR
fi
# DSpark's measured depth policy (perf.py on this recipe's base with DSpark): lone streams priced by
# their measured costs (c1 +17.9%) and shared rounds drafting full blocks (c8 +8.0%). DFlash2 alone keeps 0018's policy.
if [[ "$DSPARK" == 1 ]]; then
  export TF_INKLING2_LONE_COSTS="${TF_INKLING2_LONE_COSTS:-1}"
  export TF_INKLING2_SHARED_COSTS="${TF_INKLING2_SHARED_COSTS:-0}"
fi
# Experimental knobs are disabled unless explicitly selected.
source "$(dirname "${BASH_SOURCE[0]}")/v3-config.sh"
v3_defaults
for _perf_key in TF_INKLING2_PERF_ADAPTIVE TF_INKLING2_PERF_LEARN_ROWS TF_INKLING2_PERF_GRAPH_LRU TF_INKLING2_PERF_TRACE TF_INKLING2_PERF_FP8_PAGES TF_INKLING2_PERF_FP8_ATTN_PAIR TF_INKLING2_PERF_MOE_CONV_FUSED TF_INKLING2_PERF_CONTEXT_STRICT TF_INKLING2_PERF_CONTEXT_TRACE; do
  _perf_value="${!_perf_key:-0}"
  [[ "$_perf_value" =~ ^[01]$ ]] || { echo "$_perf_key must be 0 or 1" >&2; exit 1; }
  export "$_perf_key=$_perf_value"
done
unset _perf_key _perf_value
for _perf_key in TF_INKLING2_PERF_NVFP4_TC_MIN_ROWS TF_INKLING2_PERF_MXFP8_TC_MIN_ROWS; do
  _perf_value="${!_perf_key:-0}"
  [[ "$_perf_value" =~ ^(0|1[6-9]|[2-5][0-9]|6[0-4])$ ]] || { echo "$_perf_key must be 0 or 16..64" >&2; exit 1; }
  export "$_perf_key=$_perf_value"
done
unset _perf_key _perf_value
if [[ -n "${TF_INKLING2_PERF_CONTEXT_MS:-}" ]]; then
  [[ "$TF_INKLING2_PERF_ADAPTIVE" == 1 && "$TF_INKLING2_PERF_LEARN_ROWS" == 0 && -z "${TF_INKLING2_PERF_VERIFY_MS:-}" ]] || {
    echo "Context curves require adaptive pricing, no row learning and no global verify override" >&2; exit 1; }
fi
if [[ ( "$TF_INKLING2_PERF_CONTEXT_STRICT" == 1 || "$TF_INKLING2_PERF_CONTEXT_TRACE" == 1 ) && -z "${TF_INKLING2_PERF_CONTEXT_MS:-}" ]]; then
  echo "Context coverage/trace requires a reviewed context curve" >&2; exit 1
fi
if [[ -n "${TF_KPROF_PHASE:-}" ]]; then
  [[ "$TF_KPROF_PHASE" =~ ^(all|other|prefill|verify|draft_absorb|draft_hold|draft_read|rollback)$ ]] || { echo "Invalid TF_KPROF_PHASE" >&2; exit 1; }
fi
export TF_INKLING2_PERF_SHARED_DEPTH="${TF_INKLING2_PERF_SHARED_DEPTH:-0}"
[[ "$TF_INKLING2_PERF_SHARED_DEPTH" =~ ^[0-7]$ ]] || { echo "TF_INKLING2_PERF_SHARED_DEPTH must be 0..7" >&2; exit 1; }
if [[ "$TF_INKLING2_PERF_ADAPTIVE" == 1 ]]; then
  [[ "$DRAFTER" == hybrid && "$DRAFTS" == 1 && "${TF_INKLING2_SHARED_COSTS:-0}" == 1 && "${TF_INKLING2_DFLASH2_CHANCES_SHARED:-0}" == 0 ]] || {
    echo "Adaptive pricing needs hybrid drafts, shared costs=1 and shared confidence=0" >&2; exit 1; }
fi
# What loading takes of MemAvailable: the engine reported "model 22.82 GiB" with no drafter (2026-11-22). The DSpark
# drafter adds its 0.6 GiB of weights, a 0.1 GiB folded head and its scratch; DFlash2 1.67 GiB (FP8 layers, an NVFP4 target
# head copy, the selector's codebooks and scratch; "model 26.18 GiB" with 4 streams of 32k and an FP8 head, 2026-11-24); the
# vision tower (VISION=1) 0.6 GiB. PROVISIONAL.
if [[ "$DFLASH2" == 1 && "$DSPARK" == 1 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-29}"
elif [[ "$DFLASH2" == 1 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-27}"; else WEIGHTS_GIB="${WEIGHTS_GIB:-25}"; fi
drafts_label() { if [[ "$DRAFTS" != 1 ]]; then echo off; elif [[ "$DRAFTER" == hybrid ]]; then echo DFlash2+DSpark; elif [[ "$DRAFTER" == dflash2 ]]; then echo DFlash2; else echo DSpark; fi; }
# VISION=1 loads the checkpoint's inkling2_vision tower (--vision, ~0.6 GiB of bf16 weights) for image inputs (PNG,
# JPEG, WebP). VISION_URLS=1 also lets image_url fetch http(s) URLs (data: URLs always work). VISION_MAX_IMAGES and
# VISION_IMAGE_TOKENS (an image's token budget, engine default 4096) are passed when set.
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
# Patch 0041: active named efforts or numeric 0..0.99. Unbound defaults to low.
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
# Patch 0041: numeric effort and a marker-aware reasoning cap. 0 is no server default cap.
THINKING_BUDGET="${THINKING_BUDGET:-0}"
# Target only checkpoint file pages, never global drop_caches. Advisory CUDA probe follows.
export RECLAIM_CHECKPOINT_CACHE="${RECLAIM_CHECKPOINT_CACHE:-1}"
CUDA_PREFLIGHT="${CUDA_PREFLIGHT:-1}"
VALIDATE_ON_START="${VALIDATE_ON_START:-0}"  # 0, quick or full; templates opt in to quick
VALIDATION_REQUIRED="${VALIDATION_REQUIRED:-0}" # a failure exits nonzero but leaves the server available for diagnosis
# generation_config.json: do_sample, temperature 1.0; the card names no top_p or top_k.
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-9}"

# The target's attention caches: bf16 (exact, the default) or fp8 (`--kv-cache fp8`: e4m3 codes with a scale a position and
# key head, about half the bytes; lossy, so a reply can differ from the bf16 one). The drafter's own caches stay bf16.
KV_DTYPE="${KV_DTYPE:-fp8}"
# Optional explicit prompt-cache size; empty keeps engine auto sizing.
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-}"
# SHARED_KV=1 (0037 BF16, 0047 gated FP8 code pages with dense scales): the 8 whole-cache visits live on 2 MiB pages leased per request from one pool
# instead of a full CONTEXT window reserved per stream at startup, so PARALLEL x CONTEXT may exceed the memory (8 x 262,144
# bf16 with a 20 GiB prompt cache); a request waits when the pool cannot hold its window. With a DSpark head loaded its
# global ring is leased the same way (TF_INKLING2_DRAFT_PAGES=1, patch 0038). Prompt-cache snapshots share whole pages.
SHARED_KV="${SHARED_KV:-0}"
[[ "$SHARED_KV" =~ ^[01]$ ]] || { echo "SHARED_KV is 0 or 1, not $SHARED_KV" >&2; exit 1; }
if [[ "$SHARED_KV" == 1 ]]; then
  [[ "$KV_DTYPE" == bf16 || ( "$KV_DTYPE" == fp8 && "$TF_INKLING2_PERF_FP8_PAGES" == 1 ) ]] || { echo "Shared FP8 KV requires TF_INKLING2_PERF_FP8_PAGES=1 (experimental)" >&2; exit 1; }
  export TF_INKLING2_SHARED_KV=1
  if [[ "$DSPARK" == 1 ]]; then export TF_INKLING2_DRAFT_PAGES="${TF_INKLING2_DRAFT_PAGES:-1}"; fi
else
  export TF_INKLING2_SHARED_KV=0
fi
if [[ "$TF_INKLING2_PERF_FP8_PAGES" == 1 && ( "$KV_DTYPE" != fp8 || "$SHARED_KV" != 1 ) ]]; then
  echo "FP8 page experiment needs KV_DTYPE=fp8 SHARED_KV=1" >&2; exit 1
fi
if [[ "$TF_INKLING2_PERF_FP8_ATTN_PAIR" == 1 && ( "$KV_DTYPE" != fp8 || "$NATIVE_FP_DECODE" != 1 ) ]]; then
  echo "FP8 attention pair experiment needs FP8 KV and native FP decode" >&2; exit 1
fi
v3_validate || exit 1
# FP8 attention projections (patch 0012; lossy, the engine's default is off): half the attention weight bytes, decode
# about +22% at one stream. Teacher-forced top-1 agreement with bf16 98.26% (fp8 KV alone 98.52%).
# TF_INKLING2_ATTN_FP8=0 serves the exact bf16 projections.
export TF_INKLING2_ATTN_FP8="${TF_INKLING2_ATTN_FP8:-1}"
# Tensor-core prefill experts (patch 0015; lossy, the engine's default is off): prompt rows are quantized once a layer
# to NVFP4 (layers 0-19) or MXFP8 (20-23) for block-scaled MMA. Prefill +5% at 8k to +41% at 120k tokens; a 734-problem
# accuracy set scored 732 either way, teacher-forced top-1 agreement with the exact path 96.3%.
# TF_INKLING2_PREFILL_TC=0 serves the exact bf16 prefill.
export TF_INKLING2_PREFILL_TC="${TF_INKLING2_PREFILL_TC:-1}"
# FP8 tensor-core prompt attention projections (patch 0023; lossy, the engine's default is off): prompt activations
# are quantized per-row to e4m3 for native FP8 MMA (decode stays BF16). Adds +5-8% prefill; teacher-forced top-1
# agreement with exact bf16 96.18%, qeval easy 240/240 & hard 239/240 parity, 200k needle 3/3 pass.
# TF_INKLING2_ATTN_FP8_TC=0 serves exact BF16-activation prompt attention projections.
export TF_INKLING2_ATTN_FP8_TC="${TF_INKLING2_ATTN_FP8_TC:-1}"
# The kit's vLLM serves reasoning in a `reasoning` field (its inkling reasoning parser); TensorFold names it
# reasoning_content. For Derisked and Unbound both are sent (TF_REASONING_FIELD: reasoning_content, reasoning or both).
if [[ "$MODEL_VARIANT" != stock ]]; then export TF_REASONING_FIELD="${TF_REASONING_FIELD:-both}"; fi

# One stream's cache at a CONTEXT-token window. Per token: the 8 full visits' K and V (bf16: 8 x 1024 x 2 x 2 = 32,768 bytes;
# fp8: 8 x 2 x (1024 + 8 scales x 4) = 16,896 bytes); the 40 sliding visits keep fixed 1,536-row rings and 48 visits keep conv
# states (~0.24 GiB together a stream). The engine reported 1.24 GiB a stream at 32,768 tokens, which this reproduces.
# The DSpark head's global layer adds 4,096 bytes a token; DFlash2 a fixed 40 MiB ring a stream (5 layers' K and V over
# its 2,048-position window), inside the rounding. PROVISIONAL.
kv_gib() {
  local ctx=${1:-$CONTEXT} per=32768
  [[ "$KV_DTYPE" == fp8 ]] && per=16896
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  [[ "$DSPARK" == 1 ]] && per=$((per + 4096))
  echo $(( (per * ctx + 268435456 + 1073741823) / 1073741824 ))
}
# MemAvailable a start needs: weights, every stream's window, scratch slack and the floor. PROVISIONAL.
mem_need_gib() {
  local ctx=${1:-$CONTEXT} streams=$PARALLEL
  [[ "$SHARED_KV" == 1 ]] && streams=1   # leased per request: one full window must fit, the rest waits for pages
  local scale_gib=0
  if [[ "$SHARED_KV" == 1 && "$KV_DTYPE" == fp8 ]]; then
    # Conservative startup estimate: reserve full private FP32 scales for every
    # slot (128 global K/V planes on Mini). Native allocation/ledger remain authoritative.
    local ring=$(( (ctx + MAX_TOKENS + 32768 + 32767) / 32768 * 32768 ))
    scale_gib=$(( (PARALLEL * ring * 128 * 4 + 1073741823) / 1073741824 ))
  fi
  echo $(( WEIGHTS_GIB + streams * $(kv_gib "$ctx") + scale_gib + 4 + MEM_FLOOR_GIB ))
}
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-inkling2}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/inkling2-mini-perf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-inkling2/logs}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-40}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# size and mtime of the weight files (and the DFlash2 draft's): a change makes prepare.sh hash them again
weights_stamp() {
  local f out="variant=$MODEL_VARIANT dir=$MODEL_DIR target=$SHARD_SHA256 mtp=$MTP_SHA256 "
  [[ "$DFLASH2" == 1 ]] && out+="draft=$DRAFTER_DIR hash=$DRAFTER_SHA256 "
  local -a files=("$MODEL_DIR/$SHARD_NAME" "$MODEL_DIR/$MTP_NAME")
  [[ "$DFLASH2" == 1 ]] && files+=("$DRAFTER_DIR/$DRAFTER_NAME")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  local complete=no
  model_files_ready && complete=yes
  echo "model=$MODEL_DIR files=$complete $(weights_stamp)image=$label patches=$(image_hash)"
}

# Resolve a single upstream revision before invoking preparation. The resolved directory and
# expected hashes are inherited by prepare.sh; stop.sh never needs the network.
sync_unbound() {
  [[ "$MODEL_VARIANT" == unbound ]] || return 0
  [[ "${UNBOUND_RESOLVED:-0}" != 1 ]] || return 0
  local mode=${1:-sync} result
  local -a resolved
  [[ "$MODEL_FETCH" != 0 ]] || mode=cached
  result=$(python3 "./scripts/unbound-sync.py" "$mode" "$UNBOUND_MODEL_ROOT" "$HF_REPO" "$HF_REVISION" "$UNBOUND_IMPORT_DIR" "${MODEL_FILES[@]}") ||
    die "Unbound checkpoint resolution failed; no running server was stopped"
  mapfile -t resolved <<< "$result"
  [[ "${#resolved[@]}" == 4 && "${resolved[1]}" =~ ^[0-9a-f]{40}$ && "${resolved[2]}" =~ ^[0-9a-f]{64}$ && "${resolved[3]}" =~ ^[0-9a-f]{64}$ ]] ||
    die "invalid Unbound resolution result"
  MODEL_DIR="${resolved[0]}"
  UNBOUND_RESOLVED_REV="${resolved[1]}"
  SHARD_SHA256="${resolved[2]}"
  MTP_SHA256="${resolved[3]}"
  UNBOUND_RESOLVED=1
  export MODEL_DIR UNBOUND_MODEL_ROOT UNBOUND_RESOLVED UNBOUND_RESOLVED_REV SHARD_SHA256 MTP_SHA256
  log "Unbound $HF_REPO@$UNBOUND_RESOLVED_REV: $MODEL_DIR"
}
