#!/usr/bin/env bash
# Serve stock Inkling-2-Mini, local Derisked or Unbound (MODEL_VARIANT) with TensorFold's Zig engine on one DGX Spark: runs
# scripts/prepare.sh when the image or the checkpoint check is not current, launches tensorfold-native serve on port
# 8888 with the DFlash2 draft model (incoai/Inkling-2-Mini-DFlash2; DRAFTER=dspark: the checkpoint's own DSpark head),
# waits until the OpenAI API answers, then runs a smoke test.
# Stop it with ./stop.sh.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                         # up to 8 requests at once, a 262,144-token window, DFlash2 drafts
#   ./start.sh restart                 # stop, then start again; the new arguments are checked before stopping
#   MODEL_VARIANT=unbound ./start.sh restart   # check for and serve the latest compatible Unbound checkpoint
#   ./start.sh restart --parallel 2 --context 131072
#   CONTEXT=131072 ./start.sh restart  # a shorter window leaves memory for more streams or the prompt cache
#   DRAFTS=0 ./start.sh restart        # no drafter (--no-drafts)
#   DRAFTER=dspark ./start.sh restart  # the checkpoint's own DSpark head instead of DFlash2
#   DRAFTER=hybrid ./start.sh restart  # route short prompts to DFlash2, long prompts to DSpark
#   KV_DTYPE=bf16 SHARED_KV=1 PROMPT_CACHE_GIB=20 ./start.sh restart
#   VISION=0 ./start.sh restart        # text only: no vision tower (saves ~0.6 GiB)
#   DRY_RUN=1 ./start.sh               # print the docker command and exit
# Extra arguments go to tensorfold-native serve after the defaults, so they win.
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving  CONTEXT, PARALLEL, MAX_TOKENS, THINKING, REASONING_EFFORT, THINKING_BUDGET, DRAFTS, DRAFTER, KV_DTYPE, SHARED_KV, PROMPT_CACHE_GIB, VISION, VISION_URLS,
#            VISION_MAX_IMAGES, VISION_IMAGE_TOKENS, TEMPERATURE, TOP_P, TOP_K, SERVED_NAME, HOST, PORT
#   model    MODEL_VARIANT (stock | derisked | unbound), MODEL_FETCH, MODEL_DIR, MODEL_LABEL, HF_REVISION
#   files    DRAFTER_DIR, KERNEL_CACHE, STATE_DIR
#   image    IMAGE, TF_REPO, TF_REF, ZIG_VERSION, BASE_IMAGE, NATIVE_FP_DECODE, CONTAINER_NAME
#   setup    PREPARE (auto | 1 | 0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, MEM_NEED_GIB, MEM_CHECK=0
#            RECLAIM_CHECKPOINT_CACHE=1, CUDA_PREFLIGHT=1, VALIDATE_ON_START=quick|full|0, VALIDATION_REQUIRED=0
#   engine   every TENSORFOLD_*, TF_INKLING2_*, TF_NVFP4_*, TF_QMMF_*, TF_CK8_*, TF_REASONING_*, TF_TOOL_CALL_* and TF_KPROF* variable goes into the
#            container (TENSORFOLD_API_KEY by name only)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage; exit 0; }; done

[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT is a token count up to 1048576 (the model's window), not $CONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS is a token count, not $MAX_TOKENS"
for v in THINKING DRAFTS VISION VISION_URLS RECLAIM_CHECKPOINT_CACHE CUDA_PREFLIGHT VALIDATION_REQUIRED; do [[ "${!v}" =~ ^[01]$ ]] || die "$v is 0 or 1, not ${!v}"; done
if [[ -n "$REASONING_EFFORT" && ! "$REASONING_EFFORT" =~ ^(minimal|low|medium|high|xhigh|max)$ ]]; then
  [[ "$REASONING_EFFORT" =~ ^(0(\.[0-9]+)?|\.[0-9]+)$ ]] &&
    awk -v e="$REASONING_EFFORT" 'BEGIN {exit !(e >= 0 && e <= 0.99)}' ||
    die "REASONING_EFFORT must be a named active effort or a decimal between 0 and 0.99"
fi
[[ "$THINKING_BUDGET" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( THINKING_BUDGET <= 4294967295 )) ||
  die "THINKING_BUDGET must be an integer in 0..4294967295"
[[ "$VALIDATE_ON_START" =~ ^(0|quick|full)$ ]] || die "VALIDATE_ON_START is 0, quick or full"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(--context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
            --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K")
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
SERVE_ARGS+=(--thinking-budget "$THINKING_BUDGET")
if [[ "$DRAFTS" != 1 ]]; then SERVE_ARGS+=(--no-drafts)
elif [[ "$DFLASH2" == 1 ]]; then SERVE_ARGS+=(--drafter "$DRAFTER_MOUNT")
else SERVE_ARGS+=(--drafter "$MODEL_MOUNT"); fi
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision)
  [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  [[ -z "$VISION_MAX_IMAGES" ]] || SERVE_ARGS+=(--vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$VISION_IMAGE_TOKENS" ]] || SERVE_ARGS+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
fi
[[ "$KV_DTYPE" =~ ^(bf16|fp8)$ ]] || die "KV_DTYPE is bf16 or fp8, not $KV_DTYPE"
[[ "$KV_DTYPE" == bf16 ]] || SERVE_ARGS+=(--kv-cache "$KV_DTYPE")
if [[ -n "$PROMPT_CACHE_GIB" ]]; then
  [[ "$PROMPT_CACHE_GIB" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "PROMPT_CACHE_GIB must be a nonnegative number"
  SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
fi
USER_ARGS=("$@")
arg_value() {
  local flag=$1 value="" i
  local -a all=("${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}
API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

# Send an optional server key without putting it in the curl command line.
api_curl() {
  if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
    printf 'Authorization: Bearer %s\n' "$TENSORFOLD_API_KEY" | curl -H @- "$@"
  else curl "$@"; fi
}

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  api_curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  Mia'"'"'s TensorFold Start Script%s\n' "$M" "$R"
printf '%s  %s · %s at once · %s-token window · %s KV%s · drafts %s · port %s%s\n\n' "$D" "$MODEL_LABEL" \
  "$(arg_value --parallel)" "$(arg_value --context)" "$KV_DTYPE" "$([[ "$SHARED_KV" == 1 ]] && echo ' (shared pages)')" "$(drafts_label)" "$PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and checkpoint"
if [[ "$MODEL_VARIANT" == unbound ]]; then
  if [[ "${PREPARE:-auto}" == 0 ]]; then
    sync_unbound cached
  elif (( DRY )); then
    sync_unbound plan
  else
    sync_unbound sync
  fi
  if (( ! DRY )) && [[ "${PREPARE:-auto}" == 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]]; then
    die "Unbound snapshot is not prepared; use PREPARE=auto (MODEL_FETCH=0 for offline use)"
  fi
fi
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (patches $(image_hash)) and $MODEL_DIR"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }
have_image=1
docker image inspect "$IMAGE" >/dev/null 2>&1 || { have_image=0; missing "image $IMAGE missing: $why build it"; }
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
fi
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)
[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/$MTP_NAME" ]] || missing "$MODEL_DIR holds no Inkling-2-Mini checkpoint (config.json, $MTP_NAME): set MODEL_DIR"
DRAFT_MOUNT=()
if [[ "$DFLASH2" == 1 ]]; then
  [[ -f "$DRAFTER_DIR/config.json" && -f "$DRAFTER_DIR/$DRAFTER_NAME" ]] ||
    missing "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_NAME): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTER=dspark"
  DRAFT_MOUNT=(-v "$DRAFTER_DIR":"$DRAFTER_MOUNT":ro)
fi

step 2 "Checks: arguments, previous server, port, memory"
if (( have_image )); then
  code=0
  docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}" \
    >/dev/null 2>"$STATE_DIR/args.err" || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then warn "DRY_RUN: tensorfold-native rejects these arguments: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else cat "$STATE_DIR/args.err" >&2; die "tensorfold-native serve rejects these arguments; nothing was changed"; fi
  fi
fi
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  if (( DRY )); then log "DRY_RUN: port $PORT is in use"
  else die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"; fi
fi
need_gib=${MEM_NEED_GIB:-$(mem_need_gib "$(arg_value --context)")}
# The previous server is stopped and all preparation/hashing is complete. Advise only the exact
# checkpoint weight files that this deployment uses; do not drop global system caches.
if (( ! DRY )) && [[ "$RECLAIM_CHECKPOINT_CACHE" == 1 ]]; then
  cache_files=("$MODEL_DIR/$SHARD_NAME" "$MODEL_DIR/$MTP_NAME")
  [[ "$DFLASH2" != 1 ]] || cache_files+=("$DRAFTER_DIR/$DRAFTER_NAME")
  python3 scripts/checkpoint_cache.py "${cache_files[@]}" || warn "targeted cache advice failed; continuing to native memory admission"
fi
if (( ! DRY )) && [[ "$CUDA_PREFLIGHT" == 1 ]]; then
  # A probe is advisory: the actual loader and shared-KV ledger remain the authority.
  if ! docker run --rm --network none --gpus all --entrypoint python3 "$IMAGE" \
      -c 'import ctypes as C; d=C.CDLL("libcuda.so.1"); dev=C.c_int(); ctx=C.c_void_p(); free=C.c_size_t(); total=C.c_size_t()
def ck(n):
    if n: raise RuntimeError("CUDA driver error "+str(n))
ck(d.cuInit(0)); ck(d.cuDeviceGet(C.byref(dev),0)); ck(d.cuDevicePrimaryCtxRetain(C.byref(ctx),dev))
try:
    ck(d.cuCtxSetCurrent(ctx)); ck(d.cuMemGetInfo_v2(C.byref(free),C.byref(total)))
    print("CUDA allocatable before load: %.2f GiB free / %.2f GiB total"%(free.value/2**30,total.value/2**30))
finally:
    d.cuCtxSetCurrent(C.c_void_p()); d.cuDevicePrimaryCtxRelease_v2(dev)' ; then
    warn "CUDA memory probe unavailable; the native memory check is unchanged"
  fi
fi
log "Host memory (GiB): $(awk '/^MemFree:|^MemAvailable:|^Cached:/ {printf "%s %.1f ", $1, $2/1048576}' /proc/meminfo)"
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)   # not free(1): its row labels are translated
if (( avail_gb >= need_gib )); then
  log "Arguments OK, port $PORT free, ${avail_gb} GiB memory available (this window needs ~$need_gib at start)"
else
  msg="only ${avail_gb} GiB memory available; $(arg_value --parallel) windows of $(arg_value --context) tokens need ~$need_gib (MemAvailable)"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi

ENV_ARGS=()
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  # Empty calibration overrides deliberately mean no override.
  if [[ "$name" =~ ^TF_INKLING2_PERF_(VERIFY_MS|CONTEXT_MS|DFLASH_HOLD_MS|DSPARK_HOLD_MS)$ && -z "${!name}" ]]; then continue; fi
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF_INKLING2|TF_NVFP4|TF_QMMF|TF_CK8|TF_REASONING|TF_TOOL_CALL)_[A-Z0-9_]+=|^TF_KPROF(_[A-Z0-9_]+)?=|^TF_SHARED_PRICE_LOG=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 3 "Launch: container $CONTAINER_NAME"
log "tensorfold-native serve $MODEL_MOUNT --name $SERVED_NAME --host $HOST --port $PORT ${SERVE_ARGS[*]} ${USER_ARGS[*]}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus all --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ${KEY_ARGS[@]+"${KEY_ARGS[@]}"}
          -v "$MODEL_DIR":"$MODEL_MOUNT":ro
          ${DRAFT_MOUNT[@]+"${DRAFT_MOUNT[@]}"}
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          tensorfold-native serve "$MODEL_MOUNT" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~$WEIGHTS_GIB GiB of weights and the $(drafts_label) drafter"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
loaded_gib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%.1f", s / 1024 }'
}
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until api_curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    printf '  %s⋯ %ss elapsed, %s GiB on the GPU (%s GiB host MemAvailable)%s\n' "$D" "$((SECONDS - start))" "$(loaded_gib)" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Server answered after ${LOADED_S}s"

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$SERVED_NAME")
# Inkling can reason at its lowest effort: leave room for a visible answer.
body="{\"model\": \"$SERVED\", \"max_tokens\": 1024, \"temperature\": 0, \"chat_template_kwargs\": {\"reasoning_effort\": \"none\"}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(api_curl -s --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); m = r["choices"][0]["message"]; c = (m.get("content") or "").strip(); assert c; print(repr(c[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi
if [[ "$RERISKED" == 1 ]]; then
  # the Derisked kit's readiness: a real completion with text in both the reasoning and the content fields
  body="{\"model\": \"$SERVED\", \"max_tokens\": 2048, \"temperature\": 0, \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 + 25? Answer in one sentence.\"}]}"
  if ready=$(api_curl -s --max-time 600 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
             python3 -c 'import json,sys; m = json.load(sys.stdin)["choices"][0]["message"]; r = (m.get("reasoning") or "").strip(); c = (m.get("content") or "").strip(); assert r and c; print(len(r), "reasoning chars,", repr(c[:60]))' 2>/dev/null); then
    log "Derisked readiness OK (reasoning and content): $ready"
  else
    fail "Derisked readiness: no reply with both reasoning and content (deployment-kit/SERVE.md); the server is still running"
  fi
fi
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED)
    Loaded   in ${LOADED_S}s · ${avail_gb} GiB host MemAvailable before load
    Model    $MODEL_DIR ($QUANT_LABEL)
    Revision ${UNBOUND_RESOLVED_REV:-${HF_REVISION:-local}}
    Window   $(arg_value --context) tokens · $(arg_value --parallel) at once · $KV_DTYPE KV · drafts $(drafts_label)
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF

# Optional per-release validation, after the visible-answer smoke test.
# Include the effective qualification criteria, not just the profile name, in
# the cached-report key. Only whole-profile PASS reports can be reused.
if [[ "$VALIDATE_ON_START" != 0 ]]; then
  revision="${UNBOUND_RESOLVED_REV:-${HF_REVISION:-local}}"
  patchhash="$(image_hash)"
  imageid="$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  toolhash="$(find tools -maxdepth 1 -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)"
  validation_args=(); [[ "$VISION" == 1 ]] || validation_args+=(--skip-vision)
  if ! planhash="$(python3 tools/validate.py --profile "$VALIDATE_ON_START" --print-plan-hash "${validation_args[@]}")"; then
    warn "Invalid validation plan; server remains running. Review VALIDATION_* settings."
    [[ "$VALIDATION_REQUIRED" == 0 ]] || exit 1
    exit 0
  fi
  # Hash effective settings without logging credentials. TENSORFOLD_API_KEY is excluded from ENV_ARGS.
  profilehash="$(printf '%s\0' "$revision" "$patchhash" "$imageid" "$toolhash" "$planhash" "$(weights_stamp)" "$KV_DTYPE" "$DRAFTER" "$SHARED_KV" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}" "${ENV_ARGS[@]}" | sha256sum | cut -c1-16)"
  report="$STATE_DIR/validation/$profilehash.json"
  mkdir -p "$STATE_DIR/validation"
  if [[ -f "$report" ]] && python3 -c '
import json, sys
r=json.load(open(sys.argv[1]))
p=r.get("plan",{})
checks=p.get("required_checks",[])
ok=(r.get("schema_version")==2 and r.get("status")=="PASS" and
    r.get("plan_hash")==sys.argv[2] and r.get("tool_hash")==sys.argv[3] and
    r.get("revision")==sys.argv[4] and r.get("patch_hash")==sys.argv[5] and
    r.get("image_id")==sys.argv[6] and bool(checks) and
    all(r.get("checks",{}).get(c,{}).get("status")=="PASS" for c in checks))
sys.exit(not ok)
' "$report" "$planhash" "$toolhash" "$revision" "$patchhash" "$imageid"; then
    log "Validation already passed for this revision/engine/config/criteria: $report"
  else
    log "Running $VALIDATE_ON_START validation; report: $report"
    # Every launch creates a new container/session. Archive a previous non-PASS
    # report rather than merging test evidence from different running sessions.
    if API_URL="$URL" API_KEY="${API_KEY:-${TENSORFOLD_API_KEY:-}}" python3 tools/validate.py \
        --profile "$VALIDATE_ON_START" --revision "$revision" --patch-hash "$patchhash" \
        --image-id "$imageid" --tool-hash "$toolhash" --container-name "$CONTAINER_NAME" \
        --overwrite --output "$report" "${validation_args[@]}"; then
      log "Validation PASS: $report"
    else
      warn "validation did not pass; see $report. Server remains running; model snapshot is not automatically rolled back."
      [[ "$VALIDATION_REQUIRED" == 0 ]] || exit 1
    fi
  fi
fi
