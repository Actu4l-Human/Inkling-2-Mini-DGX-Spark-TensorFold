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
check 'unbound|Inkling-2-Mini-Unbound|1|high|0.6|both' MODEL_VARIANT=unbound
check 'unbound|Inkling-2-Mini-Unbound|1|high|0.6|both' MODEL_VARIANT=unbound RERISKED=1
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
check 'unbound|Inkling-2-Mini-Unbound|1|high|0.6|both'
check 'stock|Inkling-2-Mini|1|high|0.6|both' MODEL_VARIANT=stock
echo 'PASS: syntax, model selection, legacy aliases, env precedence, latest ref and manifest'
python3 "$root/tests/unbound-sync-test.py"
