# Checkpoint selection for scripts/config.sh. The .env loader runs before this file.
# Explicit MODEL_VARIANT wins over the legacy RERISKED / DERISKED switches.
RERISKED="${RERISKED:-${DERISKED:-0}}"
if [[ -z "${MODEL_VARIANT:-}" ]]; then
  [[ "$RERISKED" =~ ^[01]$ ]] || { echo "RERISKED is 0 or 1, not $RERISKED" >&2; exit 1; }
  if [[ "$RERISKED" == 1 ]]; then MODEL_VARIANT=derisked; else MODEL_VARIANT=stock; fi
fi
case "$MODEL_VARIANT" in
  stock)
    RERISKED=0
    MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini}"
    MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini}"
    SHARD_SHA256="${SHARD_SHA256:-65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1}"
    HF_REPO="${HF_REPO:-thinkingmachines/Inkling-2-Mini}"
    HF_REVISION="${HF_REVISION:-7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6}"
    MODEL_FETCH="${MODEL_FETCH:-1}"
    ;;
  derisked)
    RERISKED=1
    MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini-Derisked}"
    MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini-Derisked}"
    SHARD_SHA256="${SHARD_SHA256:-b1156b5d53ddabf927a8e3f209eebc5da610d2b90ed8c14a6a945b78080bef21}"
    MODEL_FETCH=0
    ;;
  unbound)
    RERISKED=0
    MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini-Unbound-V3}"
    MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini-Unbound-V3}"
    SHARD_SHA256="${SHARD_SHA256:-88e78b0126722a99dcecf26dd7b6cf242860d415f4f74b651e57b18d6abf3b88}"
    HF_REPO="${HF_REPO:-nokeepai/Inkling-2-Mini-Unbound}"
    HF_REVISION="${HF_REVISION:-1ea729eb5099dbb1f6da28f72ecbb6c1ef73280a}"
    MODEL_FETCH="${MODEL_FETCH:-1}"
    # The current CLI accepts named efforts; numeric 0.9 is rejected.
    REASONING_EFFORT="${REASONING_EFFORT:-high}"
    TEMPERATURE="${TEMPERATURE:-0.6}"
    ;;
  *)
    echo "MODEL_VARIANT must be stock, derisked or unbound, not $MODEL_VARIANT" >&2
    exit 1
    ;;
esac
[[ "$MODEL_FETCH" =~ ^[01]$ ]] || { echo "MODEL_FETCH is 0 or 1, not $MODEL_FETCH" >&2; exit 1; }
export MODEL_VARIANT
