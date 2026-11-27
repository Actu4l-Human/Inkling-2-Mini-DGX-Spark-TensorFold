#!/usr/bin/env bash
# Download the selected stock or Unbound V3 checkpoint (pinned revision) into MODEL_DIR,
# or with `drafter` the DFlash2 draft model (incoai/Inkling-2-Mini-DFlash2, a pinned revision) into DRAFTER_DIR.
# Resumable (curl -C -); the weights are checked against the hub's SHA-256 by scripts/prepare.sh.
# Usage: scripts/fetch.sh [DIR]  |  scripts/fetch.sh drafter [DIR]   (HF_TOKEN is sent when set; both repos are public)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
if [[ "${1:-}" == drafter ]]; then
  DIR="${2:-$DRAFTER_DIR}"
  REPO="$DRAFTER_REPO"
  REV="$DRAFTER_REV"
  FILES=(config.json README.md "$DRAFTER_NAME")
else
  [[ "$MODEL_VARIANT" != derisked ]] || die "Derisked is a local checkpoint; download it separately or select stock/unbound"
  DIR="${1:-$MODEL_DIR}"
  REPO="$HF_REPO"
  REV="$HF_REVISION"
  FILES=("${MODEL_FILES[@]}" README.md)
fi
AUTH=(); [[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
mkdir -p "$DIR"
for f in "${FILES[@]}"; do
  mkdir -p "$DIR/$(dirname "$f")"
  log "fetching $f"
  curl -fL --retry 5 --retry-delay 5 -C - "${AUTH[@]}" -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/$REV/$f" \
    || die "could not fetch $f from $REPO@${REV:0:12}"
done
log "$REPO@${REV:0:12} is in $DIR"
