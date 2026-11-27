#!/usr/bin/env bash
# Download the selected stock checkpoint or resolve and sync the latest Unbound checkpoint,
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
  if [[ "$MODEL_VARIANT" == unbound ]]; then
    if [[ -n "${1:-}" ]]; then UNBOUND_MODEL_ROOT="$1"; fi
    sync_unbound sync
    exit 0
  fi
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
