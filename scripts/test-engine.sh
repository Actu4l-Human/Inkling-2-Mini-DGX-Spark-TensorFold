#!/usr/bin/env bash
# Apply the actual patch stack to the exact engine commit; optional Zig CPU host tests.
# Requires git and network access; --host-tests additionally needs the pinned Zig version.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
host=0
case "${1:-}" in
  "") ;;
  --host-tests) host=1 ;;
  *) echo "usage: scripts/test-engine.sh [--host-tests]" >&2; exit 2 ;;
esac
recipe="$PWD"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git -C "$tmp" init -q
git -C "$tmp" remote add origin "$TF_REPO"
git -C "$tmp" fetch -q --depth 1 origin "$TF_REF"
git -C "$tmp" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$tmp" rev-parse HEAD)" == "$TF_REF" ]]
for patch in "$recipe"/patches/*.patch; do
  echo "Checking $(basename "$patch")"
  git -C "$tmp" apply --check "$patch"
  git -C "$tmp" apply "$patch"
done
echo "PASS: complete patch stack applies to $TF_REF"
if (( host )); then
  command -v zig >/dev/null || { echo "Install Zig $ZIG_VERSION first." >&2; exit 2; }
  [[ "$(zig version)" == "$ZIG_VERSION" ]] || { echo "Expected Zig $ZIG_VERSION" >&2; exit 2; }
  cd "$tmp"
  zig test zig/src/core/lanes/perf_shared.zig -lc
  zig test zig/src/core/lanes/context_prices.zig -lc
  zig test zig/src/families/inkling2/mini_bv.zig -lc
  zig build test-lane-api-host test-server-cpu test-inkling2-cuda-host
fi
