#!/usr/bin/env bash
set -euo pipefail
results=${1:?expected needs JSON}
if ! jq -e '
  .["macos-arm64"].result == "success" or
  ((.["macos-arm64"].result | . == "cancelled" or . == "abandoned") and
   .["macos-arm64-abandoned"].result == "success" and
   .["macos-arm64-abandoned"].outputs.abandoned == "true" and
   .["macos-arm64-retry"].result == "success")
' <<< "$results" >/dev/null; then
  echo "The macOS release build did not succeed" >&2
  exit 1
fi
