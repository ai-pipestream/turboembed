#!/usr/bin/env bash
set -euo pipefail
gate="$(dirname "$0")/check-release-macos.sh"
cases=0
expect() {
  local input actual=fail
  input=$(jq -nc --arg first "$1" --arg probe "$2" --arg abandoned "$3" --arg retry "$4" '
    {"macos-arm64": {result: $first}, "macos-arm64-abandoned": {result: $probe, outputs: {abandoned: $abandoned}},
     "macos-arm64-retry": {result: $retry}}')
  if bash "$gate" "$input" >/dev/null 2>&1; then actual=pass; fi
  if [[ "$actual" != "$5" ]]; then
    echo "Expected $5, got $actual for $input" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
expect success skipped '' skipped pass
expect cancelled success true success pass
expect cancelled success true failure fail
expect cancelled success true skipped fail
expect cancelled success true cancelled fail
expect cancelled success false skipped fail
expect cancelled failure true success fail
expect failure skipped '' skipped fail
expect failure success true success fail
expect skipped skipped '' skipped fail
echo "$cases macOS release gate cases passed"
