#!/usr/bin/env bash
set -euo pipefail
checker="$(dirname "$0")/check-ci-lanes.sh"
lanes=(lint proto bench-throughput gate-tests test fuzz features changes backends-linux backends-macos java-jni parity static-parity windows-lint windows-test windows-fuzz windows-core windows-cuda)
# The lanes below must be exactly the check job's needs in ci.yml: a lane
# added or renamed there without a matching case here would be untested.
workflow="$(dirname "$0")/../.github/workflows/ci.yml"
needs=$(awk '/^  check:/{f=1} f && /needs: \[/{print; exit}' "$workflow" | sed 's/.*\[//; s/\].*//; s/,/\n/g' | sed 's/^ *//; s/ *$//' | sort)
listed=$(printf '%s\n' "${lanes[@]}" | sort)
if [[ "$needs" != "$listed" ]]; then
  echo "check.needs in ci.yml and the lanes tested here differ:" >&2
  diff <(echo "$needs") <(echo "$listed") >&2 || true
  exit 1
fi
baseline=$(printf '%s\n' "${lanes[@]}" | jq -Rn '[inputs | {key: ., value: {result:"success"}}] | from_entries')
check() {
  local event=$1 lane=$2 result=$3 expected=$4 output=${5:-}
  local fixture
  fixture=$(jq --arg lane "$lane" --arg result "$result" --arg output "$output" '
    .[$lane].result = $result |
    if $output == "" then . else .changes.outputs[$output] = "true" end
  ' <<< "$baseline")
  if bash "$checker" "$fixture" "$event" >/dev/null 2>&1; then
    actual=pass
  else
    actual=fail
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "$event $lane=$result selector=$output expected $expected, got $actual" >&2
    exit 1
  fi
}
for event in push pull_request merge_group schedule; do
  check "$event" lint success pass
  check "$event" lint skipped fail
  check "$event" gate-tests cancelled fail
  check "$event" backends-linux skipped pass
  check "$event" backends-linux skipped fail linux
done
check push changes skipped pass
check push windows-test skipped fail
check pull_request gate-tests skipped pass
check pull_request gate-tests skipped fail workflow
check pull_request features skipped fail
check merge_group test skipped pass
check merge_group gate-tests skipped fail
check merge_group windows-cuda skipped pass windows
check schedule windows-lint skipped pass
check schedule parity skipped fail
check schedule windows-cuda skipped fail windows
echo '31 CI lane result cases passed'
