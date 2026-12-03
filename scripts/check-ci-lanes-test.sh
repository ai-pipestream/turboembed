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
cases=0
check() {
  local event=$1 lane=$2 result=$3 expected=$4 outputs=${5:-'{}'} actual fixture
  fixture=$(jq --arg lane "$lane" --arg result "$result" --argjson outputs "$outputs" '
    .[$lane].result = $result |
    .changes.outputs = ({lanes:"[]", packages:"[]", ordinary:"false", features:"false", linux:"false", macos:"false", windows:"false"} + $outputs)
  ' <<< "$baseline")
  if bash "$checker" "$fixture" "$event" >/dev/null 2>&1; then actual=pass; else actual=fail; fi
  if [[ "$actual" != "$expected" ]]; then
    echo "$event $lane=$result selectors=$outputs expected $expected, got $actual" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
for event in pull_request merge_group schedule workflow_dispatch; do
  check "$event" lint success pass
  for lane in changes lint windows-lint; do check "$event" "$lane" skipped fail; done
  check "$event" gate-tests cancelled fail
done
for lane in proto bench-throughput gate-tests; do check merge_group "$lane" skipped fail; done
for lane in test fuzz features java-jni parity static-parity windows-test windows-fuzz windows-core windows-cuda; do
  check merge_group "$lane" skipped pass
done
for event in schedule workflow_dispatch; do
  for lane in "${lanes[@]}"; do check "$event" "$lane" skipped fail; done
done
for lane in proto bench-throughput gate-tests test fuzz features java-jni parity static-parity windows-test windows-fuzz windows-core windows-cuda; do
  check pull_request "$lane" skipped pass
done
check pull_request test failure fail
check pull_request gate-tests skipped fail '{"workflow":"true"}'
check pull_request test skipped fail '{"ordinary":"true"}'
check pull_request features skipped fail '{"features":"true"}'
check pull_request fuzz skipped fail '{"packages":"[\"turbo-fuzz\"]"}'
check pull_request bench-throughput skipped fail '{"packages":"[\"turbo-bench\"]"}'
check pull_request proto skipped fail '{"lanes":"[\"proto\"]"}'
check pull_request java-jni skipped fail '{"lanes":"[\"java\"]"}'
check pull_request static-parity skipped fail '{"lanes":"[\"static\"]"}'
check pull_request windows-cuda skipped fail '{"windows":"true"}'
for os in macos linux; do
  lane=backends-$os
  check merge_group "$lane" skipped pass
  check merge_group "$lane" skipped fail "$(jq -cn --arg os "$os" '{($os):"true"}')"
  for flag in true false; do
    check pull_request "$lane" skipped pass "$(jq -cn --arg os "$os" --arg flag "$flag" '{($os):$flag}')"
    outputs=$(jq -cn --arg os "$os" --arg flag "$flag" '{($os):$flag,lanes:(["backend-"+$os]|tojson)}')
    check pull_request "$lane" skipped fail "$outputs"
  done
done
for event in merge_group pull_request schedule workflow_dispatch; do
  for os in linux macos windows; do
    check "$event" lint success fail "$(jq -cn --arg os "$os" '{($os):null}')"
    check "$event" lint success fail "$(jq -cn --arg os "$os" '{($os):"invalid"}')"
  done
done
check pull_request test skipped fail '{"packages":null}'
check pull_request test skipped fail '{"lanes":"not JSON"}'
check merge_group windows-cuda skipped pass '{"windows":"true"}'
for output in '{"lanes":"null"}' '{"packages":"null"}' '{"ordinary":"123"}' '{"features":"123"}'; do
  check pull_request lint success fail "$output"
done
check push lint success fail
echo "$cases CI lane result cases passed"
