#!/usr/bin/env bash
set -euo pipefail
gate="$(dirname "$0")/check-release-macos.sh"
cases=0
expect() {
  local input actual=fail
  input=$(jq -nc --arg first "$1" --arg probe "$2" --arg abandoned "$3" --arg retry "$4" '
    {"macos-arm64": {result: $first}, "macos-arm64-abandoned": {result: $probe, outputs: {abandoned: $abandoned}},
     "macos-arm64-retry": {result: $retry}} | if $retry == "absent" then del(.["macos-arm64-retry"]) else . end')
  if bash "$gate" "$input" >/dev/null 2>&1; then actual=pass; fi
  if [[ "$actual" != "$5" ]]; then
    echo "Expected $5, got $actual for $input" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
expect success skipped '' skipped pass
# Use the Jobs API probe as the source of evidence for both needs-result spellings.
probe="$(dirname "$0")/ci-runner-abandoned.sh"
assignment() {
  jq -nc --argjson id "$1" --argjson steps "$2" '{
    jobs: [{name:"macos-arm64", status:"completed", conclusion:"cancelled",
            runner_id:$id, steps:$steps}]}'
}
unassigned=$(bash "$probe" macos-arm64 <(assignment 0 '[]'))
started=$(bash "$probe" macos-arm64 <(assignment 42 '[{"name":"Set up job"}]'))
for first in cancelled abandoned; do
  expect "$first" success "${unassigned#abandoned=}" success pass
  for retry in failure skipped cancelled abandoned absent; do
    expect "$first" success true "$retry" fail
  done
  expect "$first" success "${started#abandoned=}" success fail
  expect "$first" success false skipped fail
  expect "$first" failure true success fail
  expect "$first" skipped true success fail
done
expect failure skipped '' skipped fail
expect failure success true success fail
expect skipped skipped '' skipped fail
echo "$cases macOS release gate cases passed"

bash "$(dirname "$0")/ci-runner-abandoned-condition-test.sh" "$(dirname "$0")/../.github/workflows/release.yml" \
  macos-arm64-abandoned macos-arm64
