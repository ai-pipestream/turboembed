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

workflow="$(dirname "$0")/../.github/workflows/release.yml"
# Read the folded job condition and evaluate only the supported expression
# shape: a workflow cancellation guard and a disjunction of result checks.
probe_condition=$(awk '
  /^  macos-arm64-abandoned:$/ {job=1; next}
  job && /^  [^ ]/ {exit}
  job && /^    if: >-$/ {condition=1; next}
  condition && /^      / {sub(/^      /, ""); printf "%s ", $0; next}
  condition {exit}
' "$workflow")
probe_results=$(jq -cen --arg condition "$probe_condition" '
  def result_check: "needs\\.macos-arm64\\.result == \u0027[a-z]+\u0027";
  $condition
  | capture("^!cancelled\\(\\) && \\((?<checks>" + result_check + "( \\|\\| " + result_check + ")*)\\) $")
  | [.checks | scan("\u0027([a-z]+)\u0027") | .[0]]
') || { echo "Unexpected macOS probe condition: $probe_condition" >&2; exit 1; }

for workflow_cancelled in false true; do
  for first in abandoned cancelled success failure skipped; do
    expected=false
    if [[ $workflow_cancelled == false && ( $first == abandoned || $first == cancelled ) ]]; then
      expected=true
    fi
    starts_probe=$(jq -c --arg first "$first" --argjson cancelled "$workflow_cancelled" '
      ($cancelled | not) and (index($first) != null)
    ' <<< "$probe_results")
    if [[ $starts_probe != "$expected" ]]; then
      echo "macOS probe condition for result=$first and workflow cancelled=$workflow_cancelled: expected $expected, got $starts_probe" >&2
      exit 1
    fi
  done
done
echo "10 macOS probe condition cases passed"
