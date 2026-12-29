#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
gate="$here/check-release-macos.sh"
probe="$here/ci-runner-abandoned.sh"
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT
cases=0

# The probe's own answers, from Jobs API listings of an attempt that no
# runner took and of one that a runner started.
assignment() {
  jq -nc --argjson id "$1" --argjson steps "$2" '{
    jobs: [{name:"macos-arm64", status:"completed", conclusion:"cancelled",
            runner_id:$id, steps:$steps}]}'
}
unassigned=$(bash "$probe" macos-arm64 <(assignment 0 '[]'))
unassigned=${unassigned#abandoned=}
started=$(bash "$probe" macos-arm64 <(assignment 42 '[{"name":"Set up job"}]'))
started=${started#abandoned=}
[[ $unassigned == true && $started == false ]] || {
  echo "Expected the probe to find abandoned=true and abandoned=false, got $unassigned and $started" >&2
  exit 1
}

# macos-arm64-check's needs as GitHub hands them over: every job the
# arguments do not name is skipped with no outputs. `job=result` sets a
# result, `job=result:value` also the probe output `abandoned`, and
# `job=absent` leaves the job out.
needs() {
  local json spec job value
  json=$(jq -nc '[
    "macos-arm64", "macos-arm64-abandoned", "macos-arm64-retry", "macos-arm64-retry-abandoned",
    "macos-arm64-retry-2", "macos-arm64-retry-2-abandoned", "macos-arm64-retry-3"
  ] | map({key: ., value: {result: "skipped", outputs: {}}}) | from_entries')
  for spec in "$@"; do
    job=${spec%%=*} value=${spec#*=}
    json=$(jq -c --arg job "$job" --arg value "$value" '
      if $value == "absent" then del(.[$job])
      elif ($value | contains(":")) then
        .[$job] = {result: ($value | split(":")[0]), outputs: {abandoned: ($value | split(":")[1])}}
      else .[$job] = {result: $value, outputs: {}} end' <<< "$json")
  done
  printf '%s\n' "$json"
}
# expect pass|fail <needs as above>...: the gate's verdict; its report is
# left in $scratch/report.
expect() {
  local want=$1 input actual=fail
  shift
  input=$(needs "$@")
  if bash "$gate" "$input" > "$scratch/report" 2>&1; then actual=pass; fi
  if [[ $actual != "$want" ]]; then
    echo "Expected $want, got $actual for $input:" >&2
    cat "$scratch/report" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
reported() {
  grep -Fxq -- "$1" "$scratch/report" || {
    echo "Expected the report to hold the line '$1':" >&2
    cat "$scratch/report" >&2
    exit 1
  }
}

expect pass macos-arm64=success
reported "  macos-arm64: success"
# The Jobs API can report cancelled while needs reports abandoned: either
# spelling of an attempt no runner took gives way to the next attempt.
for gone in cancelled abandoned; do
  first=("macos-arm64=$gone" "macos-arm64-abandoned=success:$unassigned")
  second=("macos-arm64-retry=$gone" "macos-arm64-retry-abandoned=success:$unassigned")
  third=("macos-arm64-retry-2=$gone" "macos-arm64-retry-2-abandoned=success:$unassigned")
  expect pass "${first[@]}" macos-arm64-retry=success
  expect pass "${first[@]}" "${second[@]}" macos-arm64-retry-2=success
  expect pass "${first[@]}" "${second[@]}" "${third[@]}" macos-arm64-retry-3=success
  reported "  macos-arm64: $gone, no runner took it"
  reported "  macos-arm64-retry-2: $gone, no runner took it"
  reported "  macos-arm64-retry-3: success"

  # No attempt succeeded: the last one decides, whatever its result.
  for last in cancelled abandoned failure skipped absent; do
    expect fail "${first[@]}" "${second[@]}" "${third[@]}" macos-arm64-retry-3=$last
  done
  reported "  macos-arm64-retry-3: missing"
  expect fail "${first[@]}" "${second[@]}" "${third[@]}" macos-arm64-retry-3=cancelled
  reported "  macos-arm64-retry-3: cancelled"
  reported "An attempt that no runner took built and checked nothing: GitHub assigned no hosted macOS runner to it."
  for retry in failure skipped absent; do
    expect fail "${first[@]}" macos-arm64-retry=$retry macos-arm64-retry-2=success macos-arm64-retry-3=success
  done
  for retry in cancelled abandoned; do
    expect fail "${first[@]}" macos-arm64-retry=$retry macos-arm64-retry-abandoned=skipped macos-arm64-retry-2=success
  done

  # An attempt that a runner took keeps its result: the build ran, so a
  # later success does not stand for it.
  expect fail "macos-arm64=$gone" "macos-arm64-abandoned=success:$started" macos-arm64-retry=success
  reported "  macos-arm64: $gone, after a runner took it"
  expect fail "${first[@]}" "${second[@]}" macos-arm64-retry-2=$gone \
    "macos-arm64-retry-2-abandoned=success:$started" macos-arm64-retry-3=success
  expect fail "${first[@]}" macos-arm64-retry=failure macos-arm64-retry-2=success
  reported "  macos-arm64-retry: failure"
  if grep -Fq "no hosted macOS runner" "$scratch/report"; then :; else
    echo "Expected the report to name the attempt that no runner took" >&2
    exit 1
  fi

  # Without the probe's evidence the attempt is not known to be abandoned.
  for found in failure skipped cancelled; do
    expect fail macos-arm64=$gone macos-arm64-abandoned=$found:true macos-arm64-retry=success
  done
  reported "  macos-arm64: $gone, its runner probe ended cancelled"
  expect fail macos-arm64=$gone macos-arm64-abandoned=success macos-arm64-retry=success
  expect fail macos-arm64=$gone macos-arm64-abandoned=absent macos-arm64-retry=success
done
for first in failure skipped absent; do
  expect fail macos-arm64=$first macos-arm64-abandoned=success:true macos-arm64-retry=success
done
reported "  macos-arm64: missing"
expect fail macos-arm64=failure
if grep -Fq "no hosted macOS runner" "$scratch/report"; then
  echo "A build that ran and failed is not a runner that never came:" >&2
  cat "$scratch/report" >&2
  exit 1
fi
for input in '' '[]' 'null' '"success"' 'not json'; do
  if bash "$gate" "$input" > "$scratch/report" 2>&1; then
    echo "Expected the gate to refuse '$input'" >&2
    exit 1
  fi
  cases=$((cases + 1))
done
rm "$scratch/report"
echo "$cases macOS release gate cases passed"

workflow="$here/../.github/workflows/release.yml"
bash "$here/ci-runner-abandoned-condition-test.sh" "$workflow" macos-arm64-abandoned macos-arm64
bash "$here/ci-runner-abandoned-condition-test.sh" "$workflow" macos-arm64-retry-abandoned macos-arm64-retry
bash "$here/ci-runner-abandoned-condition-test.sh" "$workflow" macos-arm64-retry-2-abandoned macos-arm64-retry-2
