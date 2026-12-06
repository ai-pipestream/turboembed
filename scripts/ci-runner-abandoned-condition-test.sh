#!/usr/bin/env bash
# Checks the `if:` of a runner probe job (scripts/ci-runner-abandoned.sh):
# while the workflow runs, the probe starts when the first attempt's result
# is cancelled or abandoned, and for no other result. The Jobs API can report
# cancelled while needs reports abandoned, so both spellings must start it.
#
#   scripts/ci-runner-abandoned-condition-test.sh <workflow.yml> <probe job> <first job>
set -euo pipefail
workflow=${1:?expected a workflow file}
probe_job=${2:?expected the probe job}
first_job=${3:?expected the job the probe checks}
for name in "$probe_job" "$first_job"; do
  case $name in
    '' | *[!a-z0-9-]*) echo "A job name here is lower case letters, digits and hyphens: '$name'" >&2; exit 1 ;;
  esac
done
# Read the folded job condition and evaluate only the supported expression
# shape: a workflow cancellation guard and a disjunction of result checks.
condition=$(awk -v job="  $probe_job:" '
  $0 == job {found=1; next}
  found && /^  [^ ]/ {exit}
  found && /^    if: >-$/ {folded=1; next}
  folded && /^      / {sub(/^      /, ""); printf "%s ", $0; next}
  folded {exit}
' "$workflow")
starting=$(jq -cen --arg condition "$condition" --arg first "$first_job" '
  ("needs\\." + $first + "\\.result == \u0027[a-z]+\u0027") as $check
  | $condition
  | capture("^!cancelled\\(\\) && \\((?<checks>" + $check + "( \\|\\| " + $check + ")*)\\) $")
  | [.checks | scan("\u0027([a-z]+)\u0027") | .[0]]
') || { echo "Unexpected $probe_job condition in $workflow: $condition" >&2; exit 1; }

cases=0
for workflow_cancelled in false true; do
  for first in abandoned cancelled success failure skipped; do
    expected=false
    if [[ $workflow_cancelled == false && ( $first == abandoned || $first == cancelled ) ]]; then
      expected=true
    fi
    starts=$(jq -c --arg first "$first" --argjson cancelled "$workflow_cancelled" '
      ($cancelled | not) and (index($first) != null)
    ' <<< "$starting")
    if [[ $starts != "$expected" ]]; then
      echo "$probe_job condition for $first_job=$first and workflow cancelled=$workflow_cancelled: expected $expected, got $starts" >&2
      exit 1
    fi
    cases=$((cases + 1))
  done
done
echo "$cases $probe_job condition cases passed"
