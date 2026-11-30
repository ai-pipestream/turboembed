#!/usr/bin/env bash
# Check the named results from the workflow's direct dependencies.
set -euo pipefail
results=${1:?expected needs JSON}
event=${2:?expected event name}
required=(lint proto bench-throughput)
case "$event" in
  push) required+=(gate-tests features java-jni static-parity windows-lint windows-test windows-fuzz windows-core) ;;
  pull_request) required+=(changes test fuzz features java-jni parity static-parity windows-lint) ;;
  merge_group) required+=(changes gate-tests windows-lint) ;;
  schedule) required+=(changes gate-tests test fuzz features java-jni parity static-parity) ;;
  *) echo "Unknown CI event: $event" >&2; exit 1 ;;
esac

change_output() {
  jq -er --arg key "$1" '.changes.outputs[$key] // ""' <<< "$results"
}
if [[ "$event" == pull_request && "$(change_output workflow)" == true ]]; then
  required+=(gate-tests)
fi
for os in linux macos; do
  if [[ "$(change_output "$os")" == true ]]; then
    required+=("backends-$os")
  fi
done
if [[ "$event" != merge_group && "$(change_output windows)" == true ]]; then
  required+=(windows-cuda)
fi

jq -er '
  to_entries[] | "\(.key) \(.value.result)"
' <<< "$results"
if ! jq -e 'all(.[]; .result == "success" or .result == "skipped")' <<< "$results" >/dev/null; then
  jq -er 'to_entries[] | select(.value.result != "success" and .value.result != "skipped") | "CI lane did not pass: \(.key) \(.value.result)"' <<< "$results" >&2
  exit 1
fi
for job in "${required[@]}"; do
  if ! jq -e --arg job "$job" '.[$job].result == "success"' <<< "$results" >/dev/null; then
    echo "Required CI lane did not succeed: $job" >&2
    exit 1
  fi
done
