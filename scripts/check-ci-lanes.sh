#!/usr/bin/env bash
# Check the named results from the workflow's direct dependencies.
set -euo pipefail
results=${1:?expected needs JSON}
event=${2:?expected event name}
required=(shortcuts changes lint windows-lint)
config="$(dirname "$0")/../.github/ci-shortcuts.json"
change_output() {
  jq -er --arg key "$1" '.changes.outputs[$key] // ""' <<< "$results"
}
# Accept the retry only when the probe confirmed the first attempt never got
# a runner and the retry passed. The same job can be cancelled in the Jobs
# API and abandoned in needs.
if jq -e '( .["backends-macos"].result | . == "cancelled" or . == "abandoned" )
          and .["backends-macos-abandoned"].result == "success"
          and .["backends-macos-abandoned"].outputs.abandoned == "true"
          and .["backends-macos-retry"].result == "success"' <<< "$results" >/dev/null; then
  results=$(jq '.["backends-macos"].result = .["backends-macos-retry"].result' <<< "$results")
fi
# The shortcuts (docs/ci-shortcuts.md): a lane the shortcuts job named
# and that then skipped counts as passed. Reuse applies to the merge queue
# and the waiver to pull requests and the queue, each only to the lanes
# .github/ci-shortcuts.json allows; the hourly run takes neither. A lane
# that ran anyway keeps its own result.
for kind in reused waived; do
  case "$kind:$event" in
    reused:merge_group) allowed=reusable ;;
    waived:merge_group | waived:pull_request) allowed=waivable ;;
    *) allowed='' ;;
  esac
  if ! named=$(jq -ec --arg kind "$kind" '.shortcuts.outputs[$kind] // "[]" | fromjson
        | select(type == "array" and all(.[]; type == "string"))' <<< "$results"); then
    echo "Missing or invalid shortcut list: $kind" >&2
    exit 1
  fi
  if [[ $named != '[]' ]]; then
    if [[ -z $allowed ]] || ! jq -e --argjson named "$named" --arg allowed "$allowed" \
        '.[$allowed] as $ok | $named | all(.[]; . as $lane | $ok | index($lane) != null)' "$config" >/dev/null; then
      echo "Shortcut not allowed on $event: $kind $named" >&2
      exit 1
    fi
    from=$(jq -r --arg kind "$kind" '.shortcuts.outputs[if $kind == "reused" then "reused_from" else "waived_by" end] // ""' <<< "$results")
    for lane in $(jq -r '.[]' <<< "$named"); do
      if jq -e --arg lane "$lane" '.[$lane].result == "skipped"' <<< "$results" >/dev/null; then
        echo "$lane $kind ($from)"
        results=$(jq --arg lane "$lane" '.[$lane].result = "success"' <<< "$results")
      fi
    done
  fi
done
if ! jq -e '.changes.outputs | all([.linux, .macos, .windows][]; . == "true" or . == "false")' <<< "$results" >/dev/null; then
  echo "Missing or invalid backend selection" >&2
  exit 1
fi
case "$event" in
  merge_group)
    required+=(proto bench-throughput gate-tests)
    # backends-macos is an eval lane on the hourly run only: it never gates
    # the queue or a pull request.
    if [[ $(change_output linux) == true ]]; then required+=(backends-linux); fi
    ;;
  schedule | workflow_dispatch) required+=(proto bench-throughput gate-tests test fuzz features java-jni parity static-parity
                       windows-test windows-fuzz windows-core backends-linux backends-macos windows-cuda) ;;
  pull_request)
    # A missing or malformed plan must fail even when all dependent jobs skip.
    plan=$(jq -ec '.changes.outputs | {
      lanes: (.lanes | fromjson), packages: (.packages | fromjson),
      ordinary: (.ordinary | fromjson), features: (.features | fromjson)
    } | select((.lanes | type) == "array" and (.packages | type) == "array"
               and (.ordinary | type) == "boolean" and (.features | type) == "boolean")' <<< "$results")
    selected() {
      jq -e --arg key "$1" --arg name "$2" '.[$key] | index($name) != null' <<< "$plan" >/dev/null
    }
    if [[ $(change_output workflow) == true ]]; then required+=(gate-tests); fi
    if [[ $(change_output ordinary) == true ]]; then required+=(test); fi
    if [[ $(change_output features) == true ]]; then required+=(features); fi
    if selected packages turbo-fuzz; then required+=(fuzz); fi
    if selected packages turbo-bench; then required+=(bench-throughput); fi
    if selected lanes proto; then required+=(proto); fi
    if selected lanes java; then required+=(java-jni); fi
    if selected lanes static; then required+=(static-parity); fi
    if selected lanes backend-linux; then required+=(backends-linux); fi
    if [[ $(change_output windows) == true ]]; then required+=(windows-cuda); fi
    ;;
  *) echo "Unknown CI event: $event" >&2; exit 1 ;;
esac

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
