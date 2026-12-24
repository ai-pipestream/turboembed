#!/usr/bin/env bash
# The macOS release gate. RESULTS is the `needs` of release.yml's
# macos-arm64-check as JSON: the macOS build's attempts and the runner
# probe after each attempt but the last.
#
# An attempt after the first runs only when the probe found the attempt
# before it abandoned: cancelled with no runner and no step, so nothing was
# built or checked (scripts/ci-runner-abandoned.sh). The gate passes when an
# attempt succeeded and the probe found every attempt before it abandoned.
# An attempt that got a runner and did not succeed fails the gate, as does
# the last attempt ending without success. Either way it prints each
# attempt it read, with its result and what its probe found.
#
#   scripts/check-release-macos.sh <needs.json>
set -euo pipefail
results=${1:?expected needs JSON}
attempts=(macos-arm64 macos-arm64-retry macos-arm64-retry-2 macos-arm64-retry-3)

if ! jq -e 'type == "object"' <<< "$results" >/dev/null 2>&1; then
  echo "The macOS release gate expected the needs JSON, got: $results" >&2
  exit 1
fi
result() { jq -r --arg job "$1" '.[$job].result // "missing" | tostring' <<< "$results"; }
probe_found() { jq -r --arg job "$1-abandoned" '.[$job].outputs.abandoned // "" | tostring' <<< "$results"; }

read_attempts=()
verdict=fail
unassigned=0
last=$((${#attempts[@]} - 1))
for i in "${!attempts[@]}"; do
  job=${attempts[i]}
  outcome=$(result "$job")
  if [[ $outcome == success ]]; then
    read_attempts+=("$job: success")
    verdict=pass
    break
  fi
  if ((i == last)); then
    read_attempts+=("$job: $outcome")
    break
  fi
  # The probe runs only after a cancelled attempt, which may or may not
  # have had a runner.
  if [[ $outcome != cancelled && $outcome != abandoned ]]; then
    read_attempts+=("$job: $outcome")
    break
  fi
  probe=$(result "$job-abandoned")
  if [[ $probe != success ]]; then
    read_attempts+=("$job: $outcome, its runner probe ended $probe")
    break
  fi
  if [[ $(probe_found "$job") != true ]]; then
    read_attempts+=("$job: $outcome, after a runner took it")
    break
  fi
  # Only an attempt that built nothing gives way to the next one.
  read_attempts+=("$job: $outcome, no runner took it")
  unassigned=$((unassigned + 1))
done

if [[ $verdict == pass ]]; then
  echo "The macOS release build succeeded:"
  printf '  %s\n' "${read_attempts[@]}"
  exit 0
fi
{
  echo "The macOS release build did not succeed:"
  printf '  %s\n' "${read_attempts[@]}"
  if ((unassigned > 0)); then
    echo "An attempt that no runner took built and checked nothing: GitHub assigned no hosted macOS runner to it."
  fi
} >&2
exit 1
