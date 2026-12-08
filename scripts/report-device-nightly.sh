#!/usr/bin/env bash
# After a nightly device run on main (.github/workflows/device-nightly.yml),
# open or comment on a tracked issue for each lane that did not pass.
#
# RESULTS is the report job's `needs` as JSON: each lane's result and its
# `outcome` output. A lane whose suite ran and failed is a real break: its
# issue is a bug and names the commit range from the lane's last passing
# run on main to this commit. A lane that did not run to a verdict (the
# device stayed busy, another job was on it at both runs of a failing
# command, no runner took the job, the setup failed) is not a pass and
# not a bug in the commit:
# it gets its own issue, so nights without a device run stay visible.
set -euo pipefail
# A failed gh call inside a lookup ends the report: no issue is filed on
# a guess.
shopt -s inherit_errexit

results="${RESULTS:?expected the needs JSON}"
repo="${GITHUB_REPOSITORY:?}"
sha="${GITHUB_SHA:?}"
run_id="${GITHUB_RUN_ID:?}"
run_number="${GITHUB_RUN_NUMBER:?}"
server="${GITHUB_SERVER_URL:-https://github.com}"
run_url="${server}/${repo}/actions/runs/${run_id}"
workflow=device-nightly.yml

# The newest earlier run on main whose job for this lane passed, as
# "run-id commit", or nothing when the last 30 runs hold none.
last_pass() {
  local lane="$1" runs id commit passed
  runs="$(gh api "repos/${repo}/actions/workflows/${workflow}/runs?branch=main&status=completed&per_page=30" \
    --jq ".workflow_runs[] | select(.run_number < ${run_number} and .event != \"pull_request\") | \"\(.id) \(.head_sha)\"")"
  while read -r id commit; do
    [ -n "$id" ] || continue
    passed="$(gh api "repos/${repo}/actions/runs/${id}/jobs?per_page=100" \
      --jq "[.jobs[] | select(.name == \"${lane}\" and .conclusion == \"success\")] | length")"
    if [ "$passed" != 0 ]; then
      echo "$id $commit"
      return 0
    fi
  done <<<"$runs"
}

# Open the issue titled with `prefix`, or comment on the open one.
file() {
  local prefix="$1" body="$2" comment="$3" existing
  shift 3
  existing="$(gh issue list --repo "$repo" --state open --search "\"${prefix}\" in:title" --json number,title --jq '.[0].number // empty')"
  if [ -n "$existing" ]; then
    gh issue comment "$existing" --repo "$repo" --body "$comment"
    echo "commented on #${existing}"
  else
    gh issue create --repo "$repo" --title "${prefix} at ${sha:0:12}" --body "$body" "$@"
  fi
}

lanes="$(jq -r 'keys[]' <<<"$results")"
for lane in $lanes; do
  result="$(jq -r --arg l "$lane" '.[$l].result' <<<"$results")"
  outcome="$(jq -r --arg l "$lane" '.[$l].outputs.outcome // ""' <<<"$results")"
  case "$result" in
    success | skipped) continue ;;
    failure | cancelled) ;;
    *) echo "report-device-nightly: lane ${lane} has the unknown result ${result}" >&2; exit 1 ;;
  esac

  if [ "$outcome" = failed ]; then
    good="$(last_pass "$lane")"
    if [ -n "$good" ]; then
      read -r good_run good_sha <<<"$good"
      since="- Last passing run of this lane: \`${good_sha}\` (${server}/${repo}/actions/runs/${good_run})
- First failing commit range: \`${good_sha:0:12}..${sha:0:12}\` (${server}/${repo}/compare/${good_sha}...${sha})"
      later="- Last passing run of this lane: \`${good_sha}\` (${server}/${repo}/actions/runs/${good_run})"
    else
      since="- First failing commit range: unknown, the last 30 runs on main hold no passing run of this lane"
      later="- Last passing run of this lane: none in the last 30 runs on main"
    fi
    file "nightly device suite failed: ${lane}" \
      "The nightly \`${lane}\` device suite failed on real hardware on main at \`${sha}\`.

- Run: ${run_url}
${since}

The suite ran to a verdict: each command named as failed in the run's log failed with no other job on the device just before it or just after, on its first run or on its one rerun. Treat this as a real break and continue the investigation from this evidence. Do not dismiss it without a cause.

This issue is opened or updated by the \`report\` job in \`.github/workflows/device-nightly.yml\`." \
      "A later nightly run of the \`${lane}\` device suite failed at \`${sha}\`.

- Run: ${run_url}
${later}

Treat this as a real break. Do not dismiss it without a cause." \
      --label "area:ci" --label "type:bug" --label "hw:${lane}"
    continue
  fi

  case "$outcome" in
    busy) why="the device stayed busy with another job for the whole wait" ;;
    shared) why="another job was on the device at both runs of a command that failed, so the failure is not a verdict on the commit" ;;
    *) why="the job ended before the suite gave a verdict (no runner took it, the setup failed, or it was cancelled)" ;;
  esac
  file "nightly device suite did not run: ${lane}" \
    "The nightly \`${lane}\` device suite gave no verdict on main at \`${sha}\`: ${why}.

- Run: ${run_url}

This is not a pass and not a failure of the commit: main has no device result for this night. Each further night without one adds a comment here. Close the issue once the lane runs again.

This issue is opened or updated by the \`report\` job in \`.github/workflows/device-nightly.yml\`." \
    "The nightly \`${lane}\` device suite gave no verdict at \`${sha}\`: ${why}.

- Run: ${run_url}" \
    --label "area:ci" --label "hw:${lane}"
done
