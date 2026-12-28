#!/usr/bin/env bash
# After a nightly device run on main (.github/workflows/device-nightly.yml),
# open or comment on a tracked issue for each lane that did not pass, and
# close the issues a lane's verdict answers.
#
# RESULTS is the report job's `needs` as JSON: each lane's result and its
# `outcome` output. A lane whose suite ran and failed is a real break: its
# issue is a bug and names the commit range from the lane's last passing
# run on main to this commit. A lane that did not run to a verdict (the
# device stayed busy, another job was on it at both runs of a failing
# command, no runner took the job, the setup failed) is not a pass and
# not a bug in the commit:
# it gets its own issue, so nights without a device run stay visible.
#
# A lane that passed closes its open bug with this run as the evidence. A
# lane that gave a verdict, passed or failed, closes its open "did not
# run" issue: the lane ran again. A night without a verdict closes nothing.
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

# A title can be copied by a contributor or another workflow. An issue is
# reused or closed only with the Actions identity and this reporter's
# signature; a body that is null reads as unsigned.
signature='This issue is opened or updated by the `report` job in `.github/workflows/device-nightly.yml`.'

# Close each open issue of this reporter titled with `prefix`.
close() {
  local prefix="$1" comment="$2" numbers number
  numbers="$(gh issue list --repo "$repo" --state open --search "\"${prefix}\" in:title" \
    --json number,title,author,body --jq "
      .[] | select(.author.login == \"app/github-actions\")
          | select(.title | startswith(\"${prefix} at \"))
          | select((.body // \"\") | contains(\"${signature}\"))
          | .number")"
  for number in $numbers; do
    gh issue close "$number" --repo "$repo" --comment "$comment"
    echo "closed #${number}"
  done
}

# The lane ran to a verdict: its open "did not run" issue is answered.
ran_again() {
  local lane="$1" verdict="$2"
  close "nightly device suite did not run: ${lane}" \
    "The nightly \`${lane}\` device suite ran again on main at \`${sha}\` and ${verdict}.

- Run: ${run_url}

Closed by the \`report\` job in \`.github/workflows/device-nightly.yml\`. A later night without a verdict opens a new issue."
}

# Open the issue titled with `prefix`, or comment on the open one. The
# first matching issue is reused only with the Actions identity and this
# reporter's signature; a copied title alone does not make it this
# reporter's issue, so a new one is opened instead.
file() {
  local prefix="$1" body="$2" comment="$3" existing
  shift 3
  existing="$(gh issue list --repo "$repo" --state open --search "\"${prefix}\" in:title" \
    --json number,title,author,body --jq "
      [.[] | select(.author.login == \"app/github-actions\")
          | select(.title | startswith(\"${prefix} at \"))
          | select((.body // \"\") | contains(\"${signature}\"))
          | .number] | .[0] // empty")"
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
    skipped) continue ;;
    success)
      # A lane's job succeeds only when its suite passed. Any other
      # outcome beside a success is not a verdict this report knows.
      if [ "$outcome" != passed ]; then
        echo "report-device-nightly: lane ${lane} succeeded with the outcome '${outcome}', not passed" >&2
        exit 1
      fi
      close "nightly device suite failed: ${lane}" \
        "The nightly \`${lane}\` device suite passed on real hardware on main at \`${sha}\`.

- Run: ${run_url}

Closed by the \`report\` job in \`.github/workflows/device-nightly.yml\`. A later failure opens a new issue."
      ran_again "$lane" passed
      continue
      ;;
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

The run log identifies each failed build and each failed test command whose probes show an idle device on both sides of the attempt. The next passing run of this lane on main closes this issue.

${signature}" \
      "A later nightly run of the \`${lane}\` device suite failed at \`${sha}\`.

- Run: ${run_url}
${later}

Treat this as a real break. Do not dismiss it without a cause." \
      --label "area:ci" --label "type:bug" --label "hw:${lane}"
    # The bug is on record before the "did not run" issue is closed: a
    # lookup that fails above ends the report with nothing closed.
    ran_again "$lane" failed
    continue
  fi

  case "$outcome" in
    probe-error) why="the device idle probe could not read the device" ;;
    busy) why="the device stayed busy with another job for the whole wait" ;;
    shared) why="another job was on the device at both runs of a command that failed, so the failure is not a verdict on the commit" ;;
    *) why="the job ended before the suite gave a verdict (no runner took it, the setup failed, or it was cancelled)" ;;
  esac
  file "nightly device suite did not run: ${lane}" \
    "The nightly \`${lane}\` device suite gave no verdict on main at \`${sha}\`: ${why}.

- Run: ${run_url}

This is not a pass and not a failure of the commit: main has no device result for this night. Each further night without one adds a comment here. The next run of this lane on main that gives a verdict closes this issue.

${signature}" \
    "The nightly \`${lane}\` device suite gave no verdict at \`${sha}\`: ${why}.

- Run: ${run_url}" \
    --label "area:ci" --label "hw:${lane}"
done
