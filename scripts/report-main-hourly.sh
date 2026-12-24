#!/usr/bin/env bash
# Report the aggregate result of an hourly CI run on main, or of the full
# run on develop that each push to develop starts. On a failure, open or
# comment on a tracked issue for that branch: failures are treated as real
# breaks, never as flakes. On a success, close every open tracked issue of
# that branch with the green run as evidence.
set -euo pipefail

result="${1:?expected the check result: failure or success}"

repo="${GITHUB_REPOSITORY:?}"
sha="${GITHUB_SHA:?}"
run_id="${GITHUB_RUN_ID:?}"
server="${GITHUB_SERVER_URL:-https://github.com}"
run_url="${server}/${repo}/actions/runs/${run_id}"
short="${sha:0:12}"
case "${GITHUB_REF_NAME:-main}" in
  main)
    title_prefix="main hourly CI failed"
    run_name="The hourly CI run on main"
    later_name="A later hourly run"
    advice="Treat this as a real break and continue the investigation from this evidence. Do not dismiss it without a cause."
    ;;
  develop)
    title_prefix="develop CI failed"
    run_name="The full CI run on develop"
    later_name="A later full run on develop"
    advice="Treat this as a real break. Find the pull request that caused it and revert its merge on develop (AGENTS.md, \"The develop branch\"); do not dismiss it without a cause."
    ;;
  *)
    echo "no tracked issue for branch ${GITHUB_REF_NAME}" >&2
    exit 1
    ;;
esac
jobs_api="repos/${repo}/actions/runs/${run_id}/jobs?per_page=100"

# A title can be copied by a contributor or another workflow. Require
# both the Actions identity and this reporter's signature.
signature='This issue is opened or updated by the `report-main-hourly` job in `.github/workflows/ci.yml`.'
tracked_issues() {
  gh issue list --repo "$repo" --state open --search "${title_prefix} in:title" \
    --json number,title,author,body --jq "
      .[] | select(.author.login == \"app/github-actions\")
          | select(.title | startswith(\"${title_prefix} at \"))
          | select(.body | contains(\"${signature}\"))
          | .number"
}

case "$result" in
  failure) ;;
  success)
    closing="${run_name} passed at \`${sha}\`, with every required lane green.

- Run: ${run_url}

Closed by the \`report-main-hourly\` job in \`.github/workflows/ci.yml\`. A later failure opens a new issue."
    open_issues="$(tracked_issues)"
    for number in $open_issues; do
      gh issue close "$number" --repo "$repo" --comment "$closing"
      echo "closed #${number}"
    done
    if [ -z "$open_issues" ]; then
      echo "no open hourly CI issue"
    fi
    exit 0
    ;;
  *)
    echo "unexpected check result: ${result}" >&2
    exit 1
    ;;
esac

# Lanes failed or timed out are named straight from the jobs response. A
# job-level timeout instead surfaces as conclusion "cancelled"; only that
# job's own annotations tell it apart from a fail-fast or concurrency
# cancellation. The required macOS retry also has a distinct failure
# annotation when the hosted runner never takes it.
jobs="$(gh api --paginate "$jobs_api" | jq -sc '{jobs: [.[].jobs[]]}')"
failed_names="$(jq -r '.jobs[] | select((.conclusion=="failure" or .conclusion=="timed_out") and .name != "check" and .name != "report-main-hourly") | .name' <<<"$jobs")"
cancelled="$(jq -r '.jobs[] | select(.conclusion=="cancelled" and .name != "check" and .name != "report-main-hourly") | "\(.id) \(.name)"' <<<"$jobs")"
cancelled_names="$(
  printf '%s\n' "$cancelled" | while IFS=' ' read -r job_id job_name; do
    [ -n "$job_id" ] || continue
    reasons="$(gh api --paginate "repos/${repo}/check-runs/${job_id}/annotations?per_page=100" --jq '
      .[] | select(.annotation_level == "failure") | .message
      | if test("^The job( running on runner .+)? has exceeded the maximum execution time([ .:]|$)") then "timeout"
        elif . == "The job was not acquired by Runner of type hosted even after multiple attempts" then "unassigned"
        else empty end
    ')" || exit 1
    if grep -Fxq timeout <<<"$reasons"; then
      printf '%s\n' "$job_name"
    elif [[ $job_name == backends-macos-retry ]] && grep -Fxq unassigned <<<"$reasons" &&
      jq -e '[.jobs[] | select(.name=="backends-macos-abandoned") | .conclusion] == ["success"]' <<<"$jobs" >/dev/null; then
      proof="$(bash "$(dirname "$0")/ci-runner-abandoned.sh" "$job_name" /dev/stdin <<<"$jobs")" || exit 1
      if [[ $proof == abandoned=true ]]; then
        printf '%s (no hosted runner acquired)\n' "$job_name"
      fi
    fi
  done
)"

names="$(printf '%s\n%s\n' "$failed_names" "$cancelled_names")"
failed="$(printf '%s\n' "$names" | sed '/^$/d' | sort -u | awk 'NR > 1 { printf ", " } { printf "%s", $0 } END { printf "\n" }')"
if [ -z "$failed" ]; then
  failed="(see the run; the check aggregator failed)"
fi

body="${run_name} failed at \`${sha}\`.

- Run: ${run_url}
- Failed lanes: ${failed}

${advice}

${signature}"

comment="${later_name} failed at \`${sha}\`.

- Run: ${run_url}
- Failed lanes: ${failed}

Treat this as a real break. Do not dismiss it without a cause."

# The newest tracked issue takes the comment.
existing="$(tracked_issues)"
existing="${existing%%$'\n'*}"

if [ -n "$existing" ]; then
  gh issue comment "$existing" --repo "$repo" --body "$comment"
  echo "commented on #${existing}"
else
  gh issue create --repo "$repo" --title "${title_prefix} at ${short}" --body "$body" --label "area:ci" --label "bug"
fi
