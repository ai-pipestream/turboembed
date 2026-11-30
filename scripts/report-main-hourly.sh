#!/usr/bin/env bash
# On a failed hourly CI run on main, open or comment on a tracked issue.
# Failures are treated as real breaks, never as flakes.
set -euo pipefail

repo="${GITHUB_REPOSITORY:?}"
sha="${GITHUB_SHA:?}"
run_id="${GITHUB_RUN_ID:?}"
server="${GITHUB_SERVER_URL:-https://github.com}"
run_url="${server}/${repo}/actions/runs/${run_id}"
short="${sha:0:12}"
title_prefix="main hourly CI failed"

failed="$(gh api "repos/${repo}/actions/runs/${run_id}/jobs?per_page=100" \
  --jq '[.jobs[] | select((.conclusion=="failure" or .conclusion=="timed_out") and .name != "check" and .name != "report-main-hourly") | .name] | unique | join(", ")')"
if [ -z "$failed" ]; then
  failed="(see the run; the check aggregator failed)"
fi

body="The hourly CI run on main failed at \`${sha}\`.

- Run: ${run_url}
- Failed lanes: ${failed}

Treat this as a real break and continue the investigation from this evidence. Do not dismiss it without a cause.

This issue is opened or updated by the \`report-main-hourly\` job in \`.github/workflows/ci.yml\`."

comment="A later hourly run failed at \`${sha}\`.

- Run: ${run_url}
- Failed lanes: ${failed}

Treat this as a real break. Do not dismiss it without a cause."

existing="$(gh issue list --repo "$repo" --state open --search "${title_prefix} in:title" --json number,title --jq '.[0].number // empty')"

if [ -n "$existing" ]; then
  gh issue comment "$existing" --repo "$repo" --body "$comment"
  echo "commented on #${existing}"
else
  gh issue create --repo "$repo" --title "${title_prefix} at ${short}" --body "$body" --label "area:ci" --label "bug"
fi
