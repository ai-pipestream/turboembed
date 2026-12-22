#!/usr/bin/env bash
# Report the result of a release dry run on main: the daily run of
# .github/workflows/release.yml, or one started by hand. RESULTS is the
# report job's `needs` as JSON, one entry for each lane that the dry run
# builds and checks and that a tag's publish step waits on.
#
# A lane that did not pass fails the dry run, whatever its result: open
# or comment on a tracked issue that names each such lane. Failures are
# treated as real breaks, never as flakes. When every lane passed, close
# every open tracked issue with that run as evidence.
set -euo pipefail
# A failed gh call inside a lookup ends the report: no issue is filed,
# commented on or closed on a guess.
shopt -s inherit_errexit

results="${1:?expected the needs JSON}"

repo="${GITHUB_REPOSITORY:?}"
sha="${GITHUB_SHA:?}"
run_id="${GITHUB_RUN_ID:?}"
server="${GITHUB_SERVER_URL:-https://github.com}"
run_url="${server}/${repo}/actions/runs/${run_id}"
short="${sha:0:12}"
title_prefix="main release dry run failed"

# A title can be copied by a contributor or another workflow. Require
# both the Actions identity and this reporter's signature.
signature='This issue is opened or updated by the `report-release-dry-run` job in `.github/workflows/release.yml`.'
tracked_issues() {
  gh issue list --repo "$repo" --state open --search "${title_prefix} in:title" \
    --json number,title,author,body --jq "
      .[] | select(.author.login == \"app/github-actions\")
          | select(.title | startswith(\"${title_prefix} at \"))
          | select(.body | contains(\"${signature}\"))
          | .number"
}

# Each lane that did not pass, as `name` (result), in name order. A
# lane that is missing its result, or no lane at all, is a broken
# workflow, not a green run.
if ! failed="$(jq -er '
    if type == "object" and length > 0 and all(.[]; type == "object" and (.result | type == "string"))
    then to_entries | map(select(.value.result != "success")) | sort_by(.key)
         | map("`\(.key)` (\(.value.result))") | join(", ")
    else error("no lane results") end' <<<"$results")"; then
  echo "report-release-dry-run: expected the needs JSON with a result for each lane" >&2
  exit 1
fi

if [ -z "$failed" ]; then
  closing="The release dry run on main passed at \`${sha}\`, with every lane green.

- Run: ${run_url}

Closed by the \`report-release-dry-run\` job in \`.github/workflows/release.yml\`. A later failure opens a new issue."
  open_issues="$(tracked_issues)"
  for number in $open_issues; do
    gh issue close "$number" --repo "$repo" --comment "$closing"
    echo "closed #${number}"
  done
  if [ -z "$open_issues" ]; then
    echo "no open release dry run issue"
  fi
  exit 0
fi

body="The release dry run on main failed at \`${sha}\`.

- Run: ${run_url}
- Lanes that did not pass: ${failed}

A tag's publish step waits on each of these lanes. Treat this as a real break and continue the investigation from this evidence. Do not dismiss it without a cause.

${signature}"

comment="A later release dry run failed at \`${sha}\`.

- Run: ${run_url}
- Lanes that did not pass: ${failed}

Treat this as a real break. Do not dismiss it without a cause."

# The newest tracked issue takes the comment.
existing="$(tracked_issues)"
existing="${existing%%$'\n'*}"

if [ -n "$existing" ]; then
  gh issue comment "$existing" --repo "$repo" --body "$comment"
  echo "commented on #${existing}"
else
  gh issue create --repo "$repo" --title "${title_prefix} at ${short}" --body "$body" --label "area:ci" --label "type:bug"
fi
