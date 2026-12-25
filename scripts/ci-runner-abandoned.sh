#!/usr/bin/env bash
# Says whether the latest execution of a job was cancelled before any runner
# took it, as a line for $GITHUB_OUTPUT: `abandoned=true|false`.
#
# A hosted macOS job can wait for a runner that never comes and be
# cancelled 15 to 50 minutes later with no runner and no step (#2399,
# #3104). Nothing was built or checked then, so the lane is run again. A
# job that got a runner and was cancelled, failed or timed out after that
# is not abandoned: its result stands.
#
#   scripts/ci-runner-abandoned.sh <job> [<jobs.json>]
#
# Without <jobs.json>, jobs are read, newest attempt first, from the GitHub API
# (GITHUB_REPOSITORY, GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT, and GH_TOKEN with
# actions: read). The file is that listing, `{"jobs": [...]}`, for tests.
# A job that is not listed exactly once is not abandoned.
set -euo pipefail
job=${1:?expected a job name}
if [[ $# -ge 2 ]]; then
  listing=$(cat "$2")
else
  # A selective rerun can keep a dependency from an earlier attempt.
  for ((attempt = GITHUB_RUN_ATTEMPT; attempt >= 1; attempt--)); do
    path="repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/attempts/$attempt/jobs"
    listing=$(gh api --paginate "$path" --jq '.jobs[]' |
      jq -s --arg job "$job" '{jobs: map(select(.name == $job))}')
    # Stop even on duplicates: an ambiguous current match must fail closed.
    if jq -e '.jobs | length > 0' <<< "$listing" >/dev/null; then
      break
    fi
  done
fi
abandoned=$(jq -r --arg job "$job" '
  [.jobs[] | select(.name == $job)]
  | if length != 1 then false
    else .[0] | .status == "completed" and .conclusion == "cancelled"
      and (.runner_name // "") == "" and (.runner_id // 0) == 0 and ((.steps // []) | length) == 0
    end
' <<< "$listing")
echo "abandoned=$abandoned"
