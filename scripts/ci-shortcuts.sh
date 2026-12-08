#!/usr/bin/env bash
# Which lanes a merge queue run may skip because a run of this workflow
# on the same tree already passed them (docs/ci-shortcuts.md), decided
# once at the start of the run and written as lines for $GITHUB_OUTPUT.
# .github/ci-shortcuts.json names the lanes that may be reused.
#
#   reused=<JSON array>   the lanes to skip
#   reused_from=<ids>     the runs their results came from
#
# Every run also writes a `ci-tested-tree` notice with the tree it tests.
# A pull request run checks out GitHub's merge of the pull request into
# its base, so that notice is the only record of what the run tested.
#
#   scripts/ci-shortcuts.sh <event>
#
# Environment: GITHUB_REPOSITORY, GITHUB_RUN_ID, GITHUB_OUTPUT, GH_TOKEN;
# GROUP_BASE and GROUP_HEAD on a merge group.
# Whatever the API cannot answer gives no shortcut: every lookup fails
# closed, and the lanes run.
set -euo pipefail
event=${1:?expected an event name}
config=${CI_SHORTCUTS_CONFIG:-$(dirname "$0")/../.github/ci-shortcuts.json}
repo=${GITHUB_REPOSITORY:?}
out=${GITHUB_OUTPUT:?}
tree=$(git rev-parse 'HEAD^{tree}')
echo "::notice title=ci-tested-tree::$tree"

reused='[]' reused_from=''

# The pull request heads merged into the group, newest first. The queue
# builds a group as one merge per pull request on top of its base; any
# other shape gives no heads.
group_heads=()
read_group() {
  local commit=$GROUP_HEAD parents
  while [[ $commit != "$GROUP_BASE" ]]; do
    if (( ${#group_heads[@]} >= 16 )); then return 1; fi
    parents=$(gh api "repos/$repo/git/commits/$commit" --jq '[.parents[].sha] | join(" ")') || return 1
    read -r -a parents <<< "$parents"
    if (( ${#parents[@]} != 2 )); then return 1; fi
    group_heads+=("${parents[1]}")
    commit=${parents[0]}
  done
  (( ${#group_heads[@]} > 0 ))
}

# The reusable lanes run $1 passed, when its own notice says it tested
# this tree. Equal trees mean the same workflow file and scripts, and the
# reusable lanes' steps do not depend on the event or the base
# (bench/tests/tree/ci_shortcuts.rs), so their result stands for this run.
passed_in() {
  local jobs check notice
  jobs=$(gh api --paginate "repos/$repo/actions/runs/$1/jobs" --jq '.jobs[]' | jq -s .) || return 1
  check=$(jq -er '[.[] | select(.name == "shortcuts")] | if length == 1 then .[0].id else empty end' <<< "$jobs") || return 1
  notice=$(gh api "repos/$repo/check-runs/$check/annotations" --jq \
    '[.[] | select(.title == "ci-tested-tree") | .message] | unique | if length == 1 then .[0] else "" end') || return 1
  [[ $notice == "$tree" ]] || return 1
  jq -c --slurpfile config "$config" '
    [.[] | select(.conclusion == "success") | .name] as $passed
    | $config[0].reusable | map(select(. as $lane | $passed | index($lane) != null))' <<< "$jobs"
}

if [[ $event == merge_group ]] && read_group; then
  # Runs that may have tested this tree: the pull request runs of the
  # newest head (its tree is the group's when it already holds the base)
  # and earlier queue runs, as when a group is queued again.
  runs=$( {
    gh api "repos/$repo/actions/workflows/ci.yml/runs?head_sha=${group_heads[0]}&event=pull_request&per_page=20" --jq '.workflow_runs[].id' || true
    gh api "repos/$repo/actions/workflows/ci.yml/runs?event=merge_group&per_page=30" --jq '.workflow_runs[].id' || true
  } | grep -vx "${GITHUB_RUN_ID:?}" || true)
  for run in $runs; do
    if lanes=$(passed_in "$run") && [[ $lanes != '[]' ]]; then
      reused=$(jq -c --argjson more "$lanes" '. + $more | unique' <<< "$reused")
      reused_from="${reused_from:+$reused_from }$run"
    fi
  done
fi

{
  echo "reused=$reused"
  echo "reused_from=$reused_from"
} | tee -a "$out"
