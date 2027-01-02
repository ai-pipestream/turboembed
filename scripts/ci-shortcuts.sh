#!/usr/bin/env bash
# Which lanes a merge queue run may skip because a run of this workflow
# on the same tree already passed them (docs/ci-shortcuts.md), decided
# once at the start of the run and written as lines for $GITHUB_OUTPUT.
# .github/ci-shortcuts.json names the lanes that may be reused.
#
#   reused=<JSON array>   the lanes to skip
#   reused_from=<ids>     the runs their results came from
#
# What an earlier run tested is read from GitHub's own records, never
# from anything the run wrote: a queue run tests its head commit, whose
# tree the git API gives. A pull request run tests GitHub's merge of the
# head into the base the pull request had when the run started; that is
# the head itself when the head holds that base. So a pull request run
# counts when the head's tree is this run's tree, the head holds this
# group's base (and so every earlier main), and the pull request has been
# on this base branch since before the run started.
#
# A signed record of a run on one of the project's machines counts the
# same way for the newest head (scripts/machine-records.sh).
#
#   scripts/ci-shortcuts.sh <event>
#
# Environment: GITHUB_REPOSITORY, GITHUB_RUN_ID, GITHUB_OUTPUT, GH_TOKEN;
# GROUP_BASE, GROUP_HEAD and BASE_REF on a merge group; MACHINE_SIGNERS
# for machine records. Whatever the API
# cannot answer gives no shortcut: every lookup fails closed, and the
# lanes run.
set -euo pipefail
event=${1:?expected an event name}
config=${CI_SHORTCUTS_CONFIG:-$(dirname "$0")/../.github/ci-shortcuts.json}
repo=${GITHUB_REPOSITORY:?}
out=${GITHUB_OUTPUT:?}
tree=$(git rev-parse 'HEAD^{tree}')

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

tree_of() {
  gh api "repos/$repo/git/commits/$1" --jq .tree.sha
}

# The one open pull request on the base branch whose head is $1.
pull_of() {
  local numbers
  numbers=$(gh api "repos/$repo/commits/$1/pulls" --jq \
    ".[] | select(.head.sha == \"$1\" and .state == \"open\" and .base.ref == \"$base_ref\") | .number") || return 1
  [[ -n $numbers && $numbers != *$'\n'* ]] || return 1
  echo "$numbers"
}

# The pull request runs of head $1 that tested exactly its tree, as
# described at the top.
pull_runs() {
  local head=$1 status pr since
  status=$(gh api "repos/$repo/compare/$GROUP_BASE...$head" --jq .status) || return 1
  [[ $status == ahead || $status == identical ]] || return 1
  pr=$(pull_of "$head") || return 1
  since=$(gh api --paginate "repos/$repo/issues/$pr/events" --jq '.[] | select(.event == "base_ref_changed") | .created_at' |
    sort | tail -n 1) || return 1
  gh api "repos/$repo/actions/workflows/ci.yml/runs?head_sha=$head&event=pull_request&per_page=20" --jq \
    ".workflow_runs[] | select(.head_sha == \"$head\" and .event == \"pull_request\" and .created_at > \"$since\") | \"\\(.id) $head\""
}

# The queue runs whose head commit has this tree.
queue_runs() {
  local listing id head
  listing=$(gh api "repos/$repo/actions/workflows/ci.yml/runs?event=merge_group&per_page=30" --jq \
    '.workflow_runs[] | select(.event == "merge_group") | "\(.id) \(.head_sha)"') || return 1
  while read -r id head; do
    if [[ -n $id && $(tree_of "$head" 2> /dev/null) == "$tree" ]]; then echo "$id $head"; fi
  done <<< "$listing"
}

# The reusable lanes run $1 passed in jobs on commit $2. Equal trees mean the same workflow
# file and scripts, and the reusable lanes' steps do not depend on the
# event or the base (bench/tests/tree/ci_shortcuts.rs), so their result
# stands for this run.
passed_in() {
  local jobs
  jobs=$(gh api --paginate "repos/$repo/actions/runs/$1/jobs" --jq '.jobs[]' | jq -s .) || return 1
  jq -c --arg head "$2" --slurpfile config "$config" '
    [.[] | select(.head_sha == $head and .conclusion == "success") | .name] as $passed
    | $config[0].reusable | map(select(. as $lane | $passed | index($lane) != null))' <<< "$jobs"
}

if [[ $event == merge_group ]] && read_group; then
  base_ref=${BASE_REF#refs/heads/}
  runs=$( {
    if [[ $(tree_of "${group_heads[0]}" 2> /dev/null) == "$tree" ]]; then pull_runs "${group_heads[0]}" || true; fi
    queue_runs || true
  } || true)
  while read -r run head; do
    [[ $run =~ ^[0-9]+$ && $run != "${GITHUB_RUN_ID:?}" && $head =~ ^[0-9a-f]{40}$ ]] || continue
    if lanes=$(passed_in "$run" "$head") && [[ $lanes != '[]' ]]; then
      reused=$(jq -c --argjson more "$lanes" '. + $more | unique' <<< "$reused")
      reused_from="${reused_from:+$reused_from }$run"
    fi
  done <<< "$runs"
  if [[ $(tree_of "${group_heads[0]}" 2> /dev/null) == "$tree" ]] &&
    machine=$("$(dirname "$0")/machine-records.sh" "${group_heads[0]}" "$tree"); then
    lanes=$(sed -n 's/^lanes=//p' <<< "$machine")
    from=$(sed -n 's/^from=//p' <<< "$machine")
    if [[ -n $lanes && $lanes != '[]' ]] && jq -e 'type == "array" and all(.[]; type == "string")' <<< "$lanes" > /dev/null; then
      reused=$(jq -c --argjson more "$lanes" '. + $more | unique' <<< "$reused")
      reused_from="${reused_from:+$reused_from }$(sed -E 's/([0-9]+)/machine-record-\1/g' <<< "$from")"
    fi
  fi
fi

{
  echo "reused=$reused"
  echo "reused_from=$reused_from"
} | tee -a "$out"
