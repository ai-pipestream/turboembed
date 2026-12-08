#!/usr/bin/env bash
# Write the lanes a queue run can reuse and the source run IDs to GITHUB_OUTPUT.
set -euo pipefail
event=${1:?expected an event name}
config=${CI_SHORTCUTS_CONFIG:-$(dirname "$0")/../.github/ci-shortcuts.json}
repo=${GITHUB_REPOSITORY:?}
out=${GITHUB_OUTPUT:?}

reused='[]' reused_from=''

passed_in() {
  local run=$1 head=$2 candidate_tree jobs
  candidate_tree=$(gh api "repos/$repo/git/commits/$head" --jq '.tree.sha') || return 1
  [[ $candidate_tree == "$tree" ]] || return 1
  jobs=$(gh api --paginate "repos/$repo/actions/runs/$run/jobs" --jq '.jobs[]' | jq -s .) || return 1
  jq -c --arg head "$head" --slurpfile config "$config" '
    [.[] | select(.head_sha == $head and .conclusion == "success") | .name] as $passed
    | $config[0].reusable | map(select(. as $lane | $passed | index($lane) != null))' <<< "$jobs"
}

if [[ $event == merge_group ]]; then
  tree=$(git rev-parse 'HEAD^{tree}')
  # Queue jobs check out the merge group commit recorded by GitHub. The
  # pull request jobs API reports the contributor head, while checkout
  # uses the pull request merge ref.
  if runs=$(gh api "repos/$repo/actions/workflows/ci.yml/runs?event=merge_group&per_page=30" \
    --jq '.workflow_runs[] | select(.event == "merge_group") | [.id, .head_sha] | @tsv'); then
    while IFS=$'\t' read -r run head; do
      [[ $run =~ ^[0-9]+$ && $run != "${GITHUB_RUN_ID:?}" && $head =~ ^[0-9a-f]{40}$ ]] || continue
      if lanes=$(passed_in "$run" "$head") && [[ $lanes != '[]' ]]; then
        reused=$(jq -c --argjson more "$lanes" '. + $more | unique' <<< "$reused")
        reused_from="${reused_from:+$reused_from }$run"
      fi
    done <<< "$runs"
  fi
fi

{
  echo "reused=$reused"
  echo "reused_from=$reused_from"
} | tee -a "$out"
