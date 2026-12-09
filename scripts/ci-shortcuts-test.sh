#!/usr/bin/env bash
# scripts/ci-shortcuts.sh against API answers kept as files. The fake gh
# serves each API path from a file named by the path, with / and ? and &
# as _, applies --jq as gh does, and fails for a path with no file, as an
# API error would.
set -euo pipefail
shortcuts="$(cd "$(dirname "$0")" && pwd)/ci-shortcuts.sh"
config="$(cd "$(dirname "$0")/.." && pwd)/.github/ci-shortcuts.json"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/bin"
cat > "$scratch/bin/gh" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == api ]] || exit 40
shift
path='' filter=.
while (( $# )); do
  case "$1" in
    --paginate) ;;
    --jq) filter=$2; shift ;;
    *) path=$1 ;;
  esac
  shift
done
file="$FIXTURES/$(tr '/?&=' '____' <<< "$path")"
[[ -f $file ]] || exit 44
jq -r "$filter" "$file"
MOCK
chmod +x "$scratch/bin/gh"
export PATH="$scratch/bin:$PATH" GITHUB_REPOSITORY=example/repo GITHUB_RUN_ID=200 CI_SHORTCUTS_CONFIG="$config"
# The tree the run tests: a commit in a scratch repository.
git init -q "$scratch/repo"
git -C "$scratch/repo" -c user.name=t -c user.email=t@example.com commit -q --allow-empty -m tested
tree=$(git -C "$scratch/repo" rev-parse 'HEAD^{tree}')
other=4b825dc642cb6eb9a060e54bf8d69288fbc4904a

fix() { # <path> <JSON>
  printf '%s\n' "$2" > "$FIXTURES/$(tr '/?&=' '____' <<< "$1")"
}
commit() { # <sha> <tree> <parent>...
  local sha=$1 t=$2; shift 2
  fix "repos/example/repo/git/commits/$sha" "$(jq -nc --arg t "$t" '{tree: {sha: $t}, parents: ($ARGS.positional | map({sha: .}))}' --args "$@")"
}
pull() { # <head> <number> [<state> [<base>]]
  fix "repos/example/repo/commits/$1/pulls" \
    "[{\"number\": $2, \"state\": \"${3:-open}\", \"base\": {\"ref\": \"${4:-main}\"}, \"head\": {\"sha\": \"$1\"}}]"
}
holds() { # <head> <compare status>
  fix "repos/example/repo/compare/7777777777777777777777777777777777777777...$1" "{\"status\": \"$2\"}"
}
retargeted() { # <pr> <time>...
  fix "repos/example/repo/issues/$1/events" "$(jq -nc '[{event: "labeled", created_at: "2026-12-09T00:00:00Z"}]
    + ($ARGS.positional | map({event: "base_ref_changed", created_at: .}))' --args "${@:2}")"
}
run_jobs() { # <run> <commit> <job:conclusion>...
  local run=$1 sha=$2; shift 2
  fix "repos/example/repo/actions/runs/$run/jobs" "$(jq -nc --argjson run "$run" --arg sha "$sha" '
    {jobs: ($ARGS.positional | to_entries | map({id: ($run * 10 + .key), head_sha: $sha,
      name: (.value | split(":")[0]), conclusion: (.value | split(":")[1])}))}' \
    --args "$@")"
}
pr_runs() { # <run:created_at>... of 1111111111111111111111111111111111111111
  fix "repos/example/repo/actions/workflows/ci.yml/runs?head_sha=1111111111111111111111111111111111111111&event=pull_request&per_page=20" "$(jq -nc '
    {workflow_runs: ($ARGS.positional | map(split("@") | {id: (.[0] | tonumber), created_at: .[1], head_sha: "1111111111111111111111111111111111111111", event: "pull_request"}))}' --args "$@")"
}
queue_runs() { # <run:head>...
  fix "repos/example/repo/actions/workflows/ci.yml/runs?event=merge_group&per_page=30" "$(jq -nc '
    {workflow_runs: ($ARGS.positional | map(split("@") | {id: (.[0] | tonumber), head_sha: .[1], event: "merge_group"}))}' --args "$@")"
}

cases=0
expect() { # <name> <event> <expected outputs>
  local got
  : > "$scratch/out"
  got=$(cd "$scratch/repo" && GITHUB_OUTPUT="$scratch/out" "$shortcuts" "$2" 2>&1) || { echo "$1: exited non-zero: $got" >&2; exit 1; }
  if [[ $(cat "$scratch/out") != "$3" ]]; then
    printf '%s: expected\n%s\ngot\n%s\n' "$1" "$3" "$(cat "$scratch/out")" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
none=$'reused=[]\nreused_from='
scenario() { FIXTURES="$scratch/$1"; mkdir -p "$FIXTURES"; export FIXTURES; }
# One pull request, 7777777777777777777777777777777777777777 <- 3333333333333333333333333333333333333333 (merges 1111111111111111111111111111111111111111), 1111111111111111111111111111111111111111 holding 7777777777777777777777777777777777777777 and
# carrying the group's tree, on main all along.
group() {
  commit 3333333333333333333333333333333333333333 "$tree" 7777777777777777777777777777777777777777 1111111111111111111111111111111111111111; commit 1111111111111111111111111111111111111111 "$tree" x; holds 1111111111111111111111111111111111111111 ahead; pull 1111111111111111111111111111111111111111 12; retargeted 12
  pr_runs 100@2026-12-08T20:00:00Z; run_jobs 100 1111111111111111111111111111111111111111 lint:success gate-tests:failure proto:success windows-lint:success
  queue_runs
}
export GROUP_BASE=7777777777777777777777777777777777777777 GROUP_HEAD=3333333333333333333333333333333333333333 BASE_REF=refs/heads/main

scenario pr-run; group
expect "the pull request run on the same tree" merge_group $'reused=["lint"]\nreused_from=100'
scenario queue-run; group; pr_runs
queue_runs 200@3333333333333333333333333333333333333333 201@5555555555555555555555555555555555555555 202@6666666666666666666666666666666666666666; commit 5555555555555555555555555555555555555555 "$tree" 7777777777777777777777777777777777777777 1111111111111111111111111111111111111111; commit 6666666666666666666666666666666666666666 "$other" 7777777777777777777777777777777777777777 1111111111111111111111111111111111111111
run_jobs 200 3333333333333333333333333333333333333333 lint:success; run_jobs 201 5555555555555555555555555555555555555555 backends-linux:success gate-tests:success; run_jobs 202 6666666666666666666666666666666666666666 lint:success
expect "an earlier queue run on the same tree" merge_group $'reused=["backends-linux","gate-tests"]\nreused_from=201'
scenario both; group; queue_runs 201@5555555555555555555555555555555555555555; commit 5555555555555555555555555555555555555555 "$tree" 7777777777777777777777777777777777777777 1111111111111111111111111111111111111111; run_jobs 201 5555555555555555555555555555555555555555 gate-tests:success
expect "both kinds" merge_group $'reused=["gate-tests","lint"]\nreused_from=100 201'
# The head's tree is not the group's: main moved, or another pull request
# shares the group.
scenario other-tree; group; commit 1111111111111111111111111111111111111111 "$other" x
expect "a head with another tree" merge_group "$none"
for status in behind diverged; do
  scenario "base-$status"; group; holds 1111111111111111111111111111111111111111 "$status"
  expect "a head that does not hold the group's base ($status)" merge_group "$none"
done
scenario retargeted-after; group; retargeted 12 2026-12-07T00:00:00Z 2026-12-08T20:30:00Z
expect "a pull request retargeted after its run" merge_group "$none"
scenario retargeted-before; group; retargeted 12 2026-12-08T19:00:00Z
expect "a pull request retargeted before its run" merge_group $'reused=["lint"]\nreused_from=100'
scenario other-base; group; pull 1111111111111111111111111111111111111111 12 open release
expect "a pull request on another base" merge_group "$none"
scenario closed; group; pull 1111111111111111111111111111111111111111 12 closed
expect "a closed pull request" merge_group "$none"
scenario two-prs; group
fix "repos/example/repo/commits/1111111111111111111111111111111111111111/pulls" '[{"number": 12, "state": "open", "base": {"ref": "main"}, "head": {"sha": "1111111111111111111111111111111111111111"}},
  {"number": 13, "state": "open", "base": {"ref": "main"}, "head": {"sha": "1111111111111111111111111111111111111111"}}]'
expect "two open pull requests on one head" merge_group "$none"
scenario events-down; group; rm "$FIXTURES/repos_example_repo_issues_12_events"
expect "the events API fails" merge_group "$none"
scenario compare-down; group; rm "$FIXTURES/repos_example_repo_compare_7777777777777777777777777777777777777777...1111111111111111111111111111111111111111"
expect "the compare API fails" merge_group "$none"
scenario job-other-commit; group; run_jobs 100 6666666666666666666666666666666666666666 lint:success
expect "a passed job on another commit" merge_group "$none"
scenario jobs-down; group; rm "$FIXTURES/repos_example_repo_actions_runs_100_jobs"
expect "a job listing fails" merge_group "$none"
scenario queue-tree-down; group; pr_runs; queue_runs 201@5555555555555555555555555555555555555555; run_jobs 201 5555555555555555555555555555555555555555 lint:success
expect "a queue run whose commit the API cannot read" merge_group "$none"
# The listing of queue runs fails: nothing is reused from a queue run, and
# the run still gets its outputs. An earlier form of this test held the
# case and a merge of two fixes dropped it.
queue_list="repos_example_repo_actions_workflows_ci.yml_runs_event_merge_group_per_page_30"
scenario queue-list-down; group; pr_runs; rm "$FIXTURES/$queue_list"
expect "the queue run listing fails" merge_group "$none"
scenario queue-list-down-pr-run; group; rm "$FIXTURES/$queue_list"
expect "the queue run listing fails beside a pull request run" merge_group $'reused=["lint"]\nreused_from=100'
# A run of another event in the listing of queue runs is no queue run,
# whatever its tree.
scenario queue-list-other-event; group; pr_runs; commit 5555555555555555555555555555555555555555 "$tree" 7777777777777777777777777777777777777777 1111111111111111111111111111111111111111; run_jobs 203 5555555555555555555555555555555555555555 lint:success
printf '%s\n' '{"workflow_runs": [{"id": 203, "head_sha": "5555555555555555555555555555555555555555", "event": "pull_request"}]}' > "$FIXTURES/$queue_list"
expect "a run of another event among the queue runs" merge_group "$none"
scenario not-a-merge; group; commit 3333333333333333333333333333333333333333 "$tree" 7777777777777777777777777777777777777777
expect "a group commit that is not a merge" merge_group "$none"
# Two pull requests: 7777777777777777777777777777777777777777 <- 4444444444444444444444444444444444444444 (2222222222222222222222222222222222222222) <- 3333333333333333333333333333333333333333 (1111111111111111111111111111111111111111). The newest head
# can carry the group's tree only when it holds 2222222222222222222222222222222222222222 as well.
scenario two; group; commit 3333333333333333333333333333333333333333 "$tree" 4444444444444444444444444444444444444444 1111111111111111111111111111111111111111; commit 4444444444444444444444444444444444444444 "$other" 7777777777777777777777777777777777777777 2222222222222222222222222222222222222222
expect "two pull requests in the group" merge_group $'reused=["lint"]\nreused_from=100'

# A pull request, the hourly run or a run started by hand reuses nothing.
for event in pull_request schedule workflow_dispatch; do
  scenario "$event"; group; queue_runs 201@5555555555555555555555555555555555555555; commit 5555555555555555555555555555555555555555 "$tree" 7777777777777777777777777777777777777777 1111111111111111111111111111111111111111; run_jobs 201 5555555555555555555555555555555555555555 lint:success
  expect "$event run" "$event" "$none"
done
echo "$cases shortcut cases passed"
