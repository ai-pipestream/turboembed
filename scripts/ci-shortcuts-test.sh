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
  fix "repos/example/repo/compare/base0...$1" "{\"status\": \"$2\"}"
}
retargeted() { # <pr> <time>...
  fix "repos/example/repo/issues/$1/events" "$(jq -nc '[{event: "labeled", created_at: "2026-12-09T00:00:00Z"}]
    + ($ARGS.positional | map({event: "base_ref_changed", created_at: .}))' --args "${@:2}")"
}
run_jobs() { # <run> <job:conclusion>...
  local run=$1; shift
  fix "repos/example/repo/actions/runs/$run/jobs" "$(jq -nc --argjson run "$run" '
    {jobs: ($ARGS.positional | to_entries | map({id: ($run * 10 + .key), name: (.value | split(":")[0]), conclusion: (.value | split(":")[1])}))}' \
    --args "$@")"
}
pr_runs() { # <run:created_at>... of head1
  fix "repos/example/repo/actions/workflows/ci.yml/runs?head_sha=head1&event=pull_request&per_page=20" "$(jq -nc '
    {workflow_runs: ($ARGS.positional | map(split("@") | {id: (.[0] | tonumber), created_at: .[1], head_sha: "head1", event: "pull_request"}))}' --args "$@")"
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
# One pull request, base0 <- g1 (merges head1), head1 holding base0 and
# carrying the group's tree, on main all along.
group() {
  commit g1 "$tree" base0 head1; commit head1 "$tree" x; holds head1 ahead; pull head1 12; retargeted 12
  pr_runs 100@2026-12-08T20:00:00Z; run_jobs 100 lint:success gate-tests:failure proto:success windows-lint:success
  queue_runs
}
export GROUP_BASE=base0 GROUP_HEAD=g1 BASE_REF=refs/heads/main

scenario pr-run; group
expect "the pull request run on the same tree" merge_group $'reused=["lint"]\nreused_from=100'
scenario queue-run; group; pr_runs
queue_runs 200@g1 201@g9 202@g8; commit g9 "$tree" base0 head1; commit g8 "$other" base0 head1
run_jobs 200 lint:success; run_jobs 201 backends-linux:success gate-tests:success; run_jobs 202 lint:success
expect "an earlier queue run on the same tree" merge_group $'reused=["backends-linux","gate-tests"]\nreused_from=201'
scenario both; group; queue_runs 201@g9; commit g9 "$tree" base0 head1; run_jobs 201 gate-tests:success
expect "both kinds" merge_group $'reused=["gate-tests","lint"]\nreused_from=100 201'
# The head's tree is not the group's: main moved, or another pull request
# shares the group.
scenario other-tree; group; commit head1 "$other" x
expect "a head with another tree" merge_group "$none"
for status in behind diverged; do
  scenario "base-$status"; group; holds head1 "$status"
  expect "a head that does not hold the group's base ($status)" merge_group "$none"
done
scenario retargeted-after; group; retargeted 12 2026-12-07T00:00:00Z 2026-12-08T20:30:00Z
expect "a pull request retargeted after its run" merge_group "$none"
scenario retargeted-before; group; retargeted 12 2026-12-08T19:00:00Z
expect "a pull request retargeted before its run" merge_group $'reused=["lint"]\nreused_from=100'
scenario other-base; group; pull head1 12 open release
expect "a pull request on another base" merge_group "$none"
scenario closed; group; pull head1 12 closed
expect "a closed pull request" merge_group "$none"
scenario two-prs; group
fix "repos/example/repo/commits/head1/pulls" '[{"number": 12, "state": "open", "base": {"ref": "main"}, "head": {"sha": "head1"}},
  {"number": 13, "state": "open", "base": {"ref": "main"}, "head": {"sha": "head1"}}]'
expect "two open pull requests on one head" merge_group "$none"
scenario events-down; group; rm "$FIXTURES/repos_example_repo_issues_12_events"
expect "the events API fails" merge_group "$none"
scenario compare-down; group; rm "$FIXTURES/repos_example_repo_compare_base0...head1"
expect "the compare API fails" merge_group "$none"
scenario jobs-down; group; rm "$FIXTURES/repos_example_repo_actions_runs_100_jobs"
expect "a job listing fails" merge_group "$none"
scenario queue-tree-down; group; pr_runs; queue_runs 201@g9; run_jobs 201 lint:success
expect "a queue run whose commit the API cannot read" merge_group "$none"
scenario not-a-merge; group; commit g1 "$tree" base0
expect "a group commit that is not a merge" merge_group "$none"
# Two pull requests: base0 <- g0 (head0) <- g1 (head1). The newest head
# can carry the group's tree only when it holds head0 as well.
scenario two; group; commit g1 "$tree" g0 head1; commit g0 "$other" base0 head0
expect "two pull requests in the group" merge_group $'reused=["lint"]\nreused_from=100'

# A pull request or the hourly run reuses nothing.
for event in pull_request schedule; do
  scenario "$event"; group; queue_runs 201@g9; commit g9 "$tree" base0 head1; run_jobs 201 lint:success
  expect "$event run" "$event" "$none"
done
echo "$cases shortcut cases passed"
