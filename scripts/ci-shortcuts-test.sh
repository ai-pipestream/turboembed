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
commit() { # <sha> <parent>...
  local sha=$1; shift
  fix "repos/example/repo/git/commits/$sha" "$(printf '%s\n' "$@" | jq -Rsc '{parents: (split("\n")[:-1] | map({sha: .}))}')"
}
run_jobs() { # <run> <tested tree> <job:conclusion>...
  local run=$1 tested=$2; shift 2
  local jobs
  jobs=$(printf '%s\n' "shortcuts:success" "$@" | jq -Rsc --argjson run "$run" '
    split("\n")[:-1] | to_entries | map({id: ($run * 10 + .key), name: (.value | split(":")[0]), conclusion: (.value | split(":")[1])})
    | {jobs: .}')
  fix "repos/example/repo/actions/runs/$run/jobs" "$jobs"
  fix "repos/example/repo/check-runs/$((run * 10))/annotations" \
    "[{\"title\": \"ci-tested-tree\", \"message\": \"$tested\"}, {\"title\": \"other\", \"message\": \"x\"}]"
}
runs() { # <query path> <run>...
  local path=$1; shift
  fix "$path" "$(jq -nc '{workflow_runs: ($ARGS.positional | map({id: tonumber}))}' --args "$@")"
}
pr_runs="repos/example/repo/actions/workflows/ci.yml/runs?head_sha=head1&event=pull_request&per_page=20"
queue_runs="repos/example/repo/actions/workflows/ci.yml/runs?event=merge_group&per_page=30"

cases=0
expect() { # <name> <event> <expected outputs>
  local got
  : > "$scratch/out"
  got=$(cd "$scratch/repo" && GITHUB_OUTPUT="$scratch/out" "$shortcuts" "$2" 2>&1) || { echo "$1: exited non-zero: $got" >&2; exit 1; }
  if [[ $(cat "$scratch/out") != "$3" ]]; then
    printf '%s: expected\n%s\ngot\n%s\n' "$1" "$3" "$(cat "$scratch/out")" >&2
    exit 1
  fi
  if [[ $got != "::notice title=ci-tested-tree::$tree"* ]]; then
    echo "$1: no tested-tree notice: $got" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
none=$'reused=[]\nreused_from='
scenario() { FIXTURES="$scratch/$1"; mkdir -p "$FIXTURES"; export FIXTURES; }

# Merge groups: base0 <- g1 (merges head1) for one pull request.
export GROUP_BASE=base0 GROUP_HEAD=g1
scenario mq-reuse; commit g1 base0 head1
runs "$pr_runs" 100 101
run_jobs 100 "$tree" lint:success windows-lint:success gate-tests:failure proto:success test:success
run_jobs 101 "$other" backends-linux:success gate-tests:success
runs "$queue_runs" 200 201 202
run_jobs 200 "$tree" gate-tests:success
run_jobs 201 "$tree" backends-linux:success lint:success
run_jobs 202 "$other" gate-tests:success
expect "lanes passed on the same tree" merge_group $'reused=["backends-linux","lint"]\nreused_from=100 201'
scenario mq-no-notice; commit g1 base0 head1
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
rm "$FIXTURES/repos_example_repo_check-runs_1000_annotations"
runs "$queue_runs"
expect "a run with no tested-tree notice" merge_group "$none"
scenario mq-two-notices; commit g1 base0 head1
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
fix "repos/example/repo/check-runs/1000/annotations" \
  "[{\"title\": \"ci-tested-tree\", \"message\": \"$tree\"}, {\"title\": \"ci-tested-tree\", \"message\": \"$other\"}]"
runs "$queue_runs"
expect "a run with two tested trees" merge_group "$none"
scenario mq-two-shortcut-jobs; commit g1 base0 head1
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success shortcuts:success
runs "$queue_runs"
expect "a run with two shortcuts jobs" merge_group "$none"
scenario mq-lists-down; commit g1 base0 head1
expect "run listings fail" merge_group "$none"
scenario mq-jobs-down; commit g1 base0 head1
runs "$pr_runs" 100; runs "$queue_runs" 201
run_jobs 201 "$tree" lint:success
rm "$FIXTURES/repos_example_repo_actions_runs_201_jobs"
expect "a job listing fails" merge_group "$none"
# Two pull requests: base0 <- g0 (head0) <- g1 (head1). The pull request
# runs looked at are the newest head's.
scenario mq-two; commit g1 g0 head1; commit g0 base0 head0
runs "$pr_runs" 100; run_jobs 100 "$tree" gate-tests:success
runs "$queue_runs"
expect "two pull requests in the group" merge_group $'reused=["gate-tests"]\nreused_from=100'
scenario mq-not-a-merge; commit g1 g0 head1; commit g0 base0
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
runs "$queue_runs"
expect "a group commit that is not a merge" merge_group "$none"

# A pull request or the hourly run reuses nothing.
for event in pull_request schedule; do
  scenario "$event"; commit g1 base0 head1
  runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
  runs "$queue_runs" 201; run_jobs 201 "$tree" lint:success
  expect "$event run" "$event" "$none"
done
echo "$cases shortcut cases passed"
