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
other=1111111111111111111111111111111111111111
same=2222222222222222222222222222222222222222

fix() { # <path> <JSON>
  printf '%s\n' "$2" > "$FIXTURES/$(tr '/?&=' '____' <<< "$1")"
}
run_jobs() { # <run> <head> <job:conclusion>...
  local run=$1 head=$2; shift 2
  local jobs
  jobs=$(printf '%s\n' "$@" | jq -Rsc --arg head "$head" --argjson run "$run" '
    split("\n")[:-1] | to_entries | map(
      .key as $index | .value | split(":")
      | {id: ($run * 10 + $index), name: .[0], conclusion: .[1], head_sha: $head})
    | {jobs: .}')
  fix "repos/example/repo/actions/runs/$run/jobs" "$jobs"
}

queue_runs="repos/example/repo/actions/workflows/ci.yml/runs?event=merge_group&per_page=30"
runs() { # <id:head:event>...
  fix "$queue_runs" "$(jq -nc '{
    workflow_runs: ($ARGS.positional | map(split(":") | {id: (.[0] | tonumber), head_sha: .[1], event: .[2]}))
  }' --args "$@")"
}
commit_tree() { # <head> <tree>
  fix "repos/example/repo/git/commits/$1" "{\"tree\":{\"sha\":\"$2\"}}"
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

scenario mq-reuse
runs "200:$same:merge_group" "201:$same:merge_group" "202:$same:merge_group" "203:$same:pull_request"
commit_tree "$same" "$tree"
run_jobs 200 "$same" gate-tests:success
run_jobs 201 "$same" lint:success gate-tests:failure proto:success
run_jobs 202 "$same" backends-linux:success
run_jobs 203 "$same" gate-tests:success
expect "reuse only allowed lanes from another queue run" merge_group $'reused=["backends-linux","lint"]\nreused_from=201 202'

scenario mq-wrong-checkout
runs "201:$other:merge_group"
commit_tree "$other" "$other"
run_jobs 201 "$other" shortcuts:success lint:success
# A matching workflow notice cannot establish the checkout tree.
fix "repos/example/repo/check-runs/2010/annotations" \
  "[{\"title\":\"ci-tested-tree\",\"message\":\"$tree\"}]"
expect "matching notice with a different checkout tree" merge_group "$none"

scenario mq-wrong-job-head
runs "201:$same:merge_group"
commit_tree "$same" "$tree"
run_jobs 201 "$other" lint:success
expect "job head differs from the queue run head" merge_group "$none"

scenario mq-commit-down
runs "201:$same:merge_group"
run_jobs 201 "$same" lint:success
expect "commit lookup fails" merge_group "$none"

scenario mq-jobs-down
runs "201:$same:merge_group"
commit_tree "$same" "$tree"
expect "jobs lookup fails" merge_group "$none"

scenario mq-list-down
expect "run listing fails" merge_group "$none"

for event in pull_request schedule workflow_dispatch; do
  scenario "$event"
  runs "201:$same:merge_group"
  commit_tree "$same" "$tree"
  run_jobs 201 "$same" lint:success
  expect "$event run" "$event" "$none"
done
echo "$cases shortcut cases passed"
