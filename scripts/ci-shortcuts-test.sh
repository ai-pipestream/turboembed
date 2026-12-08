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
labeled() { # <pr> <event:login>... as the issue events API lists them
  local pr=$1; shift
  local events='[]'
  for e in "$@"; do
    events=$(jq -c --arg e "${e%%:*}" --arg who "${e#*:}" \
      '. + [{event: "commented", actor: {login: "x"}}, {event: $e, label: {name: "ci:just-merge"}, actor: {login: $who}},
            {event: "labeled", label: {name: "ci:models"}, actor: {login: "krickert"}}]' <<< "$events")
  done
  fix "repos/example/repo/issues/$pr/events" "$events"
}
commit() { # <sha> <parent>...
  local sha=$1; shift
  fix "repos/example/repo/git/commits/$sha" "$(printf '%s\n' "$@" | jq -Rsc '{parents: (split("\n")[:-1] | map({sha: .}))}')"
}
pulls_of() { # <head sha> <pr number>
  fix "repos/example/repo/commits/$1/pulls" "[{\"number\": $2, \"state\": \"open\", \"head\": {\"sha\": \"$1\"}}]"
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
none=$'reused=[]\nreused_from=\nwaived=[]\nwaived_by='
waived=$'reused=[]\nreused_from=\nwaived=["windows-lint","windows-cuda"]\nwaived_by='
scenario() { FIXTURES="$scratch/$1"; mkdir -p "$FIXTURES"; export FIXTURES; }

# Pull requests: the waiver counts when a listed waiver added the label
# last; reuse never applies.
export PR_NUMBER=12
scenario pr-waived; labeled 12 labeled:krickert
expect "label added by a waiver" pull_request "${waived}12:krickert"
scenario pr-other; labeled 12 labeled:someone
expect "label added by someone else" pull_request "$none"
scenario pr-removed; labeled 12 labeled:krickert unlabeled:krickert
expect "label added and removed" pull_request "$none"
scenario pr-readded; labeled 12 labeled:krickert unlabeled:someone labeled:krickert
expect "label added again by a waiver" pull_request "${waived}12:krickert"
scenario pr-readded-other; labeled 12 labeled:krickert unlabeled:krickert labeled:someone
expect "label last added by someone else" pull_request "$none"
scenario pr-api-down
expect "events API fails" pull_request "$none"
scenario pr-ignores-runs; labeled 12 labeled:someone
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
expect "a pull request run reuses nothing" pull_request "$none"
unset PR_NUMBER

# Merge groups: base0 <- g1 (merges head1) for one pull request.
export GROUP_BASE=base0 GROUP_HEAD=g1
one_group() { commit g1 base0 head1; pulls_of head1 12; }
scenario mq-reuse; one_group
runs "$pr_runs" 100 101
run_jobs 100 "$tree" lint:success windows-lint:failure gate-tests:success proto:success test:success
run_jobs 101 "$other" backends-linux:success windows-lint:success
runs "$queue_runs" 200 201 202
run_jobs 200 "$tree" windows-lint:success
run_jobs 201 "$tree" backends-linux:success lint:success
run_jobs 202 "$other" windows-lint:success
expect "lanes passed on the same tree" merge_group \
  $'reused=["backends-linux","gate-tests","lint"]\nreused_from=100 201\nwaived=[]\nwaived_by='
scenario mq-reuse-and-waive; one_group; labeled 12 labeled:krickert
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
runs "$queue_runs"
expect "reuse and waiver together" merge_group \
  $'reused=["lint"]\nreused_from=100\nwaived=["windows-lint","windows-cuda"]\nwaived_by=12:krickert'
scenario mq-no-notice; one_group
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
rm "$FIXTURES/repos_example_repo_check-runs_1000_annotations"
runs "$queue_runs"
expect "a run with no tested-tree notice" merge_group "$none"
scenario mq-two-notices; one_group
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
fix "repos/example/repo/check-runs/1000/annotations" \
  "[{\"title\": \"ci-tested-tree\", \"message\": \"$tree\"}, {\"title\": \"ci-tested-tree\", \"message\": \"$other\"}]"
runs "$queue_runs"
expect "a run with two tested trees" merge_group "$none"
scenario mq-two-shortcut-jobs; one_group
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success shortcuts:success
runs "$queue_runs"
expect "a run with two shortcuts jobs" merge_group "$none"
scenario mq-lists-down; one_group
expect "run listings fail" merge_group "$none"

# Two pull requests: base0 <- g0 (head0) <- g1 (head1). The waiver needs
# both; reuse still looks at the newest head.
two_group() { commit g1 g0 head1; commit g0 base0 head0; pulls_of head1 12; pulls_of head0 11; }
scenario mq-two-waived; two_group; labeled 12 labeled:krickert; labeled 11 labeled:krickert
expect "both pull requests waived" merge_group "${waived}12:krickert 11:krickert"
scenario mq-one-waived; two_group; labeled 12 labeled:krickert; labeled 11 labeled:someone
expect "one of two pull requests waived" merge_group "$none"
scenario mq-not-a-merge; commit g1 g0 head1; commit g0 base0; pulls_of head1 12; labeled 12 labeled:krickert
runs "$pr_runs" 100; run_jobs 100 "$tree" lint:success
expect "a group commit that is not a merge" merge_group "$none"
scenario mq-closed-pr; one_group; labeled 12 labeled:krickert
fix "repos/example/repo/commits/head1/pulls" '[{"number": 12, "state": "closed", "head": {"sha": "head1"}}]'
expect "the head's pull request is not open" merge_group "$none"
scenario mq-two-prs-one-head; one_group; labeled 12 labeled:krickert
fix "repos/example/repo/commits/head1/pulls" \
  '[{"number": 12, "state": "open", "head": {"sha": "head1"}}, {"number": 13, "state": "open", "head": {"sha": "head1"}}]'
expect "two open pull requests on one head" merge_group "$none"

# The hourly run takes no shortcut.
unset GROUP_BASE GROUP_HEAD
scenario hourly
expect "hourly run" schedule "$none"
echo "$cases shortcut cases passed"
