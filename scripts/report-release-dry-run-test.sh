#!/usr/bin/env bash
# Runs the real scripts/report-release-dry-run.sh against local issue
# answers and checks every issue it opens, comments on or closes. How the
# release workflow runs it is checked by bench/tests/tree/release_dry_run.rs.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export CALLS="$tmp/calls"

sha=5b46acb87abc0000000000000000000000000000
signature='This issue is opened or updated by the `report-release-dry-run` job in `.github/workflows/release.yml`.'
export signature

gh() {
  case "$1 $2" in
    'issue list')
      [ "${FIXTURE:-}" != list-fail ] || { echo "gh: HTTP 502" >&2; return 1; }
      local repo='' state='' search='' fields='' filter='' field
      shift 2
      while [ $# -ge 2 ]; do
        case "$1" in
          --repo) repo="$2" ;;
          --state) state="$2" ;;
          --search) search="$2" ;;
          --json) fields="$2" ;;
          --jq) filter="$2" ;;
        esac
        shift 2
      done
      if [ "$repo" != ai-pipestream/turboembed ] || [ "$state" != open ] ||
        [ "$search" != 'main release dry run failed in:title' ]; then
        echo "gh: unexpected issue search: --repo $repo --state $state --search $search" >&2
        return 1
      fi
      for field in number title author body; do
        if [[ ",$fields," != *,"$field",* ]]; then
          echo "gh: the issue lookup must request $field with --json" >&2
          return 1
        fi
      done
      # Always open: a human copy of the report, another workflow's issue
      # under the same title, and a title that only mentions the prefix.
      # None of them may be commented on or closed. With OPEN_ISSUE set,
      # it and an older tracked issue (#3100) are open too, newest first.
      # The reporter's own --jq runs on the listing, as gh would run it.
      jq -nc --arg n "${OPEN_ISSUE:-}" --arg sig "$signature" '
        {author: {login: "app/github-actions"}, title: "main release dry run failed at 5b46acb87abc",
         body: ("The release dry run on main failed.\n\n" + $sig)} as $tracked |
        [
          ($tracked + {number: 3301, author: {login: "contributor"}}),
          ($tracked + {number: 3302, body: "Other workflow"}),
          ($tracked + {number: 3300, title: "docs: what to do when main release dry run failed"}),
          (if $n != "" then
            ($tracked + {number: ($n | tonumber)}),
            ($tracked + {number: 3100, title: "main release dry run failed at 0d119556fabc"})
          else empty end)
        ]' | jq -r "$filter"
      ;;
    'issue close')
      local number="$3"
      while [ "$1" != --comment ]; do shift; done
      printf 'CLOSE #%s\n%s\nEND\n' "$number" "$2" >>"$CALLS"
      ;;
    'issue comment')
      local number="$3"
      while [ "$1" != --body ]; do shift; done
      printf 'COMMENT #%s\n%s\nEND\n' "$number" "$2" >>"$CALLS"
      ;;
    'issue create')
      local title='' body='' labels=''
      shift 2
      while [ $# -ge 2 ]; do
        case "$1" in
          --title) title="$2" ;;
          --body) body="$2" ;;
          --label) labels="$labels $2" ;;
        esac
        shift 2
      done
      printf 'CREATE %s\nLABELS%s\n%s\nEND\n' "$title" "$labels" "$body" >>"$CALLS"
      ;;
    *)
      echo "gh: unexpected call: $*" >&2
      return 1
      ;;
  esac
}
export -f gh
export GITHUB_REPOSITORY=ai-pipestream/turboembed GITHUB_RUN_ID=910 GITHUB_SHA="$sha"

# The report job's needs as JSON, from lane=result pairs.
needs() {
  jq -nc '[$ARGS.positional[] | split("=") | {key: .[0], value: {result: .[1], outputs: {}}}] | from_entries' --args "$@"
}
lanes=(linux-x86_64 macos-arm64-check linux-aarch64 windows-x86_64 windows-x86_64-check android image proto-and-stubs checksums)
green="$(needs "${lanes[@]/%/=success}")"
# The Windows build failed, so its check on a fresh runner was skipped,
# and one leg of the image matrix failed.
red="$(needs linux-x86_64=success macos-arm64-check=success linux-aarch64=success windows-x86_64=failure \
  windows-x86_64-check=skipped android=success image=failure proto-and-stubs=success checksums=skipped)"

# Run the reporter, which must succeed; its output is in $tmp/log and
# its issue calls in $CALLS.
report() {
  : >"$CALLS"
  bash "$here/report-release-dry-run.sh" "$1" >"$tmp/log" 2>&1 || {
    echo "the reporter failed on $1:" >&2
    cat "$tmp/log" >&2
    exit 1
  }
}
# The reporter must fail and open, comment on or close nothing.
refuses() {
  local why="$1"
  shift
  : >"$CALLS"
  if bash "$here/report-release-dry-run.sh" "$@" >"$tmp/log" 2>&1; then
    echo "expected the reporter to fail when $why" >&2
    exit 1
  fi
  if [ -s "$CALLS" ]; then
    printf 'the reporter acted although %s:\n' "$why" >&2
    cat "$CALLS" >&2
    exit 1
  fi
}
# $CALLS (or the file named second) must hold exactly the expected text.
expect() {
  local what="$1" file="${2:-$CALLS}"
  if ! diff -u "$tmp/expected" "$file" >"$tmp/diff"; then
    echo "$what:" >&2
    cat "$tmp/diff" >&2
    exit 1
  fi
}

# A failed run with no tracked issue open opens one that names each lane
# that did not pass, a skipped lane included, with the run as evidence.
report "$red"
cat >"$tmp/expected" <<EOF
CREATE main release dry run failed at 5b46acb87abc
LABELS area:ci type:bug
The release dry run on main failed at \`$sha\`.

- Run: https://github.com/ai-pipestream/turboembed/actions/runs/910
- Lanes that did not pass: \`checksums\` (skipped), \`image\` (failure), \`windows-x86_64\` (failure), \`windows-x86_64-check\` (skipped)

A tag's publish step waits on each of these lanes. Treat this as a real break and continue the investigation from this evidence. Do not dismiss it without a cause.

$signature
END
EOF
expect 'a failed run with no open issue'

# With tracked issues open, the newest takes a comment and none is opened.
OPEN_ISSUE=3248 report "$red"
cat >"$tmp/expected" <<EOF
COMMENT #3248
A later release dry run failed at \`$sha\`.

- Run: https://github.com/ai-pipestream/turboembed/actions/runs/910
- Lanes that did not pass: \`checksums\` (skipped), \`image\` (failure), \`windows-x86_64\` (failure), \`windows-x86_64-check\` (skipped)

Treat this as a real break. Do not dismiss it without a cause.
END
EOF
expect 'a failed run with a tracked issue open'

# Report a failed checksum lane even when every build succeeded.
report "$(needs "${lanes[@]/%/=success}" checksums=failure)"
grep -Fxq -- '- Lanes that did not pass: `checksums` (failure)' "$CALLS"

# A lane cancelled by its own timeout fails the run like any other.
report "$(needs "${lanes[@]/%/=success}" macos-arm64-check=cancelled)"
grep -Fxq -- '- Lanes that did not pass: `macos-arm64-check` (cancelled)' "$CALLS" || {
  echo "a cancelled lane was not reported:" >&2
  cat "$CALLS" >&2
  exit 1
}

# A green run closes every tracked issue with the run as evidence, and
# leaves the copies, the other workflow's issue and the mention open.
OPEN_ISSUE=3248 report "$green"
: >"$tmp/expected"
for n in 3248 3100; do
  cat >>"$tmp/expected" <<EOF
CLOSE #$n
The release dry run on main passed at \`$sha\`, with every lane green.

- Run: https://github.com/ai-pipestream/turboembed/actions/runs/910

Closed by the \`report-release-dry-run\` job in \`.github/workflows/release.yml\`. A later failure opens a new issue.
END
EOF
done
expect 'a green run with tracked issues open'
printf 'closed #3248\nclosed #3100\n' >"$tmp/expected"
expect 'the green run log' "$tmp/log"

# A green run with no tracked issue open opens, comments on and closes
# nothing.
report "$green"
: >"$tmp/expected"
expect 'a green run with no open issue'
echo 'no open release dry run issue' >"$tmp/expected"
expect 'the green run log with no open issue' "$tmp/log"

# Results it cannot read are a broken workflow, never a green run.
refuses 'no results are given'
refuses 'the results are empty' ''
refuses 'the results are not JSON' 'success'
refuses 'there are no lanes' '{}'
refuses 'the results are a list' '[]'
refuses 'a lane is not an object' '{"image":"success"}'
refuses 'a lane has no result' '{"image":{"outputs":{}}}'
refuses 'a lane result is not text' '{"image":{"result":null}}'
# A failed issue lookup ends the report, never falls back to a new issue.
FIXTURE=list-fail refuses 'the issue lookup fails on a red run' "$red"
FIXTURE=list-fail refuses 'the issue lookup fails on a green run' "$green"

echo "report-release-dry-run-test: all cases passed"
