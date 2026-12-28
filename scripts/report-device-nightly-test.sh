#!/usr/bin/env bash
# Runs the real scripts/report-device-nightly.sh against local Actions and
# issue answers and checks what it files: a bug with the commit range for
# a lane whose suite failed, a separate issue for a lane that gave no
# verdict, and nothing for a lane that passed or was switched off. A lane
# that passed closes its own open bug, and a lane that gave a verdict
# closes its own open "did not run" issue. A copied title alone does not
# make an issue the reporter's: only the Actions identity with the
# reporter's signature is commented on or closed, so a contributor issue
# under a copied title is left alone and a new own issue is opened.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export CALLS="$tmp/calls"

sha=5b46acb87abc0000000000000000000000000000
pass7=a700000000000000000000000000000000000007
pass8=a800000000000000000000000000000000000008

# The workflow's earlier runs, newest first: one started after this run,
# a pull request's, run 8 where only levelzero passed, run 7 where both did.
runs_response() {
  jq -n --arg p7 "$pass7" --arg p8 "$pass8" '{workflow_runs: [
    {id: 912, run_number: 12, event: "schedule", head_sha: "c000000000000000000000000000000000000012"},
    {id: 909, run_number: 9, event: "pull_request", head_sha: "f000000000000000000000000000000000000009"},
    {id: 908, run_number: 8, event: "schedule", head_sha: $p8},
    {id: 907, run_number: 7, event: "workflow_dispatch", head_sha: $p7}
  ]}'
}
jobs_response() {
  case "$1" in
    908) echo '{"jobs":[{"name":"cuda","conclusion":"failure"},{"name":"levelzero","conclusion":"success"},{"name":"report","conclusion":"success"}]}' ;;
    907) echo '{"jobs":[{"name":"cuda","conclusion":"success"},{"name":"levelzero","conclusion":"success"},{"name":"report","conclusion":"skipped"}]}' ;;
    *) echo "gh: the reporter read the jobs of run $1, which is not an earlier run on main" >&2; return 1 ;;
  esac
}

gh() {
  case "$1 $2" in
    'api repos/ai-pipestream/turboembed/actions/workflows/device-nightly.yml/runs?branch=main&status=completed&per_page=30')
      [ "${FIXTURE:-}" != api-fail ] || { echo "gh: HTTP 500" >&2; return 1; }
      if [ "${FIXTURE:-}" = never-passed ]; then
        echo '{"workflow_runs":[]}' | jq -r "$4"
      else
        runs_response | jq -r "$4"
      fi
      ;;
    'api repos/ai-pipestream/turboembed/actions/runs/'*)
      local id="${2#repos/ai-pipestream/turboembed/actions/runs/}"
      jobs_response "${id%%/*}" | jq -r "$4"
      ;;
    'issue list')
      local state='' search='' filter=''
      shift 2
      while [ $# -ge 2 ]; do
        case "$1" in
          --state) state="$2" ;;
          --search) search="$2" ;;
          --jq) filter="$2" ;;
        esac
        shift 2
      done
      [ "$state" = open ] || { echo "gh: issue search in state $state" >&2; return 1; }
      # OPEN_ISSUES holds lines of "number title-prefix" for the open issues.
      # Each is the reporter's own, but for the numbers in BY_A_PERSON
      # (opened by a contributor under the same title) and in UNSIGNED
      # (opened by another workflow, without the reporter's signature) and
      # in NO_BODY (no body at all). A number in LONGER_LANE is the
      # reporter's own issue for a lane whose name only starts with the
      # one searched for, which a title search for the shorter name finds.
      local found='[]' number prefix login body title
      while read -r number prefix; do
        [ -n "$number" ] || continue
        if [ "$search" = "\"$prefix\" in:title" ]; then
          login=app/github-actions
          body='- Run: an earlier run

This issue is opened or updated by the `report` job in `.github/workflows/device-nightly.yml`.'
          case " ${BY_A_PERSON:-} " in *" $number "*) login=a-contributor ;; esac
          case " ${UNSIGNED:-} " in *" $number "*) body='- Run: an earlier run' ;; esac
          title="$prefix at 0d119556fabc"
          case " ${LONGER_LANE:-} " in *" $number "*) title="$prefix-b70 at 0d119556fabc" ;; esac
          found="$(jq -c --argjson n "$number" --arg t "$title" --arg a "$login" --arg b "$body" \
            '. + [{number: $n, title: $t, author: {login: $a}, body: $b}]' <<<"$found")"
          case " ${NO_BODY:-} " in *" $number "*) found="$(jq -c '.[-1].body = null' <<<"$found")" ;; esac
        fi
      done <<<"${OPEN_ISSUES:-}"
      jq -r "$filter" <<<"$found"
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
export -f gh runs_response jobs_response
export pass7 pass8
export GITHUB_REPOSITORY=ai-pipestream/turboembed GITHUB_RUN_ID=910 GITHUB_RUN_NUMBER=10 GITHUB_SHA="$sha"

lane() { jq -nc --arg r "$1" --arg o "${2:-}" '{result: $r, outputs: (if $o == "" then {} else {outcome: $o} end)}'; }
needs() { jq -nc --argjson c "$1" --argjson l "$2" '{cuda: $c, levelzero: $l}'; }

report() {
  : >"$CALLS"
  RESULTS="$1" bash "$here/report-device-nightly.sh" >"$tmp/log" 2>&1 || {
    echo "the reporter failed:" >&2
    cat "$tmp/log" >&2
    exit 1
  }
}
has() {
  if ! grep -Fxq -- "$2" "$CALLS"; then
    printf '%s: expected the line:\n%s\nfiled:\n' "$1" "$2" >&2
    cat "$CALLS" >&2
    exit 1
  fi
}
lacks() {
  if grep -Fq -- "$2" "$CALLS"; then
    printf '%s: did not expect:\n%s\nfiled:\n' "$1" "$2" >&2
    cat "$CALLS" >&2
    exit 1
  fi
}
count() {
  local got
  got="$(grep -c -e '^CREATE ' -e '^COMMENT ' "$CALLS" || true)"
  if [ "$got" != "$2" ]; then
    echo "$1: expected $2 issues or comments, got $got" >&2
    cat "$CALLS" >&2
    exit 1
  fi
}
closes() {
  local got
  got="$(grep -c -e '^CLOSE ' "$CALLS" || true)"
  if [ "$got" != "$2" ]; then
    echo "$1: expected $2 closed issues, got $got" >&2
    cat "$CALLS" >&2
    exit 1
  fi
}
url=https://github.com/ai-pipestream/turboembed

# A failed suite is a bug that names the range since the lane's own last
# passing run: run 7 for cuda, though run 8 is newer and levelzero passed there.
t='cuda failed'
report "$(needs "$(lane failure failed)" "$(lane success passed)")"
count "$t" 1
closes "$t" 0
has "$t" 'CREATE nightly device suite failed: cuda at 5b46acb87abc'
has "$t" 'LABELS area:ci type:bug hw:cuda'
has "$t" "The nightly \`cuda\` device suite failed on real hardware on main at \`$sha\`."
has "$t" "- Run: $url/actions/runs/910"
has "$t" "- Last passing run of this lane: \`$pass7\` ($url/actions/runs/907)"
has "$t" "- First failing commit range: \`a70000000000..5b46acb87abc\` ($url/compare/$pass7...$sha)"

# Both lanes fail: one issue each, each with its own range.
t='both failed'
report "$(needs "$(lane failure failed)" "$(lane failure failed)")"
count "$t" 2
has "$t" 'CREATE nightly device suite failed: levelzero at 5b46acb87abc'
has "$t" 'LABELS area:ci type:bug hw:levelzero'
has "$t" "- First failing commit range: \`a80000000000..5b46acb87abc\` ($url/compare/$pass8...$sha)"
has "$t" "- First failing commit range: \`a70000000000..5b46acb87abc\` ($url/compare/$pass7...$sha)"

# With the lane's bug already open, a later failure is a comment on it.
# The failure is a verdict, so the lane's "did not run" issue is closed.
t='cuda failed again'
OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite did not run: cuda
3603 nightly device suite did not run: levelzero' report "$(needs "$(lane failure failed)" "$(lane skipped)")"
count "$t" 1
has "$t" 'COMMENT #3601'
has "$t" "A later nightly run of the \`cuda\` device suite failed at \`$sha\`."
has "$t" "- Last passing run of this lane: \`$pass7\` ($url/actions/runs/907)"
closes "$t" 1
has "$t" 'CLOSE #3602'
has "$t" "The nightly \`cuda\` device suite ran again on main at \`$sha\` and failed."

# No passing run on record: the bug says so and still gets filed.
t='never passed'
FIXTURE=never-passed report "$(needs "$(lane failure failed)" "$(lane skipped)")"
count "$t" 1
has "$t" 'CREATE nightly device suite failed: cuda at 5b46acb87abc'
has "$t" '- First failing commit range: unknown, the last 30 runs on main hold no passing run of this lane'

# No verdict is its own issue, never a bug: a busy device, a shared one,
# and a job that ended before its suite.
t='levelzero busy'
report "$(needs "$(lane success passed)" "$(lane failure busy)")"
count "$t" 1
has "$t" 'CREATE nightly device suite did not run: levelzero at 5b46acb87abc'
has "$t" 'LABELS area:ci hw:levelzero'
has "$t" "The nightly \`levelzero\` device suite gave no verdict on main at \`$sha\`: the device stayed busy with another job for the whole wait."
lacks "$t" 'type:bug'
lacks "$t" 'commit range'

t='cuda shared'
report "$(needs "$(lane failure shared)" "$(lane success passed)")"
count "$t" 1
has "$t" 'CREATE nightly device suite did not run: cuda at 5b46acb87abc'
has "$t" "The nightly \`cuda\` device suite gave no verdict on main at \`$sha\`: another job was on the device at both runs of a command that failed, so the failure is not a verdict on the commit."
lacks "$t" 'type:bug'

t='cuda probe unreadable'
report "$(needs "$(lane failure probe-error)" "$(lane success passed)")"
count "$t" 1
has "$t" 'CREATE nightly device suite did not run: cuda at 5b46acb87abc'
has "$t" "The nightly \`cuda\` device suite gave no verdict on main at \`$sha\`: the device idle probe could not read the device."
lacks "$t" 'type:bug'
lacks "$t" 'commit range'

t='cuda cancelled before its suite, levelzero failed in setup'
OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite did not run: cuda' report "$(needs "$(lane cancelled)" "$(lane failure)")"
count "$t" 2
has "$t" 'COMMENT #3602'
has "$t" "The nightly \`cuda\` device suite gave no verdict at \`$sha\`: the job ended before the suite gave a verdict (no runner took it, the setup failed, or it was cancelled)."
has "$t" 'CREATE nightly device suite did not run: levelzero at 5b46acb87abc'
lacks "$t" 'COMMENT #3601'
closes "$t" 0

# A lane that passed, or was switched off, files nothing.
t='nothing to report'
report "$(needs "$(lane success passed)" "$(lane skipped)")"
count "$t" 0
closes "$t" 0

# A lane that passed closes its own bug and its own "did not run" issue,
# each with this run as the evidence. The other lane's issues stay open:
# a lane that is switched off gave no verdict.
t='cuda passed again'
OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite did not run: cuda
3603 nightly device suite failed: levelzero
3604 nightly device suite did not run: levelzero' report "$(needs "$(lane success passed)" "$(lane skipped)")"
count "$t" 0
closes "$t" 2
has "$t" 'CLOSE #3601'
has "$t" "The nightly \`cuda\` device suite passed on real hardware on main at \`$sha\`."
has "$t" "- Run: $url/actions/runs/910"
has "$t" 'Closed by the `report` job in `.github/workflows/device-nightly.yml`. A later failure opens a new issue.'
has "$t" 'CLOSE #3602'
has "$t" "The nightly \`cuda\` device suite ran again on main at \`$sha\` and passed."
has "$t" 'Closed by the `report` job in `.github/workflows/device-nightly.yml`. A later night without a verdict opens a new issue.'

# Both lanes pass: each closes its own.
t='both passed again'
OPEN_ISSUES='3601 nightly device suite failed: cuda
3603 nightly device suite failed: levelzero' report "$(needs "$(lane success passed)" "$(lane success passed)")"
count "$t" 0
closes "$t" 2
has "$t" 'CLOSE #3601'
has "$t" 'CLOSE #3603'
has "$t" "The nightly \`levelzero\` device suite passed on real hardware on main at \`$sha\`."

# A night without a verdict closes nothing: the bug stays open, and the
# "did not run" issue gets its comment.
t='cuda busy with its bug open'
OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite did not run: cuda' report "$(needs "$(lane failure busy)" "$(lane skipped)")"
count "$t" 1
has "$t" 'COMMENT #3602'
closes "$t" 0

# Only the reporter's own issues are closed: not one a contributor opened
# under the same title, not one without the reporter's signature, and not
# one with no body, which is read as unsigned and does not end the report.
t='copied titles stay open'
BY_A_PERSON='3601' UNSIGNED='3602' NO_BODY='3606' OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite failed: cuda
3606 nightly device suite failed: cuda
3605 nightly device suite failed: cuda' report "$(needs "$(lane success passed)" "$(lane skipped)")"
count "$t" 0
closes "$t" 1
has "$t" 'CLOSE #3605'

# The same fence guards where a failure is filed. A contributor issue
# under a copied title gets no comment: with no own issue open, a new
# one is created instead.
t='copied title gets a new issue, not a comment'
BY_A_PERSON='3601' OPEN_ISSUES='3601 nightly device suite failed: cuda' report "$(needs "$(lane failure failed)" "$(lane skipped)")"
count "$t" 1
has "$t" 'CREATE nightly device suite failed: cuda at 5b46acb87abc'
lacks "$t" 'COMMENT #3601'

# The decoy sorts first, but an own signed issue also exists: the
# comment lands on the own issue, not on the decoy.
t='decoy first, own issue gets the comment'
BY_A_PERSON='3601' OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite failed: cuda' report "$(needs "$(lane failure failed)" "$(lane skipped)")"
count "$t" 1
has "$t" 'COMMENT #3602'
lacks "$t" 'COMMENT #3601'
lacks "$t" 'CREATE nightly device suite failed: cuda'

# An Actions-authored issue with no body reads as unsigned, like the
# unsigned one above: no comment, a new issue is opened.
t='null body reads as unsigned'
NO_BODY='3601' OPEN_ISSUES='3601 nightly device suite failed: cuda' report "$(needs "$(lane failure failed)" "$(lane skipped)")"
count "$t" 1
has "$t" 'CREATE nightly device suite failed: cuda at 5b46acb87abc'
lacks "$t" 'COMMENT #3601'

# A title search for `cuda` also finds the reporter's own issue for a
# lane named `cuda-b70`. That issue is the other lane's: a cuda failure
# opens its own issue beside it, and a cuda pass leaves it open.
t='another lane with a longer name gets no comment'
LONGER_LANE='3601' OPEN_ISSUES='3601 nightly device suite failed: cuda' report "$(needs "$(lane failure failed)" "$(lane skipped)")"
count "$t" 1
has "$t" 'CREATE nightly device suite failed: cuda at 5b46acb87abc'
lacks "$t" 'COMMENT #3601'

t='another lane with a longer name is not closed'
LONGER_LANE='3601 3602' OPEN_ISSUES='3601 nightly device suite failed: cuda
3602 nightly device suite did not run: cuda' report "$(needs "$(lane success passed)" "$(lane skipped)")"
count "$t" 0
closes "$t" 0

# A gh failure aborts the report; so does a result the script does not know.
expect_fail() {
  : >"$CALLS"
  if RESULTS="$2" FIXTURE="${3:-}" bash "$here/report-device-nightly.sh" >/dev/null 2>&1; then
    echo "expected the reporter to fail when $1" >&2
    exit 1
  fi
  count "$1" 0
  closes "$1" 0
}
expect_fail 'the runs API fails' "$(needs "$(lane failure failed)" "$(lane success passed)")" api-fail
# A failed verdict whose range cannot be read files no bug, so the lane's
# "did not run" issue stays open: nothing is closed ahead of the report.
OPEN_ISSUES='3602 nightly device suite did not run: cuda' \
  expect_fail 'the runs API fails with a did-not-run issue open' "$(needs "$(lane failure failed)" "$(lane skipped)")" api-fail
# A successful lane closes issues only on the suite's own passed outcome.
OPEN_ISSUES='3601 nightly device suite failed: cuda' \
  expect_fail 'a lane succeeded with no outcome' "$(needs "$(lane success)" "$(lane skipped)")"
OPEN_ISSUES='3601 nightly device suite failed: cuda' \
  expect_fail 'a lane succeeded with the busy outcome' "$(needs "$(lane success busy)" "$(lane skipped)")"
expect_fail 'a lane has an unknown result' "$(needs "$(lane neutral)" "$(lane success passed)")"

echo "report-device-nightly: all cases passed"
