#!/usr/bin/env bash
set -euo pipefail

# Exercise the real report with local Actions responses and capture the
# issue body or follow-up comment it posts. FIXTURE selects which jobs and
# annotations payloads the stubbed gh serves; OPEN_ISSUE, when set, is the
# open hourly failure issue its issue search finds.
here="$(cd "$(dirname "$0")" && pwd)"

jobs_response() {
  case "${FIXTURE:-}" in
    mixed)
      cat <<'JSON'
{"jobs":[
  {"id":1101,"name":"test (shard 1/4)","conclusion":"timed_out"},
  {"id":1102,"name":"fuzz","conclusion":"failure"},
  {"id":1103,"name":"fuzz","conclusion":"failure"},
  {"id":1104,"name":"build","conclusion":"cancelled"},
  {"id":1105,"name":"parity","conclusion":"cancelled"},
  {"id":1106,"name":"proto","conclusion":"success"},
  {"id":1107,"name":"docs","conclusion":"skipped"},
  {"id":1108,"name":"check","conclusion":"failure"},
  {"id":1109,"name":"report-main-hourly","conclusion":"failure"}
]}
JSON
      ;;
    retry-*)
      # Two Jobs API pages, as on a run with the probe and retry on different pages.
      jq -nc --arg fixture "$FIXTURE" '{jobs:[
        {id:1201,name:"backends-macos",status:"completed",conclusion:"cancelled",steps:[]},
        {id:1202,name:"backends-macos-abandoned",conclusion:(if $fixture=="retry-no-probe" then "skipped" else "success" end)}
      ]}'
      jq -nc --arg fixture "$FIXTURE" '{jobs:[
        {id:1203,name:"backends-macos-retry",status:"completed",conclusion:"cancelled",
         runner_id:(if $fixture=="retry-assigned" then 42 else 0 end),
         steps:(if $fixture=="retry-started" then [{name:"Checkout"}] else [] end)}
      ]}'
      ;;
    cancelled-timeout | large-annotations)
      cat <<'JSON'
{"jobs":[
  {"id":1101,"name":"test (shard 1/4)","conclusion":"cancelled"},
  {"id":1108,"name":"check","conclusion":"cancelled"},
  {"id":1109,"name":"report-main-hourly","conclusion":"cancelled"}
]}
JSON
      ;;
    fallback)
      cat <<'JSON'
{"jobs":[
  {"id":1106,"name":"proto","conclusion":"success"},
  {"id":1107,"name":"docs","conclusion":"skipped"},
  {"id":1108,"name":"check","conclusion":"failure"},
  {"id":1109,"name":"report-main-hourly","conclusion":"failure"}
]}
JSON
      ;;
    empty)
      cat <<'JSON'
{"jobs":[]}
JSON
      ;;
    annotations-fail)
      cat <<'JSON'
{"jobs":[
  {"id":1101,"name":"test (shard 1/4)","conclusion":"cancelled"},
  {"id":1108,"name":"check","conclusion":"failure"}
]}
JSON
      ;;
    paginated | second-page-fail)
      jq -n '{total_count: 101, jobs: [range(100) | {id: ., name: "passing lane", conclusion: "success"}]}'
      if [ "$1" = paginated ]; then
        if [ "$FIXTURE" = second-page-fail ]; then
          echo "gh: HTTP 500 on page two" >&2
          return 1
        fi
        printf '%s\n' '{"total_count":101,"jobs":[{"id":101,"name":"page two failure","conclusion":"failure"}]}'
      fi
      ;;
    api-fail)
      echo "gh: HTTP 500" >&2
      return 1
      ;;
    *)
      echo "gh: no jobs fixture for ${FIXTURE:-unset}" >&2
      return 1
      ;;
  esac
}

gh() {
  local level
  case "$1 $2" in
    'api repos/ai-pipestream/turboembed/actions/runs/1/jobs?per_page=100')
      jobs_response first-page | jq -r "$4"
      ;;
    'api --paginate')
      if [ "$3" = 'repos/ai-pipestream/turboembed/actions/runs/1/jobs?per_page=100' ]; then
        jobs_response paginated
        return
      fi
      if [ "${FIXTURE:-}" = annotations-fail ]; then
        echo "gh: HTTP 500" >&2
        return 1
      fi
      if [ "${FIXTURE:-}" = large-annotations ]; then
        case "$3" in
          *'/check-runs/1101/annotations'*)
            {
              printf '%s\n' '[{"path":".github/workflows/ci.yml","start_line":1,"end_line":1,"annotation_level":"failure","title":"Job timeout","message":"The job running on runner Hosted Agent has exceeded the maximum execution time of 6h0m0s","raw_details":null},'
              printf '%s' '{"path":".github/workflows/ci.yml","start_line":2,"end_line":2,"annotation_level":"notice","title":"Log","message":"'
              head -c 1000000 /dev/zero | tr '\0' x
              printf '%s\n' '","raw_details":null}]'
            } | jq -r "$5"
            return 0
            ;;
          *) return 1 ;;
        esac
      fi
      case "$3" in
        *'/check-runs/1201/annotations'* | *'/check-runs/1203/annotations'*)
          if [ "$FIXTURE" = retry-concurrency ]; then
            printf '%s\n' '[{"annotation_level":"notice","message":"Canceling since a higher priority waiting request exists"}]'
          else
            level=failure
            if [ "$FIXTURE" = retry-notice ]; then level=notice; fi
            jq -nc --arg level "$level" '[{annotation_level:$level,message:"The job was not acquired by Runner of type hosted even after multiple attempts"}]'
          fi | jq -r "$5"
          ;;
        *'/check-runs/1104/annotations'*)
          jq -r "$5" <<'JSON'
[{"annotation_level":"failure","message":"The job has exceeded the maximum execution time while awaiting a runner for 24h0m0s"}]
JSON
          ;;
        *'/check-runs/1101/annotations'*)
          jq -r "$5" <<'JSON'
[
  {"path":".github/workflows/ci.yml","start_line":1,"end_line":1,"annotation_level":"failure","title":"Job timeout","message":"The job has exceeded the maximum execution time of 6h0m0s","raw_details":null}
]
JSON
          ;;
        *'/check-runs/1105/annotations'*)
          jq -r "$5" <<'JSON'
[
  {"path":".github/workflows/ci.yml","start_line":2,"end_line":2,"annotation_level":"notice","title":"Cancelled","message":"Canceling since a higher priority waiting request for 'ci' exists","raw_details":null},
  {"annotation_level":"failure","message":"Configured maximum execution time: 6h"},
  {"annotation_level":"failure","message":"The probe exceeded the maximum execution time of 1s"},
  {"annotation_level":"notice","message":"The job has exceeded the maximum execution time of 6h0m0s"}
]
JSON
          ;;
        *)
          echo "gh: unexpected annotations call $3" >&2
          return 1
          ;;
      esac
      ;;
    'issue list')
      # The reporter's own --jq runs on the listing, as gh would run it. An
      # older open hourly issue follows the newest, which gets the comment.
      local state='' search='' fields='' filter=''
      shift 2
      while [ $# -ge 2 ]; do
        case "$1" in
          --state) state="$2" ;;
          --search) search="$2" ;;
          --json) fields="$2" ;;
          --jq) filter="$2" ;;
        esac
        shift 2
      done
      if [ "$state" != open ] || [ "$search" != "$([ "${TEST_BRANCH:-main}" = develop ] && echo develop || echo 'main hourly') CI failed in:title" ]; then
        echo "gh: unexpected issue search: --state $state --search $search" >&2
        return 1
      fi
      local field
      for field in number title author body; do
        if [[ ",$fields," != *,"$field",* ]]; then
          echo "gh: the issue lookup must request $field with --json" >&2
          return 1
        fi
      done
      # Include a human copy of the report and a second workflow with
      # the same title. Neither may receive comments or be closed.
      jq -nc --arg n "${OPEN_ISSUE:-}" '
        {author: {login: "app/github-actions"}, title: "main hourly CI failed at 5b46acb87abc",
         body: "This issue is opened or updated by the `report-main-hourly` job in `.github/workflows/ci.yml`."} as $tracked |
        [
          ($tracked + {number: 3301, author: {login: "contributor"}}),
          ($tracked + {number: 3302, body: "Other workflow"}),
          ($tracked + {number: 3300, title: "docs: what to do when main hourly CI failed"}),
          (if $n != "" then
            ($tracked + {number: ($n | tonumber)}),
            ($tracked + {number: 3100, title: "main hourly CI failed at 0d119556fabc"})
          else empty end)
        ]
      ' | jq -r "$filter"
      ;;
    'issue close')
      # Closes are recorded with their comment so a run can check them.
      if [ "$3" != "${OPEN_ISSUE:-}" ] && [ "$3" != 3100 ]; then
        echo "gh: closed #$3, which is not a tracked hourly issue" >&2
        return 1
      fi
      while [ "$1" != --comment ]; do shift; done
      printf 'closing comment: %s\n' "$2"
      ;;
    'issue comment')
      if [ -z "${OPEN_ISSUE:-}" ] || [ "$3" != "$OPEN_ISSUE" ]; then
        echo "gh: commented on #$3, but the open hourly issue is ${OPEN_ISSUE:-none}" >&2
        return 1
      fi
      while [ "$1" != --body ]; do shift; done
      printf '%s\n' "$2"
      ;;
    'issue create')
      if [ -n "${OPEN_ISSUE:-}" ]; then
        echo "gh: opened a new issue while #$OPEN_ISSUE is open" >&2
        return 1
      fi
      while [ "$1" != --body ]; do shift; done
      printf '%s\n' "$2"
      ;;
    *) return 1 ;;
  esac
}
export -f gh jobs_response
export GITHUB_REPOSITORY=ai-pipestream/turboembed GITHUB_RUN_ID=1
export GITHUB_SHA=0000000000000000000000000000000000000000

# Each fixture reports twice: as a new issue when no hourly issue is open,
# and as a follow-up comment on the open one (#3248), which opens no issue.
expect_lanes() {
  local fixture="$1" expected="$2" report open heading
  for open in '' 3248; do
    heading="The hourly CI run on main failed at \`${GITHUB_SHA}\`."
    if [ -n "$open" ]; then
      heading="A later hourly run failed at \`${GITHUB_SHA}\`."
    fi
    report="$(FIXTURE="$fixture" OPEN_ISSUE="$open" bash "$here/report-main-hourly.sh" failure)"
    if [ -z "$open" ] && ! grep -Fxq 'This issue is opened or updated by the `report-main-hourly` job in `.github/workflows/ci.yml`.' <<<"$report"; then
      echo 'the new issue is missing the reporter signature' >&2
      exit 1
    fi
    if ! grep -Fxq -- "$heading" <<<"$report" || ! grep -Fx -- "$expected" <<<"$report"; then
      printf 'fixture %s, open issue %s: expected the lines:\n%s\n%s\nreported:\n%s\n' \
        "$fixture" "${open:-none}" "$heading" "$expected" "$report" >&2
      exit 1
    fi
  done
}

expect_fail() {
  local fixture="$1" why="$2"
  if FIXTURE="$fixture" bash "$here/report-main-hourly.sh" failure >/dev/null 2>&1; then
    echo "expected the reporter to fail when $why" >&2
    exit 1
  fi
}

# A runnerless retry needs both the completed probe and its own acquisition failure.
expect_lanes retry-unassigned '- Failed lanes: backends-macos-retry (no hosted runner acquired)'
for fixture in retry-concurrency retry-notice retry-assigned retry-started retry-no-probe; do
  expect_lanes "$fixture" '- Failed lanes: (see the run; the check aggregator failed)'
done
# Keep ordinary failures and both timeout forms, excluding cancelled peers and aggregators.
expect_lanes mixed '- Failed lanes: build, fuzz, test (shard 1/4)'
# A lone job-level timeout reported as cancelled still names the lane.
# Cancelled aggregators stay excluded, and an early match in a payload
# larger than the pipe buffer cannot hide the lane through SIGPIPE.
expect_lanes cancelled-timeout '- Failed lanes: test (shard 1/4)'
expect_lanes large-annotations '- Failed lanes: test (shard 1/4)'
# No nameable lane: only the aggregators failed, or nothing ran at all.
expect_lanes fallback '- Failed lanes: (see the run; the check aggregator failed)'
expect_lanes paginated '- Failed lanes: page two failure'
expect_lanes empty '- Failed lanes: (see the run; the check aggregator failed)'
# A gh failure must abort the report, never fall back to a masked message.
expect_fail api-fail 'the jobs API fails'
expect_fail second-page-fail 'the jobs API fails on page two'
expect_fail annotations-fail 'the annotations API fails'

# A green run closes every tracked issue with the run as evidence, reads
# no jobs (FIXTURE is unset, so any jobs call fails), and leaves the
# unrelated issues open (their close would fail).
report="$(OPEN_ISSUE=3248 bash "$here/report-main-hourly.sh" success)"
for n in 3248 3100; do
  if ! grep -Fxq "closed #$n" <<<"$report"; then
    printf 'a green run did not close #%s:\n%s\n' "$n" "$report" >&2
    exit 1
  fi
done
if [ "$(grep -Fc "closing comment: The hourly CI run on main passed at \`${GITHUB_SHA}\`" <<<"$report")" != 2 ] ||
  [ "$(grep -Fxc -- '- Run: https://github.com/ai-pipestream/turboembed/actions/runs/1' <<<"$report")" != 2 ]; then
  printf 'a green run closed without its run and head as evidence:\n%s\n' "$report" >&2
  exit 1
fi
# A green run with no tracked issue open closes, comments and opens nothing.
report="$(bash "$here/report-main-hourly.sh" success)"
if [ "$report" != 'no open hourly CI issue' ]; then
  printf 'a green run with no open issue reported:\n%s\n' "$report" >&2
  exit 1
fi
# The reporter refuses a result it does not know, and a missing one.
for result in cancelled skipped ''; do
  if OPEN_ISSUE=3248 bash "$here/report-main-hourly.sh" $result >/dev/null 2>&1; then
    echo "expected the reporter to refuse the result '${result}'" >&2
    exit 1
  fi
done

# A full run on develop reports under its own title and asks for the
# breaking pull request to be reverted. It never takes main's tracked
# issue: the stubbed search lists only main's, so a green develop run
# closes nothing.
report="$(TEST_BRANCH=develop FIXTURE=mixed bash "$here/report-main-hourly.sh" failure develop)"
for line in 'The full CI run on develop failed at `0000000000000000000000000000000000000000`.' \
    '- Failed lanes: build, fuzz, test (shard 1/4)' \
    'Treat this as a real break. Find the pull request that caused it and revert its merge on develop (AGENTS.md, "The develop branch"); do not dismiss it without a cause.'; do
  if ! grep -Fxq -- "$line" <<<"$report"; then
    printf 'a failed develop run did not report the line:\n%s\nreported:\n%s\n' "$line" "$report" >&2
    exit 1
  fi
done
report="$(TEST_BRANCH=develop OPEN_ISSUE=3248 bash "$here/report-main-hourly.sh" success develop)"
if [ "$report" != 'no open hourly CI issue' ]; then
  printf 'a green develop run touched main'"'"'s issue:\n%s\n' "$report" >&2
  exit 1
fi
# Any other branch has no tracked issue, and neither has an empty one: a
# job that lost its branch must not report into main's issue.
for branch in feature ''; do
  if FIXTURE=mixed bash "$here/report-main-hourly.sh" failure "$branch" >/dev/null 2>&1 ||
    OPEN_ISSUE=3248 bash "$here/report-main-hourly.sh" success "$branch" >/dev/null 2>&1; then
    echo "expected the reporter to refuse the branch '${branch}'" >&2
    exit 1
  fi
done

# The job runs on both aggregate results and hands the result and the
# branch over.
awk '$0 == "  report-main-hourly:" { job = 1 }
     job && index($0, "(needs.check.result == '"'failure'"' || needs.check.result == '"'success'"')") { cond = 1 }
     job && $0 == "          CHECK_RESULT: ${{ needs.check.result }}" { env = 1 }
     job && $0 == "        run: scripts/report-main-hourly.sh \"$CHECK_RESULT\" \"$BRANCH\"" { run = 1 }
     job && /^  [a-z]/ && $0 != "  report-main-hourly:" { exit }
     END { exit !(cond && env && run) }' "$here/../.github/workflows/ci.yml"

# The GITHUB_TOKEN needs this scope to read check-run annotations.
awk '$0 == "  report-main-hourly:" { job = 1 }
     job && $0 == "      checks: read" { found = 1 }
     job && $0 == "    steps:" { exit }
     END { exit !found }' "$here/../.github/workflows/ci.yml"

echo "report-main-hourly-test: all fixtures passed"
