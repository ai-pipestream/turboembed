#!/usr/bin/env bash
set -euo pipefail

# Exercise the real report with a local Actions response and capture its issue body.
gh() {
  case "$1 $2" in
    'api repos/ai-pipestream/turboembed/actions/runs/1/jobs?per_page=100')
      jq -r "$4" <<'JSON'
{"jobs":[
  {"name":"lint","conclusion":"timed_out"},
  {"name":"proto","conclusion":"success"},
  {"name":"parity","conclusion":"skipped"},
  {"name":"check","conclusion":"failure"},
  {"name":"report-main-hourly","conclusion":"failure"}
]}
JSON
      ;;
    'issue list') return 0 ;;
    'issue create')
      while [ "$1" != --body ]; do shift; done
      printf '%s\n' "$2"
      ;;
    *) return 1 ;;
  esac
}
export -f gh
export GITHUB_REPOSITORY=ai-pipestream/turboembed GITHUB_RUN_ID=1
export GITHUB_SHA=0000000000000000000000000000000000000000
report=$(bash "$(dirname "$0")/report-main-hourly.sh")
if ! grep -Fx -- '- Failed lanes: lint' <<< "$report"; then
  printf '%s\n' "$report" >&2
  exit 1
fi
