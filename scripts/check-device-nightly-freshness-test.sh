#!/usr/bin/env bash
# Offline tests for scripts/check-device-nightly-freshness.sh with a stubbed gh.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d -t device-freshness-test.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/bin"

cat >"$tmp/bin/gh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
echo "$*" >>"$STUB_DIR/gh-calls"
case "$1" in
  api)
    path="$2"
    if [[ "$path" == *"/workflows/device-nightly.yml/runs"* ]]; then
      cat "$STUB_DIR/runs.json"
    elif [[ "$path" == *"/runs/100/jobs"* ]]; then
      cat "$STUB_DIR/jobs-100.json"
    elif [[ "$path" == *"/runs/200/jobs"* ]]; then
      cat "$STUB_DIR/jobs-200.json"
    else
      echo '{"jobs":[]}'
    fi
    ;;
  issue)
    sub="$2"
    case "$sub" in
      list)
        jq_expr=""
        while [ $# -gt 0 ]; do
          if [ "$1" = "--jq" ]; then
            jq_expr="$2"
            break
          fi
          shift
        done
        if [ -f "$STUB_DIR/open-issues.json" ]; then
          jq -r "${jq_expr:-.}" "$STUB_DIR/open-issues.json"
        else
          jq -r "${jq_expr:-.}" <<<'[]'
        fi
        ;;
      create | comment | close)
        echo "OK $sub"
        ;;
      *)
        exit 1
        ;;
    esac
    ;;
  *)
    exit 1
    ;;
esac
SH
chmod +x "$tmp/bin/gh"

export PATH="$tmp/bin:$PATH"
export STUB_DIR="$tmp"
export GITHUB_REPOSITORY="org/repo"
export GITHUB_SHA="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
export GITHUB_RUN_ID="999"
export GITHUB_SERVER_URL="https://github.com"
export DEVICE_NIGHTLY_NOW_EPOCH="1700200000"
export DEVICE_NIGHTLY_MAX_AGE_HOURS="36"

fresh_ts="$(date -u -d "@$((DEVICE_NIGHTLY_NOW_EPOCH - 2 * 3600))" +%Y-%m-%dT%H:%M:%SZ)"
stale_ts="$(date -u -d "@$((DEVICE_NIGHTLY_NOW_EPOCH - 48 * 3600))" +%Y-%m-%dT%H:%M:%SZ)"

# 1. No completed runs on main -> no issue calls.
echo '{"workflow_runs":[]}' >"$tmp/runs.json"
rm -f "$tmp/gh-calls"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
if grep -q '^issue ' "$tmp/gh-calls"; then
  echo "expected no issue calls with zero completed runs" >&2
  exit 1
fi

# 2. Both lanes skipped in latest main run (disabled) -> no issue calls.
cat >"$tmp/runs.json" <<JSON
{"workflow_runs":[
  {"id":100,"event":"schedule","updated_at":"${stale_ts}","head_sha":"1111111111111111111111111111111111111111"}
]}
JSON
cat >"$tmp/jobs-100.json" <<'JSON'
{"jobs":[
  {"name":"cuda","conclusion":"skipped"},
  {"name":"levelzero","conclusion":"skipped"}
]}
JSON
rm -f "$tmp/gh-calls"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
if grep -q '^issue ' "$tmp/gh-calls"; then
  echo "expected no issue calls when both lanes are skipped" >&2
  exit 1
fi

# 3. Fresh verdict (2 hours ago) on cuda, stale verdict (48 hours ago) on levelzero.
cat >"$tmp/runs.json" <<JSON
{"workflow_runs":[
  {"id":100,"event":"schedule","updated_at":"${fresh_ts}","head_sha":"1111111111111111111111111111111111111111"},
  {"id":200,"event":"schedule","updated_at":"${stale_ts}","head_sha":"2222222222222222222222222222222222222222"}
]}
JSON
cat >"$tmp/jobs-100.json" <<JSON
{"jobs":[
  {"name":"cuda","conclusion":"success","completed_at":"${fresh_ts}"},
  {"name":"levelzero","conclusion":"cancelled","completed_at":"${fresh_ts}"}
]}
JSON
cat >"$tmp/jobs-200.json" <<JSON
{"jobs":[
  {"name":"cuda","conclusion":"success","completed_at":"${stale_ts}"},
  {"name":"levelzero","conclusion":"success","completed_at":"${stale_ts}"}
]}
JSON

rm -f "$tmp/gh-calls" "$tmp/open-issues.json"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
grep -Fq 'issue create --repo org/repo --title nightly device suite overdue: levelzero at aaaaaaaaaaaa' "$tmp/gh-calls" || {
  cat "$tmp/gh-calls" >&2
  exit 1
}
if grep -Fq 'issue create --repo org/repo --title nightly device suite overdue: cuda' "$tmp/gh-calls"; then
  echo "did not expect issue create for fresh cuda lane" >&2
  exit 1
fi

# 4. Existing open overdue issue: fresh cuda closes it, stale levelzero comments on it.
sig='This issue is opened or updated by `scripts/check-device-nightly-freshness.sh` from `.github/workflows/ci.yml`.'
cat >"$tmp/open-issues.json" <<JSON
[
  {"number":77,"title":"nightly device suite overdue: cuda at oldsha","body":"${sig}"},
  {"number":88,"title":"nightly device suite overdue: levelzero at oldsha","body":"${sig}"}
]
JSON
rm -f "$tmp/gh-calls"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
grep -Fq 'issue close 77 --repo org/repo' "$tmp/gh-calls"
grep -Fq 'issue comment 88 --repo org/repo' "$tmp/gh-calls"

# 5. Lane never had a verdict in the last 30 runs (all cancelled) -> opens overdue issue.
cat >"$tmp/jobs-200.json" <<JSON
{"jobs":[
  {"name":"cuda","conclusion":"success","completed_at":"${stale_ts}"},
  {"name":"levelzero","conclusion":"cancelled","completed_at":"${stale_ts}"}
]}
JSON
rm -f "$tmp/gh-calls" "$tmp/open-issues.json"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
grep -Fq 'none in the last 30 completed runs' "$tmp/gh-calls" || {
  cat "$tmp/gh-calls" >&2
  exit 1
}

# 6. Stale run(s) on main carrying no known lane jobs (empty jobs payload or
# renamed jobs across the window) must fail hard rather than silently exit 0.
cat >"$tmp/runs.json" <<JSON
{"workflow_runs":[
  {"id":100,"event":"schedule","updated_at":"${stale_ts}","head_sha":"1111111111111111111111111111111111111111"}
]}
JSON
echo '{"jobs":[]}' >"$tmp/jobs-100.json"
rm -f "$tmp/gh-calls" "$tmp/open-issues.json"
if bash "$here/check-device-nightly-freshness.sh" >/dev/null 2>"$tmp/err"; then
  echo "expected nonzero exit when completed run carries no lane jobs" >&2
  exit 1
fi
grep -Fq 'no completed main run in window named a device lane' "$tmp/err" || {
  cat "$tmp/err" >&2
  exit 1
}
if grep -q '^issue ' "$tmp/gh-calls"; then
  echo "expected no issue calls when lane discovery fails" >&2
  exit 1
fi

cat >"$tmp/runs.json" <<JSON
{"workflow_runs":[
  {"id":100,"event":"schedule","updated_at":"${fresh_ts}","head_sha":"1111111111111111111111111111111111111111"},
  {"id":200,"event":"schedule","updated_at":"${stale_ts}","head_sha":"2222222222222222222222222222222222222222"}
]}
JSON
echo '{"jobs":[]}' >"$tmp/jobs-100.json"
echo '{"jobs":[{"name":"renamed-lane","conclusion":"success"}]}' >"$tmp/jobs-200.json"
rm -f "$tmp/gh-calls"
if bash "$here/check-device-nightly-freshness.sh" >/dev/null 2>"$tmp/err"; then
  echo "expected nonzero exit when no run in window names a known lane" >&2
  exit 1
fi

# 7. Latest completed run carries no lane jobs ({"jobs":[]}), older run names
# active cuda lane (stale) and skipped levelzero lane -> walks older run for
# discovery and files overdue issue for cuda only.
cat >"$tmp/jobs-200.json" <<JSON
{"jobs":[
  {"name":"cuda","conclusion":"success","completed_at":"${stale_ts}"},
  {"name":"levelzero","conclusion":"skipped","completed_at":"${stale_ts}"}
]}
JSON
rm -f "$tmp/gh-calls" "$tmp/open-issues.json"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
grep -Fq 'issue create --repo org/repo --title nightly device suite overdue: cuda at aaaaaaaaaaaa' "$tmp/gh-calls" || {
  cat "$tmp/gh-calls" >&2
  exit 1
}
if grep -Fq 'issue create --repo org/repo --title nightly device suite overdue: levelzero' "$tmp/gh-calls"; then
  echo "did not expect issue create for skipped levelzero lane" >&2
  exit 1
fi

# 8. Verdict age uses the matched lane job's completed_at, not run updated_at:
# run 100 has fresh updated_at (2h ago), while cuda completed 48h ago (>36h)
# and levelzero completed 2h ago (<36h) -> overdue issue triggers for cuda.
cat >"$tmp/runs.json" <<JSON
{"workflow_runs":[
  {"id":100,"event":"schedule","updated_at":"${fresh_ts}","head_sha":"1111111111111111111111111111111111111111"}
]}
JSON
cat >"$tmp/jobs-100.json" <<JSON
{"jobs":[
  {"name":"cuda","conclusion":"success","completed_at":"${stale_ts}"},
  {"name":"levelzero","conclusion":"success","completed_at":"${fresh_ts}"}
]}
JSON
rm -f "$tmp/gh-calls" "$tmp/open-issues.json"
bash "$here/check-device-nightly-freshness.sh" >/dev/null
grep -Fq 'issue create --repo org/repo --title nightly device suite overdue: cuda at aaaaaaaaaaaa' "$tmp/gh-calls" || {
  cat "$tmp/gh-calls" >&2
  exit 1
}
grep -Fq '48 hours ago' "$tmp/gh-calls" || {
  cat "$tmp/gh-calls" >&2
  exit 1
}
if grep -Fq 'issue create --repo org/repo --title nightly device suite overdue: levelzero' "$tmp/gh-calls"; then
  echo "did not expect issue create for fresh levelzero lane" >&2
  exit 1
fi

echo "check-device-nightly-freshness: all cases passed"
