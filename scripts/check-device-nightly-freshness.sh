#!/usr/bin/env bash
# Check whether each enabled lane of .github/workflows/device-nightly.yml
# (cuda, levelzero) has completed a run on main within DEVICE_NIGHTLY_MAX_AGE_HOURS
# (default 36 hours). Called from report-main-hourly in .github/workflows/ci.yml
# so a dropped or stalled GitHub Actions cron slot does not leave main without
# hardware verdicts silently (#3780).
set -euo pipefail
shopt -s inherit_errexit

repo="${GITHUB_REPOSITORY:?}"
sha="${GITHUB_SHA:?}"
run_id="${GITHUB_RUN_ID:?}"
server="${GITHUB_SERVER_URL:-https://github.com}"
run_url="${server}/${repo}/actions/runs/${run_id}"
workflow=device-nightly.yml
max_age_hours="${DEVICE_NIGHTLY_MAX_AGE_HOURS:-36}"
now_epoch="${DEVICE_NIGHTLY_NOW_EPOCH:-$(date -u +%s)}"
cutoff_epoch=$((now_epoch - max_age_hours * 3600))

signature='This issue is opened or updated by `scripts/check-device-nightly-freshness.sh` from `.github/workflows/ci.yml`.'

# Completed non-PR runs on main (newest first).
runs_json="$(gh api "repos/${repo}/actions/workflows/${workflow}/runs?branch=main&status=completed&per_page=30")"
mapfile -t main_runs < <(
  jq -r '.workflow_runs[] | select(.event != "pull_request") | "\(.id) \(.updated_at) \(.head_sha)"' <<<"$runs_json"
)

if [ "${#main_runs[@]}" -eq 0 ]; then
  echo "device-nightly freshness: no completed non-PR runs on main"
  exit 0
fi

# Cache jobs JSON per run id so we never fetch the same run twice.
declare -A jobs_cache=()
fetch_jobs() {
  local id="$1"
  if [ -z "${jobs_cache[$id]+x}" ]; then
    jobs_cache[$id]="$(gh api "repos/${repo}/actions/runs/${id}/jobs?per_page=100")"
  fi
  printf '%s' "${jobs_cache[$id]}"
}

# Determine active lanes. On main, device-nightly.yml skips a lane job only
# when its runner variable is empty, so any lane whose job in the latest
# completed main run is not skipped is currently enabled.
enabled_lanes=()
if [ -n "${DEVICE_NIGHTLY_LANES:-}" ]; then
  read -r -a enabled_lanes <<<"$DEVICE_NIGHTLY_LANES"
else
  read -r latest_id _ _ <<<"${main_runs[0]}"
  latest_jobs="$(fetch_jobs "$latest_id")"
  for lane in cuda levelzero; do
    conc="$(jq -r --arg l "$lane" '
      [.jobs[] | select(.name == $l)] | first | .conclusion // "skipped"
    ' <<<"$latest_jobs")"
    if [ "$conc" != "skipped" ]; then
      enabled_lanes+=("$lane")
    fi
  done
fi

if [ "${#enabled_lanes[@]}" -eq 0 ]; then
  echo "device-nightly freshness: no device lanes enabled"
  exit 0
fi

# Find the most recent run whose job for `lane` completed with a verdict
# (success or failure; skipped/cancelled jobs are not verdicts).
# Prints "<updated_epoch> <run_id> <head_sha> <conclusion>" or empty.
latest_verdict() {
  local lane="$1" entry id updated head conclusion jobs_json epoch
  for entry in "${main_runs[@]}"; do
    read -r id updated head <<<"$entry"
    [ -n "$id" ] || continue
    jobs_json="$(fetch_jobs "$id")"
    conclusion="$(jq -r --arg l "$lane" '
      [.jobs[] | select(.name == $l and (.conclusion == "success" or .conclusion == "failure"))]
      | first | .conclusion // empty
    ' <<<"$jobs_json")"
    if [ -n "$conclusion" ]; then
      epoch="$(date -u -d "$updated" +%s)"
      echo "$epoch $id $head $conclusion"
      return 0
    fi
  done
}

tracked_issue() {
  local prefix="$1"
  gh issue list --repo "$repo" --state open --search "\"${prefix}\" in:title" \
    --json number,title,body --jq "
      .[] | select(.title | startswith(\"${prefix}\"))
          | select(.body | contains(\"${signature}\"))
          | .number" | head -n 1
}

for lane in "${enabled_lanes[@]}"; do
  prefix="nightly device suite overdue: ${lane}"
  verdict="$(latest_verdict "$lane" || true)"
  existing="$(tracked_issue "$prefix" || true)"

  if [ -n "$verdict" ]; then
    read -r v_epoch v_run v_sha v_conc <<<"$verdict"
    if [ "$v_epoch" -ge "$cutoff_epoch" ]; then
      echo "device-nightly freshness: ${lane} is fresh (run ${v_run}, ${v_conc}, age $(( (now_epoch - v_epoch) / 3600 ))h)"
      if [ -n "$existing" ]; then
        gh issue close "$existing" --repo "$repo" --comment "The nightly \`${lane}\` device suite produced a fresh verdict on main at \`${v_sha}\` (\`${v_conc}\`).

- Run: ${server}/${repo}/actions/runs/${v_run}

Closed by \`scripts/check-device-nightly-freshness.sh\`."
        echo "closed #${existing}"
      fi
      continue
    fi
    age_h="$(( (now_epoch - v_epoch) / 3600 ))"
    last_line="- Last verdict on main: \`${v_sha}\` (\`${v_conc}\`, ${age_h} hours ago, ${server}/${repo}/actions/runs/${v_run})"
  else
    last_line="- Last verdict on main: none in the last 30 completed runs of \`${workflow}\`"
  fi

  body="The nightly \`${lane}\` device suite has produced no verdict on main in more than ${max_age_hours} hours (checked at \`${sha}\`).

- Hourly check run: ${run_url}
${last_line}

GitHub Actions can delay or drop scheduled cron runs of \`${workflow}\`. Trigger \`workflow_dispatch\` or check runner availability so main does not go unverified on real hardware.

${signature}"

  comment="The nightly \`${lane}\` device suite is still overdue at \`${sha}\` (threshold ${max_age_hours} hours).

- Hourly check run: ${run_url}
${last_line}"

  if [ -n "$existing" ]; then
    gh issue comment "$existing" --repo "$repo" --body "$comment"
    echo "commented on #${existing}"
  else
    gh issue create --repo "$repo" --title "${prefix} at ${sha:0:12}" --body "$body" \
      --label "area:ci" --label "hw:${lane}"
  fi
done
