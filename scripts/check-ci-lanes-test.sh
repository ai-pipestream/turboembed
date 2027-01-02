#!/usr/bin/env bash
set -euo pipefail
checker="$(dirname "$0")/check-ci-lanes.sh"
lanes=(shortcuts lint proto pages bench-throughput gate-tests test fuzz features changes backends-linux backends-macos backends-macos-abandoned
       backends-macos-retry java-jni parity static-parity windows-lint windows-test windows-fuzz windows-core windows-cuda)
# The two that run only when backends-macos never got a runner (#3104).
second=(backends-macos-abandoned backends-macos-retry)
# The lanes below must be exactly the check job's needs in ci.yml: a lane
# added or renamed there without a matching case here would be untested.
workflow="$(dirname "$0")/../.github/workflows/ci.yml"
needs=$(awk '/^  check:/{f=1} f && /needs: \[/{print; exit}' "$workflow" | sed 's/.*\[//; s/\].*//; s/,/\n/g' | sed 's/^ *//; s/ *$//' | sort)
listed=$(printf '%s\n' "${lanes[@]}" | sort)
if [[ "$needs" != "$listed" ]]; then
  echo "check.needs in ci.yml and the lanes tested here differ:" >&2
  diff <(echo "$needs") <(echo "$listed") >&2 || true
  exit 1
fi
baseline=$(printf '%s\n' "${lanes[@]}" | jq -Rn '[inputs | {key: ., value: {result:"success"}}] | from_entries')
baseline=$(jq '.["backends-macos-abandoned"].result = "skipped" | .["backends-macos-retry"].result = "skipped"' <<< "$baseline")
baseline=$(jq '.proto.outputs.pages = "true"' <<< "$baseline")
cases=0
check() {
  local event=$1 lane=$2 result=$3 expected=$4 outputs=${5:-'{}'} also=${6:-.} actual fixture
  fixture=$(jq --arg lane "$lane" --arg result "$result" --argjson outputs "$outputs" '
    .[$lane].result = $result |
    .changes.outputs = ({lanes:"[]", packages:"[]", ordinary:"false", features:"false", linux:"false", macos:"false", windows:"false"} + $outputs)
  ' <<< "$baseline" | jq "$also")
  if bash "$checker" "$fixture" "$event" >/dev/null 2>&1; then actual=pass; else actual=fail; fi
  if [[ "$actual" != "$expected" ]]; then
    echo "$event $lane=$result selectors=$outputs and $also expected $expected, got $actual" >&2
    exit 1
  fi
  cases=$((cases + 1))
}
for event in pull_request merge_group schedule workflow_dispatch; do
  check "$event" lint success pass
  for lane in shortcuts changes lint; do check "$event" "$lane" skipped fail; done
  check "$event" gate-tests cancelled fail
  for result in skipped failure cancelled; do check "$event" pages "$result" fail; done
  check "$event" pages success fail '{}' 'del(.proto.outputs.pages)'
  check "$event" pages success fail '{}' '.proto.outputs.pages = "maybe"'
  check "$event" pages skipped fail '{}' '.proto.outputs.pages = false'
  if [[ $event == pull_request || $event == merge_group ]]; then
    check "$event" pages skipped pass '{}' '.proto.outputs.pages = "false"'
  else
    check "$event" pages skipped fail '{}' '.proto.outputs.pages = "false"'
  fi
done
for lane in proto bench-throughput gate-tests; do check merge_group "$lane" skipped fail; done
for lane in test fuzz features java-jni parity static-parity windows-lint windows-test windows-fuzz windows-core windows-cuda; do
  check merge_group "$lane" skipped pass
done
for event in schedule workflow_dispatch; do
  for lane in "${lanes[@]}"; do
    if [[ " ${second[*]} " == *" $lane "* ]]; then check "$event" "$lane" skipped pass; else check "$event" "$lane" skipped fail; fi
  done
done
for lane in proto bench-throughput gate-tests test fuzz features java-jni parity static-parity windows-lint windows-test windows-fuzz windows-core windows-cuda; do
  check pull_request "$lane" skipped pass
done
check pull_request pages skipped pass '{}' '.proto = {result:"skipped"}'
check pull_request pages skipped fail '{"lanes":"[\"proto\"]"}' '.proto = {result:"skipped"}'
check pull_request test failure fail
check pull_request gate-tests skipped fail '{"workflow":"true"}'
check pull_request test skipped fail '{"ordinary":"true"}'
check pull_request features skipped fail '{"features":"true"}'
check pull_request fuzz skipped fail '{"packages":"[\"turbo-fuzz\"]"}'
check pull_request bench-throughput skipped fail '{"packages":"[\"turbo-bench\"]"}'
check pull_request proto skipped fail '{"lanes":"[\"proto\"]"}'
check pull_request java-jni skipped fail '{"lanes":"[\"java\"]"}'
check pull_request static-parity skipped fail '{"lanes":"[\"static\"]"}'
# Windows lanes are hourly only: a pull request or the queue never requires
# them, even when the change selects Windows.
for event in pull_request merge_group; do check "$event" windows-cuda skipped pass '{"windows":"true"}'; done
check merge_group backends-linux skipped pass
check merge_group backends-linux skipped fail '{"linux":"true"}'
for flag in true false; do
  check pull_request backends-linux skipped pass "$(jq -cn --arg flag "$flag" '{linux:$flag}')"
  check pull_request backends-linux skipped fail "$(jq -cn --arg flag "$flag" '{linux:$flag,lanes:(["backend-linux"]|tojson)}')"
done
# backends-macos is an eval lane on the hourly run: a pull request or the
# queue never requires it, even when it is selected, and the hourly run does.
for flag in true false; do
  check merge_group backends-macos skipped pass "$(jq -cn --arg flag "$flag" '{macos:$flag}')"
  check pull_request backends-macos skipped pass "$(jq -cn --arg flag "$flag" '{macos:$flag,lanes:(["backend-macos"]|tojson)}')"
done
for event in schedule workflow_dispatch; do check "$event" backends-macos skipped fail '{"macos":"true"}'; done
for event in merge_group pull_request schedule workflow_dispatch; do
  for os in linux macos windows; do
    check "$event" lint success fail "$(jq -cn --arg os "$os" '{($os):null}')"
    check "$event" lint success fail "$(jq -cn --arg os "$os" '{($os):"invalid"}')"
  done
done
check pull_request test skipped fail '{"packages":null}'
check pull_request test skipped fail '{"lanes":"not JSON"}'
check merge_group windows-cuda skipped pass '{"windows":"true"}'
for output in '{"lanes":"null"}' '{"packages":"null"}' '{"ordinary":"123"}' '{"features":"123"}'; do
  check pull_request lint success fail "$output"
done
check push lint success fail

# Reuse (docs/ci-shortcuts.md). reused <JSON list> sets the shortcuts
# job's output for check's fixture.
reused() {
  jq -nc --arg list "$1" '".shortcuts.outputs.reused = \($list | tojson) | .shortcuts.outputs.reused_from = \"7 8\""' | jq -r .
}
# The queue only, and only the lanes the config allows.
for lane in lint gate-tests; do
  check merge_group "$lane" skipped pass '{}' "$(reused "[\"$lane\"]")"
  check merge_group "$lane" failure fail '{}' "$(reused "[\"$lane\"]")"
  for event in pull_request schedule workflow_dispatch; do
    check "$event" "$lane" skipped fail '{}' "$(reused "[\"$lane\"]")"
  done
done
check merge_group backends-linux skipped pass '{"linux":"true"}' "$(reused '["backends-linux"]')"
check merge_group backends-linux skipped fail '{"linux":"true"}' "$(reused '["lint"]')"
for lane in proto bench-throughput changes shortcuts windows-lint; do
  check merge_group "$lane" failure fail '{}' "$(reused "[\"$lane\"]")"
done
for lane in proto bench-throughput changes shortcuts; do
  check merge_group "$lane" skipped fail '{}' "$(reused "[\"$lane\"]")"
done
# A list the checker cannot read fails, even with every lane passed.
for list in 'not JSON' '{"a":1}' '[1]' 'null'; do
  check merge_group lint success fail '{}' "$(reused "$list")"
done

# backends-macos with no runner (#3104): the second attempt's result is
# the lane's, and only when the first never got a runner.
abandoned() { # <probe result> <abandoned output> <retry result>
  jq -nc --arg probe "$1" --arg out "$2" --arg retry "$3" '
    "(.[\"backends-macos-abandoned\"] = {result: \($probe | tojson), outputs: {abandoned: \($out | tojson)}})
     | .[\"backends-macos-retry\"].result = \($retry | tojson)"' | jq -r .
}
for event in merge_group schedule pull_request; do
  outputs='{"macos":"true","lanes":"[\"backend-macos\"]"}'
  for first in cancelled abandoned; do
    check "$event" backends-macos "$first" pass "$outputs" "$(abandoned success true success)"
    for retry in failure cancelled skipped; do
      check "$event" backends-macos "$first" fail "$outputs" "$(abandoned success true "$retry")"
    done
    # It got a runner (or the probe could not tell): the cancel stands.
    check "$event" backends-macos "$first" fail "$outputs" "$(abandoned success false skipped)"
    check "$event" backends-macos "$first" fail "$outputs" "$(abandoned success false success)"
    check "$event" backends-macos "$first" fail "$outputs" "$(abandoned failure true success)"
    check "$event" backends-macos "$first" fail "$outputs" "$(abandoned skipped true success)"
    check "$event" backends-macos "$first" fail "$outputs"
  done
  # A first attempt that failed is never replaced.
  check "$event" backends-macos failure fail "$outputs" "$(abandoned success true success)"
  check "$event" backends-macos success pass "$outputs"
done

bash "$(dirname "$0")/ci-runner-abandoned-condition-test.sh" "$workflow" backends-macos-abandoned backends-macos

# check's own `if:`, evaluated for every event, lane outcome and workflow
# cancellation. A run that is not cancelled reaches the checker whatever
# its lanes concluded. A pull request run cancelled by a newer push does
# not wait for a runner: GitHub ends its check as cancelled, which never
# passes. A draft runs no lane and no check. Only the names and operators translated below are understood;
# anything else in the condition fails here.
condition=$(awk '$0 == "  check:" {f=1; next} f && /^  [^ ]/ {exit} f && /^    if: / {sub(/^    if: /, ""); print; exit}' "$workflow")
condition=${condition#\"}
condition=${condition%\"}
program=$(jq -enr --arg condition "$condition" --arg q "'" '
  {"always()": "true", "cancelled()": "$cancelled", "!cancelled()": "($cancelled | not)",
   "success()": "$success", "!success()": "($success | not)", "failure()": "$failure",
   "!failure()": "($failure | not)", "github.event_name": "$event",
   "!github.event.pull_request.draft": "($draft | not)",
   "==": "==", "!=": "!=", "&&": "and", "||": "or", "(": "(", ")": ")"} as $words
  | [$condition | scan("!?[a-z]+\\(\\)|github\\.event_name|!github\\.event\\.pull_request\\.draft|\($q)[a-z_]+\($q)|==|!=|&&|\\|\\||[()]|[^ ()]+")]
  | if length == 0 then error("check has no if: condition") else . end
  | map(if test("^\($q)[a-z_]+\($q)$") then .[1:-1] | tojson
        else $words[.] // error("unsupported token in check condition: \(.)") end)
  | join(" ")') || { echo "Unexpected check condition in $workflow: $condition" >&2; exit 1; }
conditions=0
for event in pull_request draft merge_group schedule workflow_dispatch; do
  draft=false
  if [[ $event == draft ]]; then event=pull_request draft=true; fi
  for workflow_cancelled in false true; do
    # success() and failure() as GitHub gives them to a job: no lane failed
    # and the run goes on, or some lane failed. A lane cancelled on its own
    # (job timeout, no macOS runner) gives neither.
    for lanes in passed failed cancelled; do
      success=false failure=false
      if [[ $lanes == passed && $workflow_cancelled == false ]]; then success=true; fi
      if [[ $lanes == failed ]]; then failure=true; fi
      expected=true
      if [[ $workflow_cancelled == true && $event == pull_request || $draft == true ]]; then expected=false; fi
      runs=$(jq -n --arg event "$event" --argjson cancelled "$workflow_cancelled" --argjson draft "$draft" \
        --argjson success "$success" --argjson failure "$failure" "$program")
      if [[ $runs != "$expected" ]]; then
        echo "check condition for $event (draft $draft), lanes $lanes, workflow cancelled=$workflow_cancelled: expected $expected, got $runs" >&2
        exit 1
      fi
      conditions=$((conditions + 1))
    done
  done
done
echo "$conditions check condition cases passed"

# The second attempt runs what the first does: the two jobs' steps in
# ci.yml are the same lines.
steps_of() {
  # A step line is indented six spaces or more; the first other line that
  # is not blank ends the job's steps.
  awk -v job="  $1:" '$0 == job {f=1; next} f && $0 == "    steps:" {s=1; next}
    s && $0 == "" {next} s && $0 !~ /^      / {exit} s {print}' "$workflow"
}
first_steps=$(steps_of backends-macos)
if [[ -z "$first_steps" || "$first_steps" != "$(steps_of backends-macos-retry)" ]]; then
  echo "the steps of backends-macos and backends-macos-retry in ci.yml differ" >&2
  diff <(echo "$first_steps") <(steps_of backends-macos-retry) >&2 || true
  exit 1
fi

# backends-macos is the hourly eval lane. The check job waits on every job
# in its needs, so a pull request or queue run that started backends-macos
# would wait on a hosted macOS runner again even though no gate requires it.
macos_if=$(awk -v job="  backends-macos:" '$0 == job {f=1; next} f && /^  [^ ]/ {exit}
  f && $0 == "    if: >-" {c=1; next} c && /^      / {sub(/^      /, ""); printf "%s ", $0; next} c {exit}' "$workflow")
expected_if="github.event_name != 'pull_request' && github.event_name != 'merge_group' && needs.changes.outputs.macos == 'true' "
if [[ "$macos_if" != "$expected_if" ]]; then
  echo "backends-macos must run only on the hourly run and by hand; its condition in ci.yml is: $macos_if" >&2
  exit 1
fi

# The Windows lanes are hourly only, like backends-macos: check waits on
# every job in its needs, so a gated run that started one would wait on a
# hosted Windows runner again.
job_if() {
  awk -v job="  $1:" '$0 == job {f=1; next} f && /^  [^ ]/ {exit} f && /^    if: / {sub(/^    if: /, ""); print; exit}' "$workflow"
}
hourly="(github.event_name == 'schedule' || github.event_name == 'workflow_dispatch')"
for job in windows-lint windows-test windows-fuzz windows-core windows-cuda; do
  if [[ $(job_if "$job") != "$hourly"* ]]; then
    echo "$job must run only on the hourly run and by hand; its condition in ci.yml is: $(job_if "$job")" >&2
    exit 1
  fi
done

# Only ready pull requests into main run these lanes. A draft runs no lane
# and no check, and every pull request into develop runs only compile.yml:
# the full suite runs on develop after the merge.
pr_trigger=$(awk '$0 == "on:" {f=1; next} f && /^[^ #]/ {exit}
  f && $0 == "  pull_request:" {p=1; next} p && /^    / {print; next} p {exit}' "$workflow")
if [[ $pr_trigger != $'    branches: [main]\n    types: [opened, synchronize, reopened, ready_for_review]' ]]; then
  echo "ci.yml must run on ready pull requests into main only; its pull_request trigger is: $pr_trigger" >&2
  exit 1
fi
no_draft="github.event_name != 'pull_request' || !github.event.pull_request.draft"
for job in changes shortcuts; do
  if [[ $(job_if "$job") != "$no_draft" ]]; then
    echo "$job must skip drafts; its condition in ci.yml is: $(job_if "$job")" >&2
    exit 1
  fi
done
workflows="$(dirname "$workflow")"
[[ $(grep -Fx -c '    branches: [develop]' "$workflows/compile.yml") == 1 ]]
! grep -E '^    if:' "$workflows/compile.yml" >/dev/null
grep -Fx '        run: cargo check --locked --workspace --all-targets' "$workflows/compile.yml" >/dev/null
# A newer full run on develop cancels the older one; main's hourly runs
# never cancel each other.
grep -Fx "  cancel-in-progress: \${{ github.event_name == 'pull_request' || github.ref == 'refs/heads/develop' }}" "$workflow" >/dev/null
# and a develop run cancelled that way files no tracked issue.
job_if report-main-hourly | grep -F "(github.ref == 'refs/heads/main' || github.ref == 'refs/heads/develop' && !cancelled())" >/dev/null
# Each push to develop starts the full run, the same lanes as the hourly
# run on main.
grep -Fx '    branches: [develop]' "$workflows/develop.yml" >/dev/null
grep -F 'gh workflow run ci.yml --repo "$REPO" --ref develop' "$workflows/develop.yml" >/dev/null

# Only merge groups can request the reserved pool. An unset pool leaves
# the queue on the general Linux runners, then hosted Ubuntu.
job_runner() {
  awk -v job="  $1:" '$0 == job {f=1; next} f && /^  [^ ]/ {exit} f && /^    runs-on: / {sub(/^    runs-on: /, ""); print; exit}' "$workflow"
}
self_hosted="vars.TURBO_CI_LINUX && fromJSON(vars.TURBO_CI_LINUX) || 'ubuntu-24.04' }}"
merge_pool="github.event_name == 'merge_group' && vars.TURBO_CI_MERGE && fromJSON(vars.TURBO_CI_MERGE)"
pr_gate="github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository && vars.TURBO_CI_PR_GATE && fromJSON(vars.TURBO_CI_PR_GATE)"
# TURBO_CI_POOL, the one shared pool, comes first wherever it applies,
# and never for a fork's pull request.
pool="vars.TURBO_CI_POOL && (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) && fromJSON(vars.TURBO_CI_POOL)"
# Only same-repository PRs can use the short-job pool. Setup has a
# hosted fallback even when the hourly pool is configured.
for job in changes shortcuts; do
  if [[ $(job_runner "$job") != "\${{ $pool || $merge_pool || $pr_gate || 'ubuntu-24.04' }}" ]]; then
    echo "$job must select the merge pool, same-repository PR gate pool or hosted Ubuntu" >&2
    exit 1
  fi
done
if [[ $(job_runner check) != "\${{ $pool || $merge_pool || $pr_gate || github.event_name != 'pull_request' && $self_hosted" ]]; then
  echo "check must select the merge, same-repository PR gate or hourly pool with a hosted fallback" >&2
  exit 1
fi
for job in lint bench-throughput gate-tests; do
  if [[ $(job_runner "$job") != "\${{ $pool || $merge_pool || github.event_name != 'pull_request' && $self_hosted" ]]; then
    echo "$job must prefer TURBO_CI_MERGE only for merge groups; ci.yml has: $(job_runner "$job")" >&2
    exit 1
  fi
done
pr_pool="github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository && vars.TURBO_CI_PR && fromJSON(vars.TURBO_CI_PR)"
# java-jni, parity and static-parity need no Docker and follow the test lanes.
for job in test fuzz features java-jni parity static-parity; do
  if [[ $(job_runner "$job") != "\${{ $pool || $pr_pool || github.event_name != 'pull_request' && $self_hosted" ]]; then
    echo "$job must limit TURBO_CI_POOL and TURBO_CI_PR to same-repository PRs and TURBO_CI_LINUX to non-PR runs; ci.yml has: $(job_runner "$job")" >&2
    exit 1
  fi
done

# A failing preflight must prevent compilation, including the queue's
# library tests. A condition with cancelled() loses the implicit success().
job_body() {
  awk -v job="  $1:" '$0 == job {f=1; next} f && /^  [^ ]/ {exit} f' "$workflow"
}
job_body changes | grep -F 'cargo fmt --all --check' >/dev/null
job_body changes | grep -F -- '--test bench/tests/tree/line_limit.rs' >/dev/null
for job in lint gate-tests; do
  job_body "$job" | grep -Fx '    needs: [changes, shortcuts]' >/dev/null
  if job_body "$job" | grep -E '^    if:.*(cancelled|failure|always)\(' >/dev/null; then
    echo "$job must require successful preflight" >&2
    exit 1
  fi
done
# Self-hosted job containers get no Docker socket.
for job in java-jni parity static-parity; do
  if job_body "$job" | grep -E 'docker' >/dev/null; then
    echo "$job runs on self-hosted runners and must not use Docker" >&2
    exit 1
  fi
done
# With TURBO_CI_POOL any CI runner takes these jobs, and a runner image need
# not carry Python: of the images the hosts run, only the one with the extra
# build tools does (.github/runner/README.md). So a job the pool can take
# gets its Python from uv, as lint and test do: `uv run --managed-python`
# puts its own python3 on the PATH of what it runs, and an environment uv
# made has its own under bin/. A bare `python3 scripts/pr-tests.py` ends on
# such a runner with `python3: command not found`.
commands() { # stdin: step or script lines; prints each command on one line, without comments
  awk '/^[[:space:]]*#/ {next}
    /\\$/ {sub(/\\$/, ""); held = held $0; next}
    {print held $0; held = ""}
    END {if (held != "") print held}'
}
runner_python() { # stdin: step or script lines; prints the commands that call the runner's own Python
  commands | awk -v name=python 'index($0, "uv run ") {next}
    { line = $0; sub(/^[[:space:]]*(- )?(run:)?[[:space:]]*/, "", line)
      n = split(line, word, /[[:space:]]+/); hit = 0
      for (i = 1; i <= n; i++) {
        w = word[i]; gsub(/["\047]/, "", w)
        if (w == name || w == name "3" || (i == 1 && w ~ /\.py$/)) hit = 1
      }
      if (hit) print }'
}
pool_jobs=$(awk '/^  [A-Za-z0-9_-]+:$/ {job = $1; sub(/:$/, "", job)} /^    runs-on: / && index($0, "vars.TURBO_CI_POOL") {print job}' "$workflow")
if [[ $(wc -w <<< "$pool_jobs") -lt 12 ]]; then
  echo "expected the twelve jobs of the shared pool in ci.yml, found: $pool_jobs" >&2
  exit 1
fi
for job in $pool_jobs; do
  body=$(job_body "$job")
  bare=$(runner_python <<< "$body")
  if [[ -n $bare ]]; then
    echo "$job can run on any runner of the shared pool and must take its Python from uv, not from the runner image:" >&2
    echo "$bare" >&2
    exit 1
  fi
  # The shell scripts a step starts without uv, read the same way.
  for script in $(commands <<< "$body" | awk 'index($0, "uv run ") {next} {print}' | grep -oE 'scripts/[A-Za-z0-9_./-]+\.sh' | sort -u); do
    bare=$(runner_python < "$(dirname "$0")/../$script")
    if [[ -n $bare ]]; then
      echo "$job starts $script without uv, and the script calls the runner's own Python:" >&2
      echo "$bare" >&2
      exit 1
    fi
  done
  # uv itself comes from the setup step, before the first step that calls it.
  uv_at=$(awk '/^[[:space:]]*#/ {next} /(^|[[:space:]])uv (run|venv|pip) / {print NR; exit}' <<< "$body")
  setup_at=$(grep -nF -- '- uses: astral-sh/setup-uv@' <<< "$body" | head -n 1 | cut -d: -f1 || true)
  if [[ -n $uv_at && ( -z $setup_at || $setup_at -gt $uv_at ) ]]; then
    echo "$job calls uv before a step that sets it up" >&2
    exit 1
  fi
done
# The lint job runs its checks through scripts/lane-lint.sh, as a machine
# does (docs/ci-shortcuts.md); the tree suites run there, once.
tree='-p turbo-bench -p turbo-pins --test tree'
lane_lint="$(dirname "$0")/lane-lint.sh"
job_body lint | grep -Fx '        run: scripts/lane-lint.sh' >/dev/null
[[ $(cat "$workflow" "$lane_lint" | grep -Fc -- "$tree") == 1 ]]
grep -F 'scripts/test-in-scratch.sh' "$lane_lint" | grep -F -- "$tree" >/dev/null
grep -Fx 'rmdir "$TEST_SCRATCH"' "$lane_lint" >/dev/null
# A machine has no workflow `env:`, so each lane script a machine runs sets
# every variable of it itself, and a warning fails there as it does in CI.
workflow_env=$(awk '/^env:$/ {on = 1; next} on && /^[^ #]/ {exit} on && /^  [A-Z_]+:/ {sub(/^  /, ""); sub(/: /, "="); gsub(/"/, ""); print}' "$workflow")
[[ $workflow_env == $'CARGO_TERM_COLOR=always\nRUSTFLAGS=-D warnings\nCARGO_PROFILE_DEV_DEBUG=0' ]]
for lane in lint gate-tests; do
  grep -Fx "export RUSTFLAGS='-D warnings' CARGO_PROFILE_DEV_DEBUG=0" "$(dirname "$0")/lane-$lane.sh" >/dev/null
  grep -Fx 'unset CARGO_ENCODED_RUSTFLAGS' "$(dirname "$0")/lane-$lane.sh" >/dev/null
done

# proto and backends-linux go to TURBO_CI_LINUX_FULL off pull requests, and
# that image's CUDA toolkit is the one backends-linux builds against.
for job in proto backends-linux; do
  if [[ $(job_runner "$job") != "\${{ github.event_name != 'pull_request' && vars.TURBO_CI_LINUX_FULL && fromJSON(vars.TURBO_CI_LINUX_FULL) || 'ubuntu-24.04' }}" ]]; then
    echo "$job must run on TURBO_CI_LINUX_FULL in the queue and the hourly run only; ci.yml has: $(job_runner "$job")" >&2
    exit 1
  fi
done
dockerfile="$(dirname "$0")/../.github/runner/Dockerfile"
image_cuda=$(sed -n 's/^ARG CUDA_PACKAGE=//p' "$dockerfile")
lane_cuda=$(awk '$0 == "  backends-linux:" {f=1; next} f && /^  [^ ]/ {exit} f && /CUDA_PACKAGE: / {gsub(/[" ]/, ""); sub(/CUDA_PACKAGE:/, ""); print; exit}' "$workflow")
if [[ -z $image_cuda || $image_cuda != "$lane_cuda" ]]; then
  echo "the runner image installs CUDA ${image_cuda:-nothing}, backends-linux builds against ${lane_cuda:-nothing}" >&2
  exit 1
fi

# The shortcuts job carries a GitHub CLI fallback for merge-group runners
# without gh: without the step the next step fails with
# `gh: command not found`. Words alone cannot pin it: a commented digest
# check, or a guard that lost its exit, keeps every word and still passes
# a reader. So the lane test runs the step's own script with stub tools,
# and pins what a run cannot show: the step's condition, its place before
# the step that spends the token, and that the job itself carries no env.
shortcuts_body=$(job_body shortcuts)
gh_step=$(printf '%s\n' "$shortcuts_body" | awk '/Provide the GitHub CLI on runners without it/ {step=1} step && /^      - / && !/Provide the GitHub CLI/ {exit} step')
if [[ -z "$gh_step" ]]; then
  echo "shortcuts has no GitHub CLI fallback step" >&2
  exit 1
fi
if printf '%s\n' "$shortcuts_body" | grep -Fx '    env:' >/dev/null; then
  echo "the shortcuts job must have no env of its own: the token stays on the step that spends it" >&2
  exit 1
fi
gh_if=$(printf '%s\n' "$gh_step" | awk '/^        if: / {sub(/^        if: /, ""); print; exit}')
if [[ "$gh_if" != "github.event_name == 'merge_group'" ]]; then
  echo "the GitHub CLI fallback step must run for merge groups only; its condition is: $gh_if" >&2
  exit 1
fi
gh_at=$(printf '%s\n' "$shortcuts_body" | grep -nF 'Provide the GitHub CLI on runners without it' | cut -d: -f1 || true)
decide_at=$(printf '%s\n' "$shortcuts_body" | grep -nF 'scripts/ci-shortcuts.sh' | cut -d: -f1 || true)
if [[ -z "$gh_at" || -z "$decide_at" || "$gh_at" -gt "$decide_at" ]]; then
  echo "the GitHub CLI fallback step must come before the step that runs scripts/ci-shortcuts.sh" >&2
  exit 1
fi
gh_body=$(printf '%s\n' "$gh_step" | awk '/^        run: \|/ {body=1; next} body && /^ *#/ {next} body && /^          / {sub(/^          /, ""); print; next} body && /^$/ {print; next} body {exit}')
if [[ -z "$gh_body" ]]; then
  echo "the GitHub CLI fallback step has no runnable body" >&2
  exit 1
fi
gh_probe=$(mktemp -d)
trap 'rm -rf "$gh_probe"' EXIT
printf '%s\n' "$gh_body" > "$gh_probe/step.sh"
# A tool room without gh: the step must bring the CLI itself. Each case
# gets symlinks to the runner's own tools, stubs for uname and curl, and
# (the third case only) a gh to find. Nothing here reaches the network:
# the only download the step knows is the curl stub.
gh_tools() {
  local bin=$1 tool real
  mkdir -p "$bin"
  for tool in bash mktemp mkdir rm tar gzip sha256sum; do
    real=$(command -v "$tool") || { echo "the lane test needs $tool on its runner" >&2; exit 1; }
    ln -s "$real" "$bin/$tool"
  done
}
gh_run() { # <case dir>: run the step with scratch dirs, print its exit code
  local dir=$1 code=0
  (export PATH="$dir/bin" RUNNER_TEMP="$dir/temp" GITHUB_PATH="$dir/path" CALL_LOG="$dir/calls"
   mkdir -p "$RUNNER_TEMP"
   bash -e "$gh_probe/step.sh" >"$dir/stdout" 2>"$dir/stderr") || code=$?
  echo "$code"
}
gh_stub_uname() { # <bin dir> <arch>: uname answers -m only, and fails anything else
  cat > "$1/uname" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "-m" ]]; then echo "$2"; else echo "unexpected uname call: \$*" >&2; exit 1; fi
EOF
  chmod +x "$1/uname"
}
gh_stub_recorder() { # <bin dir>: curl records its call and fetches nothing
  cat > "$1/curl" <<'EOF'
#!/usr/bin/env bash
echo "curl $*" >> "$CALL_LOG"
EOF
  chmod +x "$1/curl"
}
# Case one: a foreign architecture stops before the download.
arch_case=$gh_probe/arch
gh_tools "$arch_case/bin"
gh_stub_uname "$arch_case/bin" aarch64
gh_stub_recorder "$arch_case/bin"
if [[ $(gh_run "$arch_case") != 1 ]]; then
  echo "the fallback must exit 1 on aarch64; its stderr was:" >&2
  cat "$arch_case/stderr" >&2
  exit 1
fi
if ! grep -F 'aarch64' "$arch_case/stderr" >/dev/null; then
  echo "the fallback must name the runner architecture on aarch64" >&2
  exit 1
fi
if [[ -s "$arch_case/calls" ]]; then
  echo "the fallback must not download on aarch64" >&2
  exit 1
fi
if [[ -s "$arch_case/path" ]]; then
  echo "a stopped fallback must not reach the path" >&2
  exit 1
fi
# Case two: bytes outside the digest are refused before they reach the
# path. The stub serves a working archive with the wrong content, so only
# the digest stands between the download and the path. The stub must run
# to the end: without that check a step that never downloads would pass
# the refusal.
digest_case=$gh_probe/digest
gh_tools "$digest_case/bin"
gh_stub_uname "$digest_case/bin" x86_64
cat > "$digest_case/bin/curl" <<'EOF'
#!/usr/bin/env bash
echo "curl $*" >> "$CALL_LOG"
out=""
prev=""
for arg in "$@"; do
  if [[ "$prev" == "-o" ]]; then out="$arg"; fi
  prev="$arg"
done
[[ -n "$out" ]] || exit 1
stage=$(mktemp -d)
top=${out##*/}
top=${top%.tar.gz}
mkdir -p "$stage/$top/bin"
echo "stub bytes, not the pinned archive" > "$stage/$top/bin/gh"
tar -czf "$out" -C "$stage" "$top"
rm -rf "$stage"
echo "wrote $out" >> "$CALL_LOG"
EOF
chmod +x "$digest_case/bin/curl"
if [[ $(gh_run "$digest_case") == 0 ]]; then
  echo "the fallback must refuse bytes outside its digest" >&2
  exit 1
fi
if [[ $(grep -c . "$digest_case/calls" 2>/dev/null || true) != 2 ]]; then
  echo "the digest run never finished its download" >&2
  exit 1
fi
if [[ -s "$digest_case/path" ]]; then
  echo "refused bytes must not reach the path" >&2
  exit 1
fi
# Case three: a present gh needs no download and no directory.
present_case=$gh_probe/present
gh_tools "$present_case/bin"
gh_stub_uname "$present_case/bin" x86_64
gh_stub_recorder "$present_case/bin"
cat > "$present_case/bin/gh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$present_case/bin/gh"
if [[ $(gh_run "$present_case") != 0 ]]; then
  echo "the fallback must exit 0 when gh is present; its stderr was:" >&2
  cat "$present_case/stderr" >&2
  exit 1
fi
if [[ -s "$present_case/calls" ]]; then
  echo "the fallback must not download when gh is present" >&2
  exit 1
fi
if [[ -n "$(ls -A "$present_case/temp")" ]]; then
  echo "the fallback must make no directory when gh is present" >&2
  exit 1
fi
echo "3 GitHub CLI fallback cases passed"

# The same step read as text: the download stays pinned to one archive,
# checked by its digest, with no env so no token rides the download, and
# guarded to the pinned architecture.
fallback=$(job_body shortcuts | awk '/Provide the GitHub CLI on runners without it/ {step=1} step && /^      - / && !/Provide the GitHub CLI/ {exit} step')
if [[ -z "$fallback" ]]; then
  echo "shortcuts has no GitHub CLI fallback step" >&2
  exit 1
fi
if echo "$fallback" | grep -E '^        env:' >/dev/null; then
  echo "the GitHub CLI fallback step must have no env" >&2
  exit 1
fi
archive=$(echo "$fallback" | sed -n 's/^ *archive=\([^ ][^ ]*\)$/\1/p')
if [[ -z "$archive" ]]; then
  echo "the GitHub CLI fallback step names no archive" >&2
  exit 1
fi
curl_line=$(echo "$fallback" | grep -F 'curl ' || true)
if [[ -z "$curl_line" || "$curl_line" != *'-o "$archive"'* ]]; then
  echo "the GitHub CLI fallback step must curl its archive" >&2
  exit 1
fi
digest_line=$(echo "$fallback" | grep -F 'sha256sum -c -' || true)
if [[ -z "$digest_line" ]]; then
  echo "the GitHub CLI fallback step must verify its archive" >&2
  exit 1
fi
if ! echo "$digest_line" | grep -E '[0-9a-f]{64}  \$archive' >/dev/null; then
  echo "the GitHub CLI fallback step must check a 64 digit digest of its archive" >&2
  exit 1
fi
if ! echo "$fallback" | grep -F 'uname -m' >/dev/null; then
  echo "the GitHub CLI fallback step must guard its architecture" >&2
  exit 1
fi

# Whether a job never got a runner, on listings shaped as the API gives
# them: run 46749214678 (no runner), 46960068588 (passed) and 46897031685
# (cancelled after it started).
probe="$(dirname "$0")/ci-runner-abandoned.sh"
listing() { # <conclusion> <runner name> <runner id> <steps> [<another job of the same name>]
  jq -nc --arg c "$1" --arg r "$2" --argjson id "$3" --argjson n "$4" --arg twice "${5:-}" '
    [{name: "backends-macos", status: "completed", conclusion: $c, runner_name: $r, runner_id: $id,
      steps: [range($n) | {name: "step \(.)", conclusion: "success"}]},
     {name: "lint", status: "completed", conclusion: "success", runner_name: "GitHub Actions 1", runner_id: 1,
      steps: [{name: "Set up job"}]}]
    + (if $twice == "" then [] else [{name: "backends-macos", status: "completed", conclusion: "success",
      runner_name: "GitHub Actions 2", runner_id: 2, steps: [{name: "Set up job"}]}] end)
    | {jobs: .}'
}
probes=0
expect() { # <expected> <listing>
  local got
  got=$(bash "$probe" backends-macos <(echo "$2"))
  if [[ "$got" != "abandoned=$1" ]]; then
    echo "ci-runner-abandoned.sh on $2: expected abandoned=$1, got $got" >&2
    exit 1
  fi
  probes=$((probes + 1))
}
expect true "$(listing cancelled "" 0 0)"
expect false "$(listing success "GitHub Actions 1000079620" 1000079620 8)"
expect false "$(listing cancelled "GitHub Actions 1000079404" 1000079404 8)"
expect false "$(listing cancelled "" 0 3)"
expect false "$(listing cancelled "GitHub Actions 7" 7 0)"
expect false "$(listing failure "" 0 0)"
expect false "$(listing skipped "" 0 0)"
expect false "$(listing cancelled "" 0 0 twice)"
expect false '{"jobs":[]}'
expect true "$(listing cancelled "" 0 0 | jq -c '.jobs[0].runner_name = null | .jobs[0].steps = null')"
echo "$probes runner probe cases passed"

# In run 47372331601 the Jobs API returned cancelled, while needs reported
# abandoned. Feed the actual probe output into the checker for that event.
proof=$(bash "$probe" backends-macos <(listing cancelled "" 0 0))
check workflow_dispatch backends-macos abandoned pass '{"macos":"true"}' "$(abandoned success "${proof#abandoned=}" success)"
# Even an optional lane that was attempted cannot turn green on an unexecuted retry.
check merge_group backends-macos abandoned fail '{}' "$(abandoned success true skipped)"
echo "$cases CI lane result cases passed"

"$(dirname "$0")/ci-runner-abandoned-api-test.sh"
