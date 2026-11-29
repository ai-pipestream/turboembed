#!/usr/bin/env bash
# Run the actual supervisor for one registration; all external services and
# waits are stubs. Check the sequence up to the next registration attempt.
set -euo pipefail

script="$(cd "$(dirname "$0")/.." && pwd)/.github/runner/supervise.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/bin"
export PATH="$work/bin:$PATH"
export RUNNER_REPO=example/test

cat > "$work/bin/gh" <<'FAKE'
#!/usr/bin/env bash
set -eu
endpoint="repos/$RUNNER_REPO/actions/runners"
case "$1 $2 $3 $4" in
  "api -X POST $endpoint/generate-jitconfig")
    echo post >> "$log"
    if [[ -f "$state/name" ]]; then exit 1; fi
    for arg in "$@"; do
      if [[ $arg == name=* ]]; then echo "$arg" > "$state/name"; fi
    done
    echo '4242 ZW5jb2RlZA=='
    ;;
  "api -X DELETE $endpoint/4242")
    echo 'delete 4242' >> "$log"
    if [[ $scenario == absent* || $scenario == persistent ]]; then exit 1; fi
    if [[ $scenario == retry && ! -f "$state/recovered" ]]; then exit 1; fi
    ;;
  "api -X GET $endpoint")
    [[ " $* " == *" -f $(cat "$state/name") "* && " $* " == *' --paginate --jq .runners[].id '* ]]
    echo lookup >> "$log"
    if [[ $scenario == absent ]]; then exit 0; fi
    if [[ $scenario == absent-other-id ]]; then echo 14242; exit 0; fi
    if [[ $scenario == persistent ]]; then exit 1; fi
    case "$(grep -cx lookup "$log")" in
      1) echo 4242 ;;          # DELETE failed and the runner still exists.
      2) echo 14242; exit 1 ;;  # Failed lookup cannot confirm absence.
      3) touch "$state/recovered"; echo 4242 ;;
      *) exit 1 ;;
    esac
    ;;
  *) exit 9 ;;
esac
FAKE

cat > "$work/bin/docker" <<'FAKE'
#!/usr/bin/env bash
set -eu
case "$1" in
  info) echo engine-one ;;
  run)
    [[ "$(cat)" == RUNNER_JITCONFIG=ZW5jb2RlZA== ]]
    echo "run $status" >> "$log"
    exit "$status"
    ;;
  ps)
    [[ "$*" == 'ps -a --format {{.Names}}' ]]
    echo inspect >> "$log"
    case "$(grep -cx inspect "$log")" in
      1) exit 1 ;;            # Remote unreachable.
      2) echo runner-1 ;;     # It started before the connection was lost.
      3) echo runner-10 ;;    # Only a different container remains.
      *) exit 1 ;;
    esac
    ;;
  rm)
    if [[ $scenario == disconnect* && " $* " == *' -f '* ]]; then
      echo forced-removal >> "$log"
    fi
    ;;
  *) exit 9 ;;
esac
FAKE

cat > "$work/bin/ssh" <<'FAKE'
#!/usr/bin/env bash
set -eu
[[ "$1 $2 $3" == '-T example.invalid docker' ]]
shift 3
exec docker "$@"
FAKE

cat > "$work/bin/sleep" <<'FAKE'
#!/usr/bin/env bash
echo "sleep $1" >> "$log"
# Failed second POST ends each case. Bound retries so a broken supervisor
# reports its trace instead of hanging the test job.
if [[ $1 == 30 || $(wc -l < "$log") -gt 32 ||
      ($scenario == persistent && $(grep -cx 'sleep 60' "$log") == 3) ||
      ($scenario == disconnect-stop && $1 == 60) ]]; then
  kill -TERM "$PPID"
fi
FAKE
chmod +x "$work/bin/"*

run_case() {
  local scenario=$1 status=$2 expected=$3 ending=${4-"|post|sleep 30"}
  local state="$work/$scenario" log="$work/$scenario/trace" docker=docker
  mkdir "$state"
  if [[ $scenario == disconnect* ]]; then docker='ssh -T example.invalid docker'; fi
  export scenario status state log
  STATE_DIRECTORY="$state/journal" DOCKER="$docker" "${SUPERVISOR_SHELL:-sh}" "$script" runner-1 turbo-ci 2>"$state/stderr"
  local trace
  trace=$(paste -sd '|' "$log")
  if [[ "$trace" != "post|run $status|$expected$ending" ]]; then
    echo "FAIL $scenario: $trace" >&2
    failures=$((failures + 1))
  fi
}

failures=0
for status in 125 126 127; do run_case "docker-$status" "$status" 'delete 4242|sleep 60'; done
run_case runner-failed 1 'delete 4242|sleep 2'
run_case completed 0 'delete 4242|sleep 2'
run_case absent 0 'delete 4242|lookup|sleep 2'
run_case absent-other-id 0 'delete 4242|lookup|sleep 2'
run_case retry 125 'delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 60|delete 4242|sleep 60'
run_case disconnect 255 'inspect|sleep 60|inspect|sleep 60|inspect|delete 4242|sleep 60'

run_case persistent 125 'delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 60|inspect' ''
run_case disconnect-stop 255 'inspect|sleep 60|inspect' ''

if (( failures )); then exit 1; fi
echo 'runner supervise: all cases pass'

python3 "$(dirname "$0")/runner-supervise-stop-test.py"
