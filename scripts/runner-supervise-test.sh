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
    # Refuse any repeat POST; bad-reply-two-cycles is allowed exactly two.
    if [[ -f "$state/name" &&
          ($scenario != bad-reply-two-cycles || $(grep -cx post "$log") -gt 2) ]]; then
      exit 1
    fi
    for arg in "$@"; do
      if [[ $arg == name=* ]]; then echo "$arg" > "$state/name"; fi
    done
    case "$scenario" in
      bad-reply|bad-reply-unknown|bad-reply-loop|bad-reply-no-runner|bad-reply-multiple|bad-reply-nonnumeric|bad-reply-partial|bad-reply-lagging-empty|bad-reply-ambiguous-empty|bad-reply-two-cycles)
        echo 'null null'; exit 0
        ;;
      bad-reply-space) echo '4242'; exit 0 ;;
      bad-reply-id) echo ' ZW5jb2RlZA=='; exit 0 ;;
      bad-reply-jit) echo '4242 null'; exit 0 ;;
      bad-reply-jit-stop) kill -TERM "$PPID"; echo '4242 null'; exit 0 ;;
      bad-reply-empty-jit) echo '4242 '; exit 0 ;;
      bad-reply-whitespace) echo '4242   '; exit 0 ;;
    esac
    echo '4242 ZW5jb2RlZA=='
    ;;
  "api -i -X DELETE")
    [[ "$5" == "$endpoint/4242" ]]
    echo 'delete 4242' >> "$log"
    case "$scenario" in
      absent-reasonless)
        printf 'HTTP/1.1 404\r\nContent-Length: 0\r\n\r\n'
        exit 1
        ;;
      absent|absent-other-id|lagging-404|persistent-404)
        echo 'HTTP/2.0 404 Not Found'
        exit 1
        ;;
      lagging-absent|not-found-prefix|not-http-status)
        if [[ ! -f "$state/delete-retried" ]]; then
          touch "$state/delete-retried"
          case "$scenario" in
            lagging-absent) printf 'HTTP/1.1 502 Upstream:404\r\n\r\n' ;;
            not-http-status) echo 'error 404 upstream' ;;
            *) echo 'HTTP/2.0 4040 Not A Status' ;;
          esac
          exit 1
        fi
        ;;
      persistent) exit 1 ;;
      retry)
        if [[ $(grep -cx 'delete 4242' "$log") -lt 4 ]]; then exit 1; fi
        ;;
    esac
    ;;
  "api -X GET $endpoint")
    [[ " $* " == *" -f $(cat "$state/name") "* && " $* " == *' --paginate --jq .runners[].id '* ]]
    echo lookup >> "$log"
    if [[ $scenario == lagging-404 ]]; then
      case "$(grep -cx lookup "$log")" in
        1) echo 4242; exit 0 ;;
        *) exit 0 ;;
      esac
    fi
    if [[ $scenario == lagging-absent ]]; then exit 0; fi
    if [[ $scenario == absent || $scenario == absent-reasonless || $scenario == bad-reply-no-runner || $scenario == bad-reply-two-cycles ]]; then exit 0; fi
    if [[ $scenario == bad-reply-lagging-empty ]]; then
      if [[ $(grep -cx lookup "$log") -gt 1 ]]; then echo 4242; fi
      exit 0
    fi
    if [[ $scenario == bad-reply-ambiguous-empty ]]; then
      case "$(grep -cx lookup "$log")" in
        2) echo 4242; echo 4243 ;;
      esac
      exit 0
    fi
    if [[ $scenario == absent-other-id ]]; then echo 14242; exit 0; fi
    if [[ $scenario == bad-reply-multiple ]]; then echo 4242; echo 4243; exit 0; fi
    if [[ $scenario == bad-reply-nonnumeric ]]; then echo null; exit 0; fi
    if [[ $scenario == bad-reply-partial ]]; then echo 4242; exit 1; fi
    if [[ $scenario == persistent* || $scenario == bad-reply-unknown ]]; then exit 1; fi
    case "$(grep -cx lookup "$log")" in
      1) echo 4242 ;;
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
    if [[ " $* " == *" -i "* ]]; then
      cat >/dev/null
      echo wipe >> "$log"
      exit 0
    fi
    [[ "$(cat)" == RUNNER_JITCONFIG=ZW5jb2RlZA== ]]
    echo "run $status" >> "$log"
    if [[ $scenario == *during-run ]]; then kill -TERM "$PPID"; fi
    exit "$status"
    ;;
  ps)
    [[ "$*" == 'ps -a --format {{.Names}}' ]]
    echo inspect >> "$log"
    case "$scenario" in
      live-volume|conflict-running)
        echo runner-1
        ;;
      stopped-retry)
        if [[ ! -f "$state/removed" ]]; then
          case "$(grep -cx inspect "$log")" in
            2) echo runner-10; exit 1 ;; # Failed lookup cannot confirm absence.
            *) echo runner-1 ;;          # Stopped container stays listed until rm succeeds.
          esac
        fi
        ;;
      disconnect*)
        case "$(grep -cx inspect "$log")" in
          1) exit 1 ;;            # Remote unreachable.
          2) echo runner-1 ;;     # It started before the connection was lost.
          3) echo runner-10 ;;    # Only a different container remains.
          *) exit 1 ;;
        esac
        ;;
      *) exit 0 ;;
    esac
    ;;
  rm)
    if [[ " $* " == *' -f '* ]]; then
      [[ "$*" == 'rm -f runner-1' ]]
      echo forced-removal >> "$log"
      exit 0
    fi
    [[ "$*" == 'rm runner-1' ]]
    if [[ $scenario == live-volume ]]; then
      echo remove >> "$log"
      exit 1
    fi
    if [[ $scenario == stopped-retry ]]; then
      echo remove >> "$log"
      if [[ -f "$state/removed" ]]; then exit 1; fi
      if [[ $(grep -cx remove "$log") -lt 3 ]]; then exit 1; fi
      touch "$state/removed"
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
for fd in /proc/$$/fd/*; do
  if [[ $fd -ef "$state/journal/runner-1.lock" ]]; then echo lock-inherited >> "$log"; fi
done
echo "sleep $1" >> "$log"
# Let the two loop cases finish their first 30-second retry sleep.
# Send TERM on their second retry sleep or when the trace exceeds the limit.
if [[ ($scenario == bad-reply-loop || $scenario == bad-reply-two-cycles) &&
      $1 == 30 && $(grep -cx 'sleep 30' "$log") -eq 1 ]]; then
  exit 0
fi
if [[ $1 == 30 || $(wc -l < "$log") -gt 32 ||
      ($scenario == persistent* && $(grep -cx 'sleep 60' "$log") == 3) ||
      ($scenario == disconnect-stop && $1 == 60) ||
      ($scenario == live-volume && $(grep -cx 'sleep 60' "$log") == 2) ||
      ($scenario == conflict-running && $1 == 60) ||
      (($scenario == bad-reply-unknown || $scenario == bad-reply-multiple ||
        $scenario == bad-reply-nonnumeric || $scenario == bad-reply-partial ||
        $scenario == wipe-fails) && $1 == 60) ]]; then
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
for status in 125 126 127; do
  expected='delete 4242|sleep 60'
  if [[ $status == 125 ]]; then expected='inspect|delete 4242|sleep 60'; fi
  run_case "docker-$status" "$status" "$expected"
done
run_case runner-failed 1 'delete 4242|sleep 2'
run_case completed 0 'delete 4242|sleep 2'
run_case absent 0 'delete 4242|lookup|sleep 2'
run_case absent-other-id 0 'delete 4242|lookup|sleep 2'
run_case absent-reasonless 0 'delete 4242|lookup|sleep 2'
run_case lagging-absent 0 'delete 4242|sleep 60|delete 4242|sleep 2'
run_case not-found-prefix 0 'delete 4242|sleep 60|delete 4242|sleep 2'
run_case not-http-status 0 'delete 4242|sleep 60|delete 4242|sleep 2'
run_case lagging-404 0 'delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 2'
run_case retry 125 'inspect|delete 4242|sleep 60|delete 4242|sleep 60|delete 4242|sleep 60|delete 4242|sleep 60'
run_case disconnect 255 'inspect|sleep 60|inspect|sleep 60|inspect|delete 4242|sleep 60'

run_case persistent 125 'inspect|delete 4242|sleep 60|delete 4242|sleep 60|delete 4242|sleep 60|inspect|delete 4242' ''
run_case persistent-404 125 'inspect|delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 60|delete 4242|lookup|sleep 60|inspect|delete 4242|lookup' ''
run_case disconnect-stop 255 'inspect|sleep 60|inspect' ''


run_trace_case() {
  local scenario=$1 status=$2 docker=$3 want=$4 work_dir=${5-} work_image=${6-}
  local state="$work/$scenario" log="$work/$scenario/trace"
  mkdir "$state"
  export scenario status state log
  STATE_DIRECTORY="$state/journal" WORK_DIR="$work_dir" WORK_IMAGE="$work_image" DOCKER="$docker" \
    "${SUPERVISOR_SHELL:-sh}" "$script" runner-1 turbo-ci 2>"$state/stderr"
  local trace
  trace=$(paste -sd '|' "$log")
  if [[ "$trace" != "$want" ]]; then
    echo "FAIL $scenario: $trace" >&2
    failures=$((failures + 1))
  fi
}

# A stop during the attached run ends the client only. The container is
# never force-removed, locally or over ssh: the pending record keeps the
# runner ID for the next start to reconcile.
run_trace_case stop-during-run 0 docker 'post|run 0'
run_trace_case disconnect-during-run 255 'ssh -T example.invalid docker' 'post|run 255'
for scenario in stop-during-run disconnect-during-run; do
  read -r -a record < "$work/$scenario/journal/runner-1.pending" || record=()
  if [[ ${record[3]-} != 4242 ]]; then
    echo "FAIL $scenario: runner ID not kept: ${record[*]-}" >&2
    failures=$((failures + 1))
  fi
done

# An unusable successful reply launches nothing. Reconcile the registration
# before retrying; an inconclusive unknown-ID lookup parks without another POST.
run_trace_case bad-reply 0 docker 'post|lookup|delete 4242|sleep 30'
run_trace_case bad-reply-space 0 docker 'post|delete 4242|sleep 30'
run_trace_case bad-reply-id 0 docker 'post|lookup|delete 4242|sleep 30'
run_trace_case bad-reply-jit 0 docker 'post|delete 4242|sleep 30'
run_trace_case bad-reply-empty-jit 0 docker 'post|delete 4242|sleep 30'
run_trace_case bad-reply-whitespace 0 docker 'post|delete 4242|sleep 30'
run_trace_case bad-reply-loop 0 docker 'post|lookup|delete 4242|sleep 30|post|sleep 30'
run_trace_case bad-reply-no-runner 0 docker 'post|lookup|sleep 60|lookup|sleep 30'
run_trace_case bad-reply-two-cycles 0 docker 'post|lookup|sleep 60|lookup|sleep 30|post|lookup|sleep 60|lookup|sleep 30'
if [[ $(grep -cx post "$work/bad-reply-two-cycles/trace") -ne 2 ]]; then
  echo "FAIL bad-reply-two-cycles: expected exactly 2 POSTs" >&2
  failures=$((failures + 1))
fi
run_trace_case bad-reply-lagging-empty 0 docker 'post|lookup|sleep 60|lookup|delete 4242|sleep 30'
run_trace_case bad-reply-ambiguous-empty 0 docker 'post|lookup|sleep 60|lookup|sleep 60|lookup|sleep 60|lookup|sleep 30'
run_trace_case bad-reply-unknown 0 docker 'post|lookup|sleep 60'
run_trace_case bad-reply-multiple 0 docker 'post|lookup|sleep 60'
run_trace_case bad-reply-nonnumeric 0 docker 'post|lookup|sleep 60'
run_trace_case bad-reply-partial 0 docker 'post|lookup|sleep 60'

# A stop deferred across the POST still reconciles an unusable reply with
# a numeric ID and drops the record. A stop while an unknown ID is being
# looked up keeps the name-only record so the next start refuses it.
run_trace_case bad-reply-jit-stop 0 docker 'post|inspect|delete 4242'
if [[ -e "$work/bad-reply-jit-stop/journal/runner-1.pending" ]]; then
  echo "FAIL bad-reply-jit-stop: pending record kept after removal" >&2
  failures=$((failures + 1))
fi
read -r -a record < "$work/bad-reply-unknown/journal/runner-1.pending" || record=()
if [[ ${#record[@]} -ne 3 || ${record[2]} != runner-1-* ]]; then
  echo "FAIL bad-reply-unknown: name-only record not kept: ${record[*]-}" >&2
  failures=$((failures + 1))
fi
run_trace_case wipe-fails 0 docker 'sleep 60' /volumes/runner-1 /images/other.img

# A live container's volume is never wiped, whether startup finds it or
# the new run collides with its name. A disconnect wipes only after absence.
run_trace_case live-volume 0 'ssh -T example.invalid docker' \
  'remove|inspect|sleep 60|remove|inspect|sleep 60' \
  /volumes/runner-1 /images/runner-1.img
run_trace_case stopped-retry 0 docker \
  'remove|inspect|sleep 60|remove|inspect|sleep 60|remove|wipe|post|run 0|wipe|delete 4242|sleep 2|remove|inspect|wipe|post|sleep 30' \
  /volumes/runner-1 /images/runner-1.img
for scenario in live-volume stopped-retry; do
  if [[ $(grep -Fxc 'turbo-ci: runner-1: waiting to confirm the container is gone before startup' "$work/$scenario/stderr" || true) -ne 2 ]]; then
    echo "FAIL $scenario stderr: $(cat "$work/$scenario/stderr")" >&2
    failures=$((failures + 1))
  fi
done
run_trace_case conflict-running 125 'ssh -T example.invalid docker' 'wipe|post|run 125|inspect|sleep 60|inspect' \
  /volumes/runner-1 /images/runner-1.img
run_trace_case disconnect-volume 255 'ssh -T example.invalid docker' \
  'wipe|post|run 255|inspect|sleep 60|inspect|sleep 60|inspect|wipe|delete 4242|sleep 60|wipe|post|sleep 30' \
  /volumes/runner-1 /images/runner-1.img

if (( failures )); then exit 1; fi
echo 'runner supervise: all cases pass'

python3 "$(dirname "$0")/runner-supervise-stop-test.py"
