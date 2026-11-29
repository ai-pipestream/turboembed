#!/usr/bin/env bash
# Runs .github/runner/supervise.sh against a fake gh, docker and sleep,
# and checks what happens to the runner registration after each kind of
# docker run exit.
set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")/.." && pwd)/.github/runner/supervise.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin"

# The first generate-jitconfig call registers runner 4242. The second
# fails, and the 30 second wait after it stops the supervisor, so each
# case is exactly one docker run.
cat > "$WORK/bin/gh" <<'FAKE'
#!/usr/bin/env bash
printf 'gh %s\n' "$*" >> "$FAKE_LOG"
case " $* " in
  *" -X POST "*generate-jitconfig*)
    if [[ -e "$WORK/registered" ]]; then exit 1; fi
    : > "$WORK/registered"
    echo "4242 ZW5jb2RlZA=="
    ;;
  *" -X DELETE "*) exit "${FAKE_DELETE_STATUS:-0}" ;;
esac
FAKE
cat > "$WORK/bin/docker" <<'FAKE'
#!/usr/bin/env bash
if [[ "$1" == run ]]; then
  printf 'docker run stdin=%s\n' "$(cat)" >> "$FAKE_LOG"
  exit "$FAKE_RUN_STATUS"
fi
FAKE
cat > "$WORK/bin/sleep" <<'FAKE'
#!/usr/bin/env bash
printf 'sleep %s\n' "$*" >> "$FAKE_LOG"
if [[ "$1" == 30 ]]; then kill -TERM "$PPID"; fi
FAKE
chmod +x "$WORK/bin/"*

failures=0
# run_case NAME STATUS WANT_DELETE WANT_SLEEP
run_case() {
  local log="$WORK/$1.log"
  rm -f "$WORK/registered" "$log"
  FAKE_LOG="$log" WORK="$WORK" FAKE_RUN_STATUS="$2" DOCKER="$WORK/bin/docker" \
    PATH="$WORK/bin:$PATH" sh "$SCRIPT" runner-1 turbo-ci 2>/dev/null
  if ! grep -qx 'docker run stdin=RUNNER_JITCONFIG=ZW5jb2RlZA==' "$log"; then
    echo "FAIL $1: the configuration did not reach docker run"; failures=$((failures + 1))
  fi
  if [[ "$3" == yes ]] && ! grep -q 'gh api -X DELETE repos/ai-pipestream/turboembed/actions/runners/4242' "$log"; then
    echo "FAIL $1: runner 4242 was not removed"; failures=$((failures + 1))
  fi
  if ! grep -qx "sleep $4" "$log"; then
    echo "FAIL $1: no wait of $4 seconds after docker run"; failures=$((failures + 1))
  fi
}

# docker run failed: the container never started.
run_case docker-failed 125 yes 60
# The docker command could not run (not executable, not found).
run_case docker-not-executable 126 yes 60
run_case docker-not-found 127 yes 60
# DOCKER="ssh -T <host> docker" and ssh could not reach the host.
run_case ssh-failed 255 yes 60
# The container started but the runner in it exited without a job.
run_case runner-failed 1 yes 2
# A job ran: removing the runner is harmless, and the loop goes on at once.
run_case job-ran 0 yes 2
# A failed removal does not stop the wait.
FAKE_DELETE_STATUS=1 run_case delete-failed 125 yes 60

if ((failures)); then exit 1; fi
echo "runner supervise: all cases pass"
