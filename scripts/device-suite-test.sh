#!/usr/bin/env bash
# Runs the real scripts/device-suite.sh with a stubbed cargo and a stubbed
# nvidia-smi and sysfs under the real scripts/device-idle.sh: which
# commands a lane runs and with what environment, that a failure does not
# stop the rest, and how a failure is told apart from a run another job
# shared the device with.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d -t device-test.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/bin"

# cargo: records its arguments and the test variables it was given. It
# fails when its arguments after `test --locked --no-fail-fast` are a line
# of $CARGO_FAIL, or on the first such call only for a line of
# $CARGO_FAIL_ONCE. The first failure on a line of $BUSY_AFTER puts
# another job on the device for the next $BUSY_FOR readings (for good when
# that is not set). On a line of $CARGO_HANG it waits far past the limit the test
# sets, and then passes: without the limit the lane would pass too.
cat >"$tmp/bin/cargo" <<'SH'
#!/usr/bin/env bash
args="$*"
rest="${args#test --locked --no-fail-fast }"
echo "require_cuda=${TURBO_TEST_REQUIRE_CUDA:-} require_levelzero=${TURBO_TEST_REQUIRE_LEVELZERO:-} device=${TURBO_TEST_DEVICE:-} precision=${TURBO_TEST_PRECISION:-} | $args" >>"$STUB_DIR/cargo-calls"
listed() { grep -Fxq -- "$rest" <<<"$1"; }
if listed "${CARGO_HANG:-}"; then exec /bin/sleep 20; fi
fail=no
if listed "${CARGO_FAIL:-}"; then fail=yes; fi
if listed "${CARGO_FAIL_ONCE:-}" && [ ! -e "$STUB_DIR/failed-once" ]; then
  : >"$STUB_DIR/failed-once"
  fail=yes
fi
[ "$fail" = yes ] || exit 0
if listed "${BUSY_AFTER:-}" && [ ! -e "$STUB_DIR/busy-started" ]; then
  : >"$STUB_DIR/busy-started"
  echo '93, 9000, 16376' >"$STUB_DIR/smi"
  rm -f "$STUB_DIR/busy-for"
  [ -z "${BUSY_FOR:-}" ] || echo "$BUSY_FOR" >"$STUB_DIR/busy-for"
fi
exit 101
SH
# nvidia-smi: the device as $STUB_DIR/smi has it; a busy device with a
# count in busy-for is idle again after that many readings.
cat >"$tmp/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
line=$(cat "$STUB_DIR/smi")
[ "$line" != fail ] || exit 18
echo "$line"
if [ -e "$STUB_DIR/busy-for" ]; then
  left=$(($(cat "$STUB_DIR/busy-for") - 1))
  echo "$left" >"$STUB_DIR/busy-for"
  if [ "$left" -le 0 ]; then
    rm "$STUB_DIR/busy-for"
    echo '0, 300, 16376' >"$STUB_DIR/smi"
  fi
fi
SH
# No waiting; the Intel GPU's made-up counter gains a second of idle time
# for each second slept.
cat >"$tmp/bin/sleep" <<'SH'
#!/usr/bin/env bash
[ "$1" = 1 ] || exit 0
f="$STUB_DIR/sys/class/drm/card0/device/tile0/gt0/gtidle/idle_residency_ms"
echo $(($(cat "$f") + 1000)) >"$f"
echo $(($(cat "$STUB_DIR/now") + 1000000000)) >"$STUB_DIR/now"
SH
cat >"$tmp/bin/date" <<'SH'
#!/usr/bin/env bash
cat "$STUB_DIR/now"
SH
chmod +x "$tmp/bin/"*
mkdir -p "$tmp/sys/class/drm/card0/device/tile0/gt0/gtidle"
echo 0x8086 >"$tmp/sys/class/drm/card0/device/vendor"
export PATH="$tmp/bin:$PATH" STUB_DIR="$tmp" DEVICE_IDLE_SYSFS="$tmp/sys" TURBO_ICPX=true

# run NAME WANTED-EXIT WANTED-OUTCOME LANE: runs the suite, on an idle device
# unless SMI says otherwise, for SMI_BUSY_FOR readings when that is set.
run() {
  local name="$1" want="$2" outcome="$3" lane="$4" got=0
  rm -f "$tmp/cargo-calls" "$tmp/output" "$tmp/failed-once" "$tmp/busy-for" "$tmp/busy-started"
  echo "${SMI:-0, 300, 16376}" >"$tmp/smi"
  [ -z "${SMI_BUSY_FOR:-}" ] || echo "$SMI_BUSY_FOR" >"$tmp/busy-for"
  echo 5000 >"$tmp/sys/class/drm/card0/device/tile0/gt0/gtidle/idle_residency_ms"
  echo 1000000000 >"$tmp/now"
  GITHUB_OUTPUT="$tmp/output" bash "$here/device-suite.sh" "$lane" >"$tmp/log" 2>&1 || got=$?
  if [ "$got" != "$want" ] || [ "$(cat "$tmp/output" 2>/dev/null)" != "outcome=$outcome" ]; then
    echo "$name: expected exit $want and outcome=$outcome, got exit $got and '$(cat "$tmp/output" 2>/dev/null)':" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
}
called() {
  if ! grep -Fxq -- "$2" "$tmp/cargo-calls"; then
    printf '%s: expected the cargo call:\n%s\ncalls:\n' "$1" "$2" >&2
    cat "$tmp/cargo-calls" >&2
    exit 1
  fi
}
not_called() {
  if grep -Fq -- "$2" "$tmp/cargo-calls"; then
    printf '%s: did not expect a cargo call with:\n%s\ncalls:\n' "$1" "$2" >&2
    cat "$tmp/cargo-calls" >&2
    exit 1
  fi
}
calls() {
  local got
  got="$(wc -l <"$tmp/cargo-calls")"
  if [ "$got" != "$2" ]; then
    echo "$1: expected $2 cargo calls, got $got" >&2
    cat "$tmp/cargo-calls" >&2
    exit 1
  fi
}
logged() {
  if ! grep -Fq -- "$2" "$tmp/log"; then
    printf '%s: expected in the log:\n%s\nlog:\n' "$1" "$2" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
}

# The CUDA lane: eleven commands, each built and then run, every one with the
# device required and named; FASTEST only for the second conformance run.
t='cuda passes'
run "$t" 0 passed cuda
calls "$t" 22
env='require_cuda=1 require_levelzero= device=cuda precision='
called "$t" "$env | test --locked --no-fail-fast -p turbo --features cuda,cuda-cublas --no-run"
called "$t" "$env | test --locked --no-fail-fast -p turbo --features cuda,cuda-cublas"
called "$t" "${env}fastest | test --locked --no-fail-fast -p turbo --features cuda,cuda-cublas --test conformance"
called "$t" "$env | test --locked --no-fail-fast -p turbo-kserve --features cuda"
called "$t" "$env | test --locked --no-fail-fast -p turbo-gliner --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-relation --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-schema-extract --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-tagger --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-sat --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-analysis-embed --features turbo/cuda --test heads_device --test sequence_device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-postag --features turbo/cuda --test bilstm_device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-entity-linker --features turbo/cuda --test ontology_device --test concept_tagger --test ontology_vocabulary_eval"
not_called "$t" 'features levelzero'
not_called "$t" 'turbo/levelzero'

# The Level Zero lane: the core twice, without and with oneDNN.
t='levelzero passes'
run "$t" 0 passed levelzero
calls "$t" 24
env='require_cuda= require_levelzero=1 device=levelzero precision='
called "$t" "$env | test --locked --no-fail-fast -p turbo --features levelzero"
called "$t" "$env | test --locked --no-fail-fast -p turbo --features levelzero-onednn"
called "$t" "${env}fastest | test --locked --no-fail-fast -p turbo --features levelzero-onednn --test conformance"
called "$t" "$env | test --locked --no-fail-fast -p turbo-kserve --features levelzero-onednn"
called "$t" "$env | test --locked --no-fail-fast -p turbo-schema-extract --features turbo/levelzero --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-postag --features turbo/levelzero --test bilstm_device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-entity-linker --features turbo/levelzero --test ontology_device --test concept_tagger --test ontology_vocabulary_eval"
not_called "$t" 'features cuda'
not_called "$t" 'turbo/cuda'

server='-p turbo-kserve --features cuda'
last="require_cuda=1 require_levelzero= device=cuda precision= | test --locked --no-fail-fast -p turbo-entity-linker --features turbo/cuda --test ontology_device --test concept_tagger --test ontology_vocabulary_eval"

# A failed command with the device to itself is a failure: it is not run
# again, and the rest still run.
t='the server tests fail'
CARGO_FAIL="$server" run "$t" 1 failed cuda
calls "$t" 22
logged "$t" 'device-suite: failed on the cuda device:'
logged "$t" '  server (cuda)'
called "$t" "$last"

# Even a failure that would pass a second time is not run again while no
# other job was on the device.
t='the server tests fail once on an idle device'
CARGO_FAIL_ONCE="$server" run "$t" 1 failed cuda
calls "$t" 22

# With another job on the device after the failure, the command waits for
# the device and runs once more. A failure that repeats on the idle device
# is a failure, whatever was on the device the first time.
t='the server tests fail beside another job, and again alone'
CARGO_FAIL="$server" BUSY_AFTER="$server" BUSY_FOR=3 run "$t" 1 failed cuda
calls "$t" 23
logged "$t" '::warning::another job is using the cuda device (after server (cuda) failed)'
logged "$t" 'device-suite: failed on the cuda device:'
logged "$t" '  server (cuda)'
called "$t" "$last"

# A failure that does not repeat once the other job has left is a pass.
t='the server tests fail beside another job, and pass alone'
CARGO_FAIL_ONCE="$server" BUSY_AFTER="$server" BUSY_FOR=3 run "$t" 0 passed cuda
calls "$t" 23
logged "$t" '::notice::server (cuda) passed on its second run, after another job left the cuda device'

# Another job on the device just before the command counts the same: here
# it leaves with the third reading, the one before the server's tests.
t='the server tests fail after another job was on the device'
SMI='93, 9000, 16376' SMI_BUSY_FOR=3 CARGO_FAIL_ONCE="$server" run "$t" 0 passed cuda
calls "$t" 23
logged "$t" '::warning::another job is using the cuda device (before server (cuda))'

# With the other job still there for the whole wait, the command has no
# verdict, and the lane's outcome is shared and nothing else.
t='the server tests fail on a device that stays shared'
CARGO_FAIL="$server" BUSY_AFTER="$server" DEVICE_SUITE_RERUN_TRIES=5 run "$t" 75 shared cuda
calls "$t" 22
logged "$t" 'device-suite: no verdict, another job was on the cuda device at each run:'

# A failure with the device to itself outweighs a command with no verdict.
t='one failure alone and one beside another job'
CARGO_FAIL="-p turbo-gliner --features turbo/cuda --test device
-p turbo-postag --features turbo/cuda --test bilstm_device" BUSY_AFTER='-p turbo-postag --features turbo/cuda --test bilstm_device' \
  DEVICE_SUITE_RERUN_TRIES=5 run "$t" 1 failed cuda
logged "$t" '  gliner on the device'
logged "$t" 'device-suite: no verdict, another job was on the cuda device at each run:'
logged "$t" '  BiLSTM tagger on the device'

# Another job on the device while every command passes changes nothing.
t='a shared device and no failure'
SMI='93, 9000, 16376' run "$t" 0 passed cuda
calls "$t" 22

# A command that does not build is named as that; its tests do not run.
t='the tagger tests do not build'
CARGO_FAIL='-p turbo-tagger --features turbo/levelzero --test device --no-run' run "$t" 1 failed levelzero
calls "$t" 23
logged "$t" '  tagger heads on the device (build)'

# A command that hangs ends at the limit, as a failure.
t='the conformance run hangs'
CARGO_HANG='-p turbo --features cuda,cuda-cublas --test conformance' DEVICE_SUITE_STEP_LIMIT=1 run "$t" 1 failed cuda
logged "$t" '  conformance at FASTEST'
calls "$t" 22

# A hung build is bounded, its tests are skipped, and later commands run.
t='the conformance build hangs'
CARGO_HANG='-p turbo --features cuda,cuda-cublas --test conformance --no-run' DEVICE_SUITE_STEP_LIMIT=1 run "$t" 1 failed cuda
logged "$t" '  conformance at FASTEST (build)'
calls "$t" 21
called "$t" "$last"

# An unreadable device leaves the test result unconfirmed.
t='nvidia-smi fails'
SMI=fail run "$t" 75 probe-error cuda
logged "$t" 'the cuda device could not be read (before core (cuda,cuda-cublas))'

t='a test fails with an unreadable probe'
SMI=fail CARGO_FAIL="$server" run "$t" 75 probe-error cuda
calls "$t" 22

t='a build fails with an unreadable probe'
SMI=fail CARGO_FAIL="$server --no-run" run "$t" 1 failed cuda
logged "$t" '  server (cuda) (build)'

if bash "$here/device-suite.sh" metal >/dev/null 2>&1; then
  echo "expected an unknown lane to be refused" >&2
  exit 1
fi

echo "device-suite: all cases passed"
