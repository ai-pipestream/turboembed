#!/usr/bin/env bash
# Runs the real scripts/device-suite.sh with a stubbed cargo and a stubbed
# nvidia-smi and sysfs under the real scripts/device-idle.sh: which
# commands a lane runs and with what environment, that a failure does not
# stop the rest, and how a failure is told apart from a run another job
# shared the device with.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/bin"

# cargo: records its arguments and the test variables it was given. It
# fails when its arguments after `test --locked --no-fail-fast` are a line
# of $CARGO_FAIL; with $BUSY_AFTER_FAIL another job is on the device from
# then on. On a line of $CARGO_HANG it waits far past the limit the test
# sets, and then passes: without the limit the lane would pass too.
cat >"$tmp/bin/cargo" <<'SH'
#!/usr/bin/env bash
args="$*"
rest="${args#test --locked --no-fail-fast }"
echo "require_cuda=${TURBO_TEST_REQUIRE_CUDA:-} require_levelzero=${TURBO_TEST_REQUIRE_LEVELZERO:-} device=${TURBO_TEST_DEVICE:-} precision=${TURBO_TEST_PRECISION:-} | $args" >>"$STUB_DIR/cargo-calls"
while read -r pattern; do
  [ -n "$pattern" ] || continue
  [ "$rest" != "$pattern" ] || exec /bin/sleep 20
done <<<"${CARGO_HANG:-}"
while read -r pattern; do
  [ -n "$pattern" ] || continue
  if [ "$rest" = "$pattern" ]; then
    [ -z "${BUSY_AFTER_FAIL:-}" ] || echo '93, 9000, 16376' >"$STUB_DIR/smi"
    exit 101
  fi
done <<<"${CARGO_FAIL:-}"
exit 0
SH
cat >"$tmp/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
line=$(cat "$STUB_DIR/smi")
[ "$line" != fail ] || exit 18
echo "$line"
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

# run NAME WANTED-EXIT WANTED-OUTCOME LANE: runs the suite on an idle device.
run() {
  local name="$1" want="$2" outcome="$3" lane="$4" got=0
  rm -f "$tmp/cargo-calls" "$tmp/output"
  echo "${SMI:-0, 300, 16376}" >"$tmp/smi"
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

# The CUDA lane: nine commands, each built and then run, every one with the
# device required and named; FASTEST only for the second conformance run.
t='cuda passes'
run "$t" 0 passed cuda
calls "$t" 18
env='require_cuda=1 require_levelzero= device=cuda precision='
called "$t" "$env | test --locked --no-fail-fast -p turbo --features cuda,cuda-cublas --no-run"
called "$t" "$env | test --locked --no-fail-fast -p turbo --features cuda,cuda-cublas"
called "$t" "${env}fastest | test --locked --no-fail-fast -p turbo --features cuda,cuda-cublas --test conformance"
called "$t" "$env | test --locked --no-fail-fast -p turbo-kserve --features cuda"
called "$t" "$env | test --locked --no-fail-fast -p turbo-gliner --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-relation --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-tagger --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-sat --features turbo/cuda --test device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-analysis-embed --features turbo/cuda --test heads_device --test sequence_device"
called "$t" "$env | test --locked --no-fail-fast -p turbo-postag --features turbo/cuda --test bilstm_device"
not_called "$t" 'features levelzero'
not_called "$t" 'turbo/levelzero'

# The Level Zero lane: the core twice, without and with oneDNN.
t='levelzero passes'
run "$t" 0 passed levelzero
calls "$t" 20
env='require_cuda= require_levelzero=1 device=levelzero precision='
called "$t" "$env | test --locked --no-fail-fast -p turbo --features levelzero"
called "$t" "$env | test --locked --no-fail-fast -p turbo --features levelzero-onednn"
called "$t" "${env}fastest | test --locked --no-fail-fast -p turbo --features levelzero-onednn --test conformance"
called "$t" "$env | test --locked --no-fail-fast -p turbo-kserve --features levelzero-onednn"
called "$t" "$env | test --locked --no-fail-fast -p turbo-postag --features turbo/levelzero --test bilstm_device"
not_called "$t" 'features cuda'
not_called "$t" 'turbo/cuda'

# A failed command on an idle device is a failure, and the rest still run.
t='the server tests fail'
CARGO_FAIL='-p turbo-kserve --features cuda' run "$t" 1 failed cuda
calls "$t" 18
logged "$t" 'device-suite: failed on the cuda device:'
logged "$t" '  server (cuda)'
called "$t" "require_cuda=1 require_levelzero= device=cuda precision= | test --locked --no-fail-fast -p turbo-postag --features turbo/cuda --test bilstm_device"

# The same failure with another job on the device afterwards is no verdict.
t='the server tests fail on a shared device'
CARGO_FAIL='-p turbo-kserve --features cuda' BUSY_AFTER_FAIL=1 run "$t" 75 shared cuda
calls "$t" 18
logged "$t" '::warning::another job is using the cuda device (after server (cuda) failed)'
logged "$t" 'so no verdict'

# Another job on the device while every command passes changes nothing.
t='a shared device and no failure'
SMI='93, 9000, 16376' run "$t" 0 passed cuda

# A command that does not build is named as that; its tests do not run.
t='the tagger tests do not build'
CARGO_FAIL='-p turbo-tagger --features turbo/levelzero --test device --no-run' run "$t" 1 failed levelzero
calls "$t" 19
logged "$t" '  tagger heads on the device (build)'

# A command that hangs ends at the limit, as a failure.
t='the conformance run hangs'
CARGO_HANG='-p turbo --features cuda,cuda-cublas --test conformance' DEVICE_SUITE_STEP_LIMIT=1 run "$t" 1 failed cuda
logged "$t" '  conformance at FASTEST'
calls "$t" 18

# A device that cannot be read fails the lane even when its tests pass.
t='nvidia-smi fails'
SMI=fail run "$t" 1 failed cuda
logged "$t" 'the cuda device could not be read (before core (cuda,cuda-cublas))'

if bash "$here/device-suite.sh" metal >/dev/null 2>&1; then
  echo "expected an unknown lane to be refused" >&2
  exit 1
fi

echo "device-suite: all cases passed"
