#!/usr/bin/env bash
# Runs the real scripts/device-idle.sh against a stubbed nvidia-smi and a
# made-up sysfs tree, so each reading is known: what counts as idle, how
# long the wait lasts, and that a device that cannot be read is never
# taken for an idle one.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d -t device-test.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/bin"

# nvidia-smi: the next line of $SMI_READINGS on each call, and the last
# one again after that. The line `fail` is a driver that does not answer.
cat >"$tmp/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
n=$(($(cat "$STUB_DIR/smi-calls" 2>/dev/null || echo 0) + 1))
echo "$n" >"$STUB_DIR/smi-calls"
echo "$*" >>"$STUB_DIR/smi-args"
total=$(wc -l <"$SMI_READINGS")
[ "$n" -gt "$total" ] && n=$total
line=$(sed -n "${n}p" "$SMI_READINGS")
if [ "$line" = fail ]; then
  echo "Failed to initialize NVML: Driver/library version mismatch" >&2
  exit 18
fi
echo "$line"
SH
# sleep: no waiting. A sleep of the reading window moves the made-up clock
# on by that long and adds the next line of $IDLE_STEPS, the milliseconds
# each GT spent idle meanwhile, to the counters.
cat >"$tmp/bin/sleep" <<'SH'
#!/usr/bin/env bash
[ "$1" = 1 ] || exit 0
n=$(($(cat "$STUB_DIR/sleeps" 2>/dev/null || echo 0) + 1))
echo "$n" >"$STUB_DIR/sleeps"
echo $(($(cat "$STUB_DIR/now") + 1000000000)) >"$STUB_DIR/now"
total=$(wc -l <"$IDLE_STEPS")
[ "$n" -gt "$total" ] && n=$total
i=0
for step in $(sed -n "${n}p" "$IDLE_STEPS"); do
  f=$(sed -n "$((i + 1))p" "$STUB_DIR/counters")
  echo $(($(cat "$f") + step)) >"$f"
  i=$((i + 1))
done
SH
cat >"$tmp/bin/date" <<'SH'
#!/usr/bin/env bash
cat "$STUB_DIR/now"
SH
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH" STUB_DIR="$tmp"
export SMI_READINGS="$tmp/readings" IDLE_STEPS="$tmp/steps"
export DEVICE_IDLE_EVERY=0 DEVICE_IDLE_SAMPLES=3 DEVICE_IDLE_TRIES=8

# expect NAME WANTED-EXIT BACKEND [--once]: runs the script and checks its exit.
expect() {
  local name="$1" want="$2" got=0
  shift 2
  rm -f "$tmp/smi-calls" "$tmp/smi-args" "$tmp/sleeps" "$tmp/output"
  echo 1000000000 >"$tmp/now"
  GITHUB_OUTPUT="$tmp/output" bash "$here/device-idle.sh" "$@" >"$tmp/log" 2>&1 || got=$?
  if [ "$got" != "$want" ]; then
    echo "$name: expected exit $want, got $got:" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
}
# The number of readings the last run took.
expect_readings() {
  local name="$1" want="$2" got
  got="$(grep -c "reading [0-9]*:" "$tmp/log" || true)"
  if [ "$got" != "$want" ]; then
    echo "$name: expected $want readings, got $got:" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
}
# The whole log of the last run, so a refusal says only why, and no shell
# error comes before it.
expect_log() {
  local name="$1" want="$2" got
  got="$(cat "$tmp/log")"
  if [ "$got" != "$want" ]; then
    echo "$name: expected the log '$want', got:" >&2
    echo "$got" >&2
    exit 1
  fi
}
# The number of times the last run asked nvidia-smi, and that every ask
# was for GPU 0's utilization and memory.
expect_smi_calls() {
  local name="$1" want="$2" got
  got="$(cat "$tmp/smi-calls" 2>/dev/null || echo 0)"
  if [ "$got" != "$want" ]; then
    echo "$name: expected $want nvidia-smi calls, got $got" >&2
    exit 1
  fi
  if [ "$want" != 0 ] && grep -vFxq -- '--id=0 --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits' "$tmp/smi-args"; then
    echo "$name: nvidia-smi was asked something else:" >&2
    cat "$tmp/smi-args" >&2
    exit 1
  fi
}
expect_output() {
  local name="$1" want="$2" got
  got="$(cat "$tmp/output" 2>/dev/null || true)"
  if [ "$got" != "$want" ]; then
    echo "$name: expected GITHUB_OUTPUT '$want', got '$got'" >&2
    exit 1
  fi
}

# CUDA: utilization, memory in use and memory in all (MiB), as nvidia-smi prints them.
printf '%s\n' '97, 9000, 16376' '40, 9000, 16376' '0, 300, 16376' >"$tmp/readings"
expect 'cuda: idle after two busy readings' 0 cuda
expect_readings 'cuda: three idle readings in a row end the wait' 5
expect_smi_calls 'cuda: each reading asks GPU 0 once' 5
expect_output 'cuda: an idle device writes no outcome' ''

printf '%s\n' '0, 300, 16376' '3, 300, 16376' '55, 300, 16376' '0, 300, 16376' >"$tmp/readings"
expect 'cuda: a busy reading starts the count again' 0 cuda
expect_readings 'cuda: a busy reading starts the count again' 6

# At the limits (10 percent busy, 40 percent of the memory) the device is idle; one over, it is not.
printf '%s\n' '10, 6551, 16376' >"$tmp/readings"
expect 'cuda: the limits themselves are idle' 0 cuda --once
grep -Fq 'reading 1: 10% busy, 40% of memory in use' "$tmp/log"
printf '%s\n' '11, 300, 16376' >"$tmp/readings"
expect 'cuda: over the busy limit' 75 cuda --once
printf '%s\n' '0, 6715, 16376' >"$tmp/readings"
expect 'cuda: memory held by another job alone is busy' 75 cuda --once
grep -Fq 'reading 1: 0% busy, 41% of memory in use' "$tmp/log"
expect_readings 'cuda: --once takes one reading' 1
expect_output 'cuda: --once leaves the outcome to the suite' ''

# Memory a card holds at rest is not another job: the readings of the
# first nightly run, a desktop session and two resident servers on a
# 16 GB card with nothing running.
printf '%s\n' '0, 4668, 16376' >"$tmp/readings"
expect 'cuda: memory held at rest is idle' 0 cuda --once
grep -Fq 'reading 1: 0% busy, 28% of memory in use' "$tmp/log"
expect 'cuda: memory held at rest does not hold up the wait' 0 cuda
expect_readings 'cuda: memory held at rest does not hold up the wait' 3
# The cap is the caller's to set, as the workflow does from a repository
# variable; unset there, it arrives empty and the default stands.
DEVICE_IDLE_MAX_MEM_PCT=25 expect 'cuda: a lower cap set by the caller' 75 cuda --once
DEVICE_IDLE_MAX_MEM_PCT=30 expect 'cuda: a cap above the reading' 0 cuda --once
DEVICE_IDLE_MAX_MEM_PCT='' expect 'cuda: an empty cap is the default' 0 cuda --once
printf '%s\n' '0, 6715, 16376' >"$tmp/readings"
DEVICE_IDLE_MAX_MEM_PCT='' expect 'cuda: an empty cap is the default, not no cap' 75 cuda --once
DEVICE_IDLE_MAX_MEM_PCT=lots expect 'cuda: a cap that is not a number' 2 cuda --once

# The busy cap is the caller's as well, from its own repository variable:
# a host whose device always runs a steady service (an inference server
# that kept a B70 over 10 percent busy for every reading of whole nights)
# raises it above that load, and a reading over the raised cap is still
# another job.
printf '%s\n' '45, 300, 16376' >"$tmp/readings"
expect 'cuda: a steady service is busy under the default busy cap' 75 cuda --once
DEVICE_IDLE_MAX_UTIL=60 expect 'cuda: a busy cap above the steady load' 0 cuda --once
DEVICE_IDLE_MAX_UTIL='' expect 'cuda: an empty busy cap is the default' 75 cuda --once
printf '%s\n' '61, 300, 16376' >"$tmp/readings"
DEVICE_IDLE_MAX_UTIL=60 expect 'cuda: over the raised busy cap' 75 cuda --once
# A busy cap that is not a number would make every reading busy and wait
# out the whole two hours: refused before the first reading.
printf '%s\n' '60, 300, 16376' >"$tmp/readings"
DEVICE_IDLE_MAX_UTIL=60 expect 'cuda: a reading at the raised busy cap' 0 cuda --once
DEVICE_IDLE_MAX_UTIL=060 expect 'cuda: a busy cap with a leading zero is decimal' 0 cuda --once
DEVICE_IDLE_MAX_UTIL=59 expect 'cuda: a reading one over the raised busy cap' 75 cuda --once
DEVICE_IDLE_MAX_UTIL=lots expect 'cuda: a busy cap that is not a number' 2 cuda --once
DEVICE_IDLE_MAX_UTIL=60% expect 'cuda: a busy cap with a percent sign' 2 cuda
expect_readings 'cuda: a refused busy cap takes no reading' 0
expect_smi_calls 'cuda: a refused busy cap asks the device nothing' 0
# A cap is a percent: 100 is the most there is, and anything over it would
# take a fully busy device for an idle one. A value too long for the
# shell's numbers is refused by name too, not compared into a busy reading.
printf '%s\n' '100, 16376, 16376' >"$tmp/readings"
DEVICE_IDLE_MAX_UTIL=100 DEVICE_IDLE_MAX_MEM_PCT=100 expect 'cuda: caps of 100 are allowed' 0 cuda --once
printf '%s\n' '100, 300, 16376' >"$tmp/readings"
for cap in 101 600 999 000000000000000000000101 123456789012345678901234; do
  DEVICE_IDLE_MAX_UTIL=$cap expect "cuda: a busy cap of $cap" 2 cuda
  expect_smi_calls "cuda: a busy cap of $cap asks the device nothing" 0
  expect_log "cuda: a busy cap of $cap is refused by name" "device-idle: DEVICE_IDLE_MAX_UTIL is not a whole percent from 0 to 100: $cap"
  DEVICE_IDLE_MAX_MEM_PCT=$cap expect "cuda: a memory cap of $cap" 2 cuda --once
  expect_log "cuda: a memory cap of $cap is refused by name" "device-idle: DEVICE_IDLE_MAX_MEM_PCT is not a whole percent from 0 to 100: $cap"
  DEVICE_IDLE_MAX_UTIL=$cap expect "levelzero: a busy cap of $cap" 2 levelzero --once
done
DEVICE_IDLE_MAX_UTIL=000000000000000000000060 expect 'cuda: a long zero-padded busy cap is its value' 75 cuda --once

printf '%s\n' '80, 9000, 16376' >"$tmp/readings"
expect 'cuda: busy for the whole wait' 75 cuda
expect_readings 'cuda: the wait is DEVICE_IDLE_TRIES readings' 8
expect_output 'cuda: a wait that ran out says so' 'outcome=busy'
grep -Fq '::warning::the cuda device stayed busy' "$tmp/log"

# A driver that does not answer, or an answer that is not three numbers, is
# a failure: neither idle (0) nor busy (75).
printf '%s\n' 'fail' >"$tmp/readings"
expect 'cuda: nvidia-smi fails' 18 cuda
expect 'cuda: nvidia-smi fails once' 18 cuda --once
expect_output 'cuda: an unreadable device is not reported busy' ''
printf '%s\n' '[N/A], 300, 16376' >"$tmp/readings"
expect 'cuda: an unreadable utilization' 1 cuda --once
printf '%s\n' '0, 0, 0' >"$tmp/readings"
expect 'cuda: no memory reported' 1 cuda --once

# Level Zero: a made-up sysfs with an xe card (a render GT and a media
# GT), one of its connectors, and a card of another vendor.
sys="$tmp/sys/class/drm"
mkdir -p "$sys/card0/device/tile0/gt0/gtidle" "$sys/card0/device/tile0/gt1/gtidle" "$sys/card0-DP-1" "$sys/card1/device"
echo 0x8086 >"$sys/card0/device/vendor"
echo 0x10de >"$sys/card1/device/vendor"
printf '%s\n' "$sys/card0/device/tile0/gt0/gtidle/idle_residency_ms" "$sys/card0/device/tile0/gt1/gtidle/idle_residency_ms" >"$tmp/counters"
reset_counters() { while read -r f; do echo 5000 >"$f"; done <"$tmp/counters"; }
export DEVICE_IDLE_SYSFS="$tmp/sys"

reset_counters
printf '%s\n' '1000 1000' >"$tmp/steps"
expect 'levelzero: both GTs idle for the whole window' 0 levelzero --once
grep -Fq 'reading 1: 0% busy' "$tmp/log"
printf '%s\n' '950 1000' >"$tmp/steps"
expect 'levelzero: five percent busy is idle' 0 levelzero --once
printf '%s\n' '100 1000' >"$tmp/steps"
expect 'levelzero: the render GT out of idle' 75 levelzero --once
grep -Fq 'reading 1: 90% busy' "$tmp/log"
printf '%s\n' '1000 200' >"$tmp/steps"
expect 'levelzero: the media GT out of idle' 75 levelzero --once
printf '%s\n' '0 0' '300 1000' '1000 1000' >"$tmp/steps"
expect 'levelzero: idle after two busy readings' 0 levelzero
expect_readings 'levelzero: three idle readings in a row end the wait' 5
printf '%s\n' '0 0' >"$tmp/steps"
expect 'levelzero: busy for the whole wait' 75 levelzero
expect_output 'levelzero: a wait that ran out says so' 'outcome=busy'

# The Intel lane's steady service: the render GT 45 percent busy, read as
# another job under the default busy cap and as idle under a raised one,
# where a burst over the raised cap still starts the count again.
printf '%s\n' '550 1000' >"$tmp/steps"
expect 'levelzero: a steady service is busy under the default busy cap' 75 levelzero --once
grep -Fq 'reading 1: 45% busy' "$tmp/log"
DEVICE_IDLE_MAX_UTIL=60 expect 'levelzero: a busy cap above the steady load' 0 levelzero --once
printf '%s\n' '550 1000' '100 1000' '550 1000' >"$tmp/steps"
DEVICE_IDLE_MAX_UTIL=60 expect 'levelzero: a burst over the raised busy cap' 0 levelzero
expect_readings 'levelzero: a burst over the raised busy cap starts the count again' 5

# The i915 driver keeps its counter elsewhere.
rm -rf "$sys/card0/device/tile0"
mkdir -p "$sys/card0/gt/gt0"
printf '%s\n' "$sys/card0/gt/gt0/rc6_residency_ms" >"$tmp/counters"
reset_counters
printf '%s\n' '1000' >"$tmp/steps"
expect 'levelzero: an idle i915 card' 0 levelzero --once
printf '%s\n' '400' >"$tmp/steps"
expect 'levelzero: a busy i915 card' 75 levelzero --once

# No Intel GPU, or one without the counter: a failure, not an idle device.
rm -rf "$sys/card0/gt"
expect 'levelzero: an Intel card without a residency counter' 1 levelzero --once
rm -rf "$sys/card0"
expect 'levelzero: no Intel card' 1 levelzero
expect_output 'levelzero: an unreadable device leaves no verdict' 'outcome=probe-error'

expect 'an unknown backend' 2 metal

echo "device-idle: all cases passed"
