#!/usr/bin/env bash
# device-idle.sh cuda|levelzero [--once]
#
# Waits for the device the nightly device suites run on to be idle, so a
# run does not share the GPU with a training job, a benchmark or another
# device run: the device tests read the device's free memory and time
# their kernels, and a second job on the card fails them for no fault of
# the commit under test.
#
# A reading is the whole device's, not this process's, so it also counts
# jobs in other containers:
#   cuda       nvidia-smi's utilization and memory in use on GPU 0, the
#              device TURBO_TEST_DEVICE=cuda names.
#   levelzero  the share of the last second every Intel GPU's engines
#              spent out of their idle state, from the residency counters
#              the xe and i915 drivers keep in sysfs. The drivers publish
#              no device-wide memory figure there, so only the engines
#              are read.
#
# The device is idle after DEVICE_IDLE_SAMPLES readings in a row at or
# under DEVICE_IDLE_MAX_UTIL percent busy and DEVICE_IDLE_MAX_MEM_PCT
# percent of memory in use, DEVICE_IDLE_EVERY seconds apart. After
# DEVICE_IDLE_TRIES readings without that, the script gives up.
#
# The memory cap is 40 percent when DEVICE_IDLE_MAX_MEM_PCT is unset or
# empty. A card holds memory at rest (a desktop session, servers that
# stay loaded and do no work: 28 percent of a 16 GB card on the first
# host this ran on), and that must not read as another job; a host with
# more at rest raises the cap.
#
# The busy cap is 10 percent when DEVICE_IDLE_MAX_UTIL is unset or empty.
# A host whose device always runs a steady service of its own (an
# inference server that never stops kept a B70 over 10 percent busy for
# every reading of whole nights) raises it above that load, or no reading
# is ever idle. Above the cap a reading still counts as another job, so a
# burst of more work still holds the suite back.
#
# Each cap is a whole percent from 0 to 100, leading zeros allowed.
#
# --once takes one reading and waits for nothing: what the suite asks
# between its commands, when no test of its own is on the device.
#
# Exit 0: idle. Exit 75: busy (and, in a workflow, outcome=busy is written
# to GITHUB_OUTPUT). A failed read exits nonzero and writes
# outcome=probe-error when waiting in a workflow.
set -euo pipefail
shopt -s inherit_errexit

backend=${1:?expected cuda or levelzero}
once=no
if [ "${2:-}" = --once ]; then once=yes; fi

samples=${DEVICE_IDLE_SAMPLES:-6}
every=${DEVICE_IDLE_EVERY:-10}
tries=${DEVICE_IDLE_TRIES:-720}
max_util=${DEVICE_IDLE_MAX_UTIL:-10}
max_mem=${DEVICE_IDLE_MAX_MEM_PCT:-40}
# whole_percent VAR SETTING: VAR holds SETTING's value; it becomes that
# value as a plain number from 0 to 100, or the script stops before its
# first reading. A cap that is not a number would make every comparison
# fail and every reading busy for the whole wait, a cap over 100 would
# take a fully busy device for an idle one, and a value too long for the
# shell's numbers would fail every comparison too.
whole_percent() {
  local value=${!1} digits
  case "$value" in
    '' | *[!0-9]*) ;;
    *)
      digits=${value#"${value%%[!0]*}"}
      digits=${digits:-0}
      if [ "${#digits}" -le 3 ] && [ "$digits" -le 100 ]; then
        printf -v "$1" '%s' "$digits"
        return
      fi
      ;;
  esac
  echo "device-idle: $2 is not a whole percent from 0 to 100: $value" >&2
  exit 2
}
whole_percent max_util DEVICE_IDLE_MAX_UTIL
whole_percent max_mem DEVICE_IDLE_MAX_MEM_PCT
sysfs=${DEVICE_IDLE_SYSFS:-/sys}
window=${DEVICE_IDLE_WINDOW:-1}

# "util mem", both whole percents, for the CUDA device.
read_cuda() {
  local line util used total
  line="$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits)" || return
  IFS=', ' read -r util used total <<<"$line"
  case "$util$used$total" in '' | *[!0-9]*) echo "device-idle: unreadable nvidia-smi answer: $line" >&2; return 1 ;; esac
  [ "$total" -gt 0 ] || { echo "device-idle: nvidia-smi reports no memory: $line" >&2; return 1; }
  echo "$util $((used * 100 / total))"
}

# Every Intel GPU's idle residency counters: xe's per GT, else i915's.
intel_counters() {
  local card f
  for card in "$sysfs"/class/drm/card[0-9]*; do
    case "${card##*/}" in *-*) continue ;; esac
    [ -r "$card/device/vendor" ] && [ "$(cat "$card/device/vendor")" = 0x8086 ] || continue
    for f in "$card"/device/tile*/gt*/gtidle/idle_residency_ms "$card"/gt/gt*/rc6_residency_ms; do
      [ -r "$f" ] && echo "$f"
    done
  done
  return 0
}

# "util mem" for the Intel GPUs: the busiest GT's share of the window
# spent out of idle. Memory is not published device-wide, so it reads 0.
read_levelzero() {
  local files f i=0 busiest=0 busy t0 t1
  local -a before
  files="$(intel_counters)"
  [ -n "$files" ] || { echo "device-idle: no Intel GPU idle residency counter under $sysfs/class/drm" >&2; return 1; }
  t0=$(date +%s%N)
  for f in $files; do before[i]=$(cat "$f"); i=$((i + 1)); done
  sleep "$window"
  t1=$(date +%s%N)
  local span=$(((t1 - t0) / 1000000))
  [ "$span" -gt 0 ] || span=1
  i=0
  for f in $files; do
    busy=$((100 - ($(cat "$f") - before[i]) * 100 / span))
    [ "$busy" -lt 0 ] && busy=0
    [ "$busy" -gt "$busiest" ] && busiest=$busy
    i=$((i + 1))
  done
  echo "$busiest 0"
}

case "$backend" in
  cuda | levelzero) ;;
  *) echo "device-idle: unknown backend $backend" >&2; exit 2 ;;
esac

quiet=0
for ((try = 1; try <= tries; try++)); do
  trap 'if [ "$once" = no ] && [ -n "${GITHUB_OUTPUT:-}" ]; then echo "outcome=probe-error" >>"$GITHUB_OUTPUT"; fi' ERR
  reading="$("read_$backend")"
  trap - ERR
  read -r util mem <<<"$reading"
  if [ "$util" -le "$max_util" ] && [ "$mem" -le "$max_mem" ]; then
    quiet=$((quiet + 1))
  else
    quiet=0
  fi
  echo "device-idle: $backend reading $try: ${util}% busy, ${mem}% of memory in use"
  if [ "$once" = yes ]; then
    [ "$quiet" = 1 ] && exit 0
    exit 75
  fi
  if [ "$quiet" -ge "$samples" ]; then
    echo "device-idle: $backend idle for $samples readings"
    exit 0
  fi
  [ "$try" = "$tries" ] || sleep "$every"
done

echo "::warning::the $backend device stayed busy for $tries readings, $every seconds apart: the device suite did not run"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "outcome=busy" >>"$GITHUB_OUTPUT"; fi
exit 75
