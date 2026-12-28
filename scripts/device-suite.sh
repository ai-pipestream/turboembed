#!/usr/bin/env bash
# device-suite.sh cuda|levelzero
#
# One backend's device tests on real hardware, as the nightly run on main
# makes them (.github/workflows/device-nightly.yml) and as anyone with the
# device can: from the workspace root, with the backend's toolkit
# installed (docs/setup/cuda.md, docs/setup/intel-gpu.md).
#
#   cuda       the core with cuda and cuda-cublas, conformance at FASTEST
#              as well as MODEL, the server's tests with a model loaded and
#              served on the GPU, and the analysis crates' device tests.
#   levelzero  the same on an Intel GPU, the core once with levelzero and
#              once with levelzero-onednn.
#
# TURBO_TEST_REQUIRE_<BACKEND>=1 and TURBO_TEST_DEVICE are set here, so a
# test that finds no device, or runs on the CPU instead, fails: nothing in
# this suite passes by skipping.
#
# Every command runs, whatever the ones before it did. Each is built
# first; then, with no test of this suite on the device, one reading says
# whether another job is using it (scripts/device-idle.sh), and the same
# reading is taken again after a failure. A command that fails with the
# device to itself has failed: it is not run again. A command that fails
# with another job on the device just before or after it waits for an
# idle device (half an hour at most) and runs once more; that second run
# decides, unless another job is on the device again, which leaves the
# command with no verdict. DEVICE_SUITE_STEP_LIMIT seconds (90 minutes
# when unset) bound each build and test command. A timeout fails the
# command.
#
# Exit 0: every command passed. Exit 1: a command failed with the device
# to itself. Exit 75: nothing failed that way, but a command has no
# verdict, so the run says nothing about the commit. In a workflow the
# outcome is written to GITHUB_OUTPUT as passed, failed, shared or
# probe-error. A probe error leaves the lane without a verdict unless
# another command has a confirmed failure.
set -uo pipefail

lane=${1:?expected cuda or levelzero}
here="$(cd "$(dirname "$0")" && pwd)"
limit=${DEVICE_SUITE_STEP_LIMIT:-5400}

case "$lane" in
  cuda)
    core_builds=("cuda,cuda-cublas")
    server_build=cuda
    export TURBO_TEST_REQUIRE_CUDA=1
    ;;
  levelzero)
    core_builds=(levelzero levelzero-onednn)
    server_build=levelzero-onednn
    export TURBO_TEST_REQUIRE_LEVELZERO=1
    # The oneAPI compiler and oneDNN, for levelzero-onednn, where the
    # environment has not been set already.
    if ! command -v "${TURBO_ICPX:-icpx}" >/dev/null 2>&1 && [ -r /opt/intel/oneapi/setvars.sh ]; then
      set +u
      # shellcheck disable=SC1091
      . /opt/intel/oneapi/setvars.sh >/dev/null
      set -u
    fi
    ;;
  *)
    echo "device-suite: unknown lane $lane" >&2
    exit 2
    ;;
esac
export TURBO_TEST_DEVICE=$lane

failed=()
unsettled=()
probe_errors=()

# Return the probe status and record why the device is unavailable.
probe() {
  local rc=0
  bash "$here/device-idle.sh" "$lane" --once || rc=$?
  case "$rc" in
    0) ;;
    75) echo "::warning::another job is using the $lane device ($1)" ;;
    *) probe_errors+=("the $lane device could not be read ($1)") ;;
  esac
  return "$rc"
}

# A failed test is confirmed only when both probes find the device idle.
# Exit 75 requests a rerun after contention. Exit 2 marks an unreadable probe.
attempt() {
  local name="$1" before=0 after=0
  shift
  probe "before $name" || before=$?
  echo "::group::test: $name"
  if timeout --kill-after=60 "$limit" cargo test --locked --no-fail-fast "$@"; then
    echo "::endgroup::"
    return 0
  fi
  echo "::endgroup::"
  # The device's own figures trail a process that has just left it.
  sleep "${DEVICE_SUITE_SETTLE:-3}"
  probe "after $name failed" || after=$?
  if [ "$before" = 75 ] || [ "$after" = 75 ]; then return 75; fi
  if [ "$before" != 0 ] || [ "$after" != 0 ]; then return 2; fi
  return 1
}

# suite NAME CARGO-TEST-ARGUMENTS...
suite() {
  local name="$1" rc=0 idle=0
  shift
  echo "::group::build: $name"
  if ! timeout --kill-after=60 "$limit" cargo test --locked --no-fail-fast "$@" --no-run; then
    echo "::endgroup::"
    failed+=("$name (build)")
    return
  fi
  echo "::endgroup::"
  attempt "$name" "$@" || rc=$?
  if [ "$rc" = 75 ]; then
    echo "device-suite: $name failed with another job on the $lane device: it runs once more when the device is idle"
    DEVICE_IDLE_TRIES="${DEVICE_SUITE_RERUN_TRIES:-180}" GITHUB_OUTPUT='' bash "$here/device-idle.sh" "$lane" || idle=$?
    case "$idle" in
      0)
        rc=0
        attempt "$name, second run" "$@" || rc=$?
        [ "$rc" != 0 ] || echo "::notice::$name passed on its second run, after another job left the $lane device"
        ;;
      75) ;;
      *) probe_errors+=("the $lane device could not be read (before the second run of $name)") ;;
    esac
  fi
  case "$rc" in
    0 | 2) ;;
    75) unsettled+=("$name") ;;
    *) failed+=("$name") ;;
  esac
}

for build in "${core_builds[@]}"; do
  suite "core ($build)" -p turbo --features "$build"
done
# The core's run above holds conformance to MODEL; FASTEST is the tier
# the devices serve at.
TURBO_TEST_PRECISION=fastest suite "conformance at FASTEST" -p turbo --features "${core_builds[-1]}" --test conformance
# A model loaded and served on the device, read back from the runtime
# (server/tests/device_placement.rs), among the server's other tests.
suite "server ($server_build)" -p turbo-kserve --features "$server_build"
suite "gliner on the device" -p turbo-gliner --features "turbo/$lane" --test device
suite "relations on the device" -p turbo-relation --features "turbo/$lane" --test device
suite "schema extraction on the device" -p turbo-schema-extract --features "turbo/$lane" --test device
suite "tagger heads on the device" -p turbo-tagger --features "turbo/$lane" --test device
suite "sentence segmentation on the device" -p turbo-sat --features "turbo/$lane" --test device
suite "classifier heads on the device" -p turbo-analysis-embed --features "turbo/$lane" --test heads_device --test sequence_device
suite "BiLSTM tagger on the device" -p turbo-postag --features "turbo/$lane" --test bilstm_device
suite "ontology and concept tagging on the device" -p turbo-entity-linker --features "turbo/$lane" --test ontology_device --test concept_tagger --test ontology_vocabulary_eval

if [ ${#failed[@]} -gt 0 ]; then
  outcome=failed
  echo "device-suite: failed on the $lane device:"
  for name in "${failed[@]}"; do
    echo "  $name"
  done
elif [ ${#probe_errors[@]} -gt 0 ]; then
  outcome=probe-error
elif [ ${#unsettled[@]} -gt 0 ]; then
  outcome=shared
else
  outcome=passed
  echo "device-suite: every $lane command passed"
fi
for error in "${probe_errors[@]}"; do
  echo "::warning::$error"
done
if [ ${#unsettled[@]} -gt 0 ]; then
  echo "device-suite: no verdict, another job was on the $lane device at each run:"
  for name in "${unsettled[@]}"; do
    echo "  $name"
  done
fi
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "outcome=$outcome" >>"$GITHUB_OUTPUT"; fi
case "$outcome" in
  passed) exit 0 ;;
  shared | probe-error) exit 75 ;;
  *) exit 1 ;;
esac
