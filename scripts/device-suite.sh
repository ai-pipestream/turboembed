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
# reading is taken again after a failure. DEVICE_SUITE_STEP_LIMIT seconds
# (90 minutes when unset) end a command that hangs, as a failure.
#
# Exit 0: every command passed. Exit 1: a command failed and no other job
# was seen on the device. Exit 75: a command failed while another job was
# using the device, so the run is no verdict on the commit. In a workflow
# the same three are written to GITHUB_OUTPUT as outcome=passed, failed or
# shared.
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
shared=no

# Whether another job is on the device now. A device that cannot be read
# is a failure of its own.
reading() {
  local rc=0
  bash "$here/device-idle.sh" "$lane" --once || rc=$?
  case "$rc" in
    0) ;;
    75) shared=yes; echo "::warning::another job is using the $lane device ($1)" ;;
    *) failed+=("the $lane device could not be read ($1)") ;;
  esac
}

# suite NAME CARGO-TEST-ARGUMENTS...
suite() {
  local name="$1"
  shift
  echo "::group::build: $name"
  if ! cargo test --locked --no-fail-fast "$@" --no-run; then
    echo "::endgroup::"
    failed+=("$name (build)")
    return
  fi
  echo "::endgroup::"
  reading "before $name"
  echo "::group::test: $name"
  if ! timeout --kill-after=60 "$limit" cargo test --locked --no-fail-fast "$@"; then
    echo "::endgroup::"
    failed+=("$name")
    # The device's own figures trail a process that has just left it.
    sleep "${DEVICE_SUITE_SETTLE:-3}"
    reading "after $name failed"
    return
  fi
  echo "::endgroup::"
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
suite "tagger heads on the device" -p turbo-tagger --features "turbo/$lane" --test device
suite "sentence segmentation on the device" -p turbo-sat --features "turbo/$lane" --test device
suite "classifier heads on the device" -p turbo-analysis-embed --features "turbo/$lane" --test heads_device --test sequence_device
suite "BiLSTM tagger on the device" -p turbo-postag --features "turbo/$lane" --test bilstm_device

if [ ${#failed[@]} -eq 0 ]; then
  outcome=passed
  echo "device-suite: every $lane command passed"
elif [ "$shared" = yes ]; then
  outcome=shared
  echo "device-suite: failed while another job was using the $lane device, so no verdict:"
else
  outcome=failed
  echo "device-suite: failed on the $lane device:"
fi
for name in "${failed[@]+"${failed[@]}"}"; do
  echo "  $name"
done
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "outcome=$outcome" >>"$GITHUB_OUTPUT"; fi
case "$outcome" in
  passed) exit 0 ;;
  shared) exit 75 ;;
  *) exit 1 ;;
esac
