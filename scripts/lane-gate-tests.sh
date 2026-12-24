#!/usr/bin/env bash
# The gate-tests lane: workspace and core library tests, run by the
# `gate-tests` job of .github/workflows/ci.yml after it installs the
# toolchain, and by scripts/machine-run.sh. Its result stands for any run
# on the same tree (docs/ci-shortcuts.md), so it reads nothing from the
# event, the base or another job.
#
#   scripts/lane-gate-tests.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# The workflow's own environment (`env:` in ci.yml), which a machine does
# not have: without it a warning fails nothing there.
export RUSTFLAGS='-D warnings' CARGO_PROFILE_DEV_DEBUG=0
unset CARGO_ENCODED_RUSTFLAGS
export TEST_SCRATCH
TEST_SCRATCH=$(mktemp -d /tmp/turbo-gate-scratch.XXXXXX)
echo "== workspace library tests"
scripts/test-in-scratch.sh cargo test --locked --workspace --lib --exclude turbo --exclude turbo-fuzz --no-fail-fast
# The core's own tests enable internals and need a separate libturbo.rlib (#358).
echo "== core library tests"
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-target}/core scripts/test-in-scratch.sh cargo test --locked -p turbo --lib --no-fail-fast
echo "== the tests left their scratch directory empty"
rmdir "$TEST_SCRATCH"
