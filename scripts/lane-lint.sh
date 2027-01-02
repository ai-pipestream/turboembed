#!/usr/bin/env bash
# The lint lane's checks, run by the `lint` job of .github/workflows/ci.yml
# after it installs the toolchain (with clippy and the aarch64 target) and
# uv, and by scripts/machine-run.sh on a machine that has them. Its result
# stands for any run on the same tree (docs/ci-shortcuts.md), so it reads
# nothing from the event, the base or another job.
#
#   scripts/lane-lint.sh
#
# Environment: TURBO_TEST_REQUIRE_PWSH=1 also tests install.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
# The workflow's own environment (`env:` in ci.yml), which a machine does
# not have: without it a warning fails nothing there.
export RUSTFLAGS='-D warnings' CARGO_PROFILE_DEV_DEBUG=0
unset CARGO_ENCODED_RUSTFLAGS
step() {
  if [[ -n ${GITHUB_ACTIONS:-} ]]; then echo "::endgroup::"; echo "::group::$1"; else echo "== $1"; fi
}

# Run both tree suites once, including on the combined queue commit.
step "repository tree checks"
export TEST_SCRATCH
TEST_SCRATCH=$(mktemp -d /tmp/turbo-tree-scratch.XXXXXX)
scripts/test-in-scratch.sh cargo test --locked -p turbo-bench -p turbo-pins --test tree --no-fail-fast
rmdir "$TEST_SCRATCH"
unset TEST_SCRATCH
step "Hailo header downloads are tried again, failing tests are not"
scripts/hailo-host-ci-test.sh
step "Hailo session fixture with each supported SDK's headers"
bash scripts/hailo-host-ci.sh
step "repository-wide limit and identifier checks"
cargo test --locked -p turbo-analysis --test known_limits --test legacy_layer_ids --test legacy_model_ids
step "zoo card quality scores"
cargo run --locked -p turbo-zoo -- scores
cargo test --locked -p turbo-zoo --test card_scores
step "Hourly failure report names failed lanes"
scripts/report-main-hourly-test.sh
step "Release dry run report names the lanes that did not pass"
scripts/report-release-dry-run-test.sh
step "Nightly device suite scripts wait, classify and report"
scripts/device-idle-test.sh
scripts/device-suite-test.sh
scripts/device-real-suite-test.sh
scripts/report-device-nightly-test.sh
scripts/check-device-nightly-freshness-test.sh
step "queued review guard (offline)"
uv run --no-project --isolated --managed-python --python 3.13 python -B -m unittest discover -s scripts -p test_queued_review.py
step "approval gate rules (offline)"
uv run --no-project --isolated --managed-python --python 3.13 python -B -m unittest discover -s scripts -p test_approval_gate.py
step "pull request hand-off rules (offline)"
uv run --no-project --isolated --managed-python --python 3.13 python -B -m unittest discover -s scripts -p test_pr_handoff.py
step "auto-queue rules (offline)"
uv run --no-project --isolated --managed-python --python 3.13 python -B -m unittest discover -s scripts -p test_auto_queue.py
step "release publishing marks pre-releases and the latest release"
uv run --no-project --isolated --managed-python --python 3.13 scripts/publish-release-test.sh
step "release requires PyPI's copy of each wheel to be the one it built"
uv run --no-project --isolated --managed-python --python 3.13 scripts/check-pypi-sums-test.sh
step "the release manifest and installers install and refuse as they should"
TURBO_TEST_REQUIRE_PWSH=${TURBO_TEST_REQUIRE_PWSH:-0} scripts/install-test.sh
step "runner supervisor removes its registration"
uv run --no-project --isolated --managed-python --python 3.13 scripts/runner-supervise-test.sh
step "runner work volume guards"
sh .github/runner/test-wipe-identity.sh
step "offline exchange rate histories"
uv run --no-project --isolated --managed-python --python 3.13 python -B -m unittest discover -s scripts -p test_rate_history.py
step "per-amount currency evaluation"
uv run --no-project --isolated --managed-python --python 3.13 python -B -m unittest discover -s scripts -p test_currency_eval.py
step "header compiles as C11 and C++17 with no padding"
header=$(mktemp -d)
printf '#include <turbo/turbo.h>\n#include <turbo/turbo_backend.h>\n' > "$header/h.c"
cc -std=c11 -Wall -Wextra -Wpadded -Werror -pedantic -fsyntax-only -Iinclude "$header/h.c"
c++ -std=c++17 -Wall -Wextra -Wpadded -Werror -pedantic -fsyntax-only -x c++ -Iinclude "$header/h.c"
rm -r "$header"
step "clippy"
cargo clippy --workspace --all-targets
step "clippy (fuzz)"
cargo clippy -p turbo-goldens-tool --features fuzz --all-targets
step "bench feature configurations"
cargo clippy --locked -p turbo-bench --all-targets -- -D warnings
cargo clippy --locked -p turbo-bench --all-targets --features grammar -- -D warnings
cargo clippy --locked -p turbo-bench --all-targets --features lattice -- -D warnings
cargo clippy --locked -p turbo-bench --all-targets --features lattice,grammar,postag -- -D warnings
cargo clippy --locked -p turbo-bench --all-targets --features serving -- -D warnings
step "clippy (npu)"
cargo clippy -p turbo --features npu --all-targets
step "clippy (turboquant)"
cargo clippy -p turbo-vector-index --features turboquant --all-targets
step "clippy (pii reversible)"
cargo clippy -p turbo-pii --features reversible --all-targets
step "clippy (server pii-reversible)"
cargo clippy -p turbo-kserve --features pii-reversible --all-targets
# The light server build (docs/kserve-lite.md): every target, so a test of
# a full-only service that is not behind `full` fails here.
step "clippy (server kserve-lite)"
cargo clippy -p turbo-kserve --no-default-features --features kserve-lite --all-targets
# The arm64 machines (aarch64 Linux, Apple silicon) build without the
# x86_64 kernels. Checked only: the crates left out reach aws-lc-sys
# through ureq or rustls, or ring through turbo-eval's AEAD, and those
# build scripts need an aarch64 C compiler the runner does not have. The
# server is checked without catalog-http, its one way to ureq, as the full
# build and as the light one (docs/kserve-lite.md), and the zoo client
# without tls or s3; the docling example's server client depends on the
# server with default features. turbo-trainer-recipes reaches ureq through
# turbo-train-recipes and turbo-eval.
step "check (aarch64)"
cargo check --workspace --target aarch64-unknown-linux-gnu \
  --exclude turbo-bench --exclude turbo-bundle --exclude turbo-eval --exclude turbo-kserve \
  --exclude turbo-zoo --exclude turbo-train-components --exclude turbo-train-recipes \
  --exclude turbo-kserve-demo --exclude turbo-web --exclude turbo-example-docling \
  --exclude turbo-trainer-recipes \
  --exclude turbo-zoo-remote
cargo check -p turbo-kserve --no-default-features --features full --target aarch64-unknown-linux-gnu
cargo check -p turbo-kserve --no-default-features --target aarch64-unknown-linux-gnu
cargo check -p turbo-zoo-remote --no-default-features --target aarch64-unknown-linux-gnu
if [[ -n ${GITHUB_ACTIONS:-} ]]; then echo "::endgroup::"; fi
