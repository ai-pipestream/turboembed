#!/usr/bin/env bash
# device-real-suite.sh cuda|levelzero
#
# Runs the real-checkpoint GLiNER, GLiNER2, GLiREL and schema-extraction
# device parity tests against sealed packages cached on the device runner
# (#2926). Verifies each package with turbo-bundle and prints the SHA-256
# digests of its manifests and seals to the log before running any test.
#
# Package directories are read from GLINER_PACKAGE, GLINER2_PACKAGE,
# GLIREL_PACKAGE and GLIREL_SPM, or discovered under
# TURBO_ZOO_HOME (default ~/.local/share/turbo-zoo).
set -euo pipefail

lane=${1:?expected cuda or levelzero}
case "$lane" in
  cuda)
    export TURBO_TEST_REQUIRE_CUDA=1
    server_feature=cuda
    ;;
  levelzero)
    export TURBO_TEST_REQUIRE_LEVELZERO=1
    server_feature=levelzero-onednn
    if ! command -v "${TURBO_ICPX:-icpx}" >/dev/null 2>&1 && [ -r /opt/intel/oneapi/setvars.sh ]; then
      set +u
      # shellcheck disable=SC1091
      . /opt/intel/oneapi/setvars.sh >/dev/null
      set -u
    fi
    ;;
  *)
    echo "device-real-suite: unknown lane $lane" >&2
    exit 2
    ;;
esac
export TURBO_TEST_DEVICE="$lane"

zoo="${TURBO_ZOO_HOME:-$HOME/.local/share/turbo-zoo}"
gliner_pkg="${GLINER_PACKAGE:-$zoo/packages/urchade-gliner-small-v2.1-fda86c26}"
gliner2_pkg="${GLINER2_PACKAGE:-$zoo/packages/fastino-gliner2-base-v1-sealed}"
glirel_pkg="${GLIREL_PACKAGE:-$zoo/packages/jackboyla-glirel-large-v0-sealed}"
glirel_spm="${GLIREL_SPM:-$zoo/artifacts/microsoft-deberta-v3-large-tokenizer/spm.model}"

require_dir() {
  local label="$1" dir="$2"
  if [ ! -d "$dir" ]; then
    echo "device-real-suite: missing $label directory ($dir)" >&2
    exit 1
  fi
}

require_dir "GLiNER package" "$gliner_pkg"
require_dir "GLiNER2 package" "$gliner2_pkg"
require_dir "GLiREL package" "$glirel_pkg"
if [ ! -f "$glirel_spm" ]; then
  echo "device-real-suite: missing GLiREL spm.model ($glirel_spm)" >&2
  exit 1
fi

echo "::group::verify sealed packages and record digests"
cargo run --release --locked -p turbo-bundle -- gliner-verify "$gliner_pkg"
cargo run --release --locked -p turbo-bundle -- gliner2-verify "$gliner2_pkg"
cargo run --release --locked -p turbo-bundle -- glirel-verify "$glirel_pkg"

sha256_rel() {
  local root="$1" rel="$2"
  printf '%s  %s\n' "$(sha256sum "$root/$rel" | awk '{print $1}')" "$rel"
}

echo "digests (urchade-gliner-small-v2.1):"
sha256_rel "$gliner_pkg" "gliner.json"
sha256_rel "$gliner_pkg" "encoder-seal.json"
sha256_rel "$gliner_pkg" "encoder-bundle/manifest.json"
echo "digests (fastino-gliner2-base-v1):"
sha256_rel "$gliner2_pkg" "encoder/deberta.json"
sha256_rel "$gliner2_pkg" "encoder-seal.json"
sha256_rel "$gliner2_pkg" "encoder-bundle/manifest.json"
echo "digests (jackboyla-glirel-large-v0):"
sha256_rel "$glirel_pkg" "glirel.json"
sha256_rel "$glirel_pkg" "encoder-seal.json"
sha256_rel "$glirel_pkg" "encoder-bundle/manifest.json"
echo "::endgroup::"

export GLINER_PACKAGE="$gliner_pkg"
export GLINER2_PACKAGE="$gliner2_pkg"
export GLIREL_PACKAGE="$glirel_pkg"
export GLIREL_SPM="$glirel_spm"
export DEVICE_REPS="${DEVICE_REPS:-1}"

for precision in model exact; do
  export TURBO_TEST_PRECISION="$precision"
  echo "::group::real parity ($lane, $precision): turbo-gliner"
  cargo test --release --locked -p turbo-gliner --features "turbo/$lane" --test real_device \
    the_real_checkpoint_on_the_backend_table_scores_as_its_package -- --ignored --nocapture
  echo "::endgroup::"

  echo "::group::real parity ($lane, $precision): turbo-relation"
  cargo test --release --locked -p turbo-relation --features "turbo/$lane" --test device_real \
    -- --ignored --nocapture --test-threads=1
  echo "::endgroup::"

  echo "::group::real parity ($lane, $precision): turbo-schema-extract"
  GLINER2_PACKAGE="$gliner2_pkg/encoder" \
    GLINER2_BUNDLE="$gliner2_pkg/encoder-bundle" \
    GLINER2_CHECKPOINT="$gliner2_pkg" \
    cargo test --release --locked -p turbo-schema-extract --features "turbo/$lane" --test device_real \
    -- --ignored --nocapture
  echo "::endgroup::"
done

if [ "$lane" = cuda ]; then
  echo "::group::real served parity ($lane): turbo-kserve glirel_real_served"
  cargo test --release --locked -p turbo-kserve --features "$server_feature" --test glirel_real_served \
    -- --ignored --nocapture
  echo "::endgroup::"
fi

echo "device-real-suite: every $lane real-checkpoint check passed"
