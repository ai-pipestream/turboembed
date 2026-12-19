#!/usr/bin/env bash
# Offline test for scripts/device-real-suite.sh with a stubbed cargo.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d -t device-real-test.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin"

cat >"$tmp/bin/cargo" <<'SH'
#!/usr/bin/env bash
echo "require_cuda=${TURBO_TEST_REQUIRE_CUDA:-} require_lz=${TURBO_TEST_REQUIRE_LEVELZERO:-} dev=${TURBO_TEST_DEVICE:-} prec=${TURBO_TEST_PRECISION:-} | $*" >>"$STUB_DIR/calls"
SH
chmod +x "$tmp/bin/cargo"

# Populate synthetic package directories for digest hashing.
for p in \
  "packages/urchade-gliner-small-v2.1-fda86c26/encoder-bundle" \
  "packages/fastino-gliner2-base-v1-sealed/encoder" \
  "packages/fastino-gliner2-base-v1-sealed/encoder-bundle" \
  "packages/jackboyla-glirel-large-v0-sealed/encoder-bundle" \
  "artifacts/microsoft-deberta-v3-large-tokenizer"; do
  mkdir -p "$tmp/zoo/$p"
done
printf '{}' >"$tmp/zoo/packages/urchade-gliner-small-v2.1-fda86c26/gliner.json"
printf '{}' >"$tmp/zoo/packages/urchade-gliner-small-v2.1-fda86c26/encoder-seal.json"
printf '{}' >"$tmp/zoo/packages/urchade-gliner-small-v2.1-fda86c26/encoder-bundle/manifest.json"
printf '{}' >"$tmp/zoo/packages/fastino-gliner2-base-v1-sealed/encoder/deberta.json"
printf '{}' >"$tmp/zoo/packages/fastino-gliner2-base-v1-sealed/encoder-seal.json"
printf '{}' >"$tmp/zoo/packages/fastino-gliner2-base-v1-sealed/encoder-bundle/manifest.json"
printf '{}' >"$tmp/zoo/packages/jackboyla-glirel-large-v0-sealed/glirel.json"
printf '{}' >"$tmp/zoo/packages/jackboyla-glirel-large-v0-sealed/encoder-seal.json"
printf '{}' >"$tmp/zoo/packages/jackboyla-glirel-large-v0-sealed/encoder-bundle/manifest.json"
printf 'spm' >"$tmp/zoo/artifacts/microsoft-deberta-v3-large-tokenizer/spm.model"

export PATH="$tmp/bin:$PATH"
export STUB_DIR="$tmp"
export TURBO_ZOO_HOME="$tmp/zoo"
export TURBO_ICPX=true

for lane in cuda levelzero; do
  rm -f "$tmp/calls"
  out="$(bash "$here/device-real-suite.sh" "$lane")"
  grep -Fq "digests (urchade-gliner-small-v2.1):" <<<"$out"
  grep -Fq "digests (fastino-gliner2-base-v1):" <<<"$out"
  grep -Fq "digests (jackboyla-glirel-large-v0):" <<<"$out"
  grep -Fq "gliner-verify" "$tmp/calls"
  grep -Fq "gliner2-verify" "$tmp/calls"
  grep -Fq "glirel-verify" "$tmp/calls"
  grep -Fq "prec=model | test --release --locked -p turbo-gliner --features turbo/$lane --test real_device" "$tmp/calls"
  grep -Fq "prec=exact | test --release --locked -p turbo-schema-extract --features turbo/$lane --test device_real" "$tmp/calls"
  if [ "$lane" = cuda ]; then
    grep -Fq "test --release --locked -p turbo-kserve --features cuda --test glirel_real_served" "$tmp/calls"
  fi
done

if bash "$here/device-real-suite.sh" metal >/dev/null 2>&1; then
  echo "expected unknown lane to fail" >&2
  exit 1
fi

echo "device-real-suite: all cases passed"
