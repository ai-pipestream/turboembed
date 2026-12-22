#!/usr/bin/env bash
# Writes <dir>/SHA256SUMS, the SHA-256 of every release asset in <dir>,
# one `<sha256>  <name>` line each, sorted by name, as sha256sum prints
# them (docs/release.md, docs/setup/verify-downloads.md).
#
# The assets are the archives and packages (*.tar.gz, *.zip, *.jar, *.pom,
# *.whl) and the two installers, install.sh and install.ps1, which must be
# there. A build job's `<asset>.sha256` beside an asset must name that
# asset and give the SHA-256 computed here, and a `.sha256` with no asset
# is refused: what the release publishes is what each job checked.
#
# usage: release-checksums.sh <dir>
set -euo pipefail

if (($# != 1)) || [[ ! -d "$1" ]]; then
  echo "usage: release-checksums.sh <dir>" >&2
  exit 2
fi
cd "$1"

if command -v sha256sum > /dev/null 2>&1; then
  sum=(sha256sum)
else
  sum=(shasum -a 256)
fi

fail() {
  echo "release-checksums.sh: $*" >&2
  exit 1
}

for installer in install.sh install.ps1; do
  [[ -f "$installer" ]] || fail "$installer is not in $1"
done

shopt -s nullglob
assets=()
for asset in *.tar.gz *.zip *.jar *.pom *.whl install.sh install.ps1; do
  [[ -f "$asset" ]] || fail "$asset is not a file"
  # The manifest's lines and the installers' reading of them hold one
  # plain name each.
  [[ "$asset" =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ]] || fail "'$asset' is not a plain file name"
  assets+=("$asset")
done
mapfile -t assets < <(printf '%s\n' "${assets[@]}" | LC_ALL=C sort -u)

declare -A digest
for asset in "${assets[@]}"; do
  line="$("${sum[@]}" "$asset")"
  digest[$asset]="${line%% *}"
done

for sidecar in *.sha256; do
  asset="${sidecar%.sha256}"
  [[ -n "${digest[$asset]+set}" ]] || fail "$sidecar has no asset $asset beside it"
  read -r want named rest < "$sidecar" || true
  named="${named#\*}"
  [[ -z "${rest:-}" && "$named" == "$asset" && "$(wc -l < "$sidecar")" -eq 1 ]] ||
    fail "$sidecar is not one '<sha256>  $asset' line"
  [[ "${want,,}" == "${digest[$asset]}" ]] ||
    fail "$sidecar says $want, but $asset has SHA-256 ${digest[$asset]}"
done

: > SHA256SUMS.tmp
for asset in "${assets[@]}"; do
  printf '%s  %s\n' "${digest[$asset]}" "$asset" >> SHA256SUMS.tmp
done
mv SHA256SUMS.tmp SHA256SUMS
"${sum[@]}" --check --strict --quiet SHA256SUMS ||
  fail "SHA256SUMS does not check against the files it lists"
echo "release-checksums.sh: SHA256SUMS lists ${#assets[@]} assets" >&2
