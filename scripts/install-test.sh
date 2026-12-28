#!/usr/bin/env bash
# The release manifest and the installers, offline, on archives made here
# with the release's layout: release-checksums.sh writes SHA256SUMS and
# refuses a build job's .sha256 that does not match; install.sh (under sh
# and bash) and install.ps1 (under pwsh, when it is on PATH or
# TURBO_TEST_REQUIRE_PWSH=1) install an archive that matches the manifest
# and refuse a changed one, one the manifest does not list, one with an
# entry outside its directory, and a missing manifest or provenance check
# when their switches require them. gh is kept off PATH, so the
# provenance check cannot run here; check-release-installers.sh runs it
# against a release's real attestation. Nothing leaves the machine.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

fail() {
  echo "install-test: $*" >&2
  exit 1
}

# A PATH with the tools the installers use and no gh: the system's own
# copies, where it has them, rather than any wrapper earlier on PATH.
mkdir bin
for tool in awk bash cat cp cut dd env gzip grep mkdir mktemp mv rm rmdir sed sh sha256sum sort tar tr uname wc; do
  found=""
  for dir in /usr/bin /bin; do
    if [[ -x "$dir/$tool" ]]; then
      found="$dir/$tool"
      break
    fi
  done
  ln -s "${found:-$(command -v "$tool")}" "bin/$tool"
done
PLAIN="$WORK/bin"
export TMPDIR="$WORK/tmp"
mkdir "$TMPDIR"
unset TURBO_INSTALL_REQUIRE_CHECKSUM TURBO_INSTALL_REQUIRE_ATTESTATION

version=v9.9.9
linux=turboembed-$version-linux-x86_64
windows=turboembed-$version-windows-x86_64

# The release's files: a Linux archive, its build job's .sha256, and the
# installers.
mkdir -p "src/$linux/lib" "src/$linux/bin" src/other
echo "turboembed $version, commit 0000000000000000000000000000000000000000" > "src/$linux/BUILD"
echo library > "src/$linux/lib/libturbo.so"
echo server > "src/$linux/bin/turbo-kserve"
echo outside > src/other/file
mkdir dist
tar -czf "dist/$linux.tar.gz" -C src "$linux"
(cd dist && sha256sum "$linux.tar.gz" > "$linux.tar.gz.sha256")
cp "$HERE/install.sh" "$HERE/install.ps1" dist/

# release-checksums.sh: the manifest lists every asset once, sorted, and
# refuses what does not match.
"$HERE/release-checksums.sh" dist 2> /dev/null
want="$(cd dist && LC_ALL=C sha256sum install.ps1 install.sh "$linux.tar.gz" | LC_ALL=C sort -k 2)"
[[ "$(cat dist/SHA256SUMS)" == "$want" ]] || fail "SHA256SUMS is not the sorted sums of the assets: $(cat dist/SHA256SUMS)"

refused_sums() {
  local what="$1" dir="$2" out
  if out="$("$HERE/release-checksums.sh" "$dir" 2>&1)"; then
    fail "release-checksums.sh accepted $what"
  fi
  [[ ! -e "$dir/SHA256SUMS" || "$dir" == dist ]] || fail "release-checksums.sh wrote SHA256SUMS for $what"
  echo "refused $what: $out"
}
cp -R dist bad-sidecar
rm bad-sidecar/SHA256SUMS
echo "$(printf '0%.0s' {1..64})  $linux.tar.gz" > "bad-sidecar/$linux.tar.gz.sha256"
refused_sums "a .sha256 that does not match" bad-sidecar
cp -R dist lone-sidecar
rm lone-sidecar/SHA256SUMS
cp "lone-sidecar/$linux.tar.gz.sha256" lone-sidecar/gone.zip.sha256
refused_sums "a .sha256 with no asset" lone-sidecar
cp -R dist no-installer
rm no-installer/SHA256SUMS no-installer/install.ps1
refused_sums "a release without install.ps1" no-installer
cp -R dist odd-name
rm odd-name/SHA256SUMS
cp "odd-name/$linux.tar.gz" "odd-name/a b.tar.gz"
refused_sums "an asset name with a space" odd-name

# A copy of the release in <dir> whose archive has one byte changed.
tamper() {
  local dir="$1" archive="$2" at byte
  cp -R dist "$dir"
  at=$(($(wc -c < "$dir/$archive") / 2))
  byte="$(dd if="$dir/$archive" bs=1 skip="$at" count=1 2> /dev/null | od -An -tu1 | tr -d ' \n')"
  # shellcheck disable=SC2059
  printf "$(printf '\\%03o' $((byte ^ 1)))" | dd of="$dir/$archive" bs=1 seek="$at" count=1 conv=notrunc 2> /dev/null
  ! cmp -s "dist/$archive" "$dir/$archive" || fail "the copy of $archive in $dir is unchanged"
}
tamper tampered "$linux.tar.gz"
cp -R dist unlisted
grep -v " $linux.tar.gz\$" dist/SHA256SUMS > unlisted/SHA256SUMS
cp -R dist twice
grep " $linux.tar.gz\$" dist/SHA256SUMS >> twice/SHA256SUMS
cp -R dist no-manifest
rm no-manifest/SHA256SUMS
# An archive whose sum is right but which holds a file beside its directory.
cp -R dist outside
tar -czf "outside/$linux.tar.gz" -C src "$linux" other
(cd outside && sha256sum install.ps1 install.sh "$linux.tar.gz" > SHA256SUMS)

# run <expect> <what> <dest dir> <command...>: <expect> is ok, refused (exit
# 1, nothing installed) or usage (exit 2). The temporary directory is empty
# after every run.
run() {
  local expect="$1" what="$2" dir="$3" out rc=0
  shift 3
  out="$(PATH="$PLAIN" "$@" 2>&1)" || rc=$?
  case "$expect" in
    ok) ((rc == 0)) || fail "$what: exit $rc: $out" ;;
    refused)
      ((rc == 1)) || fail "$what: exit $rc, not 1: $out"
      [[ ! -e "$dir" || -z "$(ls -A "$dir")" ]] || fail "$what: left $(ls -A "$dir") in $dir"
      ;;
    usage) ((rc == 2)) || fail "$what: exit $rc, not 2: $out" ;;
  esac
  [[ -z "$(ls -A "$TMPDIR")" ]] || fail "$what: left $(ls -A "$TMPDIR") in the temporary directory"
  printf '%s\n' "$out"
}

expect_in() {
  local text="$1" what="$2" out="$3"
  [[ "$out" == *"$text"* ]] || fail "$what: no '$text' in: $out"
}

for shell in sh bash; do
  t="$WORK/$shell"
  mkdir "$t"
  i=(env "$shell" "$WORK/dist/install.sh" --version "$version" --platform linux-x86_64)

  out="$(run ok "$shell: install" "$t/ok" "${i[@]}" --from dist --dir "$t/ok")"
  [[ "$(cat "$t/ok/$linux/lib/libturbo.so")" == library ]] || fail "$shell: the library is not installed"
  [[ "$(cat "$t/ok/$linux/bin/turbo-kserve")" == server ]] || fail "$shell: the server is not installed"
  [[ "$(ls -A "$t/ok")" == "$linux" ]] || fail "$shell: $t/ok holds $(ls -A "$t/ok")"
  expect_in "$t/ok/$linux" "$shell: install" "$out"
  expect_in "SHA-256: matches SHA256SUMS" "$shell: install" "$out"
  expect_in "provenance: NOT checked: the GitHub CLI (gh) is not on PATH" "$shell: install" "$out"
  out="$(run refused "$shell: install over an existing one" /nonexistent "${i[@]}" --from dist --dir "$t/ok")"
  expect_in "already exists" "$shell: install over an existing one" "$out"
  [[ "$(cat "$t/ok/$linux/lib/libturbo.so")" == library ]] || fail "$shell: the installed library changed"

  out="$(run refused "$shell: a changed archive" "$t/tampered" "${i[@]}" --from tampered --dir "$t/tampered")"
  expect_in "but SHA256SUMS says" "$shell: a changed archive" "$out"
  out="$(run refused "$shell: an unlisted archive" "$t/unlisted" "${i[@]}" --from unlisted --dir "$t/unlisted")"
  expect_in "does not list $linux.tar.gz exactly once" "$shell: an unlisted archive" "$out"
  out="$(run refused "$shell: an archive listed twice" "$t/twice" "${i[@]}" --from twice --dir "$t/twice")"
  expect_in "does not list $linux.tar.gz exactly once" "$shell: an archive listed twice" "$out"
  out="$(run refused "$shell: an entry outside" "$t/outside" "${i[@]}" --from outside --dir "$t/outside")"
  expect_in "holds an entry outside $linux/" "$shell: an entry outside" "$out"

  out="$(run refused "$shell: no manifest" "$t/no-manifest" "${i[@]}" --from no-manifest --dir "$t/no-manifest")"
  expect_in "TURBO_INSTALL_REQUIRE_CHECKSUM=1" "$shell: no manifest" "$out"
  out="$(run ok "$shell: no manifest, not required" "$t/unsummed" env TURBO_INSTALL_REQUIRE_CHECKSUM=0 \
    "${i[@]}" --from no-manifest --dir "$t/unsummed")"
  expect_in "SHA-256: NOT checked: no SHA256SUMS" "$shell: no manifest, not required" "$out"
  [[ -f "$t/unsummed/$linux/BUILD" ]] || fail "$shell: no manifest, not required: nothing installed"
  out="$(run refused "$shell: provenance required" "$t/required" env TURBO_INSTALL_REQUIRE_ATTESTATION=1 \
    "${i[@]}" --from dist --dir "$t/required")"
  expect_in "TURBO_INSTALL_REQUIRE_ATTESTATION=1" "$shell: provenance required" "$out"
  out="$(run refused "$shell: a switch that is not 0 or 1" "$t/switch" env TURBO_INSTALL_REQUIRE_CHECKSUM=yes \
    "${i[@]}" --from dist --dir "$t/switch")"
  expect_in "must be 0 or 1" "$shell: a switch that is not 0 or 1" "$out"

  run usage "$shell: an unknown option" "$t/usage" "${i[@]}" --frm dist > /dev/null
  run usage "$shell: an option without its value" "$t/usage" "${i[@]}" --dir > /dev/null
  out="$(run refused "$shell: --from without --version" "$t/latest" env "$shell" "$WORK/dist/install.sh" \
    --from dist --dir "$t/latest")"
  expect_in "--from needs --version" "$shell: --from without --version" "$out"
  out="$(run refused "$shell: a version that is no tag" "$t/badtag" env "$shell" "$WORK/dist/install.sh" \
    --version ../x --platform linux-x86_64 --from dist --dir "$t/badtag")"
  expect_in "is not a release tag" "$shell: a version that is no tag" "$out"
  out="$(run refused "$shell: an unknown platform" "$t/platform" env "$shell" "$WORK/dist/install.sh" \
    --version "$version" --platform beos --from dist --dir "$t/platform")"
  expect_in "unknown platform" "$shell: an unknown platform" "$out"
done
echo "install-test: install.sh installs and refuses as it should under sh and bash"

if ! command -v pwsh > /dev/null 2>&1; then
  [[ "${TURBO_TEST_REQUIRE_PWSH:-0}" != 1 ]] || fail "pwsh is not on PATH and TURBO_TEST_REQUIRE_PWSH=1"
  echo "install-test: pwsh is not on PATH: install.ps1 NOT tested (set TURBO_TEST_REQUIRE_PWSH=1 to require it)"
  exit 0
fi
PWSH="$(command -v pwsh)"

# The Windows archive, made with PowerShell's own Compress-Archive.
mkdir -p "src/$windows/bin" "src/$windows/lib"
echo "turboembed $version, commit 0000000000000000000000000000000000000000" > "src/$windows/BUILD"
echo library > "src/$windows/bin/turbo.dll"
echo import > "src/$windows/lib/turbo.lib"
zip_of() {
  "$PWSH" -NoProfile -NonInteractive -Command \
    "\$ErrorActionPreference = 'Stop'; Compress-Archive -Force -Path $1 -DestinationPath '$2'"
}
(cd src && zip_of "'$windows'" "$WORK/dist/$windows.zip")
(cd dist && sha256sum install.ps1 install.sh "$linux.tar.gz" "$windows.zip" | LC_ALL=C sort -k 2 > SHA256SUMS)
tamper ps-tampered "$windows.zip"
cp -R dist ps-unlisted
grep -v " $windows.zip\$" dist/SHA256SUMS > ps-unlisted/SHA256SUMS
cp -R dist ps-no-manifest
rm ps-no-manifest/SHA256SUMS
cp -R dist ps-outside
(cd src && zip_of "'$windows', 'other'" "$WORK/ps-outside/$windows.zip")
(cd ps-outside && sha256sum "$windows.zip" > SHA256SUMS)

t="$WORK/pwsh"
mkdir "$t"
p=(env "$PWSH" -NoProfile -NonInteractive -File "$WORK/dist/install.ps1" -Version "$version")
out="$(run ok "pwsh: install" "$t/ok" "${p[@]}" -From dist -Dir "$t/ok")"
[[ "$(cat "$t/ok/$windows/bin/turbo.dll")" == library ]] || fail "pwsh: the library is not installed"
[[ "$(ls -A "$t/ok")" == "$windows" ]] || fail "pwsh: $t/ok holds $(ls -A "$t/ok")"
expect_in "$t/ok/$windows" "pwsh: install" "$out"
expect_in "SHA-256: matches SHA256SUMS" "pwsh: install" "$out"
expect_in "provenance: NOT checked: the GitHub CLI (gh) is not on PATH" "pwsh: install" "$out"
out="$(run refused "pwsh: install over an existing one" /nonexistent "${p[@]}" -From dist -Dir "$t/ok")"
expect_in "already exists" "pwsh: install over an existing one" "$out"
out="$(run refused "pwsh: a changed archive" "$t/tampered" "${p[@]}" -From ps-tampered -Dir "$t/tampered")"
expect_in "but SHA256SUMS says" "pwsh: a changed archive" "$out"
out="$(run refused "pwsh: an unlisted archive" "$t/unlisted" "${p[@]}" -From ps-unlisted -Dir "$t/unlisted")"
expect_in "does not list $windows.zip exactly once" "pwsh: an unlisted archive" "$out"
out="$(run refused "pwsh: an entry outside" "$t/outside" "${p[@]}" -From ps-outside -Dir "$t/outside")"
expect_in "holds an entry outside $windows/" "pwsh: an entry outside" "$out"
out="$(run refused "pwsh: no manifest" "$t/no-manifest" "${p[@]}" -From ps-no-manifest -Dir "$t/no-manifest")"
expect_in "TURBO_INSTALL_REQUIRE_CHECKSUM=1" "pwsh: no manifest" "$out"
out="$(run ok "pwsh: no manifest, not required" "$t/unsummed" env TURBO_INSTALL_REQUIRE_CHECKSUM=0 \
  "${p[@]}" -From ps-no-manifest -Dir "$t/unsummed")"
expect_in "SHA-256: NOT checked: no SHA256SUMS" "pwsh: no manifest, not required" "$out"
out="$(run refused "pwsh: provenance required" "$t/required" env TURBO_INSTALL_REQUIRE_ATTESTATION=1 \
  "${p[@]}" -From dist -Dir "$t/required")"
expect_in "TURBO_INSTALL_REQUIRE_ATTESTATION=1" "pwsh: provenance required" "$out"
out="$(run refused "pwsh: a switch that is not 0 or 1" "$t/switch" env TURBO_INSTALL_REQUIRE_ATTESTATION=2 \
  "${p[@]}" -From dist -Dir "$t/switch")"
expect_in "must be 0 or 1" "pwsh: a switch that is not 0 or 1" "$out"
# PowerShell refuses a parameter it cannot bind with exit 1 (docs/setup/verify-downloads.md).
run refused "pwsh: an unknown parameter" "$t/usage" "${p[@]}" -Frm dist -Dir "$t/usage" > /dev/null
run refused "pwsh: a parameter without its value" "$t/usage" "${p[@]}" -From dist -Dir > /dev/null
echo "install-test: install.ps1 installs and refuses as it should under pwsh"
