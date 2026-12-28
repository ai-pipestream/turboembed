#!/usr/bin/env bash
# Runs the installers against a release's own files with both checks
# required, the way a user runs them (docs/setup/verify-downloads.md), and
# shows that each check refuses what it is there to refuse:
#
#   1. install.sh installs the Linux x86_64 archive and install.ps1 the
#      Windows one, each checked against SHA256SUMS and against the
#      provenance bundle by `gh attestation verify`;
#   2. an archive with one byte changed is refused by the checksum;
#   3. the same archive with SHA256SUMS rewritten to match it is refused
#      by the provenance check, which the checksum alone cannot do;
#   4. the right archive with another source ref is refused by the
#      provenance check.
#
# usage: check-release-installers.sh <dir> <version> <source-ref> [<commit>]
#
# <dir> holds the release's assets, SHA256SUMS and
# turboembed-<version>-provenance.jsonl: what release.yml's checksums job
# makes, or a published release downloaded with `gh release download`.
# With <commit>, each installed BUILD must name it. Needs gh with
# `gh attestation verify --source-ref`, pwsh, and the network for the
# Sigstore trusted root; no GitHub login.
set -euo pipefail

if (($# < 3 || $# > 4)); then
  echo "usage: check-release-installers.sh <dir> <version> <source-ref> [<commit>]" >&2
  exit 2
fi
DIST="$(cd "$1" && pwd)"
VERSION="$2"
REF="$3"
COMMIT="${4:-}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "check-release-installers: $*" >&2
  exit 1
}

command -v gh > /dev/null 2>&1 || fail "gh is not on PATH"
command -v pwsh > /dev/null 2>&1 || fail "pwsh is not on PATH"
export TURBO_INSTALL_REQUIRE_CHECKSUM=1 TURBO_INSTALL_REQUIRE_ATTESTATION=1
provenance="turboembed-$VERSION-provenance.jsonl"
for file in SHA256SUMS "$provenance" install.sh install.ps1; do
  [[ -s "$DIST/$file" ]] || fail "$file is not in $DIST"
done

# A copy of the release in <dir>, with one byte of <archive> changed.
tamper() {
  local dir="$1" archive="$2" at byte
  mkdir "$dir"
  cp "$DIST/SHA256SUMS" "$DIST/$provenance" "$DIST/$archive" "$dir/"
  at=$(($(wc -c < "$dir/$archive") / 2))
  byte="$(dd if="$dir/$archive" bs=1 skip="$at" count=1 2> /dev/null | od -An -tu1 | tr -d ' \n')"
  # shellcheck disable=SC2059
  printf "$(printf '\\%03o' $((byte ^ 1)))" | dd of="$dir/$archive" bs=1 seek="$at" count=1 conv=notrunc 2> /dev/null
  ! cmp -s "$DIST/$archive" "$dir/$archive" || fail "the copy of $archive in $dir is unchanged"
}

# <dir>'s SHA256SUMS, rewritten to give <archive>'s changed SHA-256.
resum() {
  local dir="$1" archive="$2" digest
  digest="$(sha256sum "$dir/$archive" | cut -d ' ' -f 1)"
  awk -v n="$archive" -v d="$digest" '$2 == n { $0 = d "  " n } { print }' "$DIST/SHA256SUMS" > "$dir/SHA256SUMS"
  grep -qx "$digest  $archive" "$dir/SHA256SUMS" || fail "SHA256SUMS in $dir does not give the changed SHA-256"
}

# refused <what> <text> <dest> <command...>: exit 1, <text> said, nothing
# at <dest>.
refused() {
  local what="$1" text="$2" dest="$3" out rc=0
  shift 3
  out="$("$@" 2>&1)" || rc=$?
  printf '%s\n' "$out"
  ((rc == 1)) || fail "$what: exit $rc, not 1"
  [[ "$out" == *"$text"* ]] || fail "$what: no '$text' in the output"
  [[ ! -e "$dest" ]] || fail "$what: $dest was installed"
  echo "check-release-installers: refused $what"
}

installed() {
  local what="$1" dest="$2" file="$3" out
  shift 3
  out="$("$@")" || fail "$what: not installed"
  [[ "$out" == "$dest" ]] || fail "$what: printed '$out', not $dest"
  [[ -s "$dest/$file" ]] || fail "$what: $dest/$file is missing"
  if [[ -n "$COMMIT" ]]; then
    grep -q "commit $COMMIT" "$dest/BUILD" || fail "$what: $dest/BUILD does not name commit $COMMIT"
  fi
  echo "check-release-installers: installed $what"
}

for kind in sh ps1; do
  if [[ "$kind" == sh ]]; then
    name="turboembed-$VERSION-linux-x86_64"
    archive="$name.tar.gz"
    file=lib/libturbo.so
    install() {
      local from="$1" ref="$2" dir="$3"
      sh "$DIST/install.sh" --version "$VERSION" --platform linux-x86_64 --from "$from" --source-ref "$ref" --dir "$dir"
    }
  else
    name="turboembed-$VERSION-windows-x86_64"
    archive="$name.zip"
    file=bin/turbo.dll
    install() {
      local from="$1" ref="$2" dir="$3"
      pwsh -NoProfile -NonInteractive -File "$DIST/install.ps1" -Version "$VERSION" -From "$from" -SourceRef "$ref" -Dir "$dir"
    }
  fi
  [[ -s "$DIST/$archive" ]] || fail "$archive is not in $DIST"
  w="$WORK/$kind"
  mkdir "$w"

  installed "$archive with install.$kind" "$w/ok/$name" "$file" install "$DIST" "$REF" "$w/ok"

  tamper "$w/changed" "$archive"
  refused "a changed $archive (install.$kind, checksum)" "but SHA256SUMS says" "$w/out1/$name" \
    install "$w/changed" "$REF" "$w/out1"

  resum "$w/changed" "$archive"
  refused "a changed $archive with a matching SHA256SUMS (install.$kind, provenance)" \
    "gh attestation verify refused" "$w/out2/$name" install "$w/changed" "$REF" "$w/out2"

  refused "$archive from another ref (install.$kind, provenance)" "gh attestation verify refused" \
    "$w/out3/$name" install "$DIST" "refs/tags/v0.0.0-not-this-release" "$w/out3"
done
echo "check-release-installers: both installers install the attested archives and refuse changed ones"
