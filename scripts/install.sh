#!/bin/sh
# Installs a turboembed release archive for Linux or macOS after checking
# it (docs/setup/verify-downloads.md):
#
#   1. its SHA-256 against the release's SHA256SUMS manifest, and
#   2. its build provenance with `gh attestation verify`, when the GitHub
#      CLI is on PATH: the archive must have been built by
#      .github/workflows/release.yml of ai-pipestream/turboembed, from the
#      release's tag, on a GitHub-hosted runner.
#
# A check that fails always stops the install. A check that cannot run (no
# manifest, no gh, no provenance file) stops it only when its switch is 1:
#
#   TURBO_INSTALL_REQUIRE_CHECKSUM     1 (the default) or 0
#   TURBO_INSTALL_REQUIRE_ATTESTATION  0 (the default) or 1
#
# The archive is unpacked as <dir>/turboembed-<version>-<platform>; an
# existing directory of that name is never replaced. Nothing outside it is
# touched: no PATH, profile or system directory.
#
# usage: install.sh [--version <tag>] [--dir <dir>] [--platform <name>]
#                   [--from <dir>] [--source-ref <ref>]
#
#   --version     the release tag, such as v0.2.0; default: the latest
#                 release (needs curl)
#   --dir         where to unpack; default: the current directory
#   --platform    linux-x86_64, linux-aarch64, macos-arm64 or android;
#                 default: this machine's
#   --from        a directory that already holds the archive, SHA256SUMS
#                 and turboembed-<version>-provenance.jsonl; nothing is
#                 downloaded
#   --source-ref  the git ref the archive must have been built from;
#                 default: refs/tags/<version> for a v<digit> version, and
#                 refs/heads/<version> for any other (a dry-run build)
set -eu

REPO=ai-pipestream/turboembed
WORKFLOW=$REPO/.github/workflows/release.yml

usage() {
  echo "usage: install.sh [--version <tag>] [--dir <dir>] [--platform <name>] [--from <dir>] [--source-ref <ref>]" >&2
  echo "(docs/setup/verify-downloads.md)" >&2
  exit 2
}

say() {
  echo "install.sh: $*" >&2
}

die() {
  say "$*"
  exit 1
}

version=latest
dir=.
platform=
from=
source_ref=
while [ $# -gt 0 ]; do
  case $1 in
    --version | --dir | --platform | --from | --source-ref)
      [ $# -ge 2 ] || usage
      case $1 in
        --version) version=$2 ;;
        --dir) dir=$2 ;;
        --platform) platform=$2 ;;
        --from) from=$2 ;;
        --source-ref) source_ref=$2 ;;
      esac
      shift 2
      ;;
    -h | --help) usage ;;
    *) usage ;;
  esac
done

require_checksum=${TURBO_INSTALL_REQUIRE_CHECKSUM:-1}
require_attestation=${TURBO_INSTALL_REQUIRE_ATTESTATION:-0}
case $require_checksum in
  0 | 1) ;;
  *) die "TURBO_INSTALL_REQUIRE_CHECKSUM must be 0 or 1, not '$require_checksum'" ;;
esac
case $require_attestation in
  0 | 1) ;;
  *) die "TURBO_INSTALL_REQUIRE_ATTESTATION must be 0 or 1, not '$require_attestation'" ;;
esac

if [ -z "$platform" ]; then
  case "$(uname -s) $(uname -m)" in
    "Linux x86_64" | "Linux amd64") platform=linux-x86_64 ;;
    "Linux aarch64" | "Linux arm64") platform=linux-aarch64 ;;
    "Darwin arm64") platform=macos-arm64 ;;
    "Darwin x86_64")
      # A shell under Rosetta reports x86_64 on Apple silicon.
      if [ "$(sysctl -n hw.optional.arm64 2> /dev/null || true)" = 1 ]; then
        platform=macos-arm64
      else
        die "there is no archive for an Intel Mac; build from the source tree (docs/metal.md)"
      fi
      ;;
    *) die "there is no archive for $(uname -s) $(uname -m); build from the source tree (docs/release.md, Other platforms)" ;;
  esac
fi
case $platform in
  linux-x86_64 | linux-aarch64 | macos-arm64 | android) ;;
  *) die "unknown platform '$platform': linux-x86_64, linux-aarch64, macos-arm64 or android" ;;
esac

fetch() {
  curl --fail --silent --show-error --location --proto '=https' --tlsv1.2 --retry 3 "$@"
}

if [ "$version" = latest ]; then
  [ -z "$from" ] || die "--from needs --version"
  command -v curl > /dev/null 2>&1 || die "finding the latest release needs curl"
  # The latest release's page is where /releases/latest leads.
  url=$(fetch --head --output /dev/null --write-out '%{url_effective}' "https://github.com/$REPO/releases/latest") ||
    die "cannot find the latest release at https://github.com/$REPO/releases/latest"
  version=${url##*/}
  case $version in
    v[0-9]*) ;;
    *) die "$REPO has no latest release" ;;
  esac
fi
case $version in
  -* | *[!A-Za-z0-9._-]* | "") die "'$version' is not a release tag" ;;
esac
if [ -z "$source_ref" ]; then
  case $version in
    v[0-9]*) source_ref=refs/tags/$version ;;
    *) source_ref=refs/heads/$version ;;
  esac
fi

name=turboembed-$version-$platform
archive=$name.tar.gz
provenance=turboembed-$version-provenance.jsonl
dest=$dir/$name
[ ! -e "$dest" ] && [ ! -L "$dest" ] || die "$dest already exists; remove it or pick another --dir"

work=$(mktemp -d "${TMPDIR:-/tmp}/turboembed-install.XXXXXX")
stage=
trap 'rm -rf "$work"; if [ -n "$stage" ]; then rm -rf "$stage"; fi' EXIT
trap 'exit 1' HUP INT TERM

# get <file>: puts the release's <file> in $work, or fails.
if [ -n "$from" ]; then
  [ -d "$from" ] || die "--from $from is not a directory"
  get() {
    [ -f "$from/$1" ] && cp "$from/$1" "$work/$1"
  }
  where=$from
else
  command -v curl > /dev/null 2>&1 || die "downloading needs curl"
  get() {
    fetch --output "$work/$1" "https://github.com/$REPO/releases/download/$version/$1"
  }
  where=https://github.com/$REPO/releases/tag/$version
fi

say "$archive from $where"
get "$archive" || die "cannot get $archive from $where"

# The SHA-256 of <file> in lower-case hex, or nothing when the machine has
# no tool to compute one.
sha256() {
  if command -v sha256sum > /dev/null 2>&1; then
    set -- sha256sum "$1"
  elif command -v shasum > /dev/null 2>&1; then
    set -- shasum -a 256 "$1"
  elif command -v openssl > /dev/null 2>&1; then
    set -- openssl dgst -sha256 -r "$1"
  else
    return 0
  fi
  "$@" | cut -d ' ' -f 1 | tr 'A-F' 'a-f'
}

# 1. The SHA-256 against SHA256SUMS.
if get SHA256SUMS; then
  # The one line that names the archive, in sha256sum's text or binary form.
  expected=$(awk -v n="$archive" '
    { f = $2; sub(/^\*/, "", f) }
    NF == 2 && f == n { print tolower($1); c++ }
    END { if (c != 1) exit 1 }' "$work/SHA256SUMS") ||
    die "SHA256SUMS does not list $archive exactly once; nothing is installed"
  case $expected in
    *[!0-9a-f]*) die "SHA256SUMS has no SHA-256 for $archive; nothing is installed" ;;
  esac
  [ ${#expected} -eq 64 ] || die "SHA256SUMS has no SHA-256 for $archive; nothing is installed"
  actual=$(sha256 "$work/$archive")
  [ ${#actual} -eq 64 ] || die "no sha256sum, shasum or openssl to compute a SHA-256 with"
  if [ "$actual" != "$expected" ]; then
    die "$archive has SHA-256 $actual, but SHA256SUMS says $expected: refused, nothing is installed"
  fi
  checksum="matches SHA256SUMS"
elif [ "$require_checksum" = 1 ]; then
  die "cannot get SHA256SUMS from $where; nothing is installed (TURBO_INSTALL_REQUIRE_CHECKSUM=1)"
else
  say "warning: cannot get SHA256SUMS from $where; the SHA-256 is NOT checked (TURBO_INSTALL_REQUIRE_CHECKSUM=0)"
  checksum="NOT checked: no SHA256SUMS"
fi

# 2. The build provenance, offline from the release's own attestation
# bundle, so gh needs no login.
unchecked=
if ! command -v gh > /dev/null 2>&1; then
  unchecked="the GitHub CLI (gh) is not on PATH"
elif ! gh attestation verify --help 2> /dev/null | grep -q -e '--source-ref'; then
  unchecked="this gh is too old for 'gh attestation verify --source-ref'; update it"
elif ! get "$provenance"; then
  unchecked="cannot get $provenance from $where"
fi
if [ -z "$unchecked" ]; then
  if ! gh attestation verify "$work/$archive" --hostname github.com --repo "$REPO" --bundle "$work/$provenance" \
    --signer-workflow "$WORKFLOW" --source-ref "$source_ref" --deny-self-hosted-runners >&2; then
    die "gh attestation verify refused $archive: it is not the archive $WORKFLOW built from $source_ref; nothing is installed"
  fi
  attestation="built by $WORKFLOW from $source_ref"
elif [ "$require_attestation" = 1 ]; then
  die "the build provenance cannot be checked: $unchecked; nothing is installed (TURBO_INSTALL_REQUIRE_ATTESTATION=1)"
else
  say "warning: the build provenance is NOT checked: $unchecked (TURBO_INSTALL_REQUIRE_ATTESTATION=0)"
  attestation="NOT checked: $unchecked"
fi

# Every entry sits under the archive's own directory.
tar -tzf "$work/$archive" > "$work/entries" || die "$archive is not a gzip tar archive"
awk -v n="$name" '
  { e = $0; sub(/^\.\//, "", e) }
  e != n && e != n "/" && index(e, n "/") != 1 { bad = 1 }
  e ~ /(^|\/)\.\.(\/|$)/ { bad = 1 }
  END { exit bad }' "$work/entries" || die "$archive holds an entry outside $name/; nothing is installed"

mkdir -p "$dir"
stage=$(mktemp -d "$dir/.turboembed-install.XXXXXX")
tar -xzf "$work/$archive" -C "$stage"
[ -d "$stage/$name" ] || die "$archive does not hold $name/"
[ ! -e "$dest" ] && [ ! -L "$dest" ] || die "$dest already exists; remove it or pick another --dir"
mv "$stage/$name" "$dest"
rmdir "$stage"
stage=

say "SHA-256: $checksum"
say "provenance: $attestation"
if [ -f "$dest/BUILD" ]; then
  sed -n '1p' "$dest/BUILD" >&2
fi
echo "$dest"
