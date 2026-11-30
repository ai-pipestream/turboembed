#!/usr/bin/env bash
# What publish-release.sh would run for each kind of tag (issue #2904),
# read from its dry run inside a checkout whose origin holds real tags.
set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/publish-release.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Nothing of the machine's or the user's Git configuration is read.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
git init --quiet --bare "$WORK/origin.git"
git clone --quiet "$WORK/origin.git" "$WORK/checkout" 2>/dev/null
cd "$WORK/checkout"
git -c user.name=test -c user.email=test@example.invalid commit --quiet --allow-empty -m "a release"
# Full releases, among them one whose minor has two digits, and tags that
# are not full library releases, each of a higher number than those.
for tag in v0.1.0 v0.2.0 v0.9.0 v0.10.0 v0.11.0-rc.1 v9.9.9-alpha.1 models-coref-litbank-1 vocab-en-99; do
  git tag "$tag"
done
git push --quiet origin --tags
mkdir dist
cd dist
echo "the notes" > notes
touch "a b.tar.gz" lib.zip

fail() {
  echo "publish-release-test: $*" >&2
  exit 1
}

# The command for a tag, or "refused" when the script exits non-zero and
# prints no command.
planned() {
  local out
  if out="$("$SCRIPT" --dry-run "$@" 2>/dev/null)"; then
    printf '%s\n' "$out"
  elif [[ -z "$out" ]]; then
    echo refused
  else
    fail "refused $* and still printed: $out"
  fi
}

expect() {
  local tag=$1 want=$2 got
  got="$(planned "$tag" notes "a b.tar.gz" lib.zip)"
  if [[ "$want" != refused ]]; then
    want="gh release create $tag $want --title $tag --notes-file notes a\\ b.tar.gz lib.zip "
  fi
  [[ "$got" == "$want" ]] || fail "$tag: expected '$want', got '$got'"
}

# A pre-release is marked as one, and nothing says Latest.
expect v0.11.0-alpha.1 "--verify-tag --prerelease"
expect v0.10.0-rc.1 "--verify-tag --prerelease"
# The newest full release is Latest: a new one above every full tag, and
# the highest one that is there. v0.10.0 is above v0.9.0, and neither
# pre-release above it counts.
expect v0.10.1 "--verify-tag --latest"
expect v1.0.0 "--verify-tag --latest"
expect v0.10.0 "--verify-tag --latest"
# A fix on an older line leaves Latest where it is.
expect v0.9.1 "--verify-tag --latest=false"
expect v0.2.0 "--verify-tag --latest=false"
# A model or data release never takes Latest, and its tag need not be
# pushed first.
expect models-coref-litbank-2 "--latest=false"
expect vocab-en-100 "--latest=false"
# A tag that reads as a version and is not one is refused.
for tag in v1.2 v1.2.3.4 v1.2.3+build v1.2.3- v01.x "" --latest; do
  expect "$tag" refused
done

# With no notes file, or without an origin to read the tags from, nothing
# is planned: a full release is not called Latest on a guess.
[[ "$(planned v1.0.0 no-such-notes lib.zip)" == refused ]] || fail "a missing notes file is not refused"
git remote remove origin
[[ "$(planned v1.0.0 notes lib.zip)" == refused ]] || fail "a checkout without an origin is not refused"
[[ "$(planned v1.0.0-rc.1 notes)" == "gh release create v1.0.0-rc.1 --verify-tag --prerelease --title v1.0.0-rc.1 --notes-file notes " ]] ||
  fail "a pre-release without assets"

echo "publish-release-test: ok"
