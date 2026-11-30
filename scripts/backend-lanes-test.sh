#!/usr/bin/env bash
# Checks scripts/backend-lanes.sh against a small repository made for
# the purpose: each case is one commit on top of the same base.
set -euo pipefail

lanes="$(cd "$(dirname "$0")" && pwd)/backend-lanes.sh"
repo="$(mktemp -d)"
trap 'rm -rf "$repo"' EXIT
cd "$repo"
git init -q -b main .
git config user.name test
git config user.email test@example.invalid
mkdir -p core/metal analysis/unicode/src server/src docs .github/actions/apt-install
echo kernel > core/metal/backend.mm
echo text > docs/page.md
echo manifest > analysis/unicode/Cargo.toml
echo parser > analysis/unicode/src/lib.rs
echo manifest > server/Cargo.toml
echo script > server/build.rs
echo server > server/src/main.rs
echo action > .github/actions/apt-install/action.yml
git add -A
git commit -q -m base
base="$(git rev-parse HEAD)"

failed=0
# expect <name> <event> <linux> <macos> <windows>: compares the script's
# answer for base...HEAD, then goes back to the base.
expect() {
  local got want="linux=$3 macos=$4 windows=$5"
  got="$("$lanes" "$2" "$base" HEAD 2>/dev/null | tr '\n' ' ')"
  if [ "$got" != "$want " ]; then
    echo "FAIL $1: got '$got', want '$want'" >&2
    failed=1
  else
    echo "ok   $1"
  fi
  git reset -q --hard "$base"
}
change() {
  git add -A
  git commit -q -m change
}

echo more >> docs/page.md; change
expect "a docs change needs no lane" merge_group false false false

echo more >> core/metal/backend.mm; change
expect "a core change needs every lane" merge_group true true true

echo more >> analysis/unicode/src/lib.rs; change
expect "an analysis change needs the Linux and macOS lanes" merge_group true true false

echo more >> analysis/unicode/src/lib.rs; echo more >> docs/page.md; change
expect "an analysis and docs change in a pull request needs the same two" pull_request true true false

echo more >> analysis/unicode/src/lib.rs; echo more >> core/metal/backend.mm; change
expect "an analysis and core change needs every lane" merge_group true true true

echo lock > Cargo.lock; change
expect "a lock file change needs every lane" pull_request true true true

mkdir -p analysis/unicode; echo lock > analysis/unicode/Cargo.lock; change
expect "a file named as the lock file under analysis needs two" merge_group true true false

echo more >> analysis/unicode/Cargo.toml; change
expect "a crate manifest under analysis needs every lane" pull_request true true true

echo more >> analysis/unicode/Cargo.toml; change
expect "a crate manifest under analysis in a merge group needs every lane" merge_group true true true

mkdir -p analysis/unicode/gen; echo manifest > analysis/unicode/gen/Cargo.toml; change
expect "a manifest deeper under analysis needs every lane" merge_group true true true

echo script > analysis/unicode/build.rs; change
expect "a build script under analysis needs every lane" pull_request true true true

echo source > analysis/unicode/src/build.rs; change
expect "a source file named as a build script needs two" merge_group true true false

echo other > analysis/unicode/Cargo.toml.orig; echo other > analysis/unicode/xbuild.rs; change
expect "files named nearly as a manifest or a build script need two" pull_request true true false

echo more >> server/src/main.rs; change
expect "a source change in a crate outside core and analysis needs no lane" pull_request false false false

echo more >> server/Cargo.toml; change
expect "a crate manifest outside core and analysis needs the Windows lane" pull_request false false true

echo more >> server/Cargo.toml; change
expect "a crate manifest outside core and analysis in a merge group needs the Windows lane" merge_group false false true

mkdir -p trainer/recipes; echo manifest > trainer/recipes/Cargo.toml; change
expect "a new crate's manifest deeper outside analysis needs the Windows lane" merge_group false false true

echo more >> server/build.rs; change
expect "a build script outside core and analysis needs the Windows lane" pull_request false false true

git rm -q server/build.rs; change
expect "a build script deleted beside its manifest needs the Windows lane" merge_group false false true

git rm -q -r server; change
expect "a crate deleted outside core and analysis needs the Windows lane" pull_request false false true

echo source > server/src/build.rs; change
expect "a source file named as a build script outside analysis needs no lane" merge_group false false false

echo more >> server/Cargo.toml; echo more >> analysis/unicode/src/lib.rs; change
expect "a manifest outside analysis and an analysis source need every lane" merge_group true true true

echo more >> server/Cargo.toml; echo more >> .github/actions/apt-install/action.yml; change
expect "a manifest outside analysis and an apt-install change need Linux and Windows" pull_request true false true

echo more >> .github/actions/apt-install/action.yml; change
expect "an apt-install change needs the Linux lane" pull_request true false false

mkdir -p docs/archive; git mv core/metal/backend.mm docs/archive/backend.mm; change
expect "a file moved out of core needs every lane" merge_group true true true

git mv docs/page.md core/page.md; change
expect "a file moved into core needs every lane" pull_request true true true

git mv core/metal/backend.mm analysis/unicode/backend.mm; change
expect "a file moved from core to analysis needs every lane" merge_group true true true

git rm -q core/metal/backend.mm; change
expect "a file deleted from core needs every lane" merge_group true true true

echo more >> docs/page.md; change
expect "the daily run needs every lane" schedule true true true

got="$("$lanes" merge_group no-such-commit HEAD 2>/dev/null | tr '\n' ' ')"
if [ "$got" != "linux=true macos=true windows=true " ]; then
  echo "FAIL unreadable paths: got '$got'" >&2
  failed=1
else
  echo "ok   unreadable paths need every lane"
fi

# A pull request or merge group without both ends is a usage error that
# names the missing end, and it prints no lane lines, so a caller cannot
# take silence for "skip".
# usage <name> <words the error must have> <arguments...>
usage() {
  local name="$1" says="$2" out err rc=0
  shift 2
  out="$("$lanes" "$@" 2>"$repo/err")" || rc=$?
  err="$(cat "$repo/err")"
  rm -f "$repo/err"
  if [ "$rc" = 0 ] || [ -n "$out" ] || [[ "$err" != *"$says"* ]] || [[ "$err" == *"unbound variable"* ]]; then
    echo "FAIL $name: rc $rc, output '$out', error '$err'" >&2
    failed=1
  else
    echo "ok   $name"
  fi
}
usage "a missing base is named" "the base of the change" pull_request
usage "a missing head is named" "the head of the change" merge_group "$base"

exit "$failed"
