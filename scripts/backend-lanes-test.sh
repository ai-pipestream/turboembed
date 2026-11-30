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
# Git's default, set here so a global setting cannot hide the quoting
# the cases below with non-ASCII names are about.
git config core.quotePath true
mkdir -p core/metal analysis/unicode/src docs .github/actions/apt-install
mkdir -p server
cat > server/Cargo.toml <<'EOF'
[package]
name = "turbo-kserve"
version = "0.1.0"

[dependencies]
turbo = { path = "../core" }
EOF
echo kernel > core/metal/backend.mm
echo text > docs/page.md
echo parser > analysis/unicode/src/lib.rs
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
# staged <path>...: commits a file at each path from the index alone, so a
# name the working tree's file system might refuse or rewrite is kept as
# the bytes given.
staged() {
  local blob p
  blob="$(echo staged | git hash-object -w --stdin)"
  for p in "$@"; do
    git update-index --add --cacheinfo 100644 "$blob" "$p"
  done
  git commit -q -m staged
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

echo manifest > analysis/unicode/Cargo.toml; change
expect "a crate manifest under analysis needs every lane" pull_request true true true

echo manifest > analysis/unicode/Cargo.toml; change
expect "a crate manifest under analysis in a merge group needs every lane" merge_group true true true

mkdir -p analysis/unicode/gen; echo manifest > analysis/unicode/gen/Cargo.toml; change
expect "a manifest deeper under analysis needs every lane" merge_group true true true

echo script > analysis/unicode/build.rs; change
expect "a build script under analysis needs every lane" pull_request true true true

echo source > analysis/unicode/src/build.rs; change
expect "a source file named as a build script needs two" merge_group true true false

echo other > analysis/unicode/Cargo.toml.orig; echo other > analysis/unicode/xbuild.rs; change
expect "files named nearly as a manifest or a build script need two" pull_request true true false

for event in pull_request merge_group; do
  printf '\n[features]\ndefault = ["turbo/cuda-cublas"]\n' >> server/Cargo.toml
  change
  expect "server dependency features need Windows CUDA on $event" "$event" false false true
done

for crate in bundle trainer; do
  mkdir -p "$crate"
  echo '[dependencies]' > "$crate/Cargo.toml"; change
  expect "the $crate manifest needs Windows CUDA" merge_group false false true
done

for crate in server trainer; do
  mkdir -p "$crate"
  echo 'fn main() {}' > "$crate/build.rs"; change
  expect "the $crate build script needs Windows CUDA" pull_request false false true
done

mkdir -p server/src bench/src/throughput
touch server/src/build.rs bench/src/throughput/build.rs; change
expect "source modules named build.rs need no lane" merge_group false false false

mkdir -p bench clients/rust
touch bench/Cargo.toml clients/rust/build.rs; change
expect "a manifest and build script outside the backend graph need no lane" pull_request false false false

echo more >> analysis/unicode/src/lib.rs; echo '# feature wiring' >> server/Cargo.toml; change
expect "analysis source and a server manifest need all three lanes" pull_request true true true

echo more >> .github/actions/apt-install/action.yml; echo '# feature wiring' >> server/Cargo.toml; change
expect "an apt change and a server manifest need Linux and Windows" merge_group true false true

echo more >> .github/actions/apt-install/action.yml; change
expect "an apt-install change needs the Linux lane" pull_request true false false

# Git quotes these paths in a plain list ("core/\303\251/k.c"); the
# script reads them unquoted.
mkdir -p core/é; echo kernel > core/é/k.c; change
expect "a core file under a non-ASCII directory needs every lane" pull_request true true true

mkdir -p analysis/ünicode/src; echo parser > analysis/ünicode/src/lib.rs; change
expect "an analysis source under a non-ASCII directory needs two" merge_group true true false

mkdir -p analysis/ünicode; echo manifest > analysis/ünicode/Cargo.toml; change
expect "a manifest under a non-ASCII analysis directory needs every lane" pull_request true true true

echo more >> server/Cargo.toml; echo text > docs/naïve.md; change
expect "a server manifest beside a non-ASCII docs change needs the Windows lane" merge_group false false true

echo kernel > 'core/metal/a"b.mm'; change
expect "a core file named with a double quote needs every lane" pull_request true true true

# A byte that is no UTF-8 character (0xe9 alone) in a crate's directory.
staged "analysis/caf$(printf '\351')/build.rs"
expect "a build script under a non-UTF-8 analysis directory needs every lane" merge_group true true true

staged "analysis/caf$(printf '\351')/Cargo.toml"
expect "a manifest under a non-UTF-8 analysis directory needs every lane" pull_request true true true

staged "core/caf$(printf '\351').c"
expect "a core file with a non-UTF-8 name needs every lane" merge_group true true true

# A path is read whole: a backslash at its end escapes nothing, and spaces
# at either end stay part of it.
staged 'docs/readme\' server/Cargo.toml
expect "a path ending in a backslash leaves the next path whole" pull_request false false true

staged ' core/k.c' 'server/Cargo.toml '
expect "spaces around a path are part of its name" merge_group false false false

mkdir -p docs/archive; git mv core/metal/backend.mm docs/archive/backend.mm; change
expect "a file moved out of core needs every lane" merge_group true true true

git mv docs/page.md core/page.md; change
expect "a file moved into core needs every lane" pull_request true true true

git mv core/metal/backend.mm analysis/unicode/backend.mm; change
expect "a file moved from core to analysis needs every lane" merge_group true true true

git rm -q core/metal/backend.mm; change
expect "a file deleted from core needs every lane" merge_group true true true

echo more >> docs/page.md; change
expect "the scheduled run needs every lane" schedule true true true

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
