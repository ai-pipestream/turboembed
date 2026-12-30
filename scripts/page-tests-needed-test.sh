#!/usr/bin/env bash
# Checks scripts/page-tests-needed.sh against a small repository made for
# the purpose: each case is one commit on top of the same base.
set -euo pipefail
needed="$(cd "$(dirname "$0")" && pwd)/page-tests-needed.sh"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_CONFIG GIT_CONFIG_PARAMETERS
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
repo="$(mktemp -d)"
trap 'rm -rf "$repo"' EXIT
cd "$repo"
git init -q -b main .
git config user.name test
git config user.email test@example.invalid
mkdir -p demo docs
echo page > demo/page.html
echo text > docs/page.md
git add -A
git commit -q -m base
base="$(git rev-parse HEAD)"
failed=0
is() { # <name> <expected> <arguments...>
  local name=$1 expected=$2 got
  shift 2
  got="$("$needed" "$@" 2>/dev/null)" || got="rc $?"
  if [[ $got == "$expected" ]]; then echo "ok   $name"; else echo "FAIL $name: $got" >&2; failed=1; fi
}
change() { # <expected> <path>: a commit that writes one path
  mkdir -p "$(dirname "$2")"
  echo change >> "$2"
  git add -A
  git commit -q -m "$2"
  for event in pull_request merge_group; do is "$event with $2" "page=$1" "$event" "$base" HEAD; done
  git reset -q --hard "$base"
}
for path in demo/web/e2e/learn.test.ts turbo-web/src/lib.rs turbo-manual/src/main.rs manual/start/first-call.md \
  examples/manual/src/book.rs server/src/lib.rs testdata/tiny-bert-bundle/manifest.json \
  testdata/tiny-modernbert-bundle/manifest.json bundle/recipes/potion/potion-base-8M.json \
  bundle/recipes/potion/potion-multilingual-128M.json bundle/recipes/all-minilm-l6-v2.json \
  scripts/lesson-widths.sh scripts/lesson-pooled.sh scripts/e2e-web.sh scripts/build-web.sh \
  scripts/page-tests-needed.sh .github/workflows/ci.yml; do
  change true "$path"
done
for path in docs/demo.md analysis/demo/lib.rs bundle/recipes/other.json scripts/e2e-web.sh.md .github/workflows/release.yml; do
  change false "$path"
done
git mv demo/page.html docs/page.html
git commit -q -m moved
is "a file moved out of demo/" page=true pull_request "$base" HEAD
git reset -q --hard "$base"
for event in schedule workflow_dispatch; do is "$event" page=true "$event"; done
is "a base that is not there" page=true pull_request 0000000000000000000000000000000000000001 HEAD
is "a base that reads as an option" page=true pull_request --output=x HEAD
if "$needed" pull_request >/dev/null 2>&1; then echo "FAIL a missing base passes" >&2; failed=1; else echo "ok   a missing base is an error"; fi
exit "$failed"
