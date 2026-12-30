#!/usr/bin/env bash
# Says whether a CI run needs the demo page's browser tests (docs/demo.md,
# scripts/e2e-web.sh), as a line for $GITHUB_OUTPUT: `page=true|false`.
# The hourly run and a start by hand always do. A pull request and a merge
# group do when their commits change a path the page, its server or a
# lesson is made from. When the changed paths cannot be read, they do too.
#
#   scripts/page-tests-needed.sh <event> [<base> <head>]
set -uo pipefail
export LC_ALL=C
event="${1:?event name}"
paths='^(demo/|turbo-web/|turbo-manual/|manual/|examples/manual/|server/|testdata/tiny-(bert|modernbert)-bundle/|bundle/recipes/potion/potion-base-8M\.json$|bundle/recipes/potion/potion-multilingual-128M\.json$|bundle/recipes/all-minilm-l6-v2\.json$|scripts/lesson-widths\.sh$|scripts/lesson-pooled\.sh$|scripts/(e2e-web|build-web|page-tests-needed)\.sh$|\.github/workflows/ci\.yml$)'
page=true
case "$event" in
  pull_request | merge_group)
    base="${2:?the base of the change}"
    head="${3:?the head of the change}"
    # A file moved out of a watched directory is listed under its old path too.
    if ! changed=$(git diff --name-only --no-renames --end-of-options "$base...$head" --); then
      echo "cannot read the changed paths between $base and $head: the page tests run" >&2
    elif ! grep -qE "$paths" <<<"$changed"; then
      page=false
    fi
    ;;
esac
echo "page=$page"
