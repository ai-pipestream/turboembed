#!/usr/bin/env bash
# Says which accelerator lanes a CI run needs, as lines for
# $GITHUB_OUTPUT: `linux=true|false` (CUDA and Level Zero),
# `macos=true|false` (Metal) and `windows=true|false` (CUDA built with
# MSVC). A lane is needed when the run is not for a pull request or a
# merge group, or when the commits it tests change a path the lane builds
# from. When the changed paths cannot be read, every lane is needed.
#
# The Windows lane is the slowest job of a run, so it is asked for by
# fewer paths: what it adds to the others is the native side of the
# backend and its link under MSVC. A change to the Rust sources under
# analysis/ alone does not need it. That Rust is compiled for Windows by
# windows-lint in every run, and with the cuda feature by the Linux lane.
# A crate's manifest or build script does need it, wherever the crate
# sits (server/, bundle/ and trainer/ are in the build the lane makes as
# much as analysis/ is): a manifest can turn on a feature of the core or
# add a native dependency, which changes what the native side compiles
# and links, with no change to the lock file.
#
#   scripts/backend-lanes.sh <event> [<base> <head>]
#
# <base> and <head> are the two ends of the change: the files that differ
# between their merge base and <head> are the ones looked at.
set -uo pipefail

event="${1:?event name}"
every='^(core/|include/|Cargo\.toml$|Cargo\.lock$|\.github/workflows/ci\.yml$|scripts/backend-lanes\.sh$)'
# A manifest at any depth. A file named build.rs is a crate's build
# script only when a manifest sits beside it at <head>; a source file of
# that name deeper in a crate is not one (crate_build says which).
manifest='(^|/)Cargo\.toml$'
build_script='(^|/)build\.rs$'
linux_and_macos='^analysis/'
linux_only='^\.github/actions/apt-install/'

# crate_build <head> <paths>: whether a path is a build script beside a
# crate's manifest at <head>. A build script deleted with its crate has
# its manifest deleted too, which the manifest pattern already finds.
crate_build() {
  local at="$1" path dir
  while IFS= read -r path; do
    dir="${path%build.rs}"
    if git cat-file -e "$at:${dir}Cargo.toml" 2>/dev/null; then
      return 0
    fi
  done < <(grep -E "$build_script" <<<"$2")
  return 1
}

linux=true
macos=true
windows=true
case "$event" in
  pull_request | merge_group)
    # Without rename detection: a file moved out of a watched directory
    # is then listed under its old path too.
    base="${2:?the base of the change}"
    head="${3:?the head of the change}"
    if paths="$(git diff --name-only --no-renames "$base...$head")"; then
      linux=false
      macos=false
      windows=false
      if grep -qE "$every" <<<"$paths"; then
        linux=true
        macos=true
        windows=true
      else
        if grep -qE "$manifest" <<<"$paths" || crate_build "$head" "$paths"; then
          windows=true
        fi
        if grep -qE "$linux_and_macos" <<<"$paths"; then
          linux=true
          macos=true
        elif grep -qE "$linux_only" <<<"$paths"; then
          linux=true
        fi
      fi
    else
      echo "cannot read the changed paths between $base and $head: every lane runs" >&2
    fi
    ;;
esac
echo "linux=$linux"
echo "macos=$macos"
echo "windows=$windows"
