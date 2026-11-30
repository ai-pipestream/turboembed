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
# A crate's manifest or build script under analysis/ does need it: a
# manifest can turn on a feature of the core, which changes what the
# native side compiles and links, with no change to the lock file.
# Windows also builds turbo-kserve. Its workspace dependencies outside
# core/ and analysis/ are turbo-bundle and turbo-trainer.
#
#   scripts/backend-lanes.sh <event> [<base> <head>]
#
# <base> and <head> are the two ends of the change: the files that differ
# between their merge base and <head> are the ones looked at.
set -uo pipefail
# A path is bytes, not always UTF-8: in the C locale `.` and `[^/]` in the
# patterns below match any byte, where a UTF-8 locale leaves a byte that is
# no character unmatched (or fails the whole match, on macOS).
export LC_ALL=C

event="${1:?event name}"
every='^(core/|include/|Cargo\.toml$|Cargo\.lock$|\.github/workflows/ci\.yml$|scripts/backend-lanes\.sh$)'
# A manifest at any depth, and the build script beside a crate's manifest
# (every crate is analysis/<name>/). A source file named build.rs deeper
# in a crate is not one.
analysis_build='^analysis/((.*/)?Cargo\.toml|[^/]+/build\.rs)$'
linux_and_macos='^analysis/'
linux_only='^\.github/actions/apt-install/'
windows_build='^(server|bundle|trainer)/(Cargo\.toml|build\.rs)$'

linux=true
macos=true
windows=true
case "$event" in
  pull_request | merge_group)
    # Without rename detection: a file moved out of a watched directory
    # is then listed under its old path too.
    base="${2:?the base of the change}"
    head="${3:?the head of the change}"
    # NUL-delimited: Git then prints every path as it is. A plain list
    # quotes a path holding a double quote, a backslash or a control
    # character on every Git version, and one holding a byte above 0x7f
    # unless core.quotePath is off ("core/\303\251/k.c"); no pattern below
    # would match the quoted form.
    listed=""
    trap '[ -z "$listed" ] || rm -f "$listed"' EXIT
    if [[ $base == -* || $head == -* ]]; then
      # Git would read such an end as an option, such as --output=<file>.
      echo "an end of the change starts with '-' ($base, $head): every lane runs" >&2
    elif ! listed="$(mktemp)"; then
      echo "cannot make a file for the changed paths: every lane runs" >&2
    elif ! git -c diff.relative=false diff --name-only -z --no-renames "$base...$head" >"$listed"; then
      echo "cannot read the changed paths between $base and $head: every lane runs" >&2
    else
      linux=false
      macos=false
      windows=false
      while IFS= read -r -d '' path; do
        if [[ $path =~ $every || $path =~ $analysis_build ]]; then
          linux=true
          macos=true
          windows=true
        elif [[ $path =~ $linux_and_macos ]]; then
          linux=true
          macos=true
        elif [[ $path =~ $linux_only ]]; then
          linux=true
        fi
        if [[ $path =~ $windows_build ]]; then
          windows=true
        fi
      done <"$listed"
    fi
    ;;
esac
echo "linux=$linux"
echo "macos=$macos"
echo "windows=$windows"
