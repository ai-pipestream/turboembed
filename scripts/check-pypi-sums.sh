#!/usr/bin/env bash
# Checks that PyPI holds each given wheel byte for byte: for every
# <name>-<version>-<tags>.whl it reads PyPI's JSON for that release, under
# the project name normalized as PEP 503 says, and requires a file of the
# same name with the same SHA-256 (docs/release.md, PyPI).
#
# usage: check-pypi-sums.sh [--if-listed] <wheel>...
#
# The release runs it twice. Before its upload, with --if-listed, a wheel
# PyPI does not list yet passes after one read, and one it lists with
# other bytes fails, so the upload, which skips a file PyPI already holds,
# only ever skips the same bytes. After the upload, without the flag,
# every wheel must be listed with the bytes the release built.
#
# PYPI_JSON_URL is the base of PyPI's JSON API (https://pypi.org/pypi).
# A new file can take a moment to be listed, so after an upload a release
# that does not list a wheel yet is read again, up to PYPI_TRIES times
# (12), PYPI_WAIT seconds apart (10).
set -euo pipefail

base="${PYPI_JSON_URL:-https://pypi.org/pypi}"
tries="${PYPI_TRIES:-12}"
pause="${PYPI_WAIT:-10}"
if_listed=false
if [[ "${1:-}" == --if-listed ]]; then
  if_listed=true
  tries=1
  shift
fi
if [[ $# -eq 0 ]]; then
  echo "usage: check-pypi-sums.sh [--if-listed] <wheel>..." >&2
  exit 2
fi

status=0
for wheel in "$@"; do
  file="$(basename "$wheel")"
  if [[ "$file" != *-*-*.whl ]]; then
    echo "error: $file is not <name>-<version>-<tags>.whl" >&2
    status=1
    continue
  fi
  IFS=- read -r name version _ <<< "$file"
  # PEP 503: lower case, and each run of '-', '_' and '.' one '-'.
  project="$(tr '[:upper:]' '[:lower:]' <<< "$name" | sed -E 's/[-_.]+/-/g')"
  want="$(sha256sum "$wheel" | cut -d ' ' -f 1)"
  got=""
  for ((i = 1; i <= tries; i++)); do
    if json="$(curl -fsSL --retry 3 "$base/$project/$version/json")"; then
      # An answer jq cannot read lists nothing, and is read again.
      got="$(jq -r --arg f "$file" '[.urls[] | select(.filename == $f) | .digests.sha256] | first // empty' \
        <<< "$json")" || got=""
    fi
    if [[ -n "$got" ]]; then
      break
    fi
    if ((i < tries)); then
      sleep "$pause"
    fi
  done
  if [[ -z "$got" ]] && $if_listed; then
    echo "$file: not on PyPI yet"
  elif [[ -z "$got" ]]; then
    echo "error: PyPI lists no $file under $project $version" >&2
    status=1
  elif [[ "$got" != "$want" ]]; then
    echo "error: PyPI holds $file with SHA-256 $got, not the $want this release built" >&2
    status=1
  else
    echo "$file: PyPI holds SHA-256 $want"
  fi
done
exit "$status"
