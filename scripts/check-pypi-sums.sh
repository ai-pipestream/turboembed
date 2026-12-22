#!/usr/bin/env bash
# Checks that PyPI holds each given wheel byte for byte: for every
# <name>-<version>-<tags>.whl it reads PyPI's JSON for that release and
# requires a file of the same name with the same SHA-256. The release runs
# it after its upload, which skips a file PyPI already holds so that a
# re-run can finish a half-done upload; a file PyPI holds from an earlier
# upload with other bytes fails here instead (docs/release.md).
#
# usage: check-pypi-sums.sh <wheel>...
#
# PYPI_JSON_URL is the base of PyPI's JSON API (https://pypi.org/pypi). A
# new file can take a moment to be listed, so a release that does not
# list a wheel yet is read again, up to PYPI_TRIES times (12), PYPI_WAIT
# seconds apart (10).
set -euo pipefail

base="${PYPI_JSON_URL:-https://pypi.org/pypi}"
tries="${PYPI_TRIES:-12}"
pause="${PYPI_WAIT:-10}"
if [[ $# -eq 0 ]]; then
  echo "usage: check-pypi-sums.sh <wheel>..." >&2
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
  want="$(sha256sum "$wheel" | cut -d ' ' -f 1)"
  got=""
  for ((i = 1; i <= tries; i++)); do
    if json="$(curl -fsSL --retry 3 "$base/$name/$version/json")"; then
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
  if [[ -z "$got" ]]; then
    echo "error: PyPI lists no $file under $name $version" >&2
    status=1
  elif [[ "$got" != "$want" ]]; then
    echo "error: PyPI holds $file with SHA-256 $got, not the $want this release built" >&2
    status=1
  else
    echo "$file: PyPI holds SHA-256 $want"
  fi
done
exit "$status"
