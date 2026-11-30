#!/usr/bin/env bash
# Publishes one GitHub release and decides what it is from its tag
# (issue #2904, docs/release.md):
#
#   vX.Y.Z               a library release. It is marked Latest when no
#                        higher vX.Y.Z tag is on origin, and is told not
#                        to be when one is: a fix on an older line.
#   vX.Y.Z-<prerelease>  a library pre-release. It is marked as one, so it
#                        is never Latest.
#   any other tag        a model, data or bundle release. It never takes
#                        Latest from the library.
#
# Any other tag that begins with "v" and a digit is refused. A library tag
# must be on origin already (--verify-tag); another tag is created by the
# release when it is not there.
#
# usage: publish-release.sh [--dry-run] <tag> <notes-file> [<asset>...]
#
# Run it inside a checkout of the repository, with GH_TOKEN and GH_REPO
# set as gh wants them. --dry-run prints the command and runs nothing.
set -euo pipefail

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
  dry_run=true
  shift
fi
if (($# < 2)); then
  echo "usage: publish-release.sh [--dry-run] <tag> <notes-file> [<asset>...]" >&2
  exit 2
fi
tag="$1"
notes="$2"
shift 2
if [[ ! -f "$notes" ]]; then
  echo "error: notes file '$notes' is not a file" >&2
  exit 1
fi

full='^v[0-9]+\.[0-9]+\.[0-9]+$'
kind=()
if [[ "$tag" =~ $full ]]; then
  # The tags of full library releases on origin, this one among them
  # whether it is pushed yet or not, lowest version first.
  remote="$(git ls-remote --tags --refs origin 'v*')"
  newest="$( (sed 's|.*refs/tags/||' <<< "$remote"; echo "$tag") | grep -E "$full" | sort -V | tail -n 1)"
  if [[ "$newest" == "$tag" ]]; then
    kind=(--verify-tag --latest)
  else
    kind=(--verify-tag --latest=false)
  fi
elif [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+-[0-9A-Za-z.-]+$ ]]; then
  kind=(--verify-tag --prerelease)
elif [[ "$tag" =~ ^v[0-9] || -z "$tag" || "$tag" == -* ]]; then
  echo "error: unsupported release tag '$tag'; a library tag is vX.Y.Z or vX.Y.Z-<prerelease>" >&2
  exit 1
else
  kind=(--latest=false)
fi

command=(gh release create "$tag" "${kind[@]}" --title "$tag" --notes-file "$notes" "$@")
printf '%q ' "${command[@]}"
echo
if [[ "$dry_run" == false ]]; then
  "${command[@]}"
fi
