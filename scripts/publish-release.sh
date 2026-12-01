#!/usr/bin/env bash
# Publishes one GitHub release and decides what it is from its tag
# (issue #2904, docs/release.md):
#
#   vX.Y.Z               a library release. It is created without Latest,
#                        and Latest is then put on the highest library
#                        release that is published, this one or another.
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
#        publish-release.sh [--dry-run] --set-latest
#
# --set-latest publishes nothing and only puts Latest where it belongs.
# It is what a library release runs last, and it can be run again at any
# time: after a publication that stopped half way, or to take Latest back
# from a release made by hand.
#
# Latest is read from the releases, not from the tags: a tag whose
# publication failed counts for nothing. After Latest is written the
# releases are read again, and Latest is written again when a higher
# release has been published meanwhile, so two publications that overlap
# end on the higher one in whichever order they finish.
#
# GH_TOKEN and GH_REPO are set as gh wants them. The releases are read
# and Latest is written with curl and jq at GITHUB_API_URL. --dry-run
# prints the commands, reads the releases for --set-latest, and changes
# nothing.
set -euo pipefail

usage() {
  echo "usage: publish-release.sh [--dry-run] <tag> <notes-file> [<asset>...]" >&2
  echo "       publish-release.sh [--dry-run] --set-latest" >&2
  exit 2
}

full='^v[0-9]+\.[0-9]+\.[0-9]+$'
# How often Latest is written before the script gives up on releases that
# keep arriving.
rounds=5

api() {
  local auth=()
  if [[ -n "${GH_TOKEN:-}" ]]; then
    auth=(-H "Authorization: Bearer $GH_TOKEN")
  fi
  curl --fail --silent --show-error "${auth[@]}" -H "Accept: application/vnd.github+json" \
    -H "Content-Type: application/json" "$@"
}

# The highest published library release as "<tag> <id>", or nothing when
# there is none. Drafts and pre-releases are not published library
# releases, and neither is a release under any other tag.
highest() {
  local page body count all=""
  # A repository lists its releases a hundred to a page, to the last page
  # and one empty page after it.
  for ((page = 1; ; page++)); do
    body="$(api "$releases?per_page=100&page=$page")" || return 1
    count="$(jq 'if type == "array" then length else error("the releases are not a list") end' <<< "$body")" ||
      return 1
    ((count > 0)) || break
    all+="$(jq -r '.[] | select((.draft or .prerelease) | not) | "\(.tag_name) \(.id)"' <<< "$body")"$'\n'
  done
  { grep -E "${full%\$} " <<< "$all" || true; } | sort -V | tail -n 1
}

set_latest() {
  local repo="${GH_REPO:-${GITHUB_REPOSITORY:-}}"
  if [[ -z "$repo" ]]; then
    echo "error: GH_REPO names no repository" >&2
    exit 1
  fi
  local releases="${GITHUB_API_URL:-https://api.github.com}/repos/$repo/releases"
  local want written="" round
  for ((round = 0; round <= rounds; round++)); do
    want="$(highest)" || exit 1
    if [[ -z "$want" ]]; then
      echo "no library release is published; Latest is left as it is"
      return
    fi
    if [[ "$want" == "$written" ]]; then
      echo "Latest is ${want% *}"
      return
    fi
    if [[ "$dry_run" == true ]]; then
      echo "would set Latest to ${want% *}"
      return
    fi
    if ((round == rounds)); then
      break
    fi
    api -X PATCH -d '{"make_latest":"true"}' -o /dev/null "$releases/${want#* }"
    written="$want"
  done
  echo "error: a higher release was published after each of $rounds writes of Latest; run --set-latest again" >&2
  exit 1
}

run() {
  printf '%q ' "$@"
  echo
  if [[ "$dry_run" == false ]]; then
    "$@"
  fi
}

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
  dry_run=true
  shift
fi
if [[ "${1:-}" == "--set-latest" ]]; then
  (($# == 1)) || usage
  set_latest
  exit
fi
(($# >= 2)) || usage
tag="$1"
notes="$2"
shift 2
if [[ ! -f "$notes" ]]; then
  echo "error: notes file '$notes' is not a file" >&2
  exit 1
fi

settle=false
if [[ "$tag" =~ $full ]]; then
  kind=(--verify-tag --latest=false)
  settle=true
elif [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+-[0-9A-Za-z.-]+$ ]]; then
  kind=(--verify-tag --prerelease)
elif [[ "$tag" =~ ^v[0-9] || -z "$tag" || "$tag" == -* ]]; then
  echo "error: unsupported release tag '$tag'; a library tag is vX.Y.Z or vX.Y.Z-<prerelease>" >&2
  exit 1
else
  kind=(--latest=false)
fi

run gh release create "$tag" "${kind[@]}" --title "$tag" --notes-file "$notes" "$@"
if [[ "$settle" == true ]]; then
  if [[ "$dry_run" == true ]]; then
    echo "publish-release.sh --set-latest"
  else
    set_latest
  fi
fi
