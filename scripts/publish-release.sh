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
# Any other tag that begins like a version is refused: with a digit, or
# with "v" or "V" and a digit. A library tag must be on origin already
# (--verify-tag); another tag is created by the release when it is not
# there.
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
# A publication needs a repository and a token: GH_REPO as
# <owner>/<repository> (or GITHUB_REPOSITORY) and GH_TOKEN (or
# GITHUB_TOKEN). They are settled before anything is created, and gh and
# the API calls are given the same two; without them the script stops and
# no release is made. A library release also reads the releases before it
# creates its own, so a repository or token that does not answer stops it
# there too. The releases are read and Latest is written with curl and jq
# at GITHUB_API_URL. --dry-run prints the commands, reads the releases
# for --set-latest (which then needs the repository alone), and changes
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

# Settles the repository and the token for a run that reads ("read") or
# changes ("write") the repository, or stops the script. Left to itself
# gh finds a repository in the checkout and a token in its stored login,
# where the API calls find neither, so both are given these two.
access() {
  repo="${GH_REPO:-${GITHUB_REPOSITORY:-}}"
  token="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
  if [[ -z "$repo" ]]; then
    echo "error: GH_REPO names no repository" >&2
    exit 1
  fi
  if [[ ! "$repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    echo "error: GH_REPO '$repo' is not <owner>/<repository>" >&2
    exit 1
  fi
  if [[ -z "$token" && "$1" == write ]]; then
    echo "error: GH_TOKEN holds no token" >&2
    exit 1
  fi
  local api_url="${GITHUB_API_URL:-https://api.github.com}" host
  local authority='^https?://([a-zA-Z0-9.-]+|\[[a-fA-F0-9:.]+\])(:[0-9]+)?(/[^?#]*)?$'
  if [[ ! "$api_url" =~ $authority ]]; then
    echo "error: GITHUB_API_URL must identify a GitHub API host" >&2
    exit 1
  fi
  host="$(printf '%s' "${BASH_REMATCH[1]}${BASH_REMATCH[2]}" | tr '[:upper:]' '[:lower:]')"
  case "$host" in
    api.github.com | api.*.ghe.com) host="${host#api.}" ;;
  esac
  if [[ -n "${GH_HOST:-}" && "$(printf '%s' "$GH_HOST" | tr '[:upper:]' '[:lower:]')" != "$host" ]]; then
    echo "error: GH_HOST does not match GITHUB_API_URL" >&2
    exit 1
  fi
  export GH_HOST="$host" GH_REPO="$host/$repo"
  if [[ -n "$token" ]]; then
    export GH_TOKEN="$token" GH_ENTERPRISE_TOKEN="$token"
  fi
  releases="${api_url%/}/repos/$repo/releases"
}

# One call of the API. The token reaches curl on a file descriptor and
# not among its arguments, which every user of the machine can read
# while the call runs (curl 7.55 or later reads headers from a file).
api() {
  local plain=(--fail --silent --show-error -H "Accept: application/vnd.github+json"
    -H "Content-Type: application/json")
  if [[ -n "$token" ]]; then
    curl "${plain[@]}" -H @<(printf 'Authorization: Bearer %s\n' "$token") "$@"
  else
    curl "${plain[@]}" "$@"
  fi
}

# The highest published library release as "<tag> <id>", or nothing when
# there is none. Drafts and pre-releases are not published library
# releases, and neither is a release under any other tag.
highest() {
  local page body count rows all=""
  # A repository lists its releases a hundred to a page, to the last page
  # and one empty page after it.
  for ((page = 1; ; page++)); do
    body="$(api "$releases?per_page=100&page=$page")" || return 1
    count="$(jq -ser '
      def release:
        type == "object" and (.tag_name | type == "string" and length > 0)
        and (.id | type == "number" and . > 0 and floor == .)
        and (.draft | type == "boolean") and (.prerelease | type == "boolean");
      if length == 1 and (.[0] | type == "array" and all(.[]; release))
      then .[0] | length else error("invalid release list") end
    ' <<< "$body")" ||
      return 1
    ((count > 0)) || break
    rows="$(jq -r '.[] | select((.draft or .prerelease) | not) | "\(.tag_name) \(.id)"' <<< "$body")" || return 1
    all+="$rows"$'\n'
  done
  { grep -E "${full%\$} " <<< "$all" || true; } | sort -V | tail -n 1
}

set_latest() {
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
  if [[ "$dry_run" == true ]]; then
    access read
  else
    access write
  fi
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
elif [[ "$tag" =~ ^[vV]?[0-9] || -z "$tag" || "$tag" == -* ]]; then
  echo "error: unsupported release tag '$tag'; a library tag is vX.Y.Z or vX.Y.Z-<prerelease>" >&2
  exit 1
else
  kind=(--latest=false)
fi

if [[ "$dry_run" == false ]]; then
  access write
  # A library release ends with a write of Latest. A repository that
  # cannot be read now could not be read then, with the release made.
  if [[ "$settle" == true ]] && ! highest > /dev/null; then
    echo "error: the releases of $repo cannot be read; nothing is published" >&2
    exit 1
  fi
fi
run gh release create "$tag" "${kind[@]}" --title "$tag" --notes-file "$notes" -- "$@"
if [[ "$settle" == true ]]; then
  if [[ "$dry_run" == true ]]; then
    echo "publish-release.sh --set-latest"
  else
    set_latest
  fi
fi
