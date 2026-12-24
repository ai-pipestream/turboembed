#!/usr/bin/env bash
# Which reusable lanes signed machine runs passed on a pull request head
# (docs/ci-shortcuts.md), for scripts/ci-shortcuts.sh. A machine run is a
# commit comment on the head that scripts/machine-run.sh wrote: a record of
# what ran, where and with what result, and an SSH signature over it by the
# machine's key. Only a key listed in $MACHINE_SIGNERS counts; its
# principal, `<machine>@<device>+<device>`, says which devices that machine
# has, so a record for a device counts only when signed by a machine that
# has it. The lines it writes:
#
#   lanes=<JSON array>   the lanes counted
#   from=<ids>           the comments their records came from
#
#   scripts/machine-records.sh <head> <tree>
#
# Environment: GITHUB_REPOSITORY, GROUP_BASE, GH_TOKEN, and MACHINE_SIGNERS
# in ssh-keygen's allowed signers format. A lane counts when:
#
# - the head holds GROUP_BASE and its tree is <tree>;
# - a verified record says the lane passed on that commit and tree on the
#   platform .github/ci-shortcuts.json names;
# - each device whose paths the change touches (`devices` there) has a
#   verified passing record from a machine that has that device;
# - no record on the commit, signed or not, reports anything but a pass.
#
# Whatever cannot be read or verified counts nothing.
set -euo pipefail
head=${1:?expected the head commit}
tree=${2:?expected the tree}
config=${CI_SHORTCUTS_CONFIG:-$(dirname "$0")/../.github/ci-shortcuts.json}
repo=${GITHUB_REPOSITORY:?}
namespace=turbo-machine-run
none() {
  echo 'lanes=[]'
  echo 'from='
  exit 0
}
[[ -n ${MACHINE_SIGNERS:-} && $head =~ ^[0-9a-f]{40}$ && $tree =~ ^[0-9a-f]{40}$ ]] || none
command -v ssh-keygen > /dev/null || none
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
printf '%s\n' "$MACHINE_SIGNERS" > "$work/signers"

# The paths the change touches, from the group's base to the head. The
# compare API lists at most 300 files; a longer list could hide a device
# path, so it counts nothing.
compare=$(gh api "repos/$repo/compare/${GROUP_BASE:?}...$head") || none
status=$(jq -r .status <<< "$compare")
[[ $status == ahead || $status == identical ]] || none
(( $(jq '.files | length' <<< "$compare") < 300 )) || none
needed=$(jq -c --slurpfile config "$config" '
  [.files[] | .filename, (.previous_filename // empty)] as $paths
  | $config[0].devices | to_entries
  | map(select(.value as $patterns | any($paths[]; . as $p | any($patterns[]; . as $re | $p | test($re)))) | .key)' \
  <<< "$compare") || none
platform=$(jq -r .machine_platform "$config")

# A field of the record being read.
field() { awk -v k="$1" '$1 == k {sub(/^[^ ]+ /, ""); print; exit}' "$work/record"; }
comments=$(gh api --paginate "repos/$repo/commits/$head/comments" --jq '.[] | {id, body} | @json') || none
lanes='[]' devices='[]' from=''
while IFS= read -r comment; do
  [[ -n $comment ]] || continue
  id=$(jq -r .id <<< "$comment")
  [[ $id =~ ^[0-9]+$ ]] || continue
  jq -r .body <<< "$comment" | tr -d '\r' > "$work/body"
  awk '/^```turbo-machine-run$/ {on = 1; next} on && /^```$/ {exit} on' "$work/body" > "$work/record"
  awk '/^```ssh-signature$/ {on = 1; next} on && /^```$/ {exit} on' "$work/body" > "$work/record.sig"
  [[ -s $work/record ]] || continue
  # scripts/machine-record.sh writes one record a comment; a comment with
  # more could hide a failure behind the first, so it holds the head.
  (( $(grep -c '^```turbo-machine-run$' "$work/body") == 1 )) || none
  # A failure counts against the head whoever wrote it: it has to be
  # explained, and a new commit or a full CI run answers it.
  if [[ $(field commit) == "$head" && $(field result) != pass ]]; then none; fi
  [[ $(field result) == pass && $(field version) == 1 && $(field repository) == "$repo" ]] || continue
  [[ $(field commit) == "$head" && $(field tree) == "$tree" ]] || continue
  principal=$(ssh-keygen -Y find-principals -s "$work/record.sig" -f "$work/signers" 2> /dev/null) || continue
  [[ $principal =~ ^[A-Za-z0-9._-]+@([a-z0-9]+(\+[a-z0-9]+)*)?$ ]] || continue
  ssh-keygen -Y verify -f "$work/signers" -I "$principal" -n "$namespace" -s "$work/record.sig" \
    < "$work/record" > /dev/null 2>&1 || continue
  lane=$(field lane) device=$(field device)
  if [[ -n $lane && -z $device && $(field platform) == "$platform" ]] &&
    jq -e --arg lane "$lane" '.machine | index($lane) != null' "$config" > /dev/null; then
    lanes=$(jq -c --arg lane "$lane" '. + [$lane] | unique' <<< "$lanes")
  elif [[ -n $device && -z $lane && "+${principal#*@}+" == *"+$device+"* ]]; then
    devices=$(jq -c --arg device "$device" '. + [$device] | unique' <<< "$devices")
  else
    continue
  fi
  from="${from:+$from }$id"
done <<< "$comments"
jq -e --argjson have "$devices" 'all(.[]; . as $d | $have | index($d) != null)' <<< "$needed" > /dev/null || none
[[ $lanes != '[]' ]] || none
echo "lanes=$lanes"
echo "from=$from"
