#!/usr/bin/env bash
# Writes the body of a machine run record (docs/ci-shortcuts.md): a line
# for people, the record, and an SSH signature over the record by
# TURBO_MACHINE_KEY in the turbo-machine-run namespace.
# scripts/machine-run.sh posts it as a commit comment and
# scripts/machine-records.sh reads it back.
#
#   scripts/machine-record.sh <owner/name> <commit> <tree> lane|device <name> pass|fail <platform> <toolchain>
set -euo pipefail
(( $# == 8 )) || { echo "expected 8 arguments" >&2; exit 2; }
repo=$1 commit=$2 tree=$3 kind=$4 name=$5 result=$6 platform=$7 toolchain=$8
[[ $kind == lane || $kind == device ]] || { echo "kind is lane or device" >&2; exit 2; }
[[ $result == pass || $result == fail ]] || { echo "result is pass or fail" >&2; exit 2; }
for value in "$@"; do
  [[ $value != *$'\n'* && -n $value ]] || { echo "an argument is empty or spans lines" >&2; exit 2; }
done
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
printf '%s\n' "version 1" "repository $repo" "commit $commit" "tree $tree" "$kind $name" \
  "result $result" "platform $platform" "toolchain $toolchain" > "$work/record"
ssh-keygen -Y sign -q -f "${TURBO_MACHINE_KEY:?}" -n turbo-machine-run "$work/record"
if [[ $result == pass ]]; then
  echo "Machine run: $kind \`$name\` passed on $platform."
else
  echo "Machine run: $kind \`$name\` FAILED on $platform. The merge queue takes no machine shortcut for this commit."
fi
echo
echo '```turbo-machine-run'
cat "$work/record"
echo '```'
echo
echo '```ssh-signature'
cat "$work/record.sig"
echo '```'
