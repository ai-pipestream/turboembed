#!/bin/sh
# test-wipe.sh: checks the work volume wipe in supervise.sh (run as root,
# as the wipe container is). Exercise the cleanup payload on a scratch
# directory. test-wipe-identity.sh covers the mount guard and Docker call.
set -u
# ls and sort order names by locale; pin it so the listing check is stable.
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
[ "$(id -u)" = 0 ] || { echo "test-wipe.sh: run as root" >&2; exit 2; }

t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
sh "$here/test-wipe-identity.sh" || exit 1
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

eval "$(sed -n '/^wipe_script() {/,/^}/p' "$here/supervise.sh")"

# A volume as a job leaves it.
v=$t/vol outside=$t/outside
mkdir -p "$v" "$outside"
touch "$v/.turbo-ci-volume" "$outside/keep"
mkdir -p "$v/target/debug/deps" "$v/.cache"
touch "$v/.hidden" "$v/-rf" "$v/a name" "$v/target/debug/deps/x.rlib" "$v/.cache/f"
ln -s "$outside" "$v/link-out"
# A lost+found the job made itself, holding a file and a large file.
mkdir "$v/lost+found"
printf 'left for later' > "$v/lost+found/note"
dd if=/dev/zero of="$v/lost+found/big" bs=1024 count=2048 2>/dev/null
chown -R 1001:1001 "$v/lost+found"

wipe_script | sh -s "$v"; rc=$?
check "wipe exits 0 on a marked volume" '[ $rc = 0 ]'
check "planted lost+found and its files are gone" '[ ! -e "$v/lost+found" ]'
check "the marker stays" '[ -f "$v/.turbo-ci-volume" ]'
check "only the marker and _tmp remain" '[ "$(ls -A "$v" | sort | tr "\n" " ")" = ".turbo-ci-volume _tmp " ]'
check "_tmp is 1001:1001 mode 1777" '[ "$(stat -c %u:%g:%a "$v/_tmp")" = 1001:1001:1777 ]'
check "the volume root is 1001:1001" '[ "$(stat -c %u:%g "$v")" = 1001:1001 ]'
check "a symlink's target outside the volume survives" '[ -f "$outside/keep" ]'

# No marker: nothing is deleted and the wipe fails.
u=$t/unmarked
mkdir -p "$u"; touch "$u/data"
wipe_script | sh -s "$u" 2>/dev/null; rc=$?
check "wipe fails without the marker" '[ $rc != 0 ]'
check "nothing is deleted without the marker" '[ -f "$u/data" ]'

exit $fail
