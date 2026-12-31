#!/bin/sh
# Check the supervisor's helper command with synthetic kernel metadata.
# The stand-in for find records the target and never invokes its -exec.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
eval "$(sed -n '/^verify_script() {/,/^}/p; /^wipe_script() {/,/^}/p; /^wipe() {/,/^}/p' "$here/supervise.sh")"
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
export t
real_findmnt=$(command -v findmnt)
real_cmp=$(command -v cmp)
export real_findmnt real_cmp
mkdir -p "$t/bin" "$t/mounted"
touch "$t/mounted/.turbo-ci-volume"

# Drive the supervisor through one iteration. Record the Docker arguments
# and discard stdin so the helper and runner never execute.
startup() (
  unset WORK_DIR WORK_IMAGE
  [ -z "$1" ] || export WORK_DIR="$1"
  [ -z "$2" ] || export WORK_IMAGE="$2"
  DOCKER=record_docker RUNNER_IMAGE=test-image RUNNER_REPO=test/repo
  STATE_DIRECTORY="$t/state"
  record_docker() {
    printf 'docker %s\n' "$*" >> "$t/startup"
    [ "$1" != info ] || echo fixture-engine
    [ "$1" != run ] || cat >/dev/null
  }
  gh() { echo register >> "$t/startup"; echo '4242 ZW5jb2RlZA=='; }
  sleep() { [ "$1" = 2 ] || exit 43; exit 42; }
  set -- lane test
  . "$here/supervise.sh"
)
check_startup() {
  : > "$t/startup"
  status=0
  startup "$1" "$2" 2>"$t/stderr" || status=$?
  if [ -n "$3" ]; then
    [ "$status" -eq 1 ] && [ ! -s "$t/startup" ] &&
      grep -F "$3" "$t/stderr" >/dev/null
  else
    [ "$status" -eq 42 ] && grep -Fx register "$t/startup" >/dev/null &&
      grep -Fx "docker run --rm --sig-proxy=false --name lane --env-file /dev/stdin${4-} test-image" "$t/startup" >/dev/null
  fi
}
failed=0
check_startup '' /images/lane.img 'WORK_IMAGE requires WORK_DIR' || { echo 'FAIL: image only' >&2; failed=1; }
check_startup /volumes/lane '' 'WORK_DIR requires WORK_IMAGE' || { echo 'FAIL: directory only' >&2; failed=1; }
check_startup '' '' '' || { echo 'FAIL: uncapped startup' >&2; failed=1; }
work=/home/runner/actions-runner/_work
check_startup /volumes/lane /images/lane.img '' " -v /volumes/lane:$work -v /volumes/lane/_tmp:/tmp -e TMPDIR=$work/_tmp" ||
  { echo 'FAIL: capped startup' >&2; failed=1; }
[ "$failed" -eq 0 ] || exit 1
echo 'verified supervisor startup for all four work volume settings'

cat > "$t/docker" <<'STUB'
#!/bin/sh
set -eu
[ "$#" = 15 ]
[ "$1 $2 $3 $4 $5 $6 $7 $8" = "run -i --rm --user root --network none --mount" ]
[ "$9" = "type=bind,src=$work_dir,dst=/w,bind-propagation=rprivate" ]
shift 9
[ "$1 $2 $3 $4 $5 $6" = "--entrypoint sh test-image -s /w $work_image" ]
printf 'bind\n' >> "$t/binds"
PATH="$t/bin:$PATH" exec sh -s "$t/mounted" "$6"
STUB
cat > "$t/ssh" <<'STUB'
#!/bin/sh
set -eu
[ "$1 $2" = "-T fixture" ]
shift 2
# ssh passes a joined command to a remote shell.
exec sh -c "$*"
STUB
cat > "$t/bin/findmnt" <<'STUB'
#!/bin/sh
exec "$real_findmnt" --tab-file "$t/mountinfo" "$@"
STUB
cat > "$t/bin/stat" <<'STUB'
#!/bin/sh
[ "$*" = "--format %Hd:%Ld -- $t/mounted" ] || exit 2
printf '%s\n' "$device"
STUB
cat > "$t/bin/cmp" <<'STUB'
#!/bin/sh
[ "$*" = "-s - /sys/dev/block/$device/loop/backing_file" ] && [ -n "$backing" ] || exit 1
printf '%s\n' "$backing" > "$t/backing_file"
exec "$real_cmp" -s - "$t/backing_file"
STUB
for cmd in find mkdir chown chmod rm; do
  cat > "$t/bin/$cmd" <<'STUB'
#!/bin/sh
printf '%s %s\n' "${0##*/}" "$*" >> "$t/operations"
STUB
done
chmod +x "$t/docker" "$t/ssh" "$t"/bin/*

image=test-image name=lane
work_dir=/volumes/lane work_image=/images/lane.img
device=7:42 backing=$work_image
export work_dir work_image device backing
table() {
  printf '20 1 0:3 / / rw - tmpfs rootfs rw\n' > "$t/mountinfo"
  printf '30 20 %s %s %s rw - %s /dev/fixture rw\n' "$1" "$2" "$3" "$4" >> "$t/mountinfo"
}
refuses() {
  : > "$t/operations"
  if wipe 2>/dev/null || [ -s "$t/operations" ]; then
    echo "FAIL: $1" >&2
    exit 1
  fi
  echo "refused: $1"
}
for docker in "$t/docker" "$t/ssh -T fixture $t/docker"; do
  table "$device" / "$t/mounted" ext4
  backing=/images/other.img
  refuses 'different loop image with marker present'
  backing=
  refuses 'missing loop metadata'
  backing=$work_image
  table "$device" /part "$t/mounted" ext4
  refuses 'subdirectory of expected filesystem'
  table "$device" / "$t/mounted" tmpfs
  refuses 'wrong filesystem type'
  table "$device" / "$t/elsewhere" ext4
  refuses 'no exact mount'
  table 7:43 / "$t/mounted" ext4
  refuses 'mount and inspected directory disagree'
  table "$device" / "$t/mounted" ext4
  printf '31 30 0:4 / %s/nested rw - tmpfs child rw\n' "$t/mounted" >> "$t/mountinfo"
  refuses 'nested mount'

  table "$device" / "$t/mounted" ext4
  : > "$t/binds"
  work_image=
  refuses 'missing configured image'
  work_dir=
  work_image=/images/lane.img
  refuses 'missing configured directory'
  work_dir='/volumes/la,ne'
  refuses 'comma in work directory'
  work_dir='volumes/lane'
  refuses 'relative work directory'
  work_dir='/volumes/la;ne'
  refuses 'semicolon in work directory'
  work_dir=/volumes/lane
  work_image='/images/la ne/lane.img'
  backing=$work_image
  refuses 'space in configured image'
  work_image='/images/la;ne/lane.img'
  backing=$work_image
  refuses 'semicolon in configured image'
  work_image=/images/other.img
  backing=$work_image
  refuses 'image assigned to another runner'
  [ ! -s "$t/binds" ]
  work_image=
  work_dir=
  wipe
  [ ! -s "$t/binds" ] && [ ! -s "$t/operations" ]
  work_dir=/volumes/lane
  work_image=/images/lane.img
  backing=$work_image

  wipe
  [ "$(wc -l < "$t/binds")" -eq 1 ]
  [ "$(wc -l < "$t/operations")" -eq 4 ]
  grep -Fx "find $t/mounted -mindepth 1 -maxdepth 1 ! -name .turbo-ci-volume -exec rm -rf {} +" "$t/operations" >/dev/null
  echo 'verified mount reached cleanup spy in the same helper'
done
