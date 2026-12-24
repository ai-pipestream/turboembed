#!/usr/bin/env bash
# Runs CI lanes, and a device's suite, on this machine for a commit on
# GitHub and records each result on that commit as a signed commit comment
# (docs/ci-shortcuts.md). The merge queue skips a lane that such a record
# says passed on the same tree, when the record's key is one the
# repository trusts and the change's devices were tested on machines that
# have them (scripts/machine-records.sh). A failure is recorded too, and
# holds the commit to a full CI run.
#
#   scripts/machine-run.sh [--device cuda|levelzero] <commit> [<lane>...]
#
# Run it from a checkout of the default branch, as the user that signs.
# Nothing of the commit runs as that user. Its lanes run as another one,
# TURBO_MACHINE_USER, each in a systemd service of its own that sees the
# system's directories, the Rust toolchain and uv read-only, one fresh
# directory, and nothing else of the machine: no home directory, no other
# disk, no Docker socket. A commit id goes in and an exit code comes back.
#
# With no lane, every lane .github/ci-shortcuts.json lets a machine run
# (`machine`). Each lane runs the commit's scripts/lane-<lane>.sh, as its
# CI job does; a device runs its scripts/device-suite.sh. A device suite
# with no verdict (another job on the device) records nothing.
#
# Environment: TURBO_MACHINE_KEY, the private key that signs (its public
# key is listed in the repository's TURBO_MACHINE_SIGNERS variable);
# TURBO_MACHINE_USER; GH_TOKEN or a logged-in gh that may comment on the
# repository. The lanes get none of it. They get CARGO_BUILD_JOBS, and a
# device suite its own settings and its toolkit's (docs/setup), where set.
set -euo pipefail
stop() { echo "machine-run: $1" >&2; exit 2; }
key=${TURBO_MACHINE_KEY:?expected the signing key path in TURBO_MACHINE_KEY}
user=${TURBO_MACHINE_USER:?expected the user the lanes run as in TURBO_MACHINE_USER}
[[ -r $key ]] || stop "cannot read the signing key"
key=$(realpath "$key")
cd "$(dirname "$0")/.."
config=.github/ci-shortcuts.json
device=''
if [[ ${1:-} == --device ]]; then
  device=${2:?expected cuda or levelzero after --device}
  [[ $device == cuda || $device == levelzero ]] || stop "no device suite for $device"
  shift 2
fi
commit=${1:?expected the id of the commit to run}
shift
[[ $commit =~ ^[0-9a-f]{40}$ ]] || stop "expected a full commit id, got $commit"
lanes=("$@")
if (( ${#lanes[@]} == 0 )); then mapfile -t lanes < <(jq -r '.machine[]' "$config"); fi
for lane in "${lanes[@]}"; do
  jq -e --arg lane "$lane" '.machine | index($lane) != null' "$config" > /dev/null ||
    stop "$lane is not a lane a machine may run ($config)"
done
command -v ssh-keygen > /dev/null || stop "ssh-keygen is needed to sign"

# The lanes' user is neither root nor this user, and is in no group but its
# own and the GPU's: sudo, docker and disk would each lead to root.
uid=$(id -u "$user") || stop "make the user $user first (docs/ci-shortcuts.md)"
(( uid != 0 && uid != EUID )) || stop "the lanes may not run as root or as the user that signs"
for group in $(id -Gn "$user"); do
  [[ $group == "$user" || $group == render ]] || stop "$user is in the group $group: only $user and render are allowed"
done
home=$(getent passwd "$user" | cut -d: -f6)
# One run at a time: two would share that user, and so reach each other.
exec 9> "/tmp/turbo-machine-run.$user.lock"
flock -n 9 || stop "another run is under way as $user"
! pgrep -u "$uid" > /dev/null || stop "$user still has processes from a run that was killed: stop its turbo-machine-run service"

# owner/name from the origin URL, https or ssh.
repo=$(git remote get-url origin | sed -E 's#^(https://[^/]+/|[^@]+@[^:]+:|ssh://[^/]+/)##; s#\.git$##')
[[ $repo =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || stop "cannot read owner/name from origin"
default=$(gh api "repos/$repo" --jq .default_branch)
url=$(gh api "repos/$repo" --jq .clone_url)
# This checkout signs, so it has to be the default branch's and not the
# commit's: a changed copy of this script could sign anything.
[[ -z $(git status --porcelain --untracked-files=all) ]] || stop "this checkout has changes or untracked files"
status=$(gh api "repos/$repo/compare/$(git rev-parse HEAD)...$default" --jq .status 2> /dev/null) || status='not on GitHub'
[[ $status == ahead || $status == identical ]] ||
  stop "$default does not hold this checkout ($status): run this from a checkout of $default, and name the commit to test"
tree=$(gh api "repos/$repo/commits/$commit" --jq .commit.tree.sha) || stop "$commit is not on GitHub: push it first"
# The queue counts a record only when the head holds its base, so a run
# on a head behind main would be wasted.
status=$(gh api "repos/$repo/compare/$default...$commit" --jq .status)
[[ $status == ahead || $status == identical ]] || stop "$commit does not hold $default ($status): merge $default first"
# The toolchain the jobs install (dtolnay/rust-toolchain@stable with
# clippy and the aarch64 target), so a new lint fails here as it does there.
command -v rustup > /dev/null || stop "rustup is needed to install the current stable"
rustup toolchain install stable --profile minimal --component clippy,rustfmt --target aarch64-unknown-linux-gnu
export RUSTUP_TOOLCHAIN=stable
platform=$(uname -s -m)
toolchain=$(rustc --version)

# What the lanes' service has. A machine's lint pass has to test
# install.ps1 as the hosted lint job does, so pwsh is not optional.
shown="$(rustc --print sysroot):/tools/rust"
if uv=$(command -v uv); then shown+=" $(readlink -f "$uv"):/tools/bin/uv"; fi
service=(
  --uid="$user" -p NoNewPrivileges=yes -p ProtectProc=invisible -p PrivateTmp=yes -p KillSignal=SIGKILL
  -p 'TemporaryFileSystem=/:ro /dev/shm:mode=1777'
  -p "BindReadOnlyPaths=/usr /etc /opt -/bin -/sbin -/lib -/lib32 -/lib64 $(readlink -f /etc/resolv.conf) $shown"
  -E HOME=/lane -p WorkingDirectory=/lane
  -E PATH=/tools/rust/bin:/tools/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
  -E TURBO_TEST_REQUIRE_PWSH=1
)
setting() { if [[ -n ${!1:-} ]]; then service+=(-E "$1=${!1}"); fi; }
setting CARGO_BUILD_JOBS

work=$(mktemp -d)
dir='' unit='' units=0
cleanup() {
  if [[ -n $unit ]]; then sudo systemctl stop "$unit" 2> /dev/null || true; fi
  if [[ -n $dir ]]; then sudo rm -rf -- "$dir"; fi
  rm -rf "$work"
}
trap cleanup EXIT
# as_lanes <command>...: in the service, with $dir as /lane. Its output is
# a pipe, never this user's terminal or log file, and whatever it leaves
# running is killed when the command ends.
as_lanes() {
  units=$((units + 1)) unit=turbo-machine-run-$$-$units.service
  sudo systemd-run --quiet --wait --pipe --collect --unit="$unit" "${service[@]}" -p "BindPaths=$dir:/lane" -- "$@" \
    < /dev/null 2>&1 | cat
}
# A new, empty directory for the next lane.
fresh() {
  if [[ -n $dir ]]; then sudo rm -rf -- "$dir"; fi
  dir=$(sudo -u "$user" mktemp -d "$home/lane.XXXXXX") || stop "$user cannot write to its home directory $home"
}
# The commit in a new directory, fetched by the lanes' user, which has no
# GitHub login. Checking it out by its id shows that this is the commit.
checkout() {
  fresh
  as_lanes bash -ec 'git init -q src; cd src; git remote add origin "$1"
    git fetch -q --depth 1 origin "$2"; git checkout -q --detach "$2"' _ "$url" "$commit" ||
    stop "$user cannot fetch $commit from $url"
}
# record <lane|device> <name> <pass|fail>
record() {
  TURBO_MACHINE_KEY=$key scripts/machine-record.sh "$repo" "$commit" "$tree" "$1" "$2" "$3" "$platform" "$toolchain" > "$work/body"
  gh api -X POST "repos/$repo/commits/$commit/comments" -F "body=@$work/body" --jq .html_url
}

# Looked at from inside the service, before any code of the commit is there.
tools=(cargo git jq)
if [[ " ${lanes[*]} " == *" lint "* ]]; then tools+=(uv pwsh); fi
fresh
as_lanes bash -c 'if [[ -r $1 ]]; then echo "the lanes can read the signing key"; exit 1; fi
  for tool in "${@:2}"; do command -v "$tool" > /dev/null || { echo "the lanes find no $tool"; exit 1; }; done' \
  _ "$key" "${tools[@]}" || stop "this machine is not set up to run lanes as $user"

failed=0
for lane in "${lanes[@]}"; do
  echo "== lane $lane"
  checkout
  if as_lanes bash -c 'cd src && exec "$0"' "scripts/lane-$lane.sh"; then result=pass; else result=fail failed=1; fi
  record lane "$lane" "$result"
done
if [[ -n $device ]]; then
  echo "== device $device"
  for name in "${!DEVICE_@}" TURBO_CUDA_ROOT TURBO_CUDA_ARCH CUDA_PATH CUDA_HOME NVCC_CCBIN TURBO_ICPX TURBO_CLANG; do setting "$name"; done
  checkout
  code=0
  as_lanes bash -c 'cd src && exec scripts/device-suite.sh "$0"' "$device" || code=$?
  case $code in
    0) record device "$device" pass ;;
    75) echo "the $device suite has no verdict (the device was shared): nothing recorded" >&2; exit 75 ;;
    *) record device "$device" fail; failed=1 ;;
  esac
fi
exit "$failed"
