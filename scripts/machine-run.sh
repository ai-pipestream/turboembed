#!/usr/bin/env bash
# Runs CI lanes, and a device's suite, on this machine at the checked-out
# commit and records each result on that commit as a signed commit comment
# (docs/ci-shortcuts.md). The merge queue skips a lane that such a record
# says passed on the same tree, when the record's key is one the
# repository trusts and the change's devices were tested on machines that
# have them (scripts/machine-records.sh). A failure is recorded too, and
# holds the commit to a full CI run.
#
#   scripts/machine-run.sh [--device cuda|levelzero] [<lane>...]
#
# With no lane, every lane .github/ci-shortcuts.json lets a machine run
# (`machine`). Each lane runs scripts/lane-<lane>.sh, as its CI job does;
# a device runs scripts/device-suite.sh. A device suite with no verdict
# (another job on the device) records nothing.
#
# Environment: TURBO_MACHINE_KEY, the private key that signs (its public
# key is listed in the repository's TURBO_MACHINE_SIGNERS variable); GH_TOKEN
# or a logged-in gh that may comment on the repository.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
config=.github/ci-shortcuts.json
key=${TURBO_MACHINE_KEY:?expected the signing key path in TURBO_MACHINE_KEY}
# The lanes and the code they build do not get the key's path.
unset TURBO_MACHINE_KEY
device=''
if [[ ${1:-} == --device ]]; then
  device=${2:?expected cuda or levelzero after --device}
  [[ $device == cuda || $device == levelzero ]] || { echo "no device suite for $device" >&2; exit 2; }
  shift 2
fi
lanes=("$@")
if (( ${#lanes[@]} == 0 )); then mapfile -t lanes < <(jq -r '.machine[]' "$config"); fi
for lane in "${lanes[@]}"; do
  jq -e --arg lane "$lane" '.machine | index($lane) != null' "$config" > /dev/null ||
    { echo "$lane is not a lane a machine may run (.github/ci-shortcuts.json)" >&2; exit 2; }
done
command -v ssh-keygen > /dev/null || { echo "ssh-keygen is needed to sign" >&2; exit 2; }
# The hosted lint job also tests install.ps1, so a machine's lint pass has
# to: without pwsh the lane would pass with that part untested.
if [[ " ${lanes[*]} " == *" lint "* ]]; then
  command -v pwsh > /dev/null || { echo "pwsh is needed for the lint lane (install.ps1 is tested there)" >&2; exit 2; }
fi
export TURBO_TEST_REQUIRE_PWSH=1
[[ -r $key ]] || { echo "cannot read the signing key" >&2; exit 2; }

# owner/name from the origin URL, https or ssh.
repo=$(git remote get-url origin | sed -E 's#^(https://[^/]+/|[^@]+@[^:]+:|ssh://[^/]+/)##; s#\.git$##')
[[ $repo =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || { echo "cannot read owner/name from origin" >&2; exit 2; }
commit=$(git rev-parse HEAD)
tree=$(git rev-parse 'HEAD^{tree}')
if [[ -n $(git status --porcelain --untracked-files=all) ]]; then
  echo "the worktree has changes or untracked files: a record must describe the commit alone" >&2
  exit 2
fi
gh api "repos/$repo/commits/$commit" --jq .sha > /dev/null ||
  { echo "$commit is not on GitHub: push it first" >&2; exit 2; }
# The queue counts a record only when the head holds its base, so a run
# on a head behind main would be wasted.
default=$(gh api "repos/$repo" --jq .default_branch)
status=$(gh api "repos/$repo/compare/$default...$commit" --jq .status)
[[ $status == ahead || $status == identical ]] ||
  { echo "$commit does not hold $default ($status): merge $default first" >&2; exit 2; }
# The toolchain the jobs install (dtolnay/rust-toolchain@stable with
# clippy and the aarch64 target), so a new lint fails here as it does there.
command -v rustup > /dev/null || { echo "rustup is needed to install the current stable" >&2; exit 2; }
rustup toolchain install stable --profile minimal --component clippy,rustfmt --target aarch64-unknown-linux-gnu
export RUSTUP_TOOLCHAIN=stable
platform=$(uname -s -m)
toolchain=$(rustc --version)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# record <lane|device> <name> <pass|fail>
record() {
  TURBO_MACHINE_KEY=$key scripts/machine-record.sh "$repo" "$commit" "$tree" "$1" "$2" "$3" "$platform" "$toolchain" > "$work/body"
  gh api -X POST "repos/$repo/commits/$commit/comments" -F "body=@$work/body" --jq .html_url
}
unchanged() {
  [[ $(git rev-parse HEAD) == "$commit" && -z $(git status --porcelain --untracked-files=all) ]] ||
    { echo "the worktree changed during the run: nothing more is recorded" >&2; exit 1; }
}

failed=0
for lane in "${lanes[@]}"; do
  echo "== lane $lane"
  if "scripts/lane-$lane.sh"; then result=pass; else result=fail failed=1; fi
  unchanged
  record lane "$lane" "$result"
done
if [[ -n $device ]]; then
  echo "== device $device"
  code=0
  scripts/device-suite.sh "$device" || code=$?
  unchanged
  case $code in
    0) record device "$device" pass ;;
    75) echo "the $device suite has no verdict (the device was shared): nothing recorded" >&2; exit 75 ;;
    *) record device "$device" fail; failed=1 ;;
  esac
fi
exit "$failed"
