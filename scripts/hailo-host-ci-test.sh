#!/usr/bin/env bash
# Runs the real scripts/hailo-host-ci.sh with stand-ins for git, c++ and
# cargo: a download that breaks is tried again, at most three times, and a
# compile or a test that fails is not.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export CALLS="$tmp/calls" TURBO_CI_RETRY_DELAY=0
mkdir "$tmp/bin"

# Each stand-in writes its call down and fails as many times as FAIL_<call> says.
cat > "$tmp/bin/stand-in" <<'STAND_IN'
#!/usr/bin/env bash
name=$(basename "$0")
if [ "$name" = git ]; then
  [ "$1" != -C ] || shift 2
  case "$1" in fetch | checkout) name="$1" ;; *) exit 0 ;; esac
fi
echo "$name" >> "$CALLS"
variable="FAIL_${name//+/p}"
if [ "$(grep -Fxc -- "$name" "$CALLS")" -le "${!variable:-0}" ]; then
  echo "$name: Recv failure: Connection reset by peer" >&2
  exit 128
fi
if [ "$name" = cargo ]; then echo "${CARGO_SAYS-test session_release_and_reopen_follow_job_completion ... ok}"; fi
STAND_IN
chmod +x "$tmp/bin/stand-in"
for name in git c++ cargo; do ln -s stand-in "$tmp/bin/$name"; done

failed=0
# check <case> <pass|fail> <fetches> <checkouts> <compiles> <test runs> [VARIABLE=value ...]
check() {
  local case="$1" want="$2" counts="$3 $4 $5 $6" got=pass seen
  shift 6
  : > "$CALLS"
  env PATH="$tmp/bin:$PATH" "$@" bash "$here/hailo-host-ci.sh" > "$tmp/out" 2>&1 || got=fail
  seen="$(for name in fetch checkout c++ cargo; do grep -Fxc -- "$name" "$CALLS" || true; done | xargs)"
  if [ "$got" != "$want" ] || [ "$seen" != "$counts" ]; then
    echo "$case: want $want with $counts calls, got $got with $seen" >&2
    sed 's/^/  /' "$tmp/out" >&2
    failed=1
  fi
}

check "nothing breaks" pass 3 3 3 3
check "one fetch breaks" pass 4 3 3 3 FAIL_fetch=1
check "two fetches break" pass 5 3 3 3 FAIL_fetch=2
check "every fetch breaks" fail 3 0 0 0 FAIL_fetch=9
check "the headers' download breaks once" pass 3 4 3 3 FAIL_checkout=1
check "the headers' download keeps breaking" fail 1 3 0 0 FAIL_checkout=9
check "a compile fails once" fail 1 1 1 0 FAIL_cpp=1
check "a test run fails once" fail 1 1 1 1 FAIL_cargo=1
check "the test is not reported as passed" fail 1 1 1 1 "CARGO_SAYS=test result: ok. 0 passed"

[ "$failed" = 0 ] && echo "hailo-host-ci: all cases hold"
exit "$failed"
