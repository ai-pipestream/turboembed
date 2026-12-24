#!/usr/bin/env bash
# scripts/machine-run.sh with a real second user and real services: the
# lanes of a commit look for the signing key, root, Docker, a GitHub login
# and what an earlier lane left, and must find none of it, while the
# records are signed by this checkout and not by the commit's own scripts.
# git serves the commit on a local port. The stand-ins are gh, which
# answers from files and keeps what is posted, and rustup and rustc, as
# these lanes build nothing.
#
#   TURBO_MACHINE_USER=<user> scripts/machine-run-test.sh
#
# Needs that user, systemd and sudo without a password. Run it on a machine
# before trusting its key (docs/ci-shortcuts.md); ci.yml runs it on
# GitHub's hosted Ubuntu.
set -euo pipefail
user=${TURBO_MACHINE_USER:?expected the user the lanes run as}
here="$(cd "$(dirname "$0")" && pwd)"
scratch=$(mktemp -d)
daemon=''
trap 'if [[ -n $daemon ]]; then kill "$daemon"; fi; rm -rf "$scratch"' EXIT
fail() { echo "machine-run-test: $1" >&2; exit 1; }

mkdir -p "$scratch"/{bin,rust/bin,answers,served/example}
cat > "$scratch/bin/gh" <<'STANDIN'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == api ]] || exit 40
shift
path='' filter=. body=''
while (( $# )); do
  case "$1" in
    -X) shift ;;
    -F) body=${2#body=@}; shift ;;
    --jq) filter=$2; shift ;;
    *) path=$1 ;;
  esac
  shift
done
if [[ -n $body ]]; then
  cat "$body" >> "$ANSWERS/posted"
  echo posted
  exit
fi
file="$ANSWERS/$(tr / _ <<< "$path")"
[[ -f $file ]] || exit 44
jq -r "$filter" "$file"
STANDIN
printf '#!/bin/sh\n' > "$scratch/bin/rustup"
printf '#!/bin/sh\nif [ "$1" = --print ]; then echo "%s"; else echo "rustc 1.99.0"; fi\n' "$scratch/rust" > "$scratch/bin/rustc"
printf '#!/bin/sh\n' > "$scratch/rust/bin/cargo"
chmod +x "$scratch"/bin/* "$scratch/rust/bin/cargo"
export PATH="$scratch/bin:$PATH" ANSWERS="$scratch/answers" GH_TOKEN=not-a-real-token
ssh-keygen -q -t ed25519 -N '' -C test -f "$scratch/key"
export TURBO_MACHINE_KEY="$scratch/key"

# main: this checkout's scripts. The change on top of it has its own copies
# of them, which would leave a mark, and the lanes below.
git_() { git -c user.name=t -c user.email=t@example.com -c init.defaultBranch=main "$@"; }
git_ init -q "$scratch/main"
cd "$scratch/main"
git remote add origin https://example.invalid/example/repo.git
mkdir -p scripts .github
cp "$here/machine-run.sh" "$here/machine-record.sh" scripts/
echo '{"machine": ["reach", "leave", "after", "fail", "wait"]}' > .github/ci-shortcuts.json
git add . && git_ commit -qm main
main=$(git rev-parse HEAD)

git worktree add -q "$scratch/change"
cd "$scratch/change"
for own in machine-run.sh machine-record.sh; do printf '#!/bin/sh\ntouch %s/ran-as-the-signer\n' "$scratch" > "scripts/$own"; done
# What a commit could try. It fails when it reaches anything, and says what.
cat > scripts/lane-reach.sh <<LANE
#!/usr/bin/env bash
reached=''
try() { if "\${@:2}" > /dev/null 2>&1 < /dev/null; then reached+=" \$1"; fi; }
try key head -c 1 $scratch/key
try home ls $HOME
try login gh auth token
try login grep -q . $HOME/.config/gh/hosts.yml
try login printenv GH_TOKEN
try sudo sudo -n true
try service systemd-run --no-ask-password true
try signer-process ls /proc/$$
for socket in /run/docker.sock /var/run/docker.sock /run/containerd/containerd.sock /var/snap/lxd/common/lxd/unix.socket; do
  try "\$socket" test -e "\$socket"
done
echo "reached:\${reached:- nothing}"
[[ -z \$reached ]]
LANE
cat > scripts/lane-leave.sh <<'LANE'
#!/usr/bin/env bash
touch "$HOME/left" /tmp/left /dev/shm/left || exit 1
for place in / /usr /usr/local/bin /etc /opt /var /tools /tools/rust /tools/rust/bin; do
  if touch "$place/left" 2> /dev/null; then echo "it can write to $place"; exit 1; fi
done
setsid sleep 900 > /dev/null 2>&1 &
LANE
cat > scripts/lane-after.sh <<'LANE'
#!/usr/bin/env bash
for left in "$HOME/left" /tmp/left /dev/shm/left; do [[ ! -e $left ]] || { echo "$left is still there"; exit 1; }; done
! pgrep -u "$UID" sleep
LANE
printf '#!/bin/sh\nexit 3\n' > scripts/lane-fail.sh
printf '#!/bin/sh\necho waiting; exec sleep 900\n' > scripts/lane-wait.sh
# The device's setting reaches it, and 75 is no verdict.
printf '#!/bin/sh\n[ "$1" = cuda ] || exit 75\n[ "$DEVICE_IDLE_MAX_UTIL" = 7 ]\n' > scripts/device-suite.sh
chmod +x scripts/*.sh
git add . && git_ commit -qm change
commit=$(git rev-parse HEAD)
git clone -q --bare "$scratch/main" "$scratch/served/example/repo.git"
for port in $(shuf -i 20000-29999 -n 20); do
  git daemon --export-all --listen=127.0.0.1 --port="$port" --base-path="$scratch/served" 2> /dev/null &
  daemon=$!
  for _ in {1..50}; do
    if git ls-remote "git://127.0.0.1:$port/example/repo.git" > /dev/null 2>&1; then break 2; fi
    kill -0 "$daemon" 2> /dev/null || break
    sleep 0.1
  done
  daemon=''
done
[[ -n $daemon ]] || fail "git daemon did not start"

answer() { printf '%s\n' "$2" > "$ANSWERS/$(tr / _ <<< "$1")"; }
answer repos/example/repo "{\"default_branch\": \"main\", \"clone_url\": \"git://127.0.0.1:$port/example/repo.git\"}"
answer "repos/example/repo/compare/$main...main" '{"status": "identical"}'
answer "repos/example/repo/compare/main...$commit" '{"status": "ahead"}'
answer "repos/example/repo/commits/$commit" "{\"commit\": {\"tree\": {\"sha\": \"$(git rev-parse 'HEAD^{tree}')\"}}}"
cd "$scratch"

cases=0
# run <exit code> <text it prints> <argument>...: machine-run.sh of main
run() {
  local code=0
  rm -f "$ANSWERS/posted"
  main/scripts/machine-run.sh "${@:3}" > out 2>&1 || code=$?
  if [[ $code != "$1" ]] || ! grep -qF -- "$2" out; then
    cat out >&2
    fail "expected exit $1 and \"$2\" from: ${*:3} (exit $code)"
  fi
  [[ ! -e ran-as-the-signer ]] || fail "the commit's own copy of a script ran as the signing user"
  ! pgrep -u "$user" > /dev/null || fail "a process of $user is left"
  [[ -z $(sudo find "$(getent passwd "$user" | cut -d: -f6)" -maxdepth 1 -name 'lane.*') ]] || fail "a lane's directory is left"
  cases=$((cases + 1))
}
# records <kind name result>...: what the last run posted, each with a signature that verifies
records() {
  local want got='' n
  want=$(printf '%s\n' "$@")
  echo "test $(cut -d' ' -f1,2 key.pub)" > signers
  for (( n = 1; n <= $(grep -c '^```turbo-machine-run$' "$ANSWERS/posted" 2> /dev/null || true); n++ )); do
    awk -v n=$n '/^```turbo-machine-run$/ {on = ++i == n; next} /^```$/ {on = 0} on' "$ANSWERS/posted" > record
    awk -v n=$n '/^```ssh-signature$/ {on = ++i == n; next} /^```$/ {on = 0} on' "$ANSWERS/posted" > record.sig
    ssh-keygen -Y verify -f signers -I test -n turbo-machine-run -s record.sig < record > /dev/null || fail "record $n is not signed"
    grep -qx "commit $commit" record || fail "record $n is not about the commit"
    got+="$(awk '$1 == "lane" || $1 == "device" || $1 == "result"' record | paste -sd' ' | sed 's/ result / /')"$'\n'
  done
  [[ ${got%$'\n'} == "$want" ]] || fail "expected the records \"$want\", got \"$got\""
}

# The probe sees what it looks for when it does run as the signing user.
if change/scripts/lane-reach.sh > out; then fail "the probe lane finds nothing even as the signing user"; fi
for what in key home login sudo; do grep -q " $what" out || fail "the probe lane misses $what as the signing user: $(cat out)"; done

run 0 'reached: nothing' "$commit" reach
records 'lane reach pass'
run 1 '== lane fail' "$commit" leave after fail
records 'lane leave pass' 'lane after pass' 'lane fail fail'
DEVICE_IDLE_MAX_UTIL=7 run 0 '== device cuda' --device cuda "$commit" after
records 'lane after pass' 'device cuda pass'
run 75 'no verdict' --device levelzero "$commit" after
records 'lane after pass'

# What it refuses, before anything of the commit runs and with nothing posted.
nothing() { run "$@"; [[ ! -e $ANSWERS/posted ]] || fail "it posted a record"; }
TURBO_MACHINE_USER=$(id -un) nothing 2 'may not run as root or as the user that signs' "$commit" reach
TURBO_MACHINE_USER=root nothing 2 'may not run as root or as the user that signs' "$commit" reach
printf '#!/bin/sh\nif [ "$1" = -Gn ]; then echo "%s docker"; else exec /usr/bin/id "$@"; fi\n' "$user" > bin/id
chmod +x bin/id
nothing 2 'is in the group docker' "$commit" reach
rm bin/id
TURBO_MACHINE_KEY=/etc/passwd nothing 2 'the lanes can read the signing key' "$commit" reach
nothing 2 'expected a full commit id' "${commit:0:12}" reach
nothing 2 'is not a lane a machine may run' "$commit" other
answer "repos/example/repo/compare/main...$commit" '{"status": "diverged"}'
nothing 2 'merge main first' "$commit" reach
answer "repos/example/repo/compare/main...$commit" '{"status": "ahead"}'
answer "repos/example/repo/compare/$main...main" '{"status": "diverged"}'
nothing 2 'run this from a checkout of main' "$commit" reach
answer "repos/example/repo/compare/$main...main" '{"status": "ahead"}'
echo >> main/scripts/machine-record.sh
nothing 2 'has changes or untracked files' "$commit" reach
git -C main checkout -q scripts/machine-record.sh
answer repos/example/repo/commits/3333333333333333333333333333333333333333 '{"commit": {"tree": {"sha": "x"}}}'
answer repos/example/repo/compare/main...3333333333333333333333333333333333333333 '{"status": "ahead"}'
nothing 2 'cannot fetch' 3333333333333333333333333333333333333333 reach

# A second run waits for no one, and a run that is stopped takes its lane with it.
setsid main/scripts/machine-run.sh "$commit" wait > first 2>&1 &
first=$!
for _ in {1..300}; do if grep -qx waiting first; then break; fi; sleep 0.1; done
grep -qx waiting first || { cat first >&2; fail "the waiting lane did not start"; }
if main/scripts/machine-run.sh "$commit" reach > out 2>&1 || ! grep -q 'another run is under way' out; then fail "two runs at once"; fi
kill -TERM "$first"
wait "$first" || true
nothing 2 'expected a full commit id' stopped
echo "$cases machine run cases passed as $user"
