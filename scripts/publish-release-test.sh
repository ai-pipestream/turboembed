#!/usr/bin/env bash
# What publish-release.sh would run for each kind of tag, read from its dry
# run; where it puts Latest, run for real against a loopback stand-in for
# the repository's releases (publish-release-test-server.py, issue
# #2904); and what a publication does with and without its repository
# and token, run for real with a stand-in for gh that writes down how it
# is called. Needs curl, jq and python3; nothing leaves the machine.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$HERE/publish-release.sh"
WORK="$(mktemp -d)"
server=""
stop() {
  if [[ -n "$server" ]]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=""
  fi
}
trap 'stop; rm -rf "$WORK"' EXIT
# The loopback address is reached directly, whatever proxy the machine has.
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
# Nothing comes from the machine's own settings: each run below is given
# its repository and token, or none.
unset GH_REPO GH_TOKEN GITHUB_TOKEN GITHUB_REPOSITORY GH_HOST GH_ENTERPRISE_TOKEN GITHUB_ENTERPRISE_TOKEN
cd "$WORK"
echo "the notes" > notes
touch "a b.tar.gz" lib.zip
# The stand-in for gh: it makes nothing, and writes down the repository
# and the token it is given and its arguments.
mkdir bin
cat > bin/gh << 'EOF'
#!/usr/bin/env bash
host="${EXPECT_HOST:-${GITHUB_API_URL#http://}}"
[[ "$GH_HOST" == "$host" && "$GH_REPO" == "$host/o/r" && "$GH_ENTERPRISE_TOKEN" == "$GH_TOKEN" ]] || exit 1
echo "${GH_REPO#*/} ${GH_TOKEN:-} $*" >> "$GH_CALLS"
EOF
chmod +x bin/gh
export GH_CALLS="$WORK/gh-calls"

fail() {
  echo "publish-release-test: $*" >&2
  exit 1
}

# The commands for a tag, or "refused" when the script exits non-zero and
# prints nothing. No stand-in runs here, and no repository or token is
# given: a dry run for a tag reads nothing.
planned() {
  local out
  if out="$(GITHUB_API_URL=http://127.0.0.1:1 "$SCRIPT" --dry-run "$@" 2>/dev/null)"; then
    printf '%s\n' "$out"
  elif [[ -z "$out" ]]; then
    echo refused
  else
    fail "refused $* and still printed: $out"
  fi
}

expect() {
  local tag=$1 want=$2 got
  got="$(planned "$tag" notes "a b.tar.gz" lib.zip)"
  if [[ "$want" != refused ]]; then
    want="gh release create $tag $want --title $tag --notes-file notes -- a\\ b.tar.gz lib.zip "
    # A library release then puts Latest where it belongs.
    if [[ "$tag" != *-* ]] && [[ "$tag" == v[0-9]* ]]; then
      want+=$'\npublish-release.sh --set-latest'
    fi
  fi
  [[ "$got" == "$want" ]] || fail "$tag: expected '$want', got '$got'"
}

# A pre-release is marked as one, and nothing says Latest.
expect v0.11.0-alpha.1 "--verify-tag --prerelease"
expect v0.10.0-rc.1 "--verify-tag --prerelease"
# A library release is created without Latest, whatever its version.
expect v0.10.1 "--verify-tag --latest=false"
expect v1.0.0 "--verify-tag --latest=false"
expect v0.2.0 "--verify-tag --latest=false"
# A model or data release never takes Latest, and its tag need not be
# pushed first.
expect models-coref-litbank-2 "--latest=false"
expect vocab-en-100 "--latest=false"
# A tag that reads as a version and is not one is refused, and so is a
# version without its "v" or with a capital one: it would be published
# as a model release, a pre-release among them unmarked.
for tag in v1.2 v1.2.3.4 v1.2.3+build v1.2.3- v01.x 1.0.0 1.0.0-rc.1 V1.0.0 V1.0.0-rc.1 2 "" --latest; do
  expect "$tag" refused
done
[[ "$(planned v1.0.0 no-such-notes lib.zip)" == refused ]] || fail "a missing notes file is not refused"
touch -- --help
[[ "$(planned models-m-1 notes --help)" == *" -- --help " ]] || fail "asset named --help was parsed as an option"
[[ "$(planned v1.0.0-rc.1 notes)" == "gh release create v1.0.0-rc.1 --verify-tag --prerelease --title v1.0.0-rc.1 --notes-file notes -- " ]] ||
  fail "a pre-release without assets"
[[ "$(planned --set-latest notes)" == refused ]] || fail "--set-latest with more arguments is not refused"

# Starts a stand-in holding the scenario read from standard input, and
# sets api to where it listens.
serve() {
  cat > scenario
  rm -f port state
  python3 "$HERE/publish-release-test-server.py" scenario state > port &
  server=$!
  for _ in $(seq 100); do
    [[ -s port ]] && break
    sleep 0.1
  done
  [[ -s port ]] || fail "$1: the stand-in did not start"
  api="http://127.0.0.1:$(< port)"
}

# Runs --set-latest (after any other options given) against a stand-in
# holding the scenario read from standard input, and checks the script's
# exit status and what the stand-in saw: every write of Latest in order,
# then the release Latest is on. The token is the one the stand-in takes,
# or what TOKEN holds.
settles() {
  local name=$1 status=$2 want=$3 got=0
  shift 3
  serve "$name"
  GH_REPO=o/r GH_TOKEN="${TOKEN-test-token}" GITHUB_API_URL="$api" "$SCRIPT" "$@" --set-latest > out 2> err ||
    got=$?
  stop
  [[ "$got" == "$status" ]] || fail "$name: exit status $got, expected $status: $(cat out err)"
  [[ "$(< state)" == "$want" ]] || fail "$name: expected '$want', the stand-in saw '$(< state)'"
}

# Latest goes to the highest published library release. v0.10.0 is above
# v0.9.0; a pre-release by its tag or by its mark alone, a draft, a model
# release and a tag that is no version do not count, whatever their
# numbers.
settles "the highest library release" 0 $'write v0.10.0\nlatest v0.10.0' << 'EOF'
release v0.2.0
release v0.10.0
release v0.9.0
prerelease v0.11.0-rc.1
prerelease v0.12.0
draft v9.9.9
release models-coref-litbank-9
release v77
latest models-coref-litbank-9
EOF
[[ "$(< out)" == "Latest is v0.10.0" ]] || fail "the highest library release: printed '$(< out)'"

# A tag whose publication failed has no release, and counts for nothing:
# the release below it that was published is Latest.
settles "a version that was tagged and never published" 0 $'write v2.0.0\nlatest v2.0.0' << 'EOF'
release v1.1.0
draft v3.0.0
release v2.0.0
latest v1.1.0
EOF

# Two publications overlap: v4.1.0 is published, and made Latest, between
# this run's reading of the releases and its write for v4.0.0. The write
# moves Latest back; reading again finds v4.1.0 and puts it there.
settles "a higher release published meanwhile" 0 $'write v4.0.0\nwrite v4.1.0\nlatest v4.1.0' << 'EOF'
release v3.9.0
release v4.0.0
latest v3.9.0
arrive v4.1.0
EOF

# The releases are read to the last page.
settles "more releases than one page" 0 $'write v2.0.0\nlatest v2.0.0' << EOF
$(for n in $(seq 120); do echo "release v1.0.$n"; done)
release v2.0.0
$(for n in $(seq 100); do echo "release models-m-$n"; done)
latest models-m-100
EOF

# With no library release published, Latest stays where it is.
settles "no library release" 0 "latest models-coref-litbank-1" << 'EOF'
release models-coref-litbank-1
prerelease v0.1.0-rc.1
latest models-coref-litbank-1
EOF
[[ "$(< out)" == "no library release is published; Latest is left as it is" ]] || fail "no library release: printed '$(< out)'"

# A dry run reads the releases and writes nothing, and needs no token.
TOKEN="" settles "a dry run" 0 "latest models-coref-litbank-1" --dry-run << 'EOF'
release v0.1.0
release models-coref-litbank-1
latest models-coref-litbank-1
EOF
[[ "$(< out)" == "would set Latest to v0.1.0" ]] || fail "a dry run: printed '$(< out)'"

# When the releases cannot be read, nothing is written and the run fails.
settles "releases that cannot be read" 1 "latest v1.0.0" << 'EOF'
release v1.0.0
release v2.0.0
latest v1.0.0
refuse
EOF

# So it is when what is read is a list of things that are no releases,
# on a dry run too: the run does not end as if no library release were
# published.
settles "releases that are no releases" 1 "latest v1.0.0" <<< $'release v1.0.0\nlatest v1.0.0\ngarbled'
[[ ! -s out ]] || fail "releases that are no releases: printed '$(< out)'"
TOKEN="" settles "releases that are no releases, on a dry run" 1 "latest v1.0.0" --dry-run \
  <<< $'release v1.0.0\nlatest v1.0.0\ngarbled'
[[ ! -s out ]] || fail "releases that are no releases, on a dry run: printed '$(< out)'"

# Releases that keep arriving end the run as a failure after five writes,
# and not as a loop.
settles "a higher release after every write" 1 \
  $'write v1.0.0\nwrite v1.0.1\nwrite v1.0.2\nwrite v1.0.3\nwrite v1.0.4\nlatest v1.0.4' << 'EOF'
release v1.0.0
latest v1.0.0
arrive v1.0.1
arrive v1.0.2
arrive v1.0.3
arrive v1.0.4
arrive v1.0.5
EOF

# A token the repository does not take is refused at the first read, and
# the run fails with nothing written.
TOKEN=another settles "a token the repository does not take" 1 $'unsigned GET\nlatest v1.0.0' << 'EOF'
release v1.0.0
release v2.0.0
latest v1.0.0
EOF

# Without a repository to ask, or without a token to write with, nothing
# is read.
if GH_TOKEN=test-token GITHUB_API_URL=http://127.0.0.1:1 "$SCRIPT" --set-latest > out 2> err; then
  fail "--set-latest ran without a repository"
fi
[[ "$(< err)" == "error: GH_REPO names no repository" ]] || fail "without a repository: printed '$(< err)'"
if GH_REPO=o/r GITHUB_API_URL=http://127.0.0.1:1 "$SCRIPT" --set-latest > out 2> err; then
  fail "--set-latest ran without a token"
fi
[[ "$(< err)" == "error: GH_TOKEN holds no token" ]] || fail "without a token: printed '$(< err)'"

# Publishes a tag for real, with the settings given as NAME=value words,
# through the stand-in for gh and against a stand-in holding the scenario
# read from standard input. Checks the script's exit status, the last
# line it printed as an error, how gh was called, and what the stand-in
# for the releases saw.
publishes() {
  local name=$1 status=$2 error=$3 calls=$4 want=$5 tag=$6 got=0
  shift 6
  serve "$name"
  rm -f "$GH_CALLS"
  env "$@" GITHUB_API_URL="$api" PATH="$WORK/bin:$PATH" "$SCRIPT" "$tag" notes lib.zip > out 2> err || got=$?
  stop
  [[ "$got" == "$status" ]] || fail "$name: exit status $got, expected $status: $(cat out err)"
  [[ "$(tail -n 1 err)" == "$error" ]] || fail "$name: expected the error '$error', got '$(cat err)'"
  [[ "$(cat "$GH_CALLS" 2> /dev/null)" == "$calls" ]] ||
    fail "$name: expected gh to be called as '$calls', it was called as '$(cat "$GH_CALLS" 2> /dev/null)'"
  [[ "$(< state)" == "$want" ]] || fail "$name: expected '$want', the stand-in saw '$(< state)'"
}

# The stand-in for gh makes no release, so each scenario holds the one
# the run publishes. A library release is created in the repository and
# with the token the script was given, under either name of the two, and
# Latest is then written in the same repository with the same token.
publishes "a library release" 0 "" \
  "o/r test-token release create v1.0.0 --verify-tag --latest=false --title v1.0.0 --notes-file notes -- lib.zip" \
  $'write v1.0.0\nlatest v1.0.0' v1.0.0 GITHUB_REPOSITORY=o/r GITHUB_TOKEN=test-token << 'EOF'
release v0.9.0
release v1.0.0
latest v0.9.0
EOF
[[ "$(tail -n 1 out)" == "Latest is v1.0.0" ]] || fail "a library release: printed '$(< out)'"

# A model release is created the same way, and Latest stays.
publishes "a model release" 0 "" \
  "o/r test-token release create models-m-1 --latest=false --title models-m-1 --notes-file notes -- lib.zip" \
  "latest v0.9.0" models-m-1 GH_REPO=o/r GH_TOKEN=test-token << 'EOF'
release v0.9.0
latest v0.9.0
EOF

# Without a repository, with one that is not an owner and a name, or
# without a token, nothing is created, whatever the tag: gh is not
# called. Left to itself it would have found a repository in the checkout
# and a token in its stored login, and made a release whose Latest the
# script could not then write.
for tag in v1.0.0 v1.0.0-rc.1 models-m-1; do
  publishes "$tag without a repository" 1 "error: GH_REPO names no repository" "" "latest v0.9.0" \
    "$tag" GH_TOKEN=test-token <<< $'release v0.9.0\nlatest v0.9.0'
  publishes "$tag with a repository that is no owner and name" 1 \
    "error: GH_REPO 'r' is not <owner>/<repository>" "" "latest v0.9.0" \
    "$tag" GH_REPO=r GH_TOKEN=test-token <<< $'release v0.9.0\nlatest v0.9.0'
  publishes "$tag without a token" 1 "error: GH_TOKEN holds no token" "" "latest v0.9.0" \
    "$tag" GH_REPO=o/r <<< $'release v0.9.0\nlatest v0.9.0'
done

# A library release whose repository cannot be read, or does not take the
# token, is not created either: Latest could not be written after it.
publishes "a library release of a repository that cannot be read" 1 \
  "error: the releases of o/r cannot be read; nothing is published" "" "latest v0.9.0" \
  v1.0.0 GH_REPO=o/r GH_TOKEN=test-token <<< $'release v0.9.0\nlatest v0.9.0\nrefuse'
publishes "a library release of a repository whose releases are none" 1 \
  "error: the releases of o/r cannot be read; nothing is published" "" "latest v0.9.0" \
  v1.0.0 GH_REPO=o/r GH_TOKEN=test-token <<< $'release v0.9.0\nlatest v0.9.0\ngarbled'
publishes "a library release with a token the repository does not take" 1 \
  "error: the releases of o/r cannot be read; nothing is published" "" $'unsigned GET\nlatest v0.9.0' \
  v1.0.0 GH_REPO=o/r GH_TOKEN=another <<< $'release v0.9.0\nlatest v0.9.0'

# Model tags make no REST calls. Check how the CLI selects the public or
# enterprise host even when its environment already has an enterprise token.
for endpoint in https://api.github.com https://release.example/api/v3 https://api.example.ghe.com; do
  case "$endpoint" in
    https://api.github.com) host=github.com ;;
    https://release.example/*) host=release.example ;;
    *) host=example.ghe.com ;;
  esac
  GH_REPO=o/r GH_TOKEN=test-token GH_ENTERPRISE_TOKEN=unused GITHUB_API_URL="$endpoint" EXPECT_HOST="$host" \
    PATH="$WORK/bin:$PATH" "$SCRIPT" models-m-1 notes lib.zip > out
done

for invalid in empty-entry missing-id two-lists; do
  publishes "an invalid release object ($invalid)" 1 \
    "error: the releases of o/r cannot be read; nothing is published" "" "latest v0.9.0" \
    v1.0.0 GH_REPO=o/r GH_TOKEN=test-token <<< "$(printf 'release v0.9.0\nlatest v0.9.0\n%s' "$invalid")"
done
publishes "conflicting hosts" 1 "error: GH_HOST does not match GITHUB_API_URL" "" "latest v0.9.0" \
  v1.0.0 GH_REPO=o/r GH_TOKEN=test-token GH_HOST=other.invalid <<< $'release v0.9.0\nlatest v0.9.0'

# The token is in no argument of curl, where every user of the machine
# could read it while a call runs (#3050). A curl that looks at its own
# arguments and then runs the real one sees it in none, on the reads and
# on the write of Latest, and the stand-in is still given it: it takes
# no write without it.
real_curl="$(command -v curl)"
mkdir watch
cat > watch/curl << EOF
#!/usr/bin/env bash
echo called >> "$WORK/curl-calls"
for argument in "\$@"; do
  if [[ "\$argument" == *test-token* ]]; then
    echo "\$argument" >> "$WORK/token-in-arguments"
  fi
done
exec "$real_curl" "\$@"
EOF
chmod +x watch/curl
PATH="$WORK/watch:$PATH" settles "the token is in no argument of curl" 0 $'write v1.0.0\nlatest v1.0.0' \
  <<< "release v1.0.0"
[[ "$(wc -l < curl-calls)" -ge 3 ]] || fail "the token is in no argument of curl: the curl that looks was not run"
[[ ! -e token-in-arguments ]] ||
  fail "the token is in no argument of curl: curl was given '$(head -n 1 token-in-arguments)'"

echo "publish-release-test: ok"
