#!/usr/bin/env bash
# scripts/machine-records.sh against API answers kept as files, with
# records written and signed by scripts/machine-record.sh with real keys
# made here. The stand-in gh serves each API path from a file named by the
# path, with / and ? and & as _, applies --jq as gh does, and fails for a
# path with no file, as an API error would. One case goes through
# scripts/ci-shortcuts.sh, to see the lanes reach its outputs.
#
# Environment: TURBO_TEST_REQUIRE_SSH_KEYGEN=0 lets a runner without
# ssh-keygen say so and stop, as such a runner verifies no record either.
set -euo pipefail
if ! command -v ssh-keygen > /dev/null; then
  echo "ssh-keygen is not installed: no machine record can be signed or verified here" >&2
  [[ ${TURBO_TEST_REQUIRE_SSH_KEYGEN:-1} == 0 ]] && exit 0
  exit 1
fi
here="$(cd "$(dirname "$0")" && pwd)"
config="$(cd "$here/.." && pwd)/.github/ci-shortcuts.json"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/bin"
cat > "$scratch/bin/gh" <<'STANDIN'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == api ]] || exit 40
shift
path='' filter=.
while (( $# )); do
  case "$1" in
    --paginate) ;;
    --jq) filter=$2; shift ;;
    *) path=$1 ;;
  esac
  shift
done
file="$FIXTURES/$(tr '/?&=' '____' <<< "$path")"
[[ -f $file ]] || exit 44
jq -r "$filter" "$file"
STANDIN
chmod +x "$scratch/bin/gh"
export PATH="$scratch/bin:$PATH" GITHUB_REPOSITORY=example/repo GITHUB_RUN_ID=200 CI_SHORTCUTS_CONFIG="$config"
export GROUP_BASE=7777777777777777777777777777777777777777 GROUP_HEAD=3333333333333333333333333333333333333333 BASE_REF=refs/heads/main
head=1111111111111111111111111111111111111111
git init -q "$scratch/repo"
git -C "$scratch/repo" -c user.name=t -c user.email=t@example.com commit -q --allow-empty -m tested
tree=$(git -C "$scratch/repo" rev-parse 'HEAD^{tree}')
other=4b825dc642cb6eb9a060e54bf8d69288fbc4904a
platform=$(jq -r .machine_platform "$config")

# Three machine keys: a CPU machine, a CUDA machine and one the
# repository does not list.
mkdir "$scratch/keys"
for name in cpu cuda stranger; do ssh-keygen -q -t ed25519 -N '' -C "$name" -f "$scratch/keys/$name"; done
signer() { echo "$1 namespaces=\"turbo-machine-run\" $(cut -d" " -f1,2 "$scratch/keys/$2.pub")"; }
export MACHINE_SIGNERS
MACHINE_SIGNERS="$(signer box-a@ cpu)
$(signer box-b@cuda cuda)"

fix() { # <path> <JSON>
  printf '%s\n' "$2" > "$FIXTURES/$(tr '/?&=' '____' <<< "$1")"
}
changed() { # <compare status> <path>...
  fix "repos/example/repo/compare/$GROUP_BASE...$head" "$(jq -nc --arg s "$1" '{status: $s, files: ($ARGS.positional | map({filename: .}))}' --args "${@:2}")"
}
# record <key> <lane|device> <name> [<result> [<commit> [<tree> [<platform>]]]]
record() {
  TURBO_MACHINE_KEY="$scratch/keys/$1" "$here/machine-record.sh" example/repo "${5:-$head}" "${6:-$tree}" "$2" "$3" "${4:-pass}" \
    "${7:-$platform}" "rustc 1.99.0" | jq -Rs .
}
comments() { # <body JSON>...
  fix "repos/example/repo/commits/$head/comments" "$(jq -sc 'to_entries | map({id: (.key + 500), body: .value})' <<< "$(printf '%s\n' "$@")")"
}
cases=0
scenario() { FIXTURES="$scratch/$1"; mkdir -p "$FIXTURES"; export FIXTURES; }
expect() { # <name> <lanes> [<from>]
  local got
  got=$(cd "$scratch/repo" && "$here/machine-records.sh" "$head" "$tree") || { echo "$1: exited non-zero" >&2; exit 1; }
  if [[ $got != "lanes=$2"$'\n'"from=${3:-}" ]]; then
    printf '%s: expected lanes=%s from=%s, got\n%s\n' "$1" "$2" "${3:-}" "$got" >&2
    exit 1
  fi
  cases=$((cases + 1))
}

scenario plain; changed ahead analysis/x.rs; comments "$(record cpu lane lint)" "$(record cpu lane gate-tests)"
expect "a CPU change with both lanes signed" '["gate-tests","lint"]' "500 501"
scenario stranger; changed ahead analysis/x.rs; comments "$(record stranger lane lint)"
expect "a key the repository does not list" '[]'
scenario no-signers; changed ahead analysis/x.rs; comments "$(record cpu lane lint)"
MACHINE_SIGNERS='' expect "no signers configured" '[]'
scenario tampered; changed ahead analysis/x.rs; comments "$(record cpu lane lint | sed 's/rustc 1.99.0/rustc 1.98.0/')"
expect "a record changed after it was signed" '[]'
scenario other-commit; changed ahead analysis/x.rs
comments "$(record cpu lane lint pass 2222222222222222222222222222222222222222)"
expect "a record for another commit" '[]'
scenario other-tree; changed ahead analysis/x.rs; comments "$(record cpu lane lint pass "$head" "$other")"
expect "a record for another tree" '[]'
scenario arm; changed ahead analysis/x.rs; comments "$(record cpu lane lint pass "$head" "$tree" "Linux aarch64")"
expect "a lane run on another platform" '[]'
scenario not-machine; changed ahead analysis/x.rs; comments "$(record cpu lane backends-linux)" "$(record cpu lane lint)"
expect "a lane machines may not stand for" '["lint"]' 501
for status in behind diverged; do
  scenario "base-$status"; changed "$status" analysis/x.rs; comments "$(record cpu lane lint)"
  expect "a head that does not hold the base ($status)" '[]'
done
scenario failed; changed ahead analysis/x.rs; comments "$(record cpu lane lint)" "$(record cpu lane gate-tests fail)"
expect "a failed run on the head" '[]'
scenario failed-unsigned; changed ahead analysis/x.rs
comments "$(record cpu lane lint)" "$(record stranger lane gate-tests fail)"
expect "a failed run on the head from a key not listed" '[]'
scenario two-records; changed ahead analysis/x.rs
comments "$(record cpu lane gate-tests)" "$(jq -n --argjson a "$(record cpu lane lint)" --argjson b "$(record stranger lane lint fail)" '$a + $b')"
expect "a comment holding a second record behind a passing one" '[]'
# Device changes: the device needs a passing record from a machine that
# has it.
scenario cuda-missing; changed ahead core/src/cuda/encoder.rs; comments "$(record cpu lane lint)"
expect "a CUDA change with no device run" '[]'
scenario cuda-wrong-machine; changed ahead core/src/cuda/encoder.rs
comments "$(record cpu lane lint)" "$(record cpu device cuda)"
expect "a CUDA run signed by a machine without CUDA" '[]'
scenario cuda; changed ahead core/src/cuda/encoder.rs; comments "$(record cuda lane lint)" "$(record cuda device cuda)"
expect "a CUDA change run on the CUDA machine" '["lint"]' "500 501"
scenario cuda-split; changed ahead core/src/cuda/encoder.rs; comments "$(record cpu lane lint)" "$(record cuda device cuda)"
expect "lanes on one machine, the device on another" '["lint"]' "500 501"
scenario levelzero; changed ahead core/src/cuda.rs core/levelzero/kernels.cl
comments "$(record cuda lane lint)" "$(record cuda device cuda)" "$(record cuda device levelzero)"
expect "a Level Zero change with a run from a machine without it" '[]'
scenario cuda-failed; changed ahead core/src/cuda/encoder.rs
comments "$(record cuda lane lint)" "$(record cuda device cuda fail)" "$(record cuda device cuda)"
expect "a failed device run, then a pass" '[]'
scenario renamed; fix "repos/example/repo/compare/$GROUP_BASE...$head" \
  '{"status": "ahead", "files": [{"filename": "core/src/x.rs", "previous_filename": "core/hailo/x.cpp"}]}'
comments "$(record cuda lane lint)"
expect "a file moved out of a device path" '[]'
scenario long; changed ahead $(seq -f 'analysis/f%g.rs' 300); comments "$(record cpu lane lint)"
expect "a change too long for the compare API" '[]'
scenario compare-down; comments "$(record cpu lane lint)"
expect "the compare API fails" '[]'
scenario comments-down; changed ahead analysis/x.rs
expect "the comment listing fails" '[]'
scenario no-ssh; changed ahead analysis/x.rs; comments "$(record cpu lane lint)"
# The tools the check uses, without ssh-keygen.
mkdir "$scratch/nossh"
for tool in bash dirname mktemp rm jq awk tr; do ln -s "$(command -v "$tool")" "$scratch/nossh/$tool"; done
PATH="$scratch/bin:$scratch/nossh" expect "no ssh-keygen" '[]'

# Through the shortcut decision: the queue group holds one pull request
# whose head carries the group's tree.
scenario shortcuts; changed ahead analysis/x.rs; comments "$(record cpu lane lint)" "$(record cpu lane gate-tests)"
fix "repos/example/repo/git/commits/$GROUP_HEAD" "{\"tree\": {\"sha\": \"$tree\"}, \"parents\": [{\"sha\": \"$GROUP_BASE\"}, {\"sha\": \"$head\"}]}"
fix "repos/example/repo/git/commits/$head" "{\"tree\": {\"sha\": \"$tree\"}, \"parents\": [{\"sha\": \"x\"}]}"
: > "$scratch/out"
(cd "$scratch/repo" && GITHUB_OUTPUT="$scratch/out" "$here/ci-shortcuts.sh" merge_group > /dev/null)
want=$'reused=["gate-tests","lint"]\nreused_from=machine-record-500 machine-record-501'
[[ $(cat "$scratch/out") == "$want" ]] || { printf 'shortcuts: expected\n%s\ngot\n%s\n' "$want" "$(cat "$scratch/out")" >&2; exit 1; }
cases=$((cases + 1))
echo "$cases machine record cases passed"
