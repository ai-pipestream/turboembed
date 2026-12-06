#!/usr/bin/env bash
set -euo pipefail
probe="$(dirname "$0")/ci-runner-abandoned.sh"
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT
cat > "$scratch/gh" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
case "$*" in
  'api --paginate repos/example/repo/actions/runs/42/attempts/3/jobs --jq .jobs[]')
    exit 45 ;;
  'api --paginate repos/example/repo/actions/runs/42/attempts/2/jobs --jq .jobs[]')
    case "$SCENARIO" in
      newer) printf '%s\n' '{"name":"backends-macos","status":"completed","conclusion":"cancelled","runner_name":"hosted","runner_id":7,"steps":[]}' ;;
      duplicate) printf '%s\n' '{"name":"backends-macos"}' '{"name":"backends-macos"}' ;;
    esac ;;
  'api --paginate repos/example/repo/actions/runs/42/attempts/1/jobs --jq .jobs[]')
    printf '%s\n' '{"name":"backends-macos","status":"completed","conclusion":"cancelled","runner_name":"","runner_id":0,"steps":[]}' ;;
  *) exit 46 ;;
esac
MOCK
chmod +x "$scratch/gh"
export PATH="$scratch:$PATH" GITHUB_REPOSITORY=example/repo GITHUB_RUN_ID=42 GITHUB_RUN_ATTEMPT=2
expect() {
  local actual
  actual=$(SCENARIO="$1" "$probe" backends-macos)
  if [[ "$actual" != "abandoned=$2" ]]; then
    echo "$1: expected abandoned=$2, got $actual" >&2
    exit 1
  fi
}
expect earlier true
expect newer false
expect duplicate false
if GITHUB_RUN_ATTEMPT=3 SCENARIO=earlier "$probe" backends-macos; then
  echo "Expected probe to fail when fetching a newer attempt fails" >&2
  exit 1
fi
echo "4 runner API probe cases passed"
