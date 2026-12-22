#!/usr/bin/env bash
# Serves a bundle on the cpu from a release archive's turbo-kserve, waits
# for the bundle to answer SERVING, and checks that the server's build info
# names the source commit (scripts/check-kserve-build-info.sh). The release
# workflow runs it on each Linux and macOS archive it extracts.
#
#   check-release-server.sh <turbo-kserve> <bundle directory> <commit>
set -euo pipefail

server=$1
bundle=$2
commit=$3
service=$(basename "$bundle")
check="$(cd "$(dirname "$0")" && pwd)/check-kserve-build-info.sh"
work=$(mktemp -d "${TMPDIR:-/tmp}/turbo-release-server.XXXXXX")
log="$work/server.log"
"$server" --listen 127.0.0.1:0 --metrics-listen 127.0.0.1:0 \
    --model "bundle=$bundle,device=cpu,sessions=1" > "$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -rf "$work"' EXIT
for _ in {1..60}; do
    kill -0 "$pid" 2>/dev/null || break
    # Both listeners print the loopback port the system gave them.
    addr=$(sed -nE 's/^turbo-kserve: listening on (127[.]0[.]0[.]1:[1-9][0-9]*)$/\1/p' "$log")
    metrics=$(sed -nE 's/^turbo-kserve: metrics on (127[.]0[.]0[.]1:[1-9][0-9]*)$/\1/p' "$log")
    if [ -n "$addr" ] && [ -n "$metrics" ] && "$server" health --addr "$addr" --service "$service"; then
        kill -0 "$pid" 2>/dev/null || break
        if bash "$check" "http://$metrics/metrics" "$commit"; then
            exit 0
        fi
        break
    fi
    sleep 1
done
cat "$log" >&2
exit 1
