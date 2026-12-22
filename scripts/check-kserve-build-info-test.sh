#!/usr/bin/env bash
# Runs scripts/check-kserve-build-info.sh on exposition texts read through
# file:// URLs: it passes only on one build-info sample naming the commit.
set -euo pipefail
check="$(cd "$(dirname "$0")" && pwd)/check-kserve-build-info.sh"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/build-info-test.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
sha=0123456789abcdef0123456789abcdef01234567
other=fedcba9876543210fedcba9876543210fedcba98
cases=0
expect() {
    local want=$1 commit=$2 body=$3 got=fail
    printf '%b' "$body" > "$scratch/metrics"
    if bash "$check" "file://$scratch/metrics" "$commit" > "$scratch/out" 2>&1; then got=pass; fi
    if [[ "$got" != "$want" ]]; then
        echo "Expected $want, got $got for commit $commit on:" >&2
        cat "$scratch/metrics" "$scratch/out" >&2
        exit 1
    fi
    cases=$((cases + 1))
}
head='# HELP turbo_kserve_build_info The server build.\n# TYPE turbo_kserve_build_info gauge\n'
line() { printf 'turbo_kserve_build_info{version="0.1.0",commit="%s"} 1\\n' "$1"; }
expect pass "$sha" "$head$(line "$sha")process_start_time_seconds 1.0\n"
expect fail "$sha" "$head$(line unknown)"
expect fail "$sha" "$head$(line "$other")"
expect fail "$sha" "$head$(line "${sha::39}")"
expect fail "$sha" "$head$(line "$sha")$(line "$sha")"
expect fail "$sha" "$head$(line "$sha")$(line unknown)"
expect fail "$sha" "${head}turbo_kserve_build_info{version=\"\",commit=\"$sha\"} 1\n"
expect fail "$sha" "${head}turbo_kserve_build_info{version=\"0.1.0\",commit=\"$sha\"} 0\n"
expect fail "$sha" "${head}turbo_kserve_build_info{commit=\"$sha\",version=\"0.1.0\"} 1\n"
expect fail "$sha" "process_start_time_seconds 1.0\n"
expect fail "${sha::12}" "$head$(line "${sha::12}")"
expect fail "$(tr a-f A-F <<< "$sha")" "$head$(line "$(tr a-f A-F <<< "$sha")")"
# A scrape that fails is a failure, not an empty pass.
if bash "$check" "file://$scratch/missing" "$sha" > /dev/null 2>&1; then
    echo "a missing metrics page passed" >&2
    exit 1
fi
cases=$((cases + 1))
# The passing sample is printed, so a release log shows what was scraped.
printf '%b' "$head$(line "$sha")" > "$scratch/metrics"
out=$(bash "$check" "file://$scratch/metrics" "$sha")
if [[ "$out" != "build info: turbo_kserve_build_info{version=\"0.1.0\",commit=\"$sha\"} 1" ]]; then
    echo "unexpected output: $out" >&2
    exit 1
fi
cases=$((cases + 1))
echo "$cases build-info check cases passed"
