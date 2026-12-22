#!/usr/bin/env bash
# Scrapes a running turbo-kserve's metrics listener and requires exactly one
# `turbo_kserve_build_info` sample, naming the given 40-character source
# commit (docs/metrics.md). The release workflow runs it on each archive's
# and image's server, and the zoo image's smoke test on that image.
#
#   check-kserve-build-info.sh <metrics URL> <commit>
set -euo pipefail

url=$1
expected=$2
if [[ ! "$expected" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Expected a 40-character checkout SHA" >&2
    exit 1
fi

curl --noproxy '*' --fail --silent --show-error --max-time 10 "$url" |
    awk -v sha="$expected" '
        /^turbo_kserve_build_info[{ ]/ {
            count++
            if ($0 ~ ("^turbo_kserve_build_info[{]version=\"[^\"]+\",commit=\"" sha "\"[}] 1$")) {
                matches++
                sample = $0
            } else
                print "Unexpected build info: " $0 > "/dev/stderr"
        }
        END {
            if (count != 1 || matches != 1) {
                print "Expected exactly one build-info sample for " sha > "/dev/stderr"
                exit 1
            }
            print "build info: " sample
        }
    '
