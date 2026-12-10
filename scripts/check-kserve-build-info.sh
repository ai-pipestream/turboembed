#!/usr/bin/env bash
set -euo pipefail

url=$1
expected=$2
if [[ ! "$expected" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Expected a 40-character checkout SHA" >&2
    exit 1
fi

curl --fail --silent --show-error --max-time 10 "$url" |
    awk -v sha="$expected" '
        /^turbo_kserve_build_info[{ ]/ {
            count++
            if ($0 ~ ("^turbo_kserve_build_info[{]version=\"[^\"]+\",commit=\"" sha "\"[}] 1$"))
                matches++
            else
                print "Unexpected build info: " $0 > "/dev/stderr"
        }
        END {
            if (count != 1 || matches != 1) {
                print "Expected exactly one build-info sample for " sha > "/dev/stderr"
                exit 1
            }
        }
    '
