#!/usr/bin/env bash
set -euo pipefail
sdk=$(mktemp -d)
trap 'rm -rf "$sdk"' EXIT
git init -q "$sdk"
git -C "$sdk" remote add origin https://github.com/hailo-ai/hailort.git
git -C "$sdk" sparse-checkout set --no-cone /hailort/libhailort/include/
# HailoRT 4.23.0, 5.1.1 and 5.5.0. No vendor binaries or device are needed.
for sha in 08f088d3b443c7846af067269ce998c6d5d91449 1adb3306b57f0bc44166a5ecb1b87c4c116ae0e7 e7727f7482477e448f4c93b33dc62f9e5a30c3e7; do
    git -C "$sdk" fetch --depth 1 --filter=blob:none origin "$sha"
    git -C "$sdk" checkout -q --detach "$sha"
    export TURBO_HAILORT_ROOT="$sdk/hailort/libhailort"
    c++ -std=c++17 -Iinclude -isystem "$TURBO_HAILORT_ROOT/include" -fsyntax-only core/hailo/backend.cpp core/hailo/devices.cpp bundle/hailo/capture/infer.cpp
    cargo test --locked -p turbo --test hailo_frame_ownership -- --include-ignored --color never | tee "$sdk/result"
    grep -Fxq 'test session_release_and_reopen_follow_job_completion ... ok' "$sdk/result"
done
