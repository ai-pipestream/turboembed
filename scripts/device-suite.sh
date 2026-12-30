#!/usr/bin/env bash
# Probe only, never merged: who closes descriptors twice on the B70.
set -uo pipefail
if [ "$1" != levelzero ]; then echo "outcome=passed" >> "$GITHUB_OUTPUT"; exit 0; fi
set +u; . /opt/intel/oneapi/setvars.sh >/dev/null; set -u
dpkg -l | grep -E "libze|intel-opencl|oneapi-compiler-dpcpp-cpp |dnnl" | awk '{print $2, $3}'
gcc -shared -fPIC -O1 -g probe/shim.c -o /tmp/shim.so -ldl || exit 1
icpx -fsycl -O1 -std=c++17 probe/sycl.cpp -o /tmp/sycl -ldl || exit 1
for m in plain guard; do echo "== $m, with the shim"; LD_PRELOAD=/tmp/shim.so /tmp/sycl $m 2>&1 | c++filt | head -150; done
for m in plain guard; do echo "== $m, with victims"; for i in $(seq 20); do /tmp/sycl $m victims; done | sort | uniq -c; done
echo "== the failing test"
export TURBO_TEST_REQUIRE_LEVELZERO=1 TURBO_TEST_DEVICE=levelzero
cargo test --locked -p turbo-kserve --features levelzero-onednn --test gliner_core_bundle --no-run 2>&1 | tail -2
t=$(ls -t target/debug/build/turbo-kserve/*/out/gliner_core_bundle-* | grep -v '\.d$' | head -1); [ -x "$t" ] || t=$(ls -t target/debug/deps/gliner_core_bundle-* | grep -v '\.d$' | head -1)
(cd server && LD_PRELOAD=/tmp/shim.so "$OLDPWD/$t" 2>&1 | c++filt | grep -vE "runtime: info|: model " | head -120)
echo "== 100 runs"; f=0; for i in $(seq 100); do (cd server && "$OLDPWD/$t" >/tmp/o 2>&1) || { f=$((f+1)); grep -E "panicked|kind|IO Safety" /tmp/o | head -3; }; done; echo "$f of 100 failed"
echo "outcome=passed" >> "$GITHUB_OUTPUT"
