#!/usr/bin/env bash
# Probe only, never merged: who closes descriptors twice on the B70.
set -uo pipefail
if [ "$1" != levelzero ]; then echo "outcome=passed" >> "$GITHUB_OUTPUT"; exit 0; fi
set +u; . /opt/intel/oneapi/setvars.sh >/dev/null; set -u
dpkg -l | grep -E "libze|intel-opencl|oneapi-compiler-dpcpp-cpp |dnnl" | awk '{print $2, $3}'
gcc -shared -fPIC -O1 -g probe/shim.c -o /tmp/shim.so -ldl || exit 1
icpx -fsycl -O1 -std=c++17 probe/sycl.cpp -o /tmp/sycl -ldl || echo "probe did not build"
for m in plain guard; do echo "== $m, with the shim"; LD_PRELOAD=/tmp/shim.so /tmp/sycl $m 2>&1 | c++filt | head -150; done
for m in plain guard; do echo "== $m, with victims"; for i in $(seq 20); do /tmp/sycl $m victims; done | sort | uniq -c; done
export TURBO_TEST_REQUIRE_LEVELZERO=1 TURBO_TEST_DEVICE=levelzero
c=core/src/levelzero/gpu/context.rs; cp $c /tmp/fixed.rs
exe() { ls -t target/debug/build/$1/*/out/$2-* target/debug/deps/$2-* 2>/dev/null | grep -v '\.d$' | head -1; }
both() {
  echo "== $1: the core test"
  cargo test --locked -p turbo --features levelzero-onednn --test levelzero_files --no-run 2>&1 | tail -2
  t=$PWD/$(exe turbo levelzero_files)
  (cd core && LD_PRELOAD=/tmp/shim.so "$t" --nocapture 2>&1 | c++filt | head -60)
  f=0; for i in $(seq 10); do (cd core && "$t" >/tmp/o 2>&1) || { f=$((f+1)); [ $f = 1 ] && grep -A3 panicked /tmp/o; }; done; echo "$1: $f of 10 failed"
  echo "== $1: the nightly's failing test"
  cargo test --locked -p turbo-kserve --features levelzero-onednn --test gliner_core_bundle --no-run 2>&1 | tail -2
  t=$PWD/$(exe turbo-kserve gliner_core_bundle)
  (cd server && LD_PRELOAD=/tmp/shim.so "$t" 2>&1 | c++filt | grep -E "STRAY|^ *#|\(\+?0x|test " | head -40)
  f=0; for i in $(seq 60); do (cd server && "$t" >/tmp/o 2>&1) || { f=$((f+1)); grep -E "panicked|kind|IO Safety" /tmp/o | head -3; }; done; echo "$1: $f of 60 failed"
}
both fixed
sed -i 's/if let Err(e) = crate::levelzero::sysman::start() {/if let Err(e) = Ok::<(), String>(()) {/' $c; ! cmp -s $c /tmp/fixed.rs || exit 1
both unfixed
echo "outcome=passed" >> "$GITHUB_OUTPUT"
