#!/usr/bin/env bash
# Runs the demo page in a real browser against the real server
# (docs/demo.md, Tests): builds turbo-kserve and turbo-kserve-demo, starts
# the server on the CPU with test bundles and the exchange rates of
# manual/values/currencies.md, and the demo in front of it, and runs every
# test file in demo/web/e2e with Playwright. Nothing is stubbed.
#
#   scripts/e2e-web.sh [SCREENSHOT_DIR]
#
# With a directory, a full-page PNG of every tab at each width is written
# there (TURBO_E2E_SCALE sets the device scale factor, default 1).
#
# TURBO_E2E_DEVICE is the server's device index of the CPU (default 0).
# TURBO_E2E_WORKBENCH=1 runs the same tests with the page served by the
# server itself (--workbench-listen; docs/demo.md, In the server) in
# place of a demo in front of it. A test that needs the page to outlive
# its server, or a second page on one server, still starts a demo.
# TURBO_E2E_LESSON_BUNDLES names a folder of the real bundles the
# manual's lessons are written about, each under its model's name
# (potion-base-8M, made as manual/start/first-call.md says, and
# potion-multilingual-128M, made as manual/vectors/centroids.md says).
# Include snowflake-arctic-embed-m-v1.5 with its query prompt and 256
# declared as in manual/vectors/prompts-pooling-widths.md.
# Include all-minilm-l6-v2 as in manual/chunking/single-pass-vectors.md.
# With it the lessons are also run on those models and held to what they
# say; without it that check is skipped.
# TURBO_E2E_SHARD=2/3 runs the second of three parts of the test files, so
# that CI can share them out over machines. Every file is in one part.
# Unset, all of them run.
# TURBO_MANUAL_MODELS_SERVER is the gRPC address of a running server that
# has the models of manual/start/loading-models.md. Somebody has to agree
# to the licences of some of them, which no test does, so the lessons
# that use those are held to what they say on that server, and skipped
# without.
# TURBO_MANUAL_GPU_SERVER is the gRPC address of a running server on a
# machine with a GPU, started with the command for one in
# manual/devices/precision-and-devices.md. That lesson's half about a GPU
# is held to what it says there, and skipped without.
# Needs Node, npm and a headless Chromium that the pinned Playwright can
# launch: after `npm ci --prefix demo/web`,
# `demo/web/node_modules/.bin/playwright install chromium-headless-shell`
# fetches one. The `pages` matrix of .github/workflows/ci.yml runs this.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SHOTS="${1:-}"
if [[ -n "$SHOTS" ]]; then
  mkdir -p "$SHOTS"
  SHOTS="$(cd "$SHOTS" && pwd)"
fi
DEVICE="${TURBO_E2E_DEVICE:-0}"
WORKBENCH="${TURBO_E2E_WORKBENCH:-}"
if [[ -n "$WORKBENCH" && "$WORKBENCH" != 1 ]]; then
  echo "error: TURBO_E2E_WORKBENCH is 1 or unset, not '$WORKBENCH'" >&2
  exit 1
fi
SHARD=()
if [[ -n "${TURBO_E2E_SHARD:-}" ]]; then
  if [[ ! "$TURBO_E2E_SHARD" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] || ((BASH_REMATCH[1] > BASH_REMATCH[2])); then
    echo "error: TURBO_E2E_SHARD is PART/PARTS such as 2/3 or unset, not '$TURBO_E2E_SHARD'" >&2
    exit 1
  fi
  SHARD=(--test-shard="$TURBO_E2E_SHARD")
fi

cargo build --locked -p turbo-kserve -p turbo-kserve-demo
# The run blocks as programs: the Learn test runs the command a lesson
# page prints (demo/web/e2e/learn.test.ts).
cargo build --locked -p turbo-manual-examples --examples
# The binaries just built: Cargo's own target directory, which
# CARGO_TARGET_DIR or a Cargo config may put somewhere other than target/.
TARGET="$(cargo metadata --locked --no-deps --format-version 1 | node -e '
  let text = "";
  process.stdin.on("data", (d) => (text += d));
  process.stdin.on("end", () => console.log(JSON.parse(text).target_directory));')"
DEBUG="$TARGET/debug"
for exe in turbo-kserve turbo-kserve-demo; do
  if [[ ! -x "$DEBUG/$exe" ]]; then
    echo "error: $DEBUG/$exe is not there after the build" >&2
    exit 1
  fi
done
npm ci --prefix demo/web --ignore-scripts --no-audit --no-fund >/dev/null
BIN="$ROOT/demo/web/node_modules/.bin"

WORK="$(mktemp -d)"
cargo run --locked -p turbo-kserve --example inspect_layer_fixture -- "$WORK/layer-instances.graph" "$WORK/entity-relations.graph" "$WORK/entity-loops.graph"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  rm -rf "$WORK"
}
trap cleanup EXIT

# Four ports nothing listens on.
read -r SERVER_PORT DEMO_PORT INSTALL_SERVER_PORT INSTALL_DEMO_PORT < <(node -e '
  const net = require("node:net");
  const servers = [0, 1, 2, 3].map(() => net.createServer());
  let open = 0;
  for (const s of servers) s.listen(0, "127.0.0.1", () => {
    if (++open < servers.length) return;
    console.log(servers.map((x) => x.address().port).join(" "));
    for (const x of servers) x.close();
  });')

mkdir "$WORK/vocabulary" "$WORK/catalog" "$WORK/training"
BERT="bundle=testdata/tiny-bert-bundle,device=$DEVICE,sessions=1"
# The page of each server below: a demo in front of it, or with
# TURBO_E2E_WORKBENCH the server's own workbench with the same settings.
PAGE=()
INSTALL_PAGE=()
INSTALL_ALLOW=(/turbo.training.v1.TurboCatalogService/RecordLicenceAcceptance
  /turbo.training.v1.TurboCatalogService/InstallModel /turbo.result.v1.AnalysisService/LoadBundle)
if [[ -n "$WORKBENCH" ]]; then
  PAGE=(--workbench-listen "127.0.0.1:$DEMO_PORT")
  INSTALL_PAGE=(--workbench-listen "127.0.0.1:$INSTALL_DEMO_PORT" --workbench-user e2e)
  for method in "${INSTALL_ALLOW[@]}"; do INSTALL_PAGE+=(--workbench-allow "$method"); done
fi
"$DEBUG/turbo-kserve" --listen "127.0.0.1:$SERVER_PORT" \
  --vocabulary-dir "$WORK/vocabulary" --catalog-dir "$WORK/catalog" --training-dir "$WORK/training" \
  --exchange-rates examples/manual/ecb-rates.csv --model "$BERT" \
  --model "name=tiny-bert-fastest,$BERT,precision=PRECISION_FASTEST" \
  --model "name=tiny-bert-exact,$BERT,precision=PRECISION_EXACT" \
  --model "bundle=testdata/tiny-modernbert-bundle,device=$DEVICE,sessions=1" ${PAGE[@]+"${PAGE[@]}"} >"$WORK/server.log" 2>&1 &
PIDS+=($!)
if [[ -z "$WORKBENCH" ]]; then
  "$DEBUG/turbo-kserve-demo" --listen "127.0.0.1:$DEMO_PORT" \
    --server "http://127.0.0.1:$SERVER_PORT" >"$WORK/demo.log" 2>&1 &
  PIDS+=($!)
else
  : >"$WORK/demo.log"
fi

# The install flow (demo/web/e2e/install.test.ts) has a server and a
# demo of its own: a catalog of one share-alike bundle, the tiny test
# bundle with its licence set to CC-BY-SA-4.0, whose files are in a
# file:// store, and a demo that acts for the user e2e and forwards the
# writes the flow makes.
mkdir -p "$WORK/install/catalog" "$WORK/install/store"
cp -r testdata/tiny-bert-bundle "$WORK/install/bundle"
sed -i.orig 's/"license": "Apache-2.0"/"license": "CC-BY-SA-4.0"/' "$WORK/install/bundle/manifest.json"
rm "$WORK/install/bundle/manifest.json.orig"
node -e '
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const [dir, store, out] = process.argv.slice(1);
  const files = [];
  (function walk(d) {
    for (const n of fs.readdirSync(d).sort()) {
      const p = path.join(d, n);
      if (fs.statSync(p).isDirectory()) walk(p);
      else files.push(path.relative(dir, p).split(path.sep).join("/"));
    }
  })(dir);
  fs.mkdirSync(path.join(store, "blobs", "sha256"), { recursive: true });
  const entries = files.map((f) => {
    const b = fs.readFileSync(path.join(dir, f));
    const sha256 = crypto.createHash("sha256").update(b).digest("hex");
    fs.writeFileSync(path.join(store, "blobs", "sha256", sha256), b);
    const sha512 = crypto.createHash("sha512").update(b).digest("hex");
    return { path: f, url: `https://example.org/tiny-bert-sa/${f}`, size: b.length, sha256, sha512 };
  });
  fs.writeFileSync(out, JSON.stringify({ zoo_version: 1, artifacts: [{
    id: "tiny-bert-sa", kind: "KIND_MODEL", language: "en", format: "FORMAT_SAFETENSORS", version: "1",
    license: "CC-BY-SA-4.0", license_terms: "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
    trained_on: [], class: "CLASS_SHARE_ALIKE", attribution: "The tiny test bundle under share-alike terms.",
    files: entries }] }));
' "$WORK/install/bundle" "$WORK/install/store" "$WORK/install/index.json"
"$DEBUG/turbo-kserve" --listen "127.0.0.1:$INSTALL_SERVER_PORT" --admin \
  --catalog-dir "$WORK/install/catalog" --catalog-index "$WORK/install/index.json" \
  --catalog-store "file://$WORK/install/store" --model "$BERT" ${INSTALL_PAGE[@]+"${INSTALL_PAGE[@]}"} >"$WORK/install-server.log" 2>&1 &
PIDS+=($!)
if [[ -z "$WORKBENCH" ]]; then
  INSTALL_DEMO=(--user e2e)
  for method in "${INSTALL_ALLOW[@]}"; do INSTALL_DEMO+=(--allow "$method"); done
  "$DEBUG/turbo-kserve-demo" --listen "127.0.0.1:$INSTALL_DEMO_PORT" --server "http://127.0.0.1:$INSTALL_SERVER_PORT" \
    "${INSTALL_DEMO[@]}" >"$WORK/install-demo.log" 2>&1 &
  PIDS+=($!)
else
  : >"$WORK/install-demo.log"
fi
# Where each page says it is open: its demo, or the server that serves it.
PAGE_LOG="$WORK/demo.log"
INSTALL_PAGE_LOG="$WORK/install-demo.log"
if [[ -n "$WORKBENCH" ]]; then
  PAGE_LOG="$WORK/server.log"
  INSTALL_PAGE_LOG="$WORK/install-server.log"
fi

for _ in $(seq 120); do
  if grep -qx "turbo-kserve: ready" "$WORK/server.log" && grep -q "open http" "$PAGE_LOG" \
    && grep -qx "turbo-kserve: ready" "$WORK/install-server.log" && grep -q "open http" "$INSTALL_PAGE_LOG"; then break; fi
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      cat "$WORK/server.log" "$WORK/demo.log" "$WORK/install-server.log" "$WORK/install-demo.log" >&2
      echo "error: the server or the demo stopped before it was ready" >&2
      exit 1
    fi
  done
  sleep 0.5
done
for log in server install-server; do
  if ! grep -qx "turbo-kserve: ready" "$WORK/$log.log"; then
    cat "$WORK/$log.log" >&2
    echo "error: the $log was not ready in 60 s" >&2
    exit 1
  fi
done

# The tests are bundled beside node_modules so Node finds Playwright there.
OUT="$ROOT/demo/web/node_modules/.e2e"
rm -rf "$OUT"
"$BIN/esbuild" demo/web/e2e/*.test.ts --bundle --platform=node --format=esm \
  --packages=external --outdir="$OUT" --out-extension:.js=.mjs --log-level=warning
# One file at a time: each model is served with one session, which
# refuses a second call while one runs, so files run side by side would
# fail each other's calls.
# TURBO_E2E_BIN lets a test start a server and demo of its own
# (demo/web/e2e/stack.ts), to stop the server under an open page or to
# forward writes the shared demo refuses.
TURBO_E2E_BIN="$DEBUG" TURBO_E2E_DEVICE="$DEVICE" TURBO_E2E_WORKBENCH="$WORKBENCH" \
  TURBO_E2E_INSTALL_URL="http://127.0.0.1:$INSTALL_DEMO_PORT" TURBO_E2E_INSTALL_INDEX="$WORK/install/index.json" \
  TURBO_E2E_LAYER_GRAPH="$WORK/layer-instances.graph" TURBO_E2E_RELATION_GRAPH="$WORK/entity-relations.graph" \
  TURBO_E2E_LOOP_GRAPH="$WORK/entity-loops.graph" \
  TURBO_E2E_URL="http://127.0.0.1:$DEMO_PORT" TURBO_E2E_SHOTS="$SHOTS" node --test --test-concurrency=1 ${SHARD[@]+"${SHARD[@]}"} "$OUT"/*.test.mjs
