#!/usr/bin/env bash
# Packages the versioned turbo.*.v1 proto archive, generated Java Maven
# artifact, generated Python wheel and the Python client library wheel over
# it with SHA-256 sums, checks both wheels as PyPI checks an upload, and
# optionally runs minimal Java and Python clients compiled only against the
# packaged stubs against a live turbo-kserve endpoint (issues #1297, #2443).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-v0.1.0}"
OUT_DIR="${2:-$ROOT/target/proto-stubs-dist}"
SMOKE_ADDR="${3:-}"

CLEAN_TAG="$TAG"
if [[ ! "$CLEAN_TAG" =~ ^v?[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "error: unsupported release tag '${TAG}'; expected vX.Y.Z or vX.Y.Z-<prerelease>" >&2
  exit 1
fi
VERSION="${CLEAN_TAG#v}"
CLEAN_TAG="v${VERSION}"

# The Java pins live in the clients' Gradle version catalog (protoc and
# protobuf-java share `protobuf`; protoc-gen-grpc-java and grpc-java share
# `grpc`); the Python generator pins are here. The wheel's Requires-Dist
# floors are read back from the generated code (build_wheel.py).
CATALOG="$ROOT/clients/gradle/libs.versions.toml"
catalog_version() {
  sed -n "/^\[versions\]/,/^\[/s|^$1 = \"\(.*\)\"\$|\1|p" "$CATALOG"
}
GRPC_JAVA_VERSION="$(catalog_version grpc)"
PROTOC_VERSION="$(catalog_version protobuf)"
if [[ -z "$GRPC_JAVA_VERSION" || -z "$PROTOC_VERSION" ]]; then
  echo "error: $CATALOG pins no grpc or protobuf version" >&2
  exit 1
fi
GRPCIO_PYTHON_VERSION="1.85.0"
PROTOBUF_PYTHON_VERSION="7.36.2"
# The metadata validator the wheels are checked with before upload, at the
# release PyPI itself pins (clients/python/check_wheel.py).
PACKAGING_PYTHON_VERSION="26.4"
# The build interpreter, and the oldest one the wheel declares, which the
# smoke test runs on. uv fetches either if the machine lacks it.
BUILD_PYTHON_VERSION="3.13"
SMOKE_PYTHON_VERSION="3.10"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# 1. Proto archive: turboembed-proto-<tag>.tar.gz + .sha256
PROTO_ARCHIVE_DIR="turboembed-proto-${CLEAN_TAG}"
mkdir -p "$WORK_DIR/$PROTO_ARCHIVE_DIR/proto" "$WORK_DIR/$PROTO_ARCHIVE_DIR/licenses"
cp "$ROOT"/server/proto/*.proto "$ROOT/server/proto/buf.yaml" "$WORK_DIR/$PROTO_ARCHIVE_DIR/proto/"
cp "$ROOT/LICENSE" "$WORK_DIR/$PROTO_ARCHIVE_DIR/licenses/LICENSE"
cp "$ROOT/NOTICE" "$WORK_DIR/$PROTO_ARCHIVE_DIR/licenses/NOTICE"
tar -C "$WORK_DIR" -czf "$OUT_DIR/${PROTO_ARCHIVE_DIR}.tar.gz" "$PROTO_ARCHIVE_DIR"
(cd "$OUT_DIR" && sha256sum "${PROTO_ARCHIVE_DIR}.tar.gz" > "${PROTO_ARCHIVE_DIR}.tar.gz.sha256")

# 2. Java Maven stub artifact: turboembed-grpc-<version>.jar, -sources.jar, .pom + .sha256
# The clients' Gradle build (clients/java, project :turboembed-grpc) stages
# them in clients/java/build/proto-stubs, with the classpath the smoke
# programs run on beside the jar. TURBO_GRADLE_CENTRAL_MIRROR=1 resolves
# through clients/gradle/central-mirror.init.gradle, as every CI Gradle
# step does.
GRADLE_ARGS=(--console=plain "-PpublishVersion=${VERSION}")
if [[ "${TURBO_GRADLE_CENTRAL_MIRROR:-}" == 1 ]]; then
  GRADLE_ARGS+=(-I gradle/central-mirror.init.gradle)
fi
(cd "$ROOT/clients" && ./gradlew "${GRADLE_ARGS[@]}" :turboembed-grpc:stageStubs)
STAGED_DIR="$ROOT/clients/java/build/proto-stubs"
cp "$STAGED_DIR/smoke.classpath" "$WORK_DIR/java-runtime.cp"

JAR_NAME="turboembed-grpc-${VERSION}.jar"
SOURCES_JAR_NAME="turboembed-grpc-${VERSION}-sources.jar"
POM_NAME="turboembed-grpc-${VERSION}.pom"
cp "$STAGED_DIR/$JAR_NAME" "$STAGED_DIR/$SOURCES_JAR_NAME" "$STAGED_DIR/$POM_NAME" "$OUT_DIR/"
(
  cd "$OUT_DIR"
  sha256sum "$JAR_NAME" > "${JAR_NAME}.sha256"
  sha256sum "$SOURCES_JAR_NAME" > "${SOURCES_JAR_NAME}.sha256"
  sha256sum "$POM_NAME" > "${POM_NAME}.sha256"
)

# 3. Python wheel stub artifact: turboembed_proto-<version>-py3-none-any.whl + .sha256
VENV_DIR="$WORK_DIR/py-venv"
uv venv --quiet --python "$BUILD_PYTHON_VERSION" "$VENV_DIR"
uv pip install --quiet --python "$VENV_DIR/bin/python" \
  "grpcio==${GRPCIO_PYTHON_VERSION}" \
  "grpcio-tools==${GRPCIO_PYTHON_VERSION}" \
  "protobuf==${PROTOBUF_PYTHON_VERSION}" \
  "packaging==${PACKAGING_PYTHON_VERSION}"

WHEEL_PATH="$("$VENV_DIR/bin/python" "$ROOT/clients/python/build_wheel.py" \
  --proto-dir "$ROOT/server/proto" \
  --out-dir "$OUT_DIR" \
  --version "$VERSION")"
WHEEL_NAME="$(basename "$WHEEL_PATH")"
(cd "$OUT_DIR" && sha256sum "$WHEEL_NAME" > "${WHEEL_NAME}.sha256")

# 3b. The client library over those stubs: turboembed-<version>-py3-none-any.whl
# (clients/python/turboembed), requiring the stub wheel of the same version.
CLIENT_WHEEL_PATH="$("$VENV_DIR/bin/python" "$ROOT/clients/python/build_wheel.py" \
  --proto-dir "$ROOT/server/proto" \
  --out-dir "$OUT_DIR" \
  --version "$VERSION" \
  --client)"
CLIENT_WHEEL_NAME="$(basename "$CLIENT_WHEEL_PATH")"
(cd "$OUT_DIR" && sha256sum "$CLIENT_WHEEL_NAME" > "${CLIENT_WHEEL_NAME}.sha256")

# 3c. Both wheels pass the checks PyPI makes on upload, which the release
# makes after it publishes them on GitHub; and the check refuses a copy of
# each wheel with each fault PyPI refuses.
"$VENV_DIR/bin/python" "$ROOT/clients/python/check_wheel.py" "$OUT_DIR/$WHEEL_NAME" "$OUT_DIR/$CLIENT_WHEEL_NAME"
"$VENV_DIR/bin/python" "$ROOT/clients/python/check_wheel_test.py" "$OUT_DIR/$WHEEL_NAME" "$OUT_DIR/$CLIENT_WHEEL_NAME"

# 4. Write release BUILD metadata
{
  echo "turboembed proto and client stubs ${CLEAN_TAG}, commit ${GITHUB_SHA:-local}"
  echo "proto archive: ${PROTO_ARCHIVE_DIR}.tar.gz"
  echo "java maven artifact: ai.pipestream:turboembed-grpc:${VERSION} (protoc ${PROTOC_VERSION}, grpc-java ${GRPC_JAVA_VERSION})"
  echo "python wheel: ${WHEEL_NAME} (grpcio-tools ${GRPCIO_PYTHON_VERSION}, protobuf ${PROTOBUF_PYTHON_VERSION}; requires $(unzip -p "$OUT_DIR/$WHEEL_NAME" '*.dist-info/METADATA' | sed -n 's/^Requires-Dist: //p' | paste -sd ' '))"
  echo "python client library: ${CLIENT_WHEEL_NAME} (requires $(unzip -p "$OUT_DIR/$CLIENT_WHEEL_NAME" '*.dist-info/METADATA' | sed -n 's/^Requires-Dist: //p' | paste -sd ' '))"
} > "$OUT_DIR/proto-stubs.BUILD"

# 5. Optional checks: the Java artifact against its package contract, and
# end-to-end smoke clients against a running turbo-kserve instance
if [[ -n "$SMOKE_ADDR" ]]; then
  # File names and sums, the consumer POM, Java 17 classes and a stub for
  # every service (server/tests/proto_stubs_package.rs).
  TURBO_TEST_PROTO_STUBS_DIST="$OUT_DIR" \
    cargo test --locked --manifest-path "$ROOT/Cargo.toml" -p turbo-kserve --test proto_stubs_package
  DOCLING_DATA="$ROOT/examples/docling/data"
  # 5a. Compile and run the minimal Java client ONLY against the packaged stub JAR
  JAVA_SMOKE_CLASSES="$WORK_DIR/java-smoke-classes"
  mkdir -p "$JAVA_SMOKE_CLASSES"
  RUNTIME_CP="$(cat "$WORK_DIR/java-runtime.cp")"
  # The sources are UTF-8 (DocumentSmoke's text is not ASCII). Java 17's
  # javac reads the locale's encoding unless told, and the Gradle build
  # sets UTF-8 for its own compiles.
  javac --release 17 -encoding UTF-8 \
    -cp "$OUT_DIR/$JAR_NAME:$RUNTIME_CP" \
    -d "$JAVA_SMOKE_CLASSES" \
    "$ROOT/clients/java/src/test/java/ai/pipestream/turboembed/EmbeddingSmoke.java" \
    "$ROOT/clients/java/src/test/java/ai/pipestream/turboembed/ClientSmoke.java" \
    "$ROOT/clients/java/src/test/java/ai/pipestream/turboembed/DocumentSmoke.java" \
    "$ROOT/examples/docling/clients/java/DoclingClient.java"
  java -cp "$JAVA_SMOKE_CLASSES:$OUT_DIR/$JAR_NAME:$RUNTIME_CP" \
    ai.pipestream.turboembed.ClientSmoke "$SMOKE_ADDR"
  java -cp "$JAVA_SMOKE_CLASSES:$OUT_DIR/$JAR_NAME:$RUNTIME_CP" \
    ai.pipestream.turboembed.EmbeddingSmoke "$SMOKE_ADDR" tiny-bert-bundle "A red kite flew over the hill."
  # One document's typed annotations through InspectDocumentGraph, every
  # span checked in UTF-16 units against the Java string.
  java -cp "$JAVA_SMOKE_CLASSES:$OUT_DIR/$JAR_NAME:$RUNTIME_CP" \
    ai.pipestream.turboembed.DocumentSmoke "$SMOKE_ADDR"
  # Run the same conformance client with a verified certificate and a live audit service.
  TURBO_JAVA_CONFORMANCE_CP="$JAVA_SMOKE_CLASSES:$OUT_DIR/$JAR_NAME:$RUNTIME_CP" \
    cargo test --locked --manifest-path "$ROOT/Cargo.toml" -p turbo-kserve \
      --test suite java_result_conformance:: -- --ignored

  # The docling example's Java client, held to the summary the Rust and
  # Python clients print (examples/docling, docs/integration.md).
  java -cp "$JAVA_SMOKE_CLASSES:$OUT_DIR/$JAR_NAME:$RUNTIME_CP" \
    ai.pipestream.turboembed.examples.DoclingClient "$SMOKE_ADDR" \
    "$DOCLING_DATA/report.seed.graph" "$DOCLING_DATA/report.server.expected.txt"

  # 5b. Install the packaged wheels into a fresh venv on the oldest Python
  # they declare, their dependencies resolved to the lowest versions their
  # Requires-Dist allows, and run the Python clients outside the repo. A
  # floor below what the generated code checks at import fails here, and
  # so does a client wheel that does not pin the stub wheel beside it.
  SMOKE_VENV_DIR="$WORK_DIR/py-smoke-venv"
  uv venv --quiet --python "$SMOKE_PYTHON_VERSION" "$SMOKE_VENV_DIR"
  uv pip install --quiet --python "$SMOKE_VENV_DIR/bin/python" --resolution lowest \
    "$OUT_DIR/$WHEEL_NAME" "$OUT_DIR/$CLIENT_WHEEL_NAME"
  "$SMOKE_VENV_DIR/bin/python" -I - <<'PY'
import importlib.metadata as md
for dist in ("turboembed-proto", "turboembed"):
    for req in md.requires(dist):
        if "==" in req:
            name, floor = req.split("==", 1)
        else:
            name, spec = req.split(">=", 1)
            floor = spec.split(",", 1)[0]
        have = md.version(name)
        print(f"{dist}: {name} {have} (floor {floor})")
        if have != floor:
            raise SystemExit(f"{name} resolved to {have}, not the floor {floor} that {dist} declares")
PY
  (cd "$WORK_DIR" && "$SMOKE_VENV_DIR/bin/python" "$ROOT/clients/python/smoke_test.py" "$SMOKE_ADDR")
  (cd "$WORK_DIR" && "$SMOKE_VENV_DIR/bin/python" "$ROOT/clients/python/document_smoke.py" "$SMOKE_ADDR")
  (cd "$WORK_DIR" && "$SMOKE_VENV_DIR/bin/python" "$ROOT/clients/python/quickstart_smoke.py" "$SMOKE_ADDR" "tiny-bert-bundle")
  (cd "$WORK_DIR" && "$SMOKE_VENV_DIR/bin/python" "$ROOT/clients/python/embedding_smoke.py" "$SMOKE_ADDR" "tiny-bert-bundle" "A red kite flew over the hill.")
  (cd "$WORK_DIR" && "$SMOKE_VENV_DIR/bin/python" "$ROOT/examples/docling/clients/python/docling_client.py" \
    "$SMOKE_ADDR" "$DOCLING_DATA/report.seed.graph" "$DOCLING_DATA/report.server.expected.txt")

  # The client library from its wheel against servers the test starts
  # itself: a bearer token, priority lanes, a rerank model and mutual TLS
  # (server/tests/python_client.rs, clients/python/client_test.py).
  TURBO_PYTHON_CLIENT="$SMOKE_VENV_DIR/bin/python" \
    cargo test --locked --manifest-path "$ROOT/Cargo.toml" -p turbo-kserve \
      --test suite python_client:: -- --ignored
fi
