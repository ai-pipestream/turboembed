# Releases

A tag `v<version>` on `main` makes five binary archives, a proto archive,
generated Java and Python client stub artifacts and the Python client
library through
`.github/workflows/release.yml` and publishes them as one GitHub release,
each with its SHA-256, together with a manifest of every asset's
SHA-256, their build provenance and two installers that check both
(Checksums, provenance and installers, below). After that, the release
workflow uploads the two Python wheels to PyPI (PyPI, below).

The GitHub release contains:

- `turboembed-v<version>-linux-x86_64.tar.gz`: the cpu, cuda and npu backends.
- `turboembed-v<version>-macos-arm64.tar.gz`: the metal and cpu backends,
  for Apple silicon.
- `turboembed-v<version>-linux-aarch64.tar.gz`: the cpu backend.
- `turboembed-v<version>-windows-x86_64.zip`: the cpu, cuda and npu backends,
  built with MSVC.
- `turboembed-v<version>-android.tar.gz`: the cpu backend as
  `jniLibs/arm64-v8a/libturbo.so` and `jniLibs/x86_64/libturbo.so`, built
  with the Android NDK at API level 26, for the JNI binding
  (`clients/java-jni/README.md`, "Android").
- `turboembed-proto-v<version>.tar.gz`: the versioned `server/proto/*.proto`
  definitions and `buf.yaml`.
- `turboembed-grpc-<version>.jar`, `turboembed-grpc-<version>-sources.jar`,
  and `turboembed-grpc-<version>.pom`: the generated Java Maven stub artifact
  (`ai.pipestream:turboembed-grpc:<version>`, built with pinned `protoc 4.36.2`
  and `protoc-gen-grpc-java 1.85.1`, depending on `protobuf-java 4.36.2`,
  `grpc-protobuf` and `grpc-stub` 1.85.1 and `javax.annotation-api` 1.3.2,
  Java 17 or newer).
- `turboembed_proto-<version>-py3-none-any.whl`: the generated Python wheel
  stub package (`turboembed-proto`, built with pinned `grpcio-tools 1.85.0`
  and `protobuf 7.36.2` on uv-managed Python). It requires Python 3.10 or
  newer, `grpcio>=1.85.0` and `protobuf>=7.35.1,<8`. `build_wheel.py` reads
  those floors from the generated code (`GRPC_GENERATED_VERSION` and the
  protobuf gencode version that grpcio-tools 1.85.0 bundles), and the
  smoke test installs the wheel on Python 3.10 with its dependencies
  resolved to exactly those floors before calling the server. It is on
  PyPI as `turboembed-proto`.
- `turboembed-<version>-py3-none-any.whl`: the Python client library over
  the gRPC API (`turboembed`, `clients/python/turboembed`): embeddings,
  reranking and document analysis with tokens, TLS, priority lanes and
  deadlines. It requires `turboembed-proto==<version>` and the same
  `grpcio` and `protobuf` floors, and is tested from the installed wheel
  against real servers (`server/tests/python_client.rs`). It is on PyPI
  as `turboembed`.

The Java generator pins live in the clients' Gradle version catalog,
`clients/gradle/libs.versions.toml` (`protobuf` for `protoc` and
`protobuf-java`, `grpc` for `protoc-gen-grpc-java` and grpc-java), and the
Python pins in `scripts/package-proto-stubs.sh`. The script builds the Java
artifact with the clients' Gradle wrapper (`clients/gradlew
-PpublishVersion=<version> :turboembed-grpc:stageStubs`), which stages the
jar, the sources jar and a consumer POM (no Gradle module metadata) in
`clients/java/build/proto-stubs`; no Maven install is needed. Given a server
address, it checks that artifact against this contract
(`server/tests/proto_stubs_package.rs`) before the smoke clients run. The
in-process bindings share `clients/java-api`
(`ai.pipestream:turboembed-api:<version>`, pure Java 21+, no native or bridge
dependency). Callers add that API plus a matching-version implementation:
`ai.pipestream:turboembed-panama:<version>` from `clients/java-panama` for
Java 25+ FFM, or `ai.pipestream:turboembed-jni:<version>` from
`clients/java-jni` for Java 21+ and Android. Both use the platform's
`libturbo` from the binary archive; JNI entry points remain in that same
library, and Android uses the archive's `jniLibs`. Panama requires
`--enable-native-access=ALL-UNNAMED`, and JNI needs the same flag on
Java 24+ (JEP 472) to load without a warning.

The shared runtime chooses Panama on supported Java 25+ runtimes and JNI
on older supported runtimes or Android. `turbo.bridge=jni|panama` or the
typed `TurboRuntime.load(TurboBridge)` override selects one explicitly.
Public callers import `ai.pipestream.turboembed` and its compatibility adapter
package; concrete bridge packages expose implementation-specific access.
The clients' Gradle build (`clients/gradlew`, Gradle Wrapper pinned by
SHA-256) builds API, conformance, JNI and the gRPC stubs on Java 21, and
also Panama on Java 25+. `clients/java-conformance` tests the shared
interfaces directly against actual native results. These in-process jars
are built from source; this change does not add published release assets.
The Rust server builds its own stubs with
tonic 0.14.6 and prost 0.14.4 (`Cargo.lock`).

The demo page's TypeScript code is not a release artifact: it is
generated into `demo/web/src/gen` by `scripts/generate-web-stubs.sh`
from `server/proto/buf.gen.yaml`, committed, and checked against the
protos by the `proto` CI job. Its pins are exact, in
`demo/web/package.json` and its lockfile: the `buf` CLI 1.70.0
(`@bufbuild/buf`, the version the `proto` job lints with),
`@bufbuild/protoc-gen-es` 2.16.0, `@bufbuild/protobuf` 2.16.0, and
`@connectrpc/connect` and `@connectrpc/connect-web` 2.2.0. The page
itself is bundled into `demo/static/app.js` by `scripts/build-web.sh`
with TypeScript 7.0.2 and esbuild 0.28.2, pinned the same way and
checked by the same job. Playwright 1.66.1, pinned beside them, is a
development dependency of the page's browser run only
(`scripts/e2e-web.sh`); nothing built or released links it.

Before publication, the Linux and Windows x86_64 jobs unpack their archives and
compile a C probe against the shipped header and library. The probe checks the
linked backend list, creates a runtime, and requires exactly one device with CPU
kind and backend. A runtime warning or error fails the check, including a driver
probe failure that would otherwise leave just the CPU in the list. Linux runs
the probe in a stock Ubuntu 24.04 container with no host accelerator devices or
drivers. A fresh Linux x86_64 runner and a fresh Windows x86_64 runner each
download their archive and the test model from the build job. Each compiles
the C example against the extracted headers and library, runs it on the CPU,
and serves the Potion test model with the packaged server for one
`ModelInfer` call and one chunking call, without building TurboEmbed. The
Linux runner and the macOS build job run the example with the commands of
[setup/release-archive.md](setup/release-archive.md), "A first run". The
test model is excluded from release assets. Another job runs the README's
quick start in a fresh clone of the tree as a reader does: the C example,
the Potion bundle, the server and its two `grpcurl` calls
(`bench/tests/tree/readme_quickstart.rs`). A tag publishes only once these
pass. Accelerator enumeration and inference on equipped hosts require
separate hardware runs.

Running the workflow by hand (`workflow_dispatch`) is the dry run: it
builds and checks the release archives and client stubs and keeps them,
with their sums, `SHA256SUMS`, their attested provenance and the
installers, as the run's artifacts, and publishes nothing. The
same dry run starts once a day on `main`; pull requests do not run it.
When a dry run on `main`, daily or started by hand, has a lane that did
not pass, `scripts/report-release-dry-run.sh` opens a tracked issue that
names each such lane, or comments on the open one. The next dry run on
`main` that passes closes it, naming the run and the commit.
What changed in each release is in `CHANGELOG.md`; what a release may change
is under Versions and compatibility, below.

The same tag pushes two images of the gRPC server to GHCR (Images,
below), alongside the proto archive and generated Java and Python client
stub artifacts in the GitHub release (docs/grpc.md). The Python wheels
also go to PyPI; the Java stubs are not on Maven Central yet, and the
Rust crates are not published.

## Checksums, provenance and installers

Beside the assets above, every library release carries:

- `SHA256SUMS`: one `<sha256>  <name>` line, as `sha256sum` prints it,
  for every asset the release publishes, the installers included.
- `turboembed-v<version>-provenance.jsonl`: one SLSA build provenance
  attestation whose subjects are `SHA256SUMS` and every asset it lists,
  signed by this workflow's GitHub Actions identity through Sigstore. It
  is the attestation's Sigstore bundle; GitHub also keeps the
  attestation with the repository's attestations.
- `install.sh` for Linux and macOS and `install.ps1` for Windows: each
  downloads the machine's archive, checks it against `SHA256SUMS` and,
  where the GitHub CLI is installed, its provenance with
  `gh attestation verify`, and unpacks it only when no check fails.
  Environment switches make either check mandatory.

The workflow's `checksums` job writes `SHA256SUMS` after every build has
passed, refusing an asset whose build job's `.sha256` does not match,
and attests it with `actions/attest`. It then runs both installers on
the files it made with both checks required, and shows that each
refuses an archive with one byte changed: by its SHA-256 against the
manifest, and by its provenance when the manifest is changed to match
(`scripts/check-release-installers.sh`). The `publish` job checks every
asset against `SHA256SUMS` once more and publishes exactly the assets it
lists. The macOS and Windows jobs also run the installer for their own
archive, `install.sh` under macOS's `/bin/sh` and `install.ps1` under
Windows PowerShell 5.1. [setup/verify-downloads.md](setup/verify-downloads.md)
shows how to use all of it, with the installers or by hand.

## What the Linux archive holds

```
lib/libturbo.so            the library: the cpu, cuda and npu backends
bin/turbo-kserve           the gRPC server (docs/grpc.md), the same backends linked in
include/turbo/turbo.h      the C interface; the design
include/turbo/turbo_backend.h
licenses/LICENSE           Apache-2.0
licenses/NOTICE            notices for included third-party material
licenses/CUTLASS-LICENSE.txt   the CUTLASS headers the CUDA backend carries, BSD-3-Clause
BUILD                      the commit, the compilers, the architectures
README.md                  this file
```

`libturbo.so` and `turbo-kserve` link the CUDA runtime statically and
cuBLAS not at all (docs/cuda.md, Requirements), so a machine needs the
NVIDIA driver alone to use the cuda backend, and nothing at all for the
cpu backend: a
machine without a driver, or without an NVIDIA GPU, lists no CUDA device
and runs everything else as usual. The driver must support the CUDA
version the archive's `BUILD` line names; a 12.x build needs a 525
driver or newer.

The npu backend opens the Level Zero loader (`libze_loader.so.1`) at
run time, so a machine needs the loader from its distribution and
Intel's linux-npu-driver release (and access to `/dev/accel/accel0`,
usually the `render` group) to find a device (docs/setup/intel-npu.md).
A machine without the loader lists no npu device and keeps working on
cpu, and on cuda when a driver is there.

The CUDA machine code the archive carries is what `BUILD` lists, one
architecture per NVIDIA generation from Turing (sm_75) up, and the PTX of
the last, which a newer GPU compiles when the library loads. A GPU
older than the first is listed, and its capability cell says UNSUPPORTED
with the reason. Below sm_80 the GEMMs and attention run without the
tensor cores.

## What the macOS archive holds

```
lib/libturbo.dylib         the library: the metal and cpu backends, arm64
bin/turbo-kserve           the gRPC server with Metal and CPU backends
include/turbo/turbo.h      the C interface; the design
include/turbo/turbo_backend.h
licenses/LICENSE           Apache-2.0
licenses/NOTICE            notices for included third-party material
BUILD                      the commit, the compiler, the macOS SDK
README.md                  this file
```

`libturbo.dylib` links the Metal and Foundation frameworks, libc++ and
other libraries under `/usr/lib` and `/System/Library`, which every
macOS has, and nothing else; its install name is
`@rpath/libturbo.dylib`, so a program finds it through its own rpath.
macOS has no `$ORIGIN`; a C program built in the extracted directory
with the Xcode command line tools finds `lib/` through
`@executable_path`:

```sh
cc -std=c11 -I include <your program>.c -L lib -lturbo \
  -Wl,-rpath,@executable_path/lib -o <your program>
```

A browser marks the archive it downloads as quarantined, and `tar`
carries the mark to every file it extracts. The library and the server
are signed ad hoc and not notarized, so Gatekeeper refuses to run a
marked copy. `curl` and `gh release download` leave no mark. No Apple
Developer ID vouches for these files, and the SHA-256 beside the
archive comes from the same release page, so it shows that the
download is intact, not who built it; the build provenance shows which
workflow and commit built it (setup/verify-downloads.md). Running
`xattr -dr com.apple.quarantine .` in the extracted directory clears
the mark and leaves the files as a `curl` download leaves them, trusting
the release page alone; to rely on the source instead, build from the
tree (docs/setup/apple-metal.md).

The Metal kernels are in the library as source and Metal compiles them
for the device when the first context on it is made (docs/metal.md).
The metal backend runs on macOS 14 or later; on an earlier macOS its
devices are listed with their capability cell UNSUPPORTED and the
reason, and the cpu backend runs as usual. An Intel Mac builds from the
tree (below).

The server runs directly from the extracted archive without setting a
loader path. From the extracted archive directory, start the server with
a local model bundle. Replace `/path/to/model-bundle` with the path to
your bundle directory.

```sh
./bin/turbo-kserve --listen 127.0.0.1:18089 \
  --model "name=example,bundle=/path/to/model-bundle,device=cpu,sessions=1"
```

From a second terminal in the archive directory, check the named model.
The command prints `SERVING` and exits successfully when the model is ready.

```sh
./bin/turbo-kserve health --addr 127.0.0.1:18089 --service example
```

On the hosted runner, the workflow checks the tarball against its
SHA-256, serves the test bundle from the extracted archive until this
health check answers, and builds the C example in the extracted
directory with `-Wl,-rpath,@executable_path/lib` and embeds two texts
on the cpu device. Nothing runs on the runner's GPU.

GitHub's hosted Apple silicon runners are sometimes short. A job then
waits for a runner that never comes and is cancelled with no runner and
no step, so nothing was built or checked. The workflow then asks for the
macOS build again, up to four attempts in all, and waits 40 minutes
after each attempt that no runner took, so a run during such a shortage
takes up to a few hours longer. An attempt that a runner took keeps its
result. The `macos-arm64-check` job passes only when one attempt built
and checked the archive. Its log lists each attempt with its result and
whether a runner took it.

## What the Linux aarch64 archive holds

```
lib/libturbo.so            the library: the cpu backend
bin/turbo-kserve           the gRPC server (docs/grpc.md), the same backend linked in
include/turbo/turbo.h      the C interface; the design
include/turbo/turbo_backend.h
licenses/LICENSE           Apache-2.0
licenses/NOTICE            notices for included third-party material
BUILD                      the commit, the compilers, the glibc it was built against
README.md                  this file
```

It is built on an aarch64 runner (Ubuntu 24.04) and needs a glibc at
least as new as the one `BUILD` names. A Jetson or another aarch64
machine with an accelerator builds the backend it has from the tree
(Other platforms, below).

## What the Windows archive holds

```
bin/turbo.dll              the library: the cpu, cuda and npu backends
bin/turbo-kserve.exe       the gRPC server (docs/grpc.md), the same backends linked in
lib/turbo.lib              turbo.dll's import library, for the MSVC linker
include/turbo/turbo.h      the C interface; the design
include/turbo/turbo_backend.h
licenses/LICENSE           Apache-2.0
licenses/NOTICE            notices for included third-party material
licenses/CUTLASS-LICENSE.txt   BSD-3-Clause license for CUTLASS
BUILD                      the commit, compiler, CUDA version and GPU architectures
README.md                  this file
```

The library and server link the CUDA runtime statically. For GPU use,
install an NVIDIA driver compatible with the CUDA version in `BUILD`.
The toolkit is only needed to build from source.

`turbo.dll` links the C runtime dynamically: a machine needs the Visual
C++ redistributable (2015 or later), which most already have. The npu
backend opens `ze_loader.dll` at run time, so a machine needs Intel's
NPU driver package (which installs the loader) to find a device
(docs/npu.md). A machine without the loader lists no npu device and
keeps working on cpu. On a runner without accelerator drivers, the
workflow checks the ZIP digest, the CUTLASS license and the library and
server imports. It loads the DLL, checks that `turbo_version()` lists
cuda, npu and cpu, and runs the C example below to embed two texts
into finite vectors. It then starts the extracted
server on a Potion bundle and checks named health, `ModelReady`,
`ModelInfer` and progressive chunking.

Download the Windows ZIP and its `.zip.sha256` file from the same release
into an empty directory. For a dry run, unpack the outer Actions artifact
there first. With the Visual Studio C++ tools installed, open x64
Developer PowerShell and change to that directory. Verify the ZIP before
extracting it.

```powershell
$ErrorActionPreference = 'Stop'
$zip = @(Get-ChildItem -File -Filter 'turboembed-*-windows-x86_64.zip')
if ($zip.Count -ne 1) { throw "Expected one Windows archive" }
$zip = $zip[0]
$expected = (Get-Content -Raw -LiteralPath "$($zip.FullName).sha256").Split(' ')[0]
if ((Get-FileHash -LiteralPath $zip.FullName -Algorithm SHA256).Hash -ne $expected) { throw "SHA-256 mismatch" }
Expand-Archive -LiteralPath $zip.FullName -DestinationPath .
$pkg = Join-Path $PWD $zip.BaseName
Get-Content "$pkg/BUILD"
```

In the same shell, change to the root of the source tree at the commit
in `BUILD`. It supplies `docs/setup/embed.c` and `testdata/tiny-bert-bundle`.
Compile beside `turbo.dll` so Windows loads the packaged library.
Use `cpu` because the tiny BERT bundle has no NPU artifact. On a machine
with an Intel NPU, device 0 can be the NPU and device 1 the CPU.

```powershell
cl.exe /nologo /std:c11 "/I$pkg/include" docs/setup/embed.c "$pkg/lib/turbo.lib" "/Fe$pkg/bin/embed.exe"
if ($LASTEXITCODE -ne 0) { throw "compiling embed.c failed ($LASTEXITCODE)" }
& "$pkg/bin/embed.exe" testdata/tiny-bert-bundle cpu model
if ($LASTEXITCODE -ne 0) { throw "embedding failed ($LASTEXITCODE)" }
```

The example lists the devices, prints the CPU index it selected, then
prints `2 vectors of 32 values;` followed by sample values and their dot
product. If the runtime reports no CPU, the command fails. A numeric
index in place of `cpu` requests exactly that device.

Copy a prepared `potion-base-8M` bundle to `bundles/potion-base-8M` in
the source tree. To make it elsewhere, run the README quick start's
`turbo-bundle make` step on a build machine. The ZIP omits the bundler
and the model. Start the packaged server in the same shell.

```powershell
& "$pkg/bin/turbo-kserve.exe" --listen 127.0.0.1:8081 --model "bundle=bundles/potion-base-8M,device=cpu,sessions=1"
```

After the server reports ready, open a second PowerShell in the extracted
directory containing `bin`. With `grpcurl` on PATH, pass JSON over stdin
to preserve the quotes. The server supplies the descriptors by reflection.

```powershell
./bin/turbo-kserve.exe health --addr 127.0.0.1:8081 --service potion-base-8M
'{"model_name":"potion-base-8M",
  "inputs":[{"name":"texts","datatype":"BYTES","shape":[2],
             "contents":{"bytes_contents":["aGVsbG8=","d29ybGQ="]}}]}' |
    grpcurl -plaintext -d '@' 127.0.0.1:8081 inference.GRPCInferenceService/ModelInfer
'{"doc_id":"d1","profile":"default-v1","model":"potion-base-8M",
  "text":"Grid storage grew quickly in Zurich. Batteries got cheaper for transit teams.",
  "typed_result":{"offsets":"OFFSET_MODE_CODE_POINT"}}' |
    grpcurl -plaintext -d '@' 127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

Look for `SERVING`, a `vectors` output of shape `["2", "256"]`, then chunks
and chunk vectors in the typed `complete` result followed by a `receipt`.
Stop the server with Ctrl+C in its terminal.

## Images

```
ghcr.io/ai-pipestream/turbo-kserve:<version>        the cpu backend; linux/amd64 and linux/arm64
ghcr.io/ai-pipestream/turbo-kserve:<version>-cuda   the cpu and cuda backends; linux/amd64
```

`<version>` is the tag without its `v`; the release notes give each
image's digest, and a deployment that wants the exact build names it by
digest. Each image holds `turbo-kserve` alone, built from
`server/Dockerfile` on a Debian bookworm base pinned by digest, and its
`LICENSE` and `NOTICE` under `/opt/turbo/licenses/`. The cuda image is built with the
toolkit and architectures of the Linux archive and, like it, links the
CUDA runtime statically: the host needs the NVIDIA driver and the NVIDIA
container toolkit, nothing in the image. To load the mounted bundles
on CPU without a GPU, set `TURBO_KSERVE_BUNDLE_DEVICE=cpu` explicitly;
the default numeric device is refused when CUDA lists no devices.

The cpu image does not carry the npu backend. npu is compiled into the
Windows and Linux x86_64 archives, where the host already has or can
install Intel's NPU driver package. Putting npu in the cpu image would
need the Level Zero loader in the image to be useful. The cpu image is
also built for arm64, where this backend does not apply, and device
access for the Intel NPU is not a path the image documents. A container
that needs the npu backend builds from the tree with `--features npu`
and provides the loader and device on the host.

No release publishes an image with the levelzero backend.
`server/Dockerfile.levelzero` builds one from the tree for Intel Xe2
GPUs, with the cpu and levelzero backends:

```
docker build -f server/Dockerfile.levelzero -t turbo-kserve:levelzero .
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
    -p 8081:8081 -v /srv/bundles:/bundles:ro turbo-kserve:levelzero
```

Both stages use an Ubuntu 26.04 base pinned by digest, because Debian
bookworm packages neither the clang 20 or newer that compiles the
kernels at build time nor a Level Zero loader and compute runtime that
know Xe2 ([levelzero.md](levelzero.md), Requirements). The kernel driver
is the host's: the container gets the GPU's device nodes and the group
that owns the render node. The image sets
`TURBO_KSERVE_BUNDLE_DEVICE=levelzero:0`, so a container that cannot open
a Level Zero GPU fails the bundle load and exits non-zero; it does not
serve on the cpu instead. The rest (user, port, `/bundles`, health check)
is as in the release images below.

The image holds no model. It runs as user 10001, listens on
`0.0.0.0:8081`, and serves every bundle directory under `/bundles`, a
volume, on device 0 with one session. Everything else is the server's
own configuration through its `TURBO_KSERVE_*` variables (docs/grpc.md,
Flags); `TURBO_KSERVE_MODELS` names the bundles, devices and sessions
when the defaults are not what is wanted. Arguments after the image name
are the server's flags and replace their variables.

```
docker run --rm -p 8081:8081 -v /srv/bundles:/bundles:ro \
    ghcr.io/ai-pipestream/turbo-kserve:<version>
docker run --rm --gpus all -p 8081:8081 -v /srv/bundles:/bundles:ro \
    -e TURBO_KSERVE_MODELS='bundle=/bundles/bge-small-en-v1.5,device=select,sessions=4' \
    ghcr.io/ai-pipestream/turbo-kserve:<version>-cuda
```

For a different container port, set `TURBO_KSERVE_LISTEN` so both the
server and its separate health-check process use the same address:

```
docker run --rm -p 9090:9090 -v /srv/bundles:/bundles:ro \
    -e TURBO_KSERVE_LISTEN=0.0.0.0:9090 \
    ghcr.io/ai-pipestream/turbo-kserve:<version>
```

A server `--listen` flag does not change the health process's environment.
When using that flag, also replace Docker's health command:

```
docker run --rm -p 9090:9090 -v /srv/bundles:/bundles:ro \
    --health-cmd='turbo-kserve health --addr 127.0.0.1:9090' \
    ghcr.io/ai-pipestream/turbo-kserve:<version> --listen 0.0.0.0:9090
```

Changing only the host side of a port mapping, such as `-p 9090:8081`,
does not change the container listener or require a health override.

The image's health check runs `turbo-kserve health`, one
`grpc.health.v1.Health/Check` against `TURBO_KSERVE_LISTEN`: healthy once
every bundle is loaded, unhealthy while loading (after a 120 second
start period), while draining, and while a model's device does not answer
([kserve.md](kserve.md), A model that is down). Kubernetes asks the same
service itself (adjust these ports when changing the listener):

```yaml
startupProbe:
  grpc: { port: 8081 }
  periodSeconds: 5
  failureThreshold: 120   # ten minutes to load
livenessProbe:
  tcpSocket: { port: 8081 }
  periodSeconds: 10
readinessProbe:
  grpc: { port: 8081 }
  periodSeconds: 5
```

The health service answers readiness alone (every service name the
server serves maps to `ServerReady`), so liveness asks only that the
listener answers. The readiness probe turns false when the server
drains on SIGTERM, so
the endpoint leaves the service before the requests in flight finish;
`terminationGracePeriodSeconds` should cover the longest request.
On a device that has stopped answering, the process ends only once the
forward pass there has failed, and that pass can be the server's own,
with no request open.
The readiness probe is also false while a model is down, and true again
once the model's device answers. These probes restart nothing for that:
a server whose device does not come back stays out of the service until
somebody looks at it, so alert on a readiness that stays false.

Each build in `release.yml` runs its image with
`testdata/tiny-bert-bundle` mounted and waits for it to turn healthy;
both environment and command-line port overrides are checked too.
Its metrics listener must then answer one `turbo_kserve_build_info`
sample naming the commit the run checked out
(`scripts/check-kserve-build-info.sh`).
The amd64 cpu image also embeds the bundle's reference texts over gRPC
and checks them against its reference vectors
(`server/tests/image_smoke.rs`). The cuda image is checked on its cpu
backend only: the runners have no GPU.

## What a release claims

A release is built and packaged on runners that run nothing on a GPU
or an NPU. The workflow checks that each library builds, that the Linux
x86_64 one links no CUDA or Level Zero library dynamically and lists
the cuda and npu backends in `turbo_version()`, that the macOS one
links only system libraries and lists the metal backend in
`turbo_version()`, that the Windows one lists cuda, npu and cpu
in `turbo_version()` and loads without accelerator drivers, and that
the header compiles as C11 and C++17. The `turbo-kserve` in each Linux,
macOS and Windows archive and in each image serves a bundle on the cpu,
and its `turbo_kserve_build_info` series (docs/metrics.md) must name the
commit the run checked out, the one `BUILD` names
(`scripts/check-release-server.sh`, `clients/python/archive_smoke.py`).

What runs, and how fast, is what the records under `benchmarks/records/`
say, each from a named machine at a named commit, measured by
`turbo-bench` against the reference programs it names
(docs/benchmarks.md). The library carries those records and answers
`turbo_runtime_capability` and `turbo_runtime_select` from them: a
device for which no record exists reports its cell without a number and
never wins a selection on speed. Correctness on any machine is checked
the same way the records were: `docs/conformance.md` runs the sealed
test bundle, or a bundle of the user's, against the reference vectors it
carries, on the device named.

A machine not in the records is not measured. An architecture the
archive carries but no record names has been compiled for, and the
tests have not run on it. On Apple silicon the records are the M2's,
for all-MiniLM-L6-v2 at each precision, against TEI's router built with
its Metal path (docs/metal.md); other models and other chips run, and
their cells say EXPERIMENTAL until a record names them.

## Other platforms

The archives are Linux x86_64 and aarch64, macOS arm64 and Windows
x86_64. Linux and Windows x86_64 carry the cuda and npu backends.
macOS arm64 carries the metal backend. A Jetson
(aarch64 with JetPack's CUDA) or any other machine builds from the tree
with the toolkit it has:

```
export TURBO_CUDA_ROOT=/usr/local/cuda
TURBO_CUDA_ARCH=87 cargo build -p turbo --release --features cuda
```

with `TURBO_CUDA_ARCH` the machine's own architecture (docs/cuda.md,
Building). The Level Zero and Hailo backends build the same way on their
machines (docs/levelzero.md, docs/hailo.md), as does the Metal backend
on an Intel Mac (docs/metal.md).

## Making one

```
git tag v0.2.0 <commit on main>
git push origin v0.2.0
```

The version is the `turbo` crate's (`core/Cargo.toml`). The tagged
commit sets it, and `turbo-kserve`'s (`server/Cargo.toml`), to the
tag's version, so `turbo_version()` and the server report the version
the tag names. A tag on a
commit whose records are not on `main` publishes a library that carries
fewer records than it could; tag after the records land.

Tag only after `CHANGELOG.md`'s top heading is the version being tagged
and holds every change since the last tag.
Once the tag is pushed, the next pull request that changes a promised
surface adds a new top heading to `CHANGELOG.md`, `## v<next> (not yet
tagged)`, above the tagged one, and the tagged heading gets its date.

A tag with a pre-release suffix, such as `v0.2.0-alpha.1`, is published
as a GitHub pre-release. A full `v<version>` release is published without
Latest, and Latest is then put on the highest full release that is
published: the new one, or the one that has it when the new release is a
fix on an older line. The workflow's last job does both with
`scripts/publish-release.sh`, which refuses a tag that begins like a
version and is neither form. With `--dry-run` the script prints the
commands it would run and changes nothing:

```
scripts/publish-release.sh --dry-run v0.2.0-alpha.1 <notes file> <asset>...
```

A publication needs two settings, which the workflow gives it: `GH_REPO`
as `<owner>/<repository>` (or `GITHUB_REPOSITORY`) and `GH_TOKEN` (or
`GITHUB_TOKEN`), a token that may write the repository's releases. The
script settles both before it creates anything and gives the same two to
`gh` and to its own calls of the API, so a release is never made in one
repository and its Latest looked for in another. For a GitHub Enterprise
instance set `GITHUB_API_URL` to its REST API root. If `GH_HOST` is set,
it must name the same instance. Without a repository or write token
it stops and creates nothing; it does not fall back on the repository of
the checkout or on a stored `gh` login. A full release also reads the
repository's releases before it creates its own, and stops there when
they cannot be read or the token is not taken. It needs `gh`, `curl` 7.55
or later, and `jq`.

Latest is decided from the releases, never from the tags, so a tag whose
publication failed does not count. After the script has written Latest
it reads the releases again and writes once more when a higher release
was published meanwhile: two releases published at the same time end
with Latest on the higher one, in whichever order their jobs finish.

## PyPI

Once the GitHub release is published, the workflow's `pypi` job uploads
the two Python wheels to PyPI, `turboembed-proto` first and then
`turboembed`, which requires it, so a caller installs the client with
`pip install turboembed==<version>`. The version is the tag's in PEP 440
form: `v0.2.0` is `0.2.0`, and `v0.2.0-rc.1` is `0.2.0rc1`, a
pre-release on PyPI too.

The upload uses PyPI's trusted publishing: PyPI takes it from this
repository's `release.yml`, run in the `pypi` environment, and no token
is stored anywhere. Each of the two projects names that publisher on
PyPI once (owner `ai-pipestream`, repository `turboembed`, workflow
`release.yml`, environment `pypi`), as a pending publisher before its
first upload. A release tagged before then still publishes its GitHub
assets and fails only the `pypi` job; re-running that job once the
publishers are in place uploads the wheels.

`scripts/package-proto-stubs.sh` holds both wheels to the checks PyPI
makes on upload (`clients/python/check_wheel.py`) before anything is
installed from them: core metadata 2.4 that passes `packaging` 26.4,
the release PyPI runs, the name and version in the file name matching
the metadata, each `License-File` under `.dist-info/licenses/`, and a
RECORD that lists every file with its hash. It then checks that the
same script refuses a copy of each wheel with each of those faults
(`clients/python/check_wheel_test.py`). The proto CI lane and the daily
dry run make the same checks, so a wheel PyPI would refuse fails there
and not at a tag.

Before it uploads, the job takes exactly one wheel of each name from
the build and checks both against the release's `SHA256SUMS`, so it
uploads the bytes the release lists and attests. PyPI never takes the
same file name twice, so `scripts/check-pypi-sums.sh --if-listed` then
reads each wheel's SHA-256 from PyPI and stops the job, before either
upload, when PyPI already holds that file name with other bytes. The
upload skips a file PyPI already holds, which can then only be the same
bytes, so a re-run finishes an upload that stopped between the two
wheels. After it, the same script without the flag requires PyPI to
list both wheels with the sums the GitHub release carries.

## Model, data and bundle releases

The repository's Latest release is the newest library release. A release
under any other tag, such as a `models-<name>-<n>` or `data-<name>-<n>`
tag or a sealed bundle's, is made with the same script, which creates it
with `--latest=false`, so it does not take Latest from the library:

```
GH_REPO=<owner>/<repository> GH_TOKEN=<token> \
  scripts/publish-release.sh models-<name>-<n> <notes file> <asset>...
```

To mark the highest published library release as Latest, run the command
below. It can be repeated if a publication stops before updating Latest.

```
GH_REPO=<owner>/<repository> GH_TOKEN=<token> scripts/publish-release.sh --set-latest
```

It needs `curl` 7.55 or later, `jq`, the repository in `GH_REPO` and a
`GH_TOKEN` that may write the repository's releases. With `--dry-run` it
reads the releases, says where Latest would go, and needs no token for a
public repository.

## Versions and compatibility

One version names everything a release ships: the tag, the `turbo`
crate's version, what `turbo_version()` begins with, the archives and
the server. It follows semantic versioning over three surfaces, the C
ABI, the gRPC services (with the server's flags and variables) and the
bundle format; nothing else is promised. The Rust crates are not
published and their APIs may change in any release.

While the version is `0.y.z`, a minor release (`0.y` to `0.y+1`) may
break any of the three, and says so under **Breaking** in
`CHANGELOG.md` with what to do about it; a patch release (`0.y.z` to
`0.y.z+1`) breaks none of them. From `1.0.0`, only a major release
breaks one.

### The C ABI (`include/turbo/`)

A program built against one release's headers runs, unchanged and
without a rebuild, against the library of any later release that does
not break the ABI. A release that does not break it may:

- add functions, constants, tasks (by the Tasks rule in `turbo.h`),
  status codes and enumeration values;
- add fields at the end of a struct: the `struct_size` a program passes
  tells the library which fields it knows, and a size an earlier release
  accepted stays accepted;
- fix behaviour that contradicts what the header says.

Breaking, so only in a release allowed to break: removing or renaming a
function, constant or field; changing a type, a field's offset or a
signature; reusing a task, status or enumeration number; changing what
an existing value or call means. A program must treat a status code it
does not know as a failure (`turbo_status_name` names it
`TURBO_E_UNKNOWN`) and must not assume a list of devices or backends.

A field that stops meaning anything is retired, not removed: it keeps
its name, type and offset, the header marks it retired, and a non-empty
or non-zero value fails with `TURBO_E_INVALID_ARGUMENT` naming the field
in `turbo_error.field`. A program that left the field empty runs as
before. The model path fields of `turbo_analyzer_desc` are retired this
way: learned components load from its `bundle_path`, and the struct's
earlier `struct_size` (104) stays accepted and names no bundle, decoded
from that 104-byte prefix alone without reading or requiring memory
past it.

### The gRPC services and the server's configuration

The packages are the vendored Open Inference Protocol (`inference`) and
`grpc.health.v1`, which follow their own specifications, and the
server's own `turbo.*` packages (docs/grpc.md). A release that does not
break them may add services, RPCs, messages, fields under new numbers,
enumeration values and server flags or `TURBO_KSERVE_*` variables; a
client must ignore fields it does not know and treat an enumeration
value it does not know as unspecified. Breaking: removing or renaming
an RPC, message, field, flag or variable; reusing or retyping a field
number; changing what a field, a status or a default means. A removed
field's number and name are reserved, never reused.

Once the `turbo.*` packages carry a version (`turbo.<name>.v1`),
a breaking change is a new package version, served beside the old one
for at least one minor release before the old one goes.

### The bundle format (docs/bundle.md)

A bundle names its schema in `manifest.json`'s `bundle_version`. A
release reads every `bundle_version` the releases before it read, and
refuses one it does not know, and reads a bundle an earlier release
made unchanged. A release that does not break the format may add
optional manifest fields and enumeration values; the manifest is parsed
strictly (docs/bundle.md), so an older library refuses a bundle that
uses one, by name, rather than misreading it. A required field, or a
change to what a field means, is a new `bundle_version`. Dropping a
`bundle_version` is breaking.

### What is not covered

Benchmark records and the speeds they report, the conformance floors'
numbers within the bounds docs/conformance.md states, log lines, error
message text (the status code and the field it names are covered; the
words are not), and anything under `analysis/` reached other than
through the C ABI or the gRPC services.
