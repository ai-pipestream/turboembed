# The Linux and macOS release archives

A tag `v<version>` publishes `turboembed-v<version>-linux-x86_64.tar.gz`
and `turboembed-v<version>-macos-arm64.tar.gz` on the repository's
releases page, each with a SHA-256 beside it
([../release.md](../release.md)). The Linux one holds the library and
the server built with the cpu, cuda and npu backends; the macOS one
holds them built with the metal and cpu backends, for Apple silicon.
Both hold the headers and the licences.

## Using it

`install.sh` from the same release does what the commands below do and
also checks the archive's build provenance when the GitHub CLI is
installed; [verify-downloads.md](verify-downloads.md) has it, and how
to check a download by hand:

```
curl -fLO https://github.com/ai-pipestream/turboembed/releases/download/v<version>/install.sh
sh install.sh --version v<version>
cd turboembed-v<version>-linux-x86_64     # or turboembed-v<version>-macos-arm64
```

On Linux, fetch the archive and its SHA-256, replacing `<version>` with
the release version. The archive is extracted only if both downloads and
the checksum check succeed. `BUILD` names the commit, the compilers, the
CUDA version and the architectures.

```
curl -fLO https://github.com/ai-pipestream/turboembed/releases/download/v<version>/turboembed-v<version>-linux-x86_64.tar.gz &&
curl -fLO https://github.com/ai-pipestream/turboembed/releases/download/v<version>/turboembed-v<version>-linux-x86_64.tar.gz.sha256 &&
sha256sum -c turboembed-v<version>-linux-x86_64.tar.gz.sha256 &&
tar xzf turboembed-v<version>-linux-x86_64.tar.gz &&
cd turboembed-v<version>-linux-x86_64 &&
cat BUILD
```

Once in the extracted directory, compile your C program:

```
cc -std=c11 -I include <your program>.c -L lib -lturbo -Wl,-rpath,'$ORIGIN/lib' -o <your program>
```

On a Mac, fetch the archive and its SHA-256 with `curl` (or
`gh release download`), which, unlike a browser, does not mark them as
quarantined. Replace `<version>` with the release version. The archive
is extracted only if both downloads and the checksum check succeed.

```
curl -fLO https://github.com/ai-pipestream/turboembed/releases/download/v<version>/turboembed-v<version>-macos-arm64.tar.gz &&
curl -fLO https://github.com/ai-pipestream/turboembed/releases/download/v<version>/turboembed-v<version>-macos-arm64.tar.gz.sha256 &&
shasum -a 256 -c turboembed-v<version>-macos-arm64.tar.gz.sha256 &&
tar xzf turboembed-v<version>-macos-arm64.tar.gz &&
cd turboembed-v<version>-macos-arm64 &&
cat BUILD
```

Once in the extracted directory, compile your C program:

```
cc -std=c11 -I include <your program>.c -L lib -lturbo -Wl,-rpath,@executable_path/lib -o <your program>
```

macOS has no `$ORIGIN`: a program finds `lib/libturbo.dylib` beside it
through `@executable_path/lib`, and the Linux form fails to load with
`Library not loaded: @rpath/libturbo.dylib`.

The server and the library are signed ad hoc and not notarized: no
Apple Developer ID vouches for them. The `.sha256` comes from the same
release page as the archive, so it shows that the download is intact,
not who built it; the build provenance shows which workflow and commit
built it ([verify-downloads.md](verify-downloads.md)). A browser marks what it downloads as quarantined,
`tar` carries the mark to every file it extracts, and Gatekeeper then
refuses to run the server or load the library. Removing the mark from a
browser download (`xattr -d com.apple.quarantine` on the tarball before
`tar`, or `xattr -dr com.apple.quarantine` on a directory already
extracted) leaves the files as a `curl` download leaves them, trusting
the release page alone. To rely on the source instead, build the
library and the server from the tree ([apple-metal.md](apple-metal.md)).

[`embed.c`](embed.c) builds against the archive the same way it builds
against the tree.

The archive holds the library, the server, the headers and the licences.
It does not hold `embed.c`, a bundle or the proto files: the example and
the small test bundle come from the source tree at the same tag, and the
proto files from the release's `turboembed-proto-v<version>.tar.gz`.
Compiling a C program needs a C compiler and the C library's headers:
`gcc` and `libc6-dev` on Debian and Ubuntu, which a stock container
image lacks, and the Xcode command line tools (`xcode-select --install`)
on a Mac. Running the library or the server needs neither.

## A first run

Start in the directory containing both the unpacked release directory
and the release's proto tarball. If you just ran the commands under
"Using it", run `cd ..` first.

```
curl -fLO https://github.com/ai-pipestream/turboembed/archive/refs/tags/v<version>.tar.gz
tar xzf v<version>.tar.gz                   # the source tree, as turboembed-<version>/
tar xzf turboembed-proto-v<version>.tar.gz  # the protos, as turboembed-proto-v<version>/proto/
src=$PWD/turboembed-<version>
proto=$PWD/turboembed-proto-v<version>/proto
```

On Linux:

```
cd turboembed-v<version>-linux-x86_64
cc -std=c11 -I include "$src/docs/setup/embed.c" -L lib -lturbo -Wl,-rpath,'$ORIGIN/lib' -o embed
./embed "$src/testdata/tiny-bert-bundle" 0 model
```

On a Mac, build the example and list the devices:

```
cd turboembed-v<version>-macos-arm64
cc -std=c11 -I include "$src/docs/setup/embed.c" -L lib -lturbo -Wl,-rpath,@executable_path/lib -o embed
./embed "$src/testdata/tiny-bert-bundle" 4294967295 model
```

The last command prints the device list and then reports an invalid
device index. Use the number on the line ending in `(aarch64)` to run
on the CPU. For example, if that line starts with `device 1:`:

```
./embed "$src/testdata/tiny-bert-bundle" 1 model
```

On macOS 14 or later, you can also run the test bundle on the GPU.
Use the index on the GPU line, such as `device 0: Apple M2 (m2)`.

The example prints the library's version and backends, one line per
device, the session's limits, and `2 vectors of 32 values` with their
dot product. On a machine with no accelerator, device 0 is the CPU.

The server runs from the same directory, on the same bundle:

```
bin/turbo-kserve --listen 127.0.0.1:8081 \
    --model "bundle=$src/testdata/tiny-bert-bundle,device=cpu,sessions=2"
```

On macOS 14 or later, `device=metal` serves it on the GPU.

It prints `turbo-kserve: ready` once the model is loaded. From a second
terminal, with [grpcurl](https://github.com/fullstorydev/grpcurl) (server
reflection is enabled, so `-import-path` and `-proto` are optional), one
embedding call and one call that cuts a text into chunks and embeds each:

```
grpcurl -plaintext -d '{"model_name": "tiny-bert-bundle",
         "inputs": [{"name": "texts", "datatype": "BYTES", "shape": [2],
                     "contents": {"bytes_contents": ["aGVsbG8=", "d29ybGQ="]}}]}' \
    localhost:8081 inference.GRPCInferenceService/ModelInfer

grpcurl -plaintext -d '{"text": "Grid storage grew quickly. Batteries got cheaper.",
         "profile": "default-v1", "model": "tiny-bert-bundle", "doc_id": "d1"}' \
    localhost:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

The first answers an `outputs[0].shape` of `["2", "32"]` and the vectors
in `rawOutputContents` ([../grpc.md](../grpc.md), A client call). The
second streams one event per finished step, `turbo:chunker` and
`turbo:chunk-vectors` among them, then `complete` and a `receipt`
([../integration.md](../integration.md), A document, end to end).

`tiny-bert-bundle` is a test model with random weights. A published
model needs a bundle, and `turbo-bundle`, which makes and verifies
bundles, is not in the archive: it is built from the tree
([bundles.md](bundles.md)). The server loads a bundle made on another
machine as it is, for example a potion static model made as the README's
quick start shows:

```
bin/turbo-kserve --listen 127.0.0.1:8081 \
    --model "bundle=<path>/potion-base-8M,device=cpu,sessions=2"
```

A potion bundle carries a cpu artifact only, so it is served with
`device=cpu` on a Mac as well; `device=metal` refuses it with
`TURBO_E_BUNDLE_NO_ARTIFACT`.

- The CPU backend needs nothing.
- The Metal backend needs Apple silicon and macOS 14 or later. An
  earlier macOS lists the GPU with its capability cell UNSUPPORTED and
  the reason, and runs the CPU as usual.
- The CUDA backend needs the NVIDIA driver alone: the CUDA runtime is
  linked in, and cuBLAS is not linked. The driver must support the CUDA
  version `BUILD` names (a 12.x build needs driver 525 or newer). A
  machine without a driver or an NVIDIA GPU lists no CUDA device and runs
  the CPU as usual.
- The NPU backend needs the Level Zero loader from the distribution
  and Intel's linux-npu-driver release, and access to
  `/dev/accel/accel0` (usually the `render` group); see
  [intel-npu.md](intel-npu.md). The loader is opened at run time; a
  machine without it lists no npu device and runs the CPU as usual.
- The Linux archive carries machine code for the architectures `BUILD`
  lists, one per NVIDIA generation from sm_75, and PTX for the newest.

`scripts/setup/cuda.sh` checks the driver and GPU side on its own; its
toolkit checks matter only for building.

## When to build instead

The archives are Linux x86_64 with cpu, cuda and npu, macOS arm64 with
metal and cpu, and Linux aarch64 with cpu. The Windows x86_64 archive
carries cpu, cuda and npu ([../release.md](../release.md)).
Every other setup (Jetson, Intel GPU, Hailo, an Intel Mac) builds from
the tree, as its page says, and so does a CUDA build with `cuda-cublas`
or for a single architecture.
