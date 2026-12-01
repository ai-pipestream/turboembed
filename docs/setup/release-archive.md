# The Linux release archive

A tag `v<version>` publishes `turboembed-v<version>-linux-x86_64.tar.gz`
on the repository's releases page: the library built with the cpu, cuda
and npu backends, its header and its licences, with a SHA-256 beside it
([../release.md](../release.md)).

## Using it

```
sha256sum -c turboembed-v<version>-linux-x86_64.tar.gz.sha256
tar xzf turboembed-v<version>-linux-x86_64.tar.gz
cd turboembed-v<version>-linux-x86_64
cat BUILD                                   # commit, compilers, CUDA version, architectures
cc -std=c11 -I include <your program>.c -L lib -lturbo -Wl,-rpath,'$ORIGIN/lib' -o <your program>
```

[`embed.c`](embed.c) builds against the archive the same way it builds
against the tree.

The archive holds the library, the server, the headers and the licences.
It does not hold `embed.c`, a bundle or the proto files: the example and
the small test bundle come from the source tree at the same tag, and the
proto files from the release's `turboembed-proto-v<version>.tar.gz`.
Compiling a C program needs a C compiler and the C library's headers
(`gcc` and `libc6-dev` on Debian and Ubuntu, which a stock container
image lacks). Running the library or the server needs neither.

## A first run

On a machine that has never built the tree. Start in the directory that
holds the unpacked `turboembed-v<version>-linux-x86_64/` and the
release's `turboembed-proto-v<version>.tar.gz`, which is the parent of
the directory the block above ends in (`cd ..` from there):

```
curl -fLO https://github.com/ai-pipestream/turboembed/archive/refs/tags/v<version>.tar.gz
tar xzf v<version>.tar.gz                   # the source tree, as turboembed-<version>/
tar xzf turboembed-proto-v<version>.tar.gz  # the protos, as turboembed-proto-v<version>/proto/
src=$PWD/turboembed-<version>
proto=$PWD/turboembed-proto-v<version>/proto

cd turboembed-v<version>-linux-x86_64
cc -std=c11 -I include $src/docs/setup/embed.c -L lib -lturbo -Wl,-rpath,'$ORIGIN/lib' -o embed
./embed $src/testdata/tiny-bert-bundle 0 model
```

The example prints the library's version and backends, one line per
device, the session's limits, and `2 vectors of 32 values` with their
dot product. On a machine with no accelerator, device 0 is the CPU.

The server runs from the same directory, on the same bundle:

```
bin/turbo-kserve --listen 127.0.0.1:8081 \
    --model bundle=$src/testdata/tiny-bert-bundle,device=cpu,sessions=2
```

It prints `turbo-kserve: ready` once the model is loaded. From a second
terminal, with [grpcurl](https://github.com/fullstorydev/grpcurl) and
`$proto` set as above, one embedding call and one call that cuts a text
into chunks and embeds each:

```
grpcurl -plaintext -import-path $proto -proto open_inference_grpc.proto \
    -d '{"model_name": "tiny-bert-bundle",
         "inputs": [{"name": "texts", "datatype": "BYTES", "shape": [2],
                     "contents": {"bytes_contents": ["aGVsbG8=", "d29ybGQ="]}}]}' \
    localhost:8081 inference.GRPCInferenceService/ModelInfer

grpcurl -plaintext -import-path $proto -proto turbo_analysis.proto \
    -d '{"text": "Grid storage grew quickly. Batteries got cheaper.",
         "profile": "default-v1", "model": "tiny-bert-bundle", "doc_id": "d1"}' \
    localhost:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

The first answers an `outputs[0].shape` of `["2", "32"]` and the vectors
in `rawOutputContents` ([../grpc.md](../grpc.md), A client call). The
second streams one event per finished step, `turbo:chunker` and
`turbo:chunk-vectors` among them, then `complete` and a `receipt`
([../integration.md](../integration.md), A document, end to end). The
server has no gRPC reflection service, so every grpcurl call names its
proto file.

`tiny-bert-bundle` is a test model with random weights. A published
model needs a bundle, and `turbo-bundle`, which makes and verifies
bundles, is not in the archive: it is built from the tree
([bundles.md](bundles.md)). The server loads a bundle made on another
machine as it is, for example a potion static model made as the README's
quick start shows:

```
bin/turbo-kserve --listen 127.0.0.1:8081 \
    --model bundle=<path>/potion-base-8M,device=cpu,sessions=2
```

- The CPU backend needs nothing.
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
- The archive carries machine code for the architectures `BUILD` lists,
  one per NVIDIA generation from sm_75, and PTX for the newest.

`scripts/setup/cuda.sh` checks the driver and GPU side on its own; its
toolkit checks matter only for building.

## When to build instead

The archive is Linux x86_64 with cpu, cuda and npu. A Windows x86_64
archive carries cpu and npu the same way ([../release.md](../release.md)). Every other
setup (Jetson, Intel GPU, Metal, Hailo) builds from the tree, as its
page says, and so does a CUDA build with `cuda-cublas` or for a single
architecture.
