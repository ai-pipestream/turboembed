# Benchmark records

A capability cell (`turbo_runtime_capability`) says SUPPORTED only when a
benchmark record backs it. A record is one measurement of the library on
one device, for one task and precision, on one bundle, at one commit,
next to the vendor's fastest programs on the same token rows. Embedding records
are JSON files in `benchmarks/records/`. Rerank and QA use separate task
formats in `benchmarks/rerank/` and `benchmarks/qa/`. All are written by `turbo-bench`
(`bench/`), and compiled into the library by `core/build.rs`: the
library reads no file at run time. Nothing in a record is typed by hand.

## Making one

```
cargo run --release -p turbo-bench -- record --bundle <bundle-dir> [options]
```

The tool uses the library through its C interface, as any caller does:
it lists the devices, loads the bundle on the one `--device` names, makes
a session at `--precision`, writes the token rows with
`turbo_embed_write_tokens`, runs, and reads the vectors back with
`turbo_result_read`. Then it runs each reference program on the same
rows, and writes the record into `benchmarks/records/` of the working
tree the library was built from, under the name below. A record of that
name is never replaced.

A record backs the (backend, task, precision) cell on that machine and
operating system, whatever model is later loaded there: the bundle is
what was measured, and it is named in the record, but the cell does not
depend on it. So the tool refuses a bundle under the repository's
`testdata/` (compared as canonical paths, the manifest's too, so a link
or a `..` path into it is refused as well): those are test fixtures, not
models anyone runs. The guard catches a mistake, not a determined copy:
the same files copied elsewhere pass it.

| Option | Meaning |
|---|---|
| `--bundle <dir>` | The bundle. Required; not one under `testdata/`. |
| `--device <index\|backend>` | A runtime device index, or a backend name for the first device it lists. Default `cpu`. |
| `--precision model\|fastest\|exact` | The session's precision. Default `model`. |
| `--batch <n>`, `--seq <n>` | The rows' shape. Default: 32 rows, or the model's `max_batch` if fewer; the longest reference case that fits the model's `max_seq`. The npu backend refuses that default. Both flags must be the loaded artifact's `fixed_batch` and `fixed_seq`. The token-id MiniLM seal (`openvino-f16`) is `--batch 1 --seq 128`, and one library frame is one `benchmark_app` request of `[1, 128]`. Mixed rows on that frame cycle every fitting case through its own `[1, 128]` request. The flag stays `--batch 1`. |
| `--rows mixed\|dense` | The token rows (Token rows, below). `mixed`: the reference cases that fit `seq`, cycled and padded. When the frame batch is 1, that is one frame per fitting case, not case 0 alone. `dense`: every row a case of at least `seq` tokens, cut to `seq`, so all `batch` x `seq` tokens are live and packing skips none. Default `mixed`. |
| `--cpus <list>` | Processors to run on, as `0-15` or `0-7,16-23` (Linux). The tool pins itself to them before it starts the library, sets `TURBO_CPU_THREADS` to their count (docs/cpu.md), and gives TEI's container the same processors, with MKL a thread per physical core and rayon one per processor (below). Default: unpinned. |
| `--warmup <n>`, `--iterations <n>` | Untimed runs, then timed runs. Default 20 and 200. |
| `--repo <dir>` | The git working tree the library was built from; its commit must be the tool's build commit (Provenance). Default: the one the tool was built in. |
| `--out <dir>` | Where the record goes. Default `<repo>/benchmarks/records`. |
| `--tei-image <name@sha256:…>`, `--tei-model <dir>` | text-embeddings-inference: its image, and the model in the upstream layout (the directory `turbo-bundle fetch` fills). |
| `--tei-bin <path>` | TEI's router built natively, run in place of an image: for metal, whose GPU no container reaches (Reference programs). Goes with `--tei-model`, not `--tei-image`. |
| `--no-tei` | TEI is not run; the record says so. |
| `--mlx-model <dir>` | MLX on the machine's Python, for metal: the model in the upstream layout, `config.json` and the loaded artifact as `model.safetensors` (Reference programs). |
| `--no-mlx` | MLX is not run; the record says so. |
| `--tei-nsys <dir>` | Nsight Systems' command-line target directory (`target-linux-x64`), mounted into TEI's container to trace its requests' GPU kernels (cuda; "TEI's kernel time", below). |
| `--tei-nsys-libs <dir>` | Libraries the nsys command line needs that TEI's image lacks, built for the image's glibc (`libelf.so.1`, say), mounted beside it. |
| `--nsys-importer <path>` | The host's `QdstrmImporter`, where the nsys in the container leaves only its raw stream (`.qdstrm`) and the host's nsys does not import it itself. |
| `--tensorrt-image <name@sha256:…>` | NVIDIA's TensorRT container. |
| `--tensorrt-inputs <ids,mask[,types]>` | The ONNX inputs, in that order, each of `[A-Za-z0-9_.]+` and neither `.` nor `..` (each names a file and a part of trtexec's lists); two for a graph that takes no token types (an XLM-RoBERTa export). Default `input_ids,attention_mask,token_type_ids`. |
| `--tensorrt-input-dtype int64\|int32` | Their element type. Default `int64`. |
| `--tensorrt-warmup-ms <n>` | trtexec's `--warmUp`. Default 1000. |
| `--trtexec <path>` | trtexec inside the image. Default `trtexec`. |
| `--tensorrt-bin <path>` | trtexec installed on the machine, run in place of an image: for a Jetson, whose TensorRT is JetPack's (Reference programs). In place of `--tensorrt-image`; `--trtexec` is refused with it. |
| `--no-tensorrt` | TensorRT is not run; the record says so. |
| `--openvino-image <name@sha256:…>` | An OpenVINO container with `benchmark_app` (levelzero, and npu on Linux). |
| `--openvino-bin <path>` | `benchmark_app` installed on the machine, in place of an image. For npu, when the container cannot see the NPU driver. The record pins the file as `benchmark-app@sha256:<its SHA-256>` and writes the command with `<benchmark-app>`. |
| `--openvino-inputs <ids,mask[,types]>`, `--openvino-input-dtype int64\|int32` | As for TensorRT, for benchmark_app. Default `input_ids,attention_mask,token_type_ids` and `int64`. |
| `--openvino-accel <path>` | The NPU device node handed to the OpenVINO container. Default `/dev/accel/accel0`. For npu with `--openvino-image`. Refused for any other backend, and refused with `--openvino-bin` (the host binary is not given a node path). Several NPUs are still refused: `-d NPU` is OpenVINO's first device, and there is no per-device index. |
| `--benchmark-app <path>` | `benchmark_app` inside the image. Default `benchmark_app`. Refused with `--openvino-bin`. |
| `--no-openvino` | OpenVINO is not run; the record says so. |
| `--work <dir>` | Scratch for trtexec's and benchmark_app's input files. Default the system's temporary directory. |

Every reference program the tool knows for the device's backend must be
named or disabled; leaving one out is an error, checked before anything
is measured, so a record never omits
a program silently. `turbo-bench check <record.json>...` parses records
and says whether each backs SUPPORTED for its own cell in this build.

On an RTX 4080, with the toolkit in `/usr/local/cuda` and both images
pulled, from a clean checkout of a commit pushed to origin:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID TURBO_CUDA_ROOT=/usr/local/cuda cargo run --release -p turbo-bench --features cuda -- record \
    --bundle all-minilm-l6-v2/ --device cuda --precision model \
    --tei-image ghcr.io/huggingface/text-embeddings-inference@sha256:<digest of the 89-* image> \
    --tei-model upstream/ \
    --tensorrt-image nvcr.io/nvidia/tensorrt@sha256:3b127f45630cd56bf43d2ef70d7f50a7ee37e42bda4ba11adaaa069af2098125
```

That TensorRT image is NVIDIA's `26.08-py3`, with trtexec 11.2.1. Its
F16 build needs the bundle's `onnx-f16` artifact (TensorRT, below), so
the bundle must be made from a recipe that has it.

On a CPU, TEI's CPU image against the library on the same processors
and threads. On a Ryzen 9 9950X3D the CCD with the stacked cache is the
one CPU 0 is on; `cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list`
names its 16 threads (`0-7,16-23` as Linux usually numbers them: CPU
`n` and `n + 16` are one core's two threads). `--cpus 0-31` gives both
sides all 32:

```
cargo run --release -p turbo-bench -- record \
    --bundle all-minilm-l6-v2/ --device cpu --precision model --cpus 0-7,16-23 \
    --tei-image ghcr.io/huggingface/text-embeddings-inference@sha256:<digest of the cpu-* image> \
    --tei-model upstream/
```

The committed CPU records, made this way on a Ryzen 9 9950X, are listed
with their times in docs/cpu.md ("Benchmark records").

On an Intel Arc GPU, with Level Zero installed, one Intel GPU listed,
and both images pulled:

```
cargo run --release -p turbo-bench --features levelzero -- record \
    --bundle all-minilm-l6-v2/ --device levelzero --precision model \
    --tei-image ghcr.io/huggingface/text-embeddings-inference@sha256:<digest of the cpu-* image> \
    --tei-model upstream/ \
    --openvino-image openvino/ubuntu24_dev@sha256:<digest>
```

On intel-npu the token-id MiniLM seal (`openvino-f16`), with the `npu`
feature. The published shape is `--batch 1 --seq 128`: one library frame
is one `benchmark_app` request of `[1, 128]`. The tool refuses a run
that omits those flags. Do not copy `--seq 256` or a batch of 32 from a
GPU record, and do not raise `--batch` to the case count: the graph is
not that shape. Mixed rows (the default) on this frame run every
reference case that fits 128, each padded to 128 in its own `[1, 128]`
request. OpenVINO times that same set, one request per case.
`--precision model` and `--precision fastest` are two cells
at that shape. A record of one does not fill the other. The product
path is the Level Zero graph extension and `FORMAT_OPENVINO_IR`.
`benchmark_app` is the reference control and is given the static IR
(`-m openvino/model.xml`).

Two ROWS_MIXED records are committed at `bc15354`, measured at
library commit `99c9264`, cases 0 through 7, `live_tokens` 181,
`computed_tokens` 1024, `INPUT_TOKEN_IDS`, `DTYPE_F16`, library
version `0.1.0`, `machine.os` windows, driver Level Zero
`0.15.21738`, on Windows Arrow Lake (`Intel(R) AI Boost`, arch
`arl-npu`):
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json`
(library p50 30.2244 ms, 261.2454192860806 rows/s; OpenVINO IR p50
30.22 ms; `speed_ratio` 1.0001455989410986) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json`
(library p50 29.9935 ms, 262.28463787892775 rows/s; OpenVINO IR p50
30.259999999999998 ms; `speed_ratio` 0.9911929940515533). TEI was
`--no-tei`. Both name `TURBO_NPU_GRAPH_FORMAT=NGRAPH_LITE` and
`TURBO_NPU_GRAPH_INPUT=INPUT_TOKEN_IDS`. `conformance.min_cosine` is
0.999996097954919. Each file is eight `[1, 128]` frames, one per
fitting case. `conformance.rows` is 16 and `rows.cases.len()` is 8,
so eight reference cases fit seq and the rows list all eight.
`is_for` matches. `falls_short` is none, so they back SUPPORTED
(The SUPPORTED rule). `decide_embedded` sets `MODEL` and `FASTEST`
to SUPPORTED on a Windows build of library `0.1.0` whose device
arch is `arl-npu` and whose graph format is `NGRAPH_LITE`. The
library p50 is the sum of the eight frames, about 30 ms. Another
arch and a build whose OS is not windows stay EXPERIMENTAL with no
record for the cell.

The `NATIVE` cells of the same device, which a load on AI Boost
creates (docs/npu.md), are backed by two ROWS_MIXED MiniLM records of
the same IR measured at library commit `db05141`, cases 0 through 7,
`TURBO_NPU_GRAPH_FORMAT=NATIVE`, `conformance.min_cosine`
0.999996097954919, OpenVINO measured on the same frames:
`benchmarks/records/arl-npu.npu.native.embed.model.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`
(library p50 30.0209 ms; OpenVINO IR p50 30.08 ms; `speed_ratio`
0.9980352393617021) and
`benchmarks/records/arl-npu.npu.native.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`
(library p50 29.9576 ms; OpenVINO IR p50 30.1 ms; `speed_ratio`
0.9952691029900333). `decide_embedded` sets `MODEL` and `FASTEST` to
SUPPORTED on a Windows build of library `0.1.0` whose device arch is
`arl-npu` and whose graph format is `NATIVE`.

Two ROWS_DENSE records of the same IR are committed at `00aa734`,
measured at library commit `febfed530`, case 8, and are reference
evidence only. `Record::is_for` requires `ROWS_MIXED`, so they do
not bind:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.all-minilm-l6-v2-da08a0f9.febfed530b66.json`
(library p50 3.9668 ms, about 252.93 rows/s; OpenVINO IR p50 3.82 ms;
`speed_ratio` about 1.038) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.all-minilm-l6-v2-da08a0f9.febfed530b66.json`
(library p50 3.97 ms, about 251.27 rows/s; OpenVINO IR p50 3.87 ms;
`speed_ratio` about 1.026). The prior compile blocker was IR
serialized API 8.1 against expected 8.2, with NPU-VCL returning
`ZE_RESULT_ERROR_INVALID_NULL_POINTER`. That mismatch is resolved for
these cells: `benchmark_app` compiled `-m openvino/model.xml` with
OpenVINO nightly 2026.5.0 (`2026.5.0-23311-786052d995f`). The binding
driver string is the Level Zero version the records report,
`0.15.21738`. Docs for the
device and the host-only CI job are in docs/npu.md.

For `bge-small-en-v1.5`, `bge-base-en-v1.5`, and `bge-large-en-v1.5` on
the same token-id seal (`openvino-f16`) at `--batch 1 --seq 128`, twelve
arl-npu speed records are committed at `e56bb0b`, `de964e7`, and
`15631ce`, measured at library commits `ab1d3d9`, `e56bb0b`, and
`de964e7` respectively. Each model has two ROWS_MIXED records (`MODEL`
and `FASTEST`) and two ROWS_DENSE records (reference evidence only).
Settings are `TURBO_NPU_GRAPH_FORMAT=NGRAPH_LITE` and
`TURBO_NPU_GRAPH_INPUT=INPUT_TOKEN_IDS`. The npu backend has no EXACT
tier, so no EXACT records exist.

`bge-small-en-v1.5` (`BAAI/bge-small-en-v1.5`), committed at `e56bb0b`,
measured at library commit `ab1d3d9`, cases 0 through 7, `live_tokens`
181, `computed_tokens` 1024, `INPUT_TOKEN_IDS`, `DTYPE_F16`, library
version `0.1.0`, `machine.os` windows, driver Level Zero `0.15.21738`,
arch `arl-npu`:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`
(library p50 54.4216 ms, 146.85366167535852 rows/s; OpenVINO IR p50
54.52 ms; `speed_ratio` 0.9981951577402787) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`
(library p50 54.080499999999994 ms, 147.55331292554203 rows/s; OpenVINO
IR p50 54.52 ms; `speed_ratio` 0.9919387380777694). `conformance.min_cosine`
is 0.9999971877963036. Two ROWS_DENSE records of the same IR, case 8,
do not bind:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`
(library p50 6.9042 ms, 145.07147236228872 rows/s; OpenVINO IR p50 6.87
ms; `speed_ratio` 1.0049781659388646) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`
(library p50 6.9062 ms, 144.6802901968325 rows/s; OpenVINO IR p50 6.87
ms; `speed_ratio` 1.005269286754003).

`bge-base-en-v1.5` (`BAAI/bge-base-en-v1.5`), committed at `de964e7`,
measured at library commit `e56bb0b`, cases 0 through 7, `live_tokens`
181, `computed_tokens` 1024, `INPUT_TOKEN_IDS`, `DTYPE_F16`, library
version `0.1.0`, `machine.os` windows, driver Level Zero `0.15.21738`,
arch `arl-npu`:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`
(library p50 107.0687 ms, 74.21637779379553 rows/s; OpenVINO IR p50
107.20000000000002 ms; `speed_ratio` 0.9987751865671641) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`
(library p50 107.27069999999999 ms, 73.764727686881 rows/s; OpenVINO IR
p50 107.15999999999998 ms; `speed_ratio` 1.0010330347144458).
`conformance.min_cosine` is 0.999987270221037. Two ROWS_DENSE records
of the same IR, case 8, do not bind:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`
(library p50 13.5734 ms, 73.17402007639001 rows/s; OpenVINO IR p50 13.5
ms; `speed_ratio` 1.005437037037037) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`
(library p50 13.606200000000001 ms, 72.94838857739117 rows/s; OpenVINO
IR p50 13.58 ms; `speed_ratio` 1.0019293078055966).

`bge-large-en-v1.5` (`BAAI/bge-large-en-v1.5`), committed at `15631ce`,
measured at library commit `de964e7`, cases 0 through 7, `live_tokens`
181, `computed_tokens` 1024, `INPUT_TOKEN_IDS`, `DTYPE_F16`, library
version `0.1.0`, `machine.os` windows, driver Level Zero `0.15.21738`,
arch `arl-npu`:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`
(library p50 323.12330000000003 ms, 24.681533098611542 rows/s; OpenVINO
IR p50 322.96 ms; `speed_ratio` 1.0005056353728017) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`
(library p50 320.53249999999997 ms, 24.864098355112777 rows/s; OpenVINO
IR p50 322.86 ms; `speed_ratio` 0.9927909930000618).
`conformance.min_cosine` is 0.9996791858674714. Two ROWS_DENSE records
of the same IR, case 8, do not bind:
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`
(library p50 41.6858 ms, 23.55128093002972 rows/s; OpenVINO IR p50
40.59 ms; `speed_ratio` 1.0269967972406997) and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`
(library p50 40.89340000000001 ms, 24.2899285709714 rows/s; OpenVINO IR
p50 40.32 ms; `speed_ratio` 1.0142212301587303).

Windows, where a container cannot see the NPU driver. `--rows mixed` is
the default. It cycles every fitting case. Repeat with `--precision
fastest` for the other cell. The files already in
`benchmarks/records/` for these cells are that pass, committed at
`bc15354`:

```
cargo run --release -p turbo-bench --features npu -- record --bundle <bundle> --device npu --precision model --batch 1 --seq 128 --rows mixed --no-tei --openvino-bin <benchmark_app>
```

Linux. The container is given `/dev/accel/accel0` unless
`--openvino-accel` names another node:

```
cargo run --release -p turbo-bench --features npu -- record \
    --bundle all-minilm-l6-v2/ --device npu --precision model \
    --batch 1 --seq 128 \
    --tei-image ghcr.io/huggingface/text-embeddings-inference@sha256:<digest of the cpu image> \
    --tei-model upstream/ \
    --openvino-image openvino/ubuntu24_dev@sha256:<digest>
```

## Provenance

A record names the commit the library was built from, and the tool
refuses to make one unless that name is true.

When the tool is built, `bench/build.rs` runs `git rev-parse HEAD` and
`git status` in the tree it is built in, and compiles in the commit and
the tree's changes (the same exemption as step 2 below). It is run
again whenever HEAD, the branch HEAD names or `packed-refs` moves (found
with `git rev-parse --git-path`, so a worktree, whose `.git` is a file,
works), and whenever anything under `core/`, `include/`, `bench/` or
`benchmarks/`, or the workspace's `Cargo.toml` or `Cargo.lock`, changes,
or any path in the changes it found: what it compiled in is never older
than the binary, and a build of a dirty tree runs again when the tree
is put back. Only paths that exist are handed to cargo (a missing one
reads as changed on every call): a branch that is only in `packed-refs`
is watched through its directory, where its next commit writes it.

Then, with git, in `--repo`, before measuring and again before writing:

1. `git rev-parse --show-toplevel`: it is a working tree.
2. `git status --porcelain=v1 --untracked-files=all
   --ignore-submodules=none` lists nothing but new, untracked files
   under `benchmarks/records/` or `benchmarks/static/`: no change, staged or not, and no
   untracked file git does not ignore. New records are left out because
   they are not what is measured, so several can be made before they are
   committed; a committed record changed or deleted is a change like any
   other.
3. `git rev-parse --verify HEAD^{commit}` is the commit.
4. `git remote get-url origin`: there is an origin.
5. `git for-each-ref --contains <commit> refs/remotes/origin/` lists at
   least one branch, other than `origin/HEAD`. These are the refs the
   last push or fetch left; the tool does not reach the remote. The
   branches are recorded in `library.pushed_to`.

The two checks, before and after, must give the same answer. Before
measuring, the commit must also be the one the tool was built from, and
the build's tree must have had no changes; otherwise the library in the
tool is not the commit the record would name. So the tool is run with
`cargo run` from the clean, pushed tree, which builds it from that
commit first.

## The record

A sample. Its figures are from a run of an earlier build of
`turbo-bench record` on the CPU backend, with the small bundle in
`testdata/`, TEI disabled, and `--repo` a scratch repository pushed to a
local origin. The tool now refuses both that bundle and that repository,
so the commit names nothing in this repository; `manifest_sha256` is the
small bundle's as it is now.

```json
{
  "record_version": 1,
  "recorded_at": "2026-09-25T00:25:23Z",
  "machine": { "arch": "x86_64", "host_cpu": "Intel(R) Xeon(R) Processor @ 2.10GHz", "os": "linux" },
  "device": {
    "backend": "cpu", "kind": "DEVICE_CPU", "name": "Intel(R) Xeon(R) Processor @ 2.10GHz",
    "vendor": "GenuineIntel", "driver_version": "", "runtime_version": "", "memory_total": 16877465600
  },
  "library": {
    "version": "0.1.0", "build": "0.1.0 cpu",
    "commit": "2547f28967c52eed949ebe432f20a2c1a71f6157", "pushed_to": ["origin/main"]
  },
  "task": "TASK_EMBED",
  "precision": "PRECISION_MODEL",
  "compute_dtype": "DTYPE_F32",
  "bundle": {
    "model_id": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1",
    "manifest_sha256": "273ee3dfe946989a27a68e37d58e1dd7bc537c06b404075279f02a1b640b91f7",
    "artifact_sha256": "c258bffc3c37afc5a8b12324c0d29b81d31738fbf72183ade9c52c0d68e06180",
    "tokenizer_sha256": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"
  },
  "rows": {
    "kind": "ROWS_MIXED", "batch": 32, "seq": 64, "live_tokens": 621,
    "cases": [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4],
    "sha256": "b7abcfa07e539dd88d3f5b08d06f184e065c3b6789163a9b2d0be45d3c1fedde"
  },
  "timing": {
    "warmup": 20, "iterations": 200, "p50_ms": 3.833206, "p99_ms": 3.950523,
    "mean_ms": 3.6571804100000027, "min_ms": 3.241942, "max_ms": 4.662617,
    "rows_per_second": 8749.762009891207, "computed_tokens": 621
  },
  "conformance": { "rows": 41, "min_cosine": 0.999999999999992, "max_abs_diff": 8.940696716308594e-8 },
  "references": [
    {
      "name": "text-embeddings-inference", "role": "end_to_end", "pinned": "", "version": "",
      "commands": [], "procedure": "", "measured": null,
      "not_run": "disabled on the command line (--no-tei)"
    }
  ],
  "speed_ratio": null,
  "speed_reference": null
}
```

The tool writes it with serde_json's pretty printer: two-space indent,
every object member and every array element on a line of its own. Here
most objects and `cases` are folded onto fewer lines. Every
field is required, and an unknown one is an error, but for three the
tool has always written since they were added and records made before
may lack: `rows.kind`, read as `ROWS_MIXED` (then the only rows), and
`timing.computed_tokens` and `measured.computed_tokens`, read as null.
`device.clock` is written only where the clock was read.

| Field | Meaning |
|---|---|
| `record_version` | 1. |
| `recorded_at` | When the measurement finished, UTC. |
| `machine.arch` | `turbo_device_info.arch` of the device: the label the record is filed under (`rtx4080`, `x86_64`). |
| `machine.host_cpu` | The CPU device's name, for context; empty in a build that lists no CPU. |
| `machine.os` | The operating system the tool was built for (`std::env::consts::OS`): part of the cell's key. |
| `device.*` | `turbo_device_info`: backend, kind as `DEVICE_*`, name, vendor, driver and runtime versions, total memory. |
| `device.clock` | Present only where `turbo-bench` can read the GPU clock: on levelzero on Linux, from the xe driver's `min_freq`, `max_freq` and `act_freq` (MHz) under `/sys/class/drm/card<N>/device/tile0/gt0/freq0`, when the machine has exactly one Intel GPU (PCI vendor `0x8086`, under xe or i915) and that GPU is under xe: the files do not say which device was measured, so with a second Intel GPU there is no reading. Every `turbo-bench` record builder (`record`, `ranges`, `qa`, `rerank`, `static`, `postag`, `tag`, `lattice` and `grammar`) reads `before` just before its first timed run and `after` just after its last, outside the timed loop, each as `min_mhz`, `max_mhz` and `act_mhz`; the modes that run on levelzero (`record`, `ranges`, `qa` and `rerank`) therefore carry `device.clock` there, while the CPU-only modes and `analysis/eval` omit it. A pinned clock reads `min_mhz` = `max_mhz`; an `act_mhz` below it says the GPU ran slower, and 0 that it was idle at that instant (the xe driver reads 0 then). Absent on every other backend and in a record made before the field. |
| `library.version` | The version number at the start of `turbo_version()`. |
| `library.build` | `turbo_version()` whole: the version and the backends linked. |
| `library.commit`, `.pushed_to` | See Provenance. |
| `library.settings` | What changed what the backend ran, as `NAME=value`, in this order and each once: the environment variables that were set, `TURBO_CPU_THREADS` on cpu; `TURBO_CUDA_TILE`, `TURBO_CUDA_SK_STEPS`, `TURBO_CUDA_ATTENTION`, `TURBO_CUDA_CUBLAS`, `TURBO_CUDA_LAYER_NORM`, `TURBO_CUDA_POOL`, `TURBO_CUDA_TF32`, `TURBO_CUDA_F16_ACCUMULATE`, `TURBO_CUDA_GELU`, `TURBO_CUDA_RESIDUAL`, `TURBO_CUDA_PRODUCT`, `TURBO_AUTOTUNE` and `TURBO_AUTOTUNE_BUDGET_MS` on cuda, levelzero and metal; then, on cuda, always, and on levelzero and metal where the session reports a choice (on metal, a session whose linear layers have more than one path, as at FASTEST), what the session reported of its kernels (`turbo_session_info`, docs/autotune.md): `TURBO_CUDA_TUNED`, `TURBO_LEVELZERO_TUNED` or `TURBO_METAL_TUNED`, where the choices came from (`default`, `forced`, `measured` or `cache`), and `TURBO_CUDA_CHOICES`, `TURBO_LEVELZERO_CHOICES` or `TURBO_METAL_CHOICES`, the choices themselves, whatever the environment said. Setting the CHOICES variable to a record's value runs the same kernels again. On Hailo-10H, `TURBO_HAILO_EXECUTION_MODE` reports the execution mode held by the session. On npu, always, `TURBO_NPU_GRAPH_FORMAT` (`NGRAPH_LITE` or `NATIVE`, the format the device selected; an environment variable does not change it) and `TURBO_NPU_GRAPH_INPUT` (`INPUT_TOKEN_IDS` or `INPUT_EMBEDDINGS`, the loaded artifact's; setting the variable to it loads the same artifact again). An npu record that omits either does not parse. `INPUT_EMBEDDINGS` with a `speed_ratio` does not parse. Empty when nothing was set on a backend that reports no choices, or in a record made before the field was; a record made before the choices has only the variables. |
| `task`, `precision` | `TASK_EMBED`; `PRECISION_*` as the session asked. |
| `compute_dtype` | `DTYPE_*` as `turbo_session_get_info` reported it. `DTYPE_I8` has a minimum cosine of 0.93 against the F32 reference. |
| `bundle.*` | `turbo_model_info`: model id and revision, and the manifest, artifact and tokenizer hashes. |
| `rows` | `kind`, `ROWS_MIXED` or `ROWS_DENSE` (`--rows`); the shape; `live_tokens`, the mask's ones across the measured rows, which for dense rows must be `batch` x `seq`; the reference case each row is (one per row of the batch, or one per frame when `batch` is 1 and the pass cycles every fitting case); and the hash of the rows (below). |
| `timing` | The library: `warmup` untimed runs, then `iterations` timed ones, each a pass over the rows (`turbo_embed_write_tokens`, `turbo_session_run`, `turbo_result_read` of every vector and `turbo_result_release`), timed from the host. A batch-1 mixed cycle's pass is one embed per fitting case. Nearest-rank p50 and p99, mean, min, max, and rows per second over the timed runs' wall time. `computed_tokens`: cpu, cuda and levelzero count each row through its last live token. NPU and Hailo require the logical padded count, one fixed sequence per row, including one row per fitting case in a batch-1 mixed cycle. A verified Hailo-10H run with 32 rows of 128 reports 4,096 logical padded positions. The device processes 8,192 positions because verification submits each row twice. |
| `conformance` | Vectors compared with the bundle's fp32 reference on this device, through the C interface: each reference case no longer than `seq` alone, as a batch of one at its own length, then every measured row of the pass that is its case whole. A batch-1 mixed cycle measures one row per fitting case. A dense row cut to `seq` has no reference vector; it must give, within the dtype's tolerance, what it gives alone, or the tool stops with an error. The lowest cosine, in [-1, 1], and the largest absolute difference, not negative. |
| `references[]` | Each reference program the tool knows for the backend: `name` and `role`, which are `text-embeddings-inference` and `end_to_end`, `tensorrt` and `kernel`, `openvino` and `kernel`, `hailort` and `kernel`, or `mlx` and `kernel` (any other pair is refused), `pinned` (the image as `name@sha256:<64 hex>`, the name of `[a-z0-9][a-z0-9._/:-]*`; empty only when disabled before one was named), `version` (as the program reported it), `commands` (every external command, as its argv, host paths as placeholders: Reference programs), `procedure` (what the tool did around them), and either `measured` (`iterations`, `p50_ms`, `p99_ms`, `rows_per_second`, `min_cosine` against the reference when the program returns vectors, and `computed_tokens`, the token positions it computed per run, null when that cannot be known) or `not_run` with the reason. Every `computed_tokens` lies between `rows.live_tokens` and the padded pass (one frame is `batch` x `seq`; a batch-1 cycle is one frame per case). |
| `speed_ratio` | `timing.p50_ms` over the p50 of the fastest measured reference, named in `speed_reference`; both null when none was measured. The core recomputes it and refuses a record where it differs. |

### Token rows

The rows are the bundle's reference cases (`reference.file`'s `ids` and
`lengths`), in case order, those no longer than `seq`, repeated until
`batch` rows are full; each is padded to `seq` with the tokenizer's pad
id and mask 0, and every type is 0. Their hash is SHA-256 of the bytes
`turbo-bench rows 1`, a NUL, `batch` and `seq` as little-endian u32,
then the ids, the mask and the types as little-endian i32, row-major:
exactly what `turbo_embed_write_tokens` is given. Every reference program
is given the same rows.

A frame whose batch is 1 holds one case, so filling that batch and
stopping would measure case 0 only. The npu graph is that frame
(`fixed_batch` 1). Mixed rows there do not raise `--batch` to the case
count. Every reference case that fits `seq` is padded to `seq` and run
in its own `[1, seq]` frame, in case order. One library pass is those
frames in order. `rows.batch` stays 1 and `rows.cases` lists every case.
The hash header's `batch` stays 1 and the payload is every frame's ids,
mask and types in order. OpenVINO is the same set: one `benchmark_app`
request of `[1, seq]` per case, inputs under `frame-<n>`, and the
record's p50 and p99 are the sums of those requests' percentile
latencies. A wider batch is unchanged: one frame, the cases cycled
until it is full. Dense rows are unchanged.

Those are the mixed rows, the default: short and long texts together,
as a server sees them, so most of the batch is padding, which the
library packs away and a kernel on the padded shape computes. With
`--rows dense`, every row is a reference case of at least `seq` tokens
(the long cases), in case order, repeated until the batch is full. A
case longer than `seq` is its text encoded again through
`turbo_tokenizer_encode` with the bundle's template, its prompt role,
`TURBO_TRUNCATE_MODEL` and `max_tokens` `seq`: cut the way the bundle
truncates, so the row is exactly `seq` tokens. The batch then has
`batch` x `seq` live tokens and no padding. Without `--seq` it is the
longest case that fits the model, as for mixed rows, and no case is cut;
a `--seq` longer than every case is refused. The hash is made the same
way, and TEI, TensorRT and OpenVINO are given these rows.

Only a mixed record backs a capability and its `speed_ratio`, since
mixed rows are what a server sees; a dense record is committed and
parsed like any other, as reference evidence for the kernels, and backs
nothing.

### What each time covers

The figures side by side are not the same span, and a record should be
read with that in mind:

- **The library** (`timing`): write the token rows
  (`turbo_embed_write_tokens`), run (`turbo_session_run`), and read every
  vector into host memory (`turbo_result_read`, `turbo_result_release`),
  through the C interface, in the tool's process.
- **text-embeddings-inference** (`measured`, end to end): one HTTP
  request with the rows as token ids, from sending it to reading the
  whole response: TEI decodes the ids and tokenizes them again, queues
  and batches the inputs, runs the forward pass, pools, and writes the
  vectors as JSON, and the loopback carries it. Its own headers split
  that up; `procedure` gives their p50 and p99 (below), but none of
  them is the request's compute. `x-inference-time` is, for each input,
  the time of the backend batch it ran in, and the header their mean:
  TEI queues a request's inputs one at a time and its batcher takes
  whatever has arrived, so one request can run as several batches in
  turn (as of v1.8.3: `router/src/http/server.rs`, `core/src/infer.rs`,
  `core/src/queue.rs`). `procedure` gives how many batches the timed
  requests ran as, per request, and their mean size, from TEI's
  `/metrics`. Tokenization overlaps inference, so no difference of the
  headers is the compute alone either; TEI's compute is compared through
  a kernel-time profile (`kernel_time`, "TEI's kernel time", below).
- **TensorRT and OpenVINO** (`measured`, kernel): the model's graph
  alone, on the rows padded to the batch's `seq`, as the vendor's tool
  times it (trtexec: the inputs' copy to the GPU, the compute and the
  hidden states' copy back; benchmark_app: one inference request). The
  graph stops at the hidden states, so there is no pooling or
  normalization in it. On mixed rows that is a full `batch` x `seq` of
  work where the library computes only the live tokens; on dense rows
  the two do the same work.

Compare each side's per-run `computed_tokens` with `rows.live_tokens` to
see how much padding the count includes. The Hailo library count includes
one padded sequence per row. Hailo-10H verification submits each row twice,
and the timing includes both submissions.

- cpu, cuda and levelzero pack the rows (docs/cpu.md, docs/cuda.md,
  docs/levelzero.md): each computes a row's positions through its last
  live token and skips the padding after them, so for these rows the
  count is the live tokens.
- npu executes each compiled frame whole. The published cell's
  `--batch` and `--seq` are the artifact's `fixed_batch` and
  `fixed_seq`, so one frame is `batch` x `seq` (128 positions for one
  frame of the token-id MiniLM seal). A mixed pass on a frame of batch
  1 runs every fitting case, and `computed_tokens` is that many frames
  times `seq`. The zeros after the live tokens are computed.
- TensorRT and OpenVINO run the static `[batch, seq]` shape: `batch` x
  `seq` per request, whatever the mask says. On a batch-1 mixed cycle,
  OpenVINO runs one request per case and `computed_tokens` is every
  frame.
- TEI pads each batch it forms to that batch's longest input, or packs
  where it runs flash attention (`core/src/queue.rs` and each backend's
  `is_padded`, as of v1.8.3). With every row one length, dense rows,
  either way it is `batch` x `seq`. With rows of different lengths it
  depends on how TEI split the request (at most 8 inputs a batch with
  ONNX Runtime, 4 with candle on a CPU) and on the order the inputs
  reached its queue, which is not fixed, so it is null: unknown.

At 32 x 256 on MiniLM's mixed rows, 1,353 tokens are live: the library
computes 1,353 positions and TensorRT and OpenVINO 8,192. A time ratio
there is packed against padded work, not one kernel against another;
dense rows are where the kernels compare like for like. The tool prints
each side's p50 and p99 with its computed and live tokens when it writes
the record.

### TEI's kernel time

With `--tei-nsys` on cuda, the record's TEI reference also carries
`kernel_time`: the GPU time of its requests, as Nsight Systems traced
them (bench/src/tei/kernels.rs). The image has no profiler, so the tool
mounts the machine's nsys command line into the container, read-only,
and starts TEI's router under `nsys launch --trace=cuda`. The router
keeps the image's own library path. The profiled server is a second
container: the end-to-end timing runs first, in a container with no
profiler, which is removed before the profiled one starts. After the
same warm-up, the tool runs `nsys start` in the container and sends as
many /embed requests of the same rows, one at a time, leaving the GPU
idle for 50 ms after each. Then it runs `nsys stop` and reads the trace
on the host (`nsys stats --report cuda_gpu_trace --format csv`). Every
gap between two requests' activity is at least 50 ms, because the next
request goes out 50 ms after the last answer arrives. TEI's own host
work can pause the GPU that long inside a request on a loaded machine,
so a trace of n requests is cut at its n - 1 longest gaps, each of
which must be at least 50 ms. Every request is of the same rows, but
TEI's kernel count still varies a little between them (557 to 593 at
[32, 512] on bge-small), so each request's count must be within 25% of
their median. A cut in the wrong place leaves out a right one too, and
the two requests it merges launch about twice the kernels. A trace that
does not cut so is collected again.
Nsight Systems 2023.4's importer refuses long traces of TEI as events
out of order, and sometimes short ones too. So the requests are
collected 25 at a time, and a collection whose trace the host's tools
refuse, or that does not split into its requests, is taken
again, up to three times. The record's commands show each collection. `kernel_time` gives:

- `profiler`, as `nsys --version` names itself;
- `requests`, the number profiled;
- `p50_ms` and `p99_ms`, the per-request sum of kernel durations;
- `copy_p50_ms`, the per-request sum of memory copies and sets;
- `kernels_p50`, the kernels a request launched.

After each collection's requests the tool reads the GPU's SM clock
(`nvidia-smi --query-gpu=clocks.sm`), and the procedure gives the least
and the median. A kernel p50 longer than the end-to-end p50 is refused,
and the run records nothing: the kernels are part of the request, so a
longer time says the profiled requests did not run as the timed ones
did.

Measure end-to-end without a profiler. The first version of this
timed end-to-end in the same server it profiled, and
`nsys launch` tracing CUDA slowed every request. On an RTX 4080 SUPER
host, bge-small at [32, 512], the same commit, TEI's end-to-end p50 was
169.3 ms under the profiler and 35.2 ms without it. Its kernel p50 of
77.1 ms was longer than the unprofiled request. The measured cause is the
tracing: the same server ran about five times slower under it. That run
also left the GPU idle 250 ms between requests, which may have let its
clocks drop; no clock was read then, and the SM clock samples now show
it.
At 25 ms the gaps no longer told requests apart on that loaded host:
collections of 25 requests fell into 35 to 38 runs of activity.

This is the time the GPU spent in TEI's kernels. It leaves out
tokenization, queueing, launch gaps and the HTTP round trip. Read it
beside the library's `timing`, which covers a whole run through the C
interface, knowing that the library's figure includes host work this
one leaves out. On an RTX 4080 SUPER host with Nsight Systems 2023.4 in
`/usr/lib/x86_64-linux-gnu/nsight-systems` and TEI's Ubuntu 22.04 image,
the nsys command line needs a `libelf.so.1` built for glibc 2.35, and its
raw stream is imported with the host's `QdstrmImporter`:

```
... record --bundle bge-small-en-v1.5/ --device cuda --precision model \
    --tei-image ghcr.io/huggingface/text-embeddings-inference@sha256:<digest of the 89-* image> \
    --tei-model upstream/ --no-tensorrt \
    --tei-nsys /usr/lib/x86_64-linux-gnu/nsight-systems/target-linux-x64 \
    --tei-nsys-libs <dir with libelf.so.1> \
    --nsys-importer /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter
```

### Name

```
<machine>.<backend>[.<graph format or mode>].<task>.<precision>[-dense][.b<batch>].<model>-<manifest>.<commit>.json
```

`machine` is the arch label; for a CPU, the arch label, a dash and the
first 8 hex of the SHA-256 of the processor's name, since a CPU record
is filed under both (`core/src/cpu/mod.rs`). An npu record inserts the
graph format after the backend, `ngraph-lite` or `native`, so the two
formats do not share a file. A verified Hailo-10H record inserts its execution
mode after the backend so each mode has its own file. `task` and `precision` are the
enum names without their prefix, in lower case. `model` is the last part
of the model id, at most 32 characters, and shorter when needed to fit
the filename limit, whatever the device. `manifest` is the first 8 hex of the
manifest hash; `commit` the first 12 of the commit. Dense rows add
`-dense` after the precision, so a mixed and a dense record of one
commit have different names and both are kept. Batch 32 has no batch
component. Other batch sizes add `.b<batch>` after the precision and row
kind, for example `model.b1` or `model-dense.b8`. Every part is lower
case letters, digits and single dashes. The name must fit
`turbo_capability.benchmark`, 95 bytes; the tool refuses a longer one,
and the core refuses a record whose file name is not the one its
contents give. For example
`rtx4080.cuda.embed.model.all-minilm-l6-v2-<8 hex>.<12 hex>.json`, and
with dense rows `rtx4080.cuda.embed.model-dense.all-minilm-l6-v2-<8 hex>.<12 hex>.json`.

## Reference programs

| Backend | Program | Role | How it runs |
|---|---|---|---|
| cuda | TensorRT `trtexec` | kernel | NVIDIA's TensorRT container, or the machine's trtexec (`--tensorrt-bin`, a Jetson), on the bundle's ONNX file |
| cuda | text-embeddings-inference | end to end | its GPU image, over HTTP |
| cpu | text-embeddings-inference | end to end | its CPU image, over HTTP |
| levelzero | OpenVINO `benchmark_app` | kernel | an OpenVINO container, on the bundle's ONNX file, on the GPU |
| levelzero | text-embeddings-inference | end to end | its CPU image, over HTTP: the end-to-end baseline on that machine |
| npu | OpenVINO `benchmark_app` | kernel | an OpenVINO container with `-d NPU`, or `benchmark_app` on the machine (`--openvino-bin`) when the container cannot see the NPU driver |
| npu | text-embeddings-inference | end to end | its CPU image, over HTTP: the end-to-end baseline on that machine |
| metal | text-embeddings-inference | end to end | its router built natively with the Metal feature, over HTTP |
| metal | MLX | kernel | the BERT encoder written on MLX, run by the machine's Python on the same token rows (`--mlx-model`) |
| hailo | HailoRT `hailortcli` | kernel | native CLI on the same verified HEF and F32 embedding inputs (`--hailort-bin`), or explicitly disabled (`--no-hailort`) |
| any other | none yet | | a record of it backs nothing |

Images are pinned as `name@sha256:<64 hex>`, the name of lower-case
letters, digits and `._/:-`, starting with a letter or digit (so never
an option); a tag is refused. The tool
never pulls (`--pull never`, and `docker image inspect` first), so what
runs is what was fetched on purpose. Each command is recorded as run,
except that a host path in it is written as a fixed placeholder:
`<bundle>` for the bundle directory, `<work>` for the directory the
input files are written to, `<tei-model>` for the model directory TEI
serves, `<tei-bin>`, `<trtexec-bin>` and `<benchmark-app>` for a program
run from the machine. Records are published, and the operator's paths
say nothing about the measurement and may name a user. The command
executed has the real paths; only the recorded copy is rewritten. A
`not_run` reason names those directories the same way, and a home
directory in benchmark_app's own error is written as `<home>`. The core
refuses a record with `/home/`, `/Users/`, `C:\Users\` or `C:/Users/`
anywhere in its text, so one written by hand or by an older tool cannot
carry a home directory either. The machine label in a file name is the
device arch (`arl-npu` on Arrow Lake), not a hostname.

**TEI on Metal** is its router built from source with the Metal feature
(`cargo build --release -p text-embeddings-router -F metal` in TEI's
tree), since no container reaches a Mac's GPU. `--tei-bin` names the
binary; the record pins it as `text-embeddings-router@sha256:<its
SHA-256>` and gives the version `/info` reports. The tool starts it on
the loopback at a free port with the options the image gets
(`--model-id <tei-model>`, `--dtype`, `--pooling`,
`--max-client-batch-size`, `--max-batch-tokens`, `HF_HUB_OFFLINE=1`),
records the command with `<tei-bin>` for its path, checks and times it
as the image, and stops it when the run ends. It computes on the GPU, in
float32 or in float16 as the session's compute dtype asks. `--tei-bin` is
refused for any other backend, and with `--cpus`.

**MLX on Metal** is Apple's array framework, the fastest open path to a
Mac's GPU we know of, so it is the metal backend's kernel reference.
The tool writes its runner, `bench/reference/mlx_reference.py`, and the
measured rows (ids, mask and types) to a fresh directory under `--work`,
and runs `python3 -E <mlx-reference> --model <mlx-model> --dtype <float16
or float32> --pooling <mean or cls> --rows <work>/rows.json --warmup <n> --iterations <n>
--version 0.29.3 --out <work>/receipt.json`; the runner refuses an MLX
of another version (`MLX_VERSION` in `bench/src/mlx.rs`). The runner is `bench/metal-peers/mlx_bench.py`'s
encoder: every weight cast to the dtype it runs in (float16 at FASTEST,
float32 otherwise), `mx.fast` LayerNorm and attention, `mx.compile`d,
the bundle's pooling (the mean over the mask, or CLS, the first token's
state) and L2 normalization in F32. It runs the rows
as a padded batch, so `computed_tokens` is the padded pass. Its time is
host wall time, each run waited for with `mx.eval`: the encoder and
pooling, with the rows already on the device and the vectors not read
back, and no tokenization (the library's includes writing the rows and
reading the vectors). Its vectors of the last run are held against each
row's expected vector for `min_cosine`. The record pins the library the
kernels run from, `mlx@sha256:<SHA-256 of mlx/lib/libmlx.dylib>`, and
gives `mx.__version__` as the version. `procedure` gives MLX's min and
mean beside the p50 and p99 the record holds, the host's load averages
just before it ran, the SHA-256 of `mlx/lib/mlx.metallib` and of the
`mlx.core` module, and the runner's. The Python is the machine's
`python3`, with its user site packages, where pip puts MLX. `--mlx-model` must hold `config.json` and, as
`model.safetensors`, the artifact the device loaded, checked by its
hash; a bundle whose contract is not mean or CLS pooling with L2 is refused,
and so is a receipt whose pooling is not the bundle's.
MLX float16 is F16 throughout, LayerNorm included, a looser contract
than FASTEST's F32 residual stream and sums (docs/metal.md).

**TensorRT** builds an engine from one of the bundle's `FORMAT_ONNX`
artifacts, checked against its hash, and times the rows loaded from raw
files. The library never executes ONNX; a reference program may. A
bundle without the artifact the session's dtype needs gives a reference
with `not_run` saying so. The command:

```
docker run --rm --pull never --network none --gpus device=<ordinal> \
    --mount type=bind,src=<bundle>,dst=/bundle,readonly \
    --mount type=bind,src=<work>,dst=/work,readonly \
    <image> trtexec --onnx=/bundle/<onnx file> \
    --shapes=input_ids:<batch>x<seq>,attention_mask:<batch>x<seq>,token_type_ids:<batch>x<seq> \
    --loadInputs=input_ids:/work/input_ids.bin,attention_mask:/work/attention_mask.bin,token_type_ids:/work/token_type_ids.bin \
    --warmUp=<ms> --iterations=<iterations> --duration=0 --percentile=99 <precision flag>
```

For F32 the graph is upstream's (the artifact with no `compute_dtype`)
and the precision flag `--noTF32`, since the library computes F32 in
F32. For F16 and BF16 it is the artifact converted to that dtype
(`compute_dtype` `DTYPE_F16` or `DTYPE_BF16`, made by the bundle tool:
the MiniLM recipe's `onnx-f16`, docs/bundle.md) and the flag
`--stronglyTyped`, so every layer runs in the type the graph gives it.
TensorRT 11 removed weak typing, and with it `--fp16` and `--bf16`; a
strongly typed build is the same on TensorRT 10. `procedure` names the
file and the flag. An F16 TensorRT time in an older record, built with
`--fp16` on the F32 graph (weak typing), is not the same build as one
made with `--stronglyTyped` on the F16 graph, and its `procedure` says
which it was. When trtexec exits non-zero, failing to parse the graph,
build the engine or run it, the reference is `not_run` with its exit
code and its first `[E]` line, and the rest of the record is still
written; docker's own failure (exit code 125 to 127) stops the tool.
Otherwise the output must end in
`&&&& PASSED`; the version is its `TensorRT version:` line, p50 and p99
the summary's `Latency` median and `percentile(99%)` (the H2D copy, the
GPU compute and the D2H copy of one batch), the iterations its `Timing
trace has N queries`, and rows per second its `Throughput` times the
batch. Its GPU Compute Time median and p99 go in `procedure`. The ONNX
graph stops at the hidden states, so this time has no pooling or
normalization in it, and the library's has. `<ordinal>` is the CUDA
device ordinal the backend listed; docker's `--gpus device=` counts in
the driver's order, so the two agree when `CUDA_DEVICE_ORDER=PCI_BUS_ID`
is set for the tool. With more than one CUDA device listed, the tool
refuses to run a reference program on a GPU without it.

**trtexec on the machine.** Where TensorRT comes with the system and the
pinned container does not serve the GPU (a Jetson, whose TensorRT is
JetPack's and whose GPU the x86 container cannot reach), `--tensorrt-bin`
names the machine's trtexec and runs it in place of the container, with
the same arguments on the bundle's and the inputs' directories as they
are and the GPU as `--device=<ordinal>`. The record pins it as
`trtexec@sha256:<the binary's SHA-256>`, gives the version its
`TensorRT version:` line reports as for the container, records the
command with `<trtexec-bin>` for its path, and says in `procedure` that
it was the machine's own. `--tensorrt-bin` goes in place of
`--tensorrt-image`, not with it, and `--trtexec` (a path inside the
image) is refused with it. The command:

```
<trtexec-bin> --device=<ordinal> --onnx=<bundle>/<onnx file> \
    --shapes=... --loadInputs=input_ids:<work>/input_ids.bin,... \
    --warmUp=<ms> --iterations=<iterations> --duration=0 --percentile=99 <precision flag>
```

**text-embeddings-inference** serves the model directory in the upstream
layout. Its `tokenizer.json` must have the bundle tokenizer's hash and
its `model.safetensors` the loaded artifact's, and `config.json` must be
there; otherwise the reference is `not_run`. The command:

```
docker run --detach --rm --pull never --name turbo-bench-tei-<pid> [--gpus device=<ordinal>] \
    [--cpuset-cpus <list> --env OMP_NUM_THREADS=<c> --env MKL_NUM_THREADS=<c> --env RAYON_NUM_THREADS=<n>] \
    --publish 127.0.0.1::80 --env HF_HUB_OFFLINE=1 \
    --mount type=bind,src=<tei-model>,dst=/model,readonly <image> \
    --model-id /model --port 80 --dtype <float32|float16> --pooling <mean|cls|last-token> \
    --max-client-batch-size <batch> --max-batch-tokens <max(batch x seq, 16384)>
```

With `--cpus`, the bracketed options give the container the same
processors as the tool, and set every thread count TEI's CPU image
reads. `OMP_NUM_THREADS` and `MKL_NUM_THREADS`, for MKL's matrix
products, are `<c>`, the physical cores the list is on (the distinct
`physical_package_id` and `core_id` pairs under
`/sys/devices/system/cpu/cpuN/topology/`): MKL itself defaults to one
thread per core, since two on one core contend for its vector units,
and a thread per hardware thread would handicap it. `RAYON_NUM_THREADS`,
for candle's other operators, is `<n>`, the list's length; the image's
Dockerfile sets it to 8. The library runs `<n>` threads, one per
hardware thread: its kernels are written to share a core. So
`--cpus 0-7,16-23` on a Ryzen with two threads per core gives the
library 16 threads, and TEI `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`,
`RAYON_NUM_THREADS=16`. ONNX Runtime's intra-op threads
and the router's tokenization workers are counted from the processors
the container may use. Before starting it, the tool reads the image's
environment (`docker image inspect --format '{{json .Config.Env}}'`), and
`procedure` says what each side ran on: the CPU list and the library's
thread count, and TEI's CPU list and thread settings, noting any the
image set otherwise. Without `--cpus` the command is unchanged, and
`procedure` still gives the library's thread count and the thread
settings TEI had from its image.

Once it is started: `docker port` for the host port, `GET /health` until it answers
(at most 600 s, and never after the container stops), and `GET /info`
for its version and dtype. TEI takes rows as token ids but decodes them
to text and encodes that again without special tokens; the tool asks it
to do exactly that (`POST /decode` with `skip_special_tokens: false`,
then `POST /tokenize` with `add_special_tokens: false`) and records
`not_run` unless every row comes back as the same ids. Then `POST /embed`
with the batch's rows as ids (no padding), the bundle's normalization
and `truncate: false`, `--warmup` times untimed and `--iterations` times
timed, each from sending the request to reading the whole response: that
round trip is `measured`. The last response's vectors give `min_cosine`,
against the reference vector of a row that is its case whole, and the
library's vector of the row alone for a dense row cut to `seq`.

Each `/embed` answer also carries TEI's own timing, in whole
milliseconds (`router/src/lib.rs`, `impl From<ResponseMetadata> for
HeaderMap`, and the embed handler in `router/src/http/server.rs`, as of
v1.8.3): `x-total-time`, from the handler's start, the request body
already parsed, to the response headers being built, so without HTTP,
parsing the body or writing the JSON; and `x-tokenization-time`,
`x-queue-time` and `x-inference-time`, for a request of several inputs
the mean over its inputs of: the time from the input's own start to its
entering the queue, waiting behind the request's other inputs included
(`core/src/infer.rs`); its time in the queue; and the duration of the
backend batch it ran in. `procedure` gives the round trip's p50 and p99
and each header's p50 and p99 over the same timed requests, or that TEI
did not send one, and the tool's summary prints the `x-total-time` p50
beside the round trip. The tool also reads TEI's Prometheus `/metrics`
before and after the timed requests. Its batcher records the inputs
and the tokens of each batch it takes in `te_batch_next_size` and
`te_batch_next_tokens`, and a 0 in both each time it finds the queue
empty (`core/src/queue.rs`). With every row at least 2 tokens, no batch
has 1 token or fewer, so the tokens histogram's `le="1"` bucket counts
the empty polls; less those, the difference in `te_batch_next_size`
(`_count`, `_sum` and the buckets) gives the timed requests' inputs, how
many batches they ran as, per request, their mean size and how many fell
in each size bucket. What cannot be told that way, `procedure` says is
unknown: the batches without `te_batch_next_tokens` or with a row of 1
token, and all of it without `te_batch_next_size`, or when `/metrics`
could not be read before the timed requests after warmup requests had
run. The container is removed when the tool is done with
it. TEI has no BF16 dtype; a BF16 session
records it as `not_run`. So does an F16 session when TEI's container
gets no `--gpus`, which today is every device but a CUDA one (a native
TEI on Metal would have its own runner): its CPU image computes
float16 in software, many times slower than its own float32, so that
row would time the emulation.

The command gives no `--auto-truncate`. In TEI's router
(`router/src/main.rs`) it is a bare flag through 1.8, so a value after
it is a stray argument and the router exits; from 1.9 it takes a value
and defaults to true. Either way it only sets the default for a request
that does not say, and every `/embed` request here says `truncate:
false`, so an over-long row is an error, never cut.

**OpenVINO** compiles the bundle's `FORMAT_ONNX` artifact, checked
against its hash, for the Intel GPU with `benchmark_app`, and times the
rows loaded from raw files, one synchronous request at a time, as the
library runs. A bundle with no ONNX artifact gives a reference with
`not_run` saying so. The command:

```
docker run --rm --pull never --network none --device /dev/dri --group-add <render gid> \
    --mount type=bind,src=<bundle>,dst=/bundle,readonly \
    --mount type=bind,src=<work>,dst=/work,readonly \
    <image> benchmark_app -m /bundle/<onnx file> -d GPU -hint latency -api sync -nireq 1 \
    -niter <iterations> \
    -shape input_ids[<batch>,<seq>],attention_mask[<batch>,<seq>],token_type_ids[<batch>,<seq>] \
    -i input_ids:/work/input_ids.bin,attention_mask:/work/attention_mask.bin,token_type_ids:/work/token_type_ids.bin \
    -infer_precision <f32|f16> -latency_percentile <50|99>
```

`<render gid>` is the group of the first `/dev/dri/renderD*` node, so
the container's user may open it. benchmark_app reports one latency
percentile per run, so the command runs twice, the same but for
`-latency_percentile`, 50 then 99; both are recorded. Each run makes
one untimed first inference (benchmark_app's warm-up, which it does not
let a count be set for), then `-niter` timed ones. From its report
(`[ INFO ]` lines, as its Python and C++ forms print them): the version
is the `Build` line under `OpenVINO:`; p50 is the first run's `Median`
and p99 the second run's `99 percentile`, in the `Latency` block
(microseconds when the average is under a millisecond, converted); the
iterations its `Count`; rows per second the first run's count times the
batch over its `Duration`. Its `Average` and `Throughput` go in
`procedure`. The two runs must report the same version and count, and
the second a p99 no lower than the first's median, or the tool stops
with an error. When benchmark_app exits non-zero in either run, the
reference is `not_run` with its exit code and its first `[ ERROR ]`
line, as for trtexec. `-infer_precision` is `f32` for F32 and `f16` for F16;
the GPU plugin has no BF16, so a BF16 session records `not_run`. With
more than one Level Zero device listed the tool refuses to run it:
benchmark_app's `GPU` is OpenVINO's first, which need not be the device
measured. On that machine TEI's CPU image is the end-to-end reference.

For the NPU backend the same program is the kernel reference, with
`-d NPU` in place of `-d GPU`. The container is given
`/dev/accel/accel0` (or the node `--openvino-accel` names) and that
node's group, and it is not given `/dev/dri`. A missing node is an
error. `--openvino-bin` runs the machine's own `benchmark_app` with
the same arguments on the bundle and the input files, which is how a
Windows host reaches the NPU driver a Linux container cannot see. The
record pins that binary as `benchmark-app@sha256:<its SHA-256>`. The
host binary is not given a device-node path. With more than one NPU
listed the tool refuses to run it, for the same reason as the GPU:
`-d NPU` is OpenVINO's first device, and there is no per-device index.
The NPU plugin has no BF16 either. For `-d NPU` the model is the
bundle's static token-id OpenVINO IR (`model.xml`, with `model.bin`
beside it), not `onnx/model.onnx`. A bundle with no such IR is
`not_run`. The GPU reference is still the ONNX file. The library's
own NPU graph is that same IR through Level Zero, not this
`benchmark_app` compile. The published cell pins both sides to one
request of the artifact's fixed shape. For the token-id MiniLM seal
that shape is `[1, 128]`. A mixed pass runs one such request per
fitting case, and the OpenVINO p50 is the sum of those requests'
median latencies. An `INPUT_EMBEDDINGS` artifact has no
`speed_ratio`: the host gather is not the token-id IR. TEI's CPU
image is the end-to-end reference for the token-id cell. Two
ROWS_MIXED npu records and two ROWS_DENSE npu records are committed
(the intel-npu paragraph above, and docs/npu.md). On those cells
`benchmark_app` compiled the static IR (`-m openvino/model.xml`).
The earlier intel-npu compile report, IR serialized API found
8.1, expected 8.2, NPU-VCL
`ZE_RESULT_ERROR_INVALID_NULL_POINTER`, was the OpenVINO package and
the driver compiler out of step. It is resolved for the measured
cells by OpenVINO nightly 2026.5.0. The binding driver string is
Level Zero `0.15.21738`.
The IR file is not the versioned party: the plugin re-serializes for
the driver, and the library compiles this IR through the graph
extension. The product path is that Level Zero graph and
`FORMAT_OPENVINO_IR`. The mixed records, committed at `bc15354`,
are cases 0 through 7 at `[1, 128]`, `live_tokens` 181,
`computed_tokens` 1024, `INPUT_TOKEN_IDS`, F16, `NGRAPH_LITE`. They
match the `arl-npu` windows `MODEL` and `FASTEST` cells and cover
every reference case that fits seq, so those cells are SUPPORTED.
The dense records are case 8 at the same shape. They are reference
evidence and back no capability cell.

For the CPU backend the reference is TEI's CPU image, which runs on any
x86_64 machine. A CPU record without it measured backs nothing.

## The SUPPORTED rule

For a cell (device, task, precision), the backend first says what it
has built. If it says UNSUPPORTED, that stands. If it says EXPERIMENTAL,
the core looks at the records compiled into the build.

A record is for the cell when its `machine.arch` is the device's arch
label, `machine.os` the operating system this build is for,
`device.backend` the device's backend, and `task` and `precision` the
cell's; for a CPU, `device.kind` is `DEVICE_CPU` and `device.name` is
the processor's name too. For npu, `library.settings` must name
`TURBO_NPU_GRAPH_FORMAT` as the format that device loads (`NGRAPH_LITE`
unless bit `0x1` is set, then `NATIVE`). The bundle is not part of the
key: a record backs the (backend, task, precision) cell on that machine
and OS, whatever model is later loaded there. The graph format is part
of the npu key, so a `NATIVE` record does not back an `NGRAPH_LITE`
cell.

A record for the cell backs SUPPORTED when all of these hold:

1. `library.version` is this build's version number (the start of
   `turbo_version()`).
2. `compute_dtype` has a tolerance, and it is the dtype the backend says
   the precision computes in.
3. The conformance reaches the tolerance for that dtype:

   | Compute dtype | Lowest cosine | Largest absolute difference |
   |---|---|---|
   | F32 | 0.9999 | 1e-4 |
   | F16, BF16 | 0.999 | not bounded |
   | I8 | 0.93 | not bounded |

4. At least one of the known reference programs,
   `text-embeddings-inference`, `tensorrt`, `openvino`, `hailort` or `mlx`, was measured.
   (A record naming any other program, or one with another's role, does
   not parse.) The tool gives each backend its own programs (Reference
   programs), so a levelzero or npu record is backed by OpenVINO or TEI.
   The npu backend reports `TURBO_DTYPE_F16` before a model is loaded,
   the compute dtype the published recipes declare. `SUPPORTED` needs
   a mixed-row record that measures a reference, does not fall short
   of the dtype floor, and lists every reference case that fits
   `seq`. Conformance counts those cases run alone and then every
   measured row. The timed count is `rows.cases.len()`, which equals
   `rows.batch` when the pass is one batch and is one row per case
   when `batch` is 1 and the pass cycles. The distinct cases in
   `rows.cases` must equal `conformance.rows` minus that count. Two
   ROWS_MIXED MiniLM IR records are committed at `bc15354`
   (docs/npu.md). They match the `arl-npu` windows `NGRAPH_LITE`
   `MODEL` and `FASTEST` cells at library `0.1.0` and `DTYPE_F16`.
   Each lists cases 0 through 7 (`live_tokens` 181, eight `[1, 128]`
   frames). `conformance.rows` is 16 and `rows.cases.len()` is 8, so
   they cover 8 of 8 cases. OpenVINO was measured on those rows.
   `falls_short` is none, and `decide_embedded` sets those cells to
   SUPPORTED. `benchmark` is the file name. The ROWS_DENSE npu files
   are not for a cell. Another arch, a `NATIVE` graph, and a build
   for another OS stay EXPERIMENTAL, and `reason` is `no benchmark
   record for this cell`.

Of the records that back the cell, the newest by `recorded_at` (then by
name) is named: the cell is SUPPORTED, `benchmark` is its file name,
`cosine_floor` its `conformance.min_cosine`, and `speed_ratio` its
`speed_ratio`. When none backs it, the cell stays EXPERIMENTAL and
`reason` is the newest record's file name and what it lacks, or `no
benchmark record for this cell` when no record is for it.

For rerank and extractive QA the core reads the task-specific measurements
in `benchmarks/rerank/` and `benchmarks/qa/`. It matches the device name
as well as arch, OS, backend, precision and library version. Version 1 of
these formats records the requested precision but omits upstream score
conformance. For the two Linux RTX 4080 SUPER CUDA EXACT rerank receipts,
the core pairs the SHA-256 of each complete timing file with the largest
absolute error measured against Transformers on that model at F32
(docs/reranking.md, Parity). The acceptable error is at most 1e-4. These
runs used the default rerank options and one untruncated window per pair.
The reported ratio is the library's pass p50 divided by TEI's pass p50 on
those requests. Scalar scores have no cosine floor. The QA records contain
question and window throughput only. Timing the library on a CPU supplies
no reference-program p50 for a GPU or CPU capability.

The version rule is the simplest one that is honest: a record counts
only for the library version it was measured with. A later commit of the
same version may run different code, and the record still names the
commit it was measured at; a new version number needs new records.

`core/src/record/mod.rs` holds the schema, the name, the checks and the
rule; the tool writes records through the same types and checks, and
`core/tests/conformance.rs` uses the same tolerances.

## Ranges

`turbo-bench ranges --bundle <dir> --device <d> [--precision <p>]
[--batch <n>] [--seq <n>] [--chunk <n>]` measures what one vector per
chunk costs, three ways, on dense token rows (every position live; the
default shape is 32 rows of 256 tokens, or the model's limits if
smaller):

- rows: one vector per row (`turbo_embed_write_tokens`), the cost of
  reading the text at all;
- ranges: the same rows, one range per chunk of `--chunk` text tokens
  (default 64; the last of a row may be shorter, and the row's first
  and last positions are in no chunk), through
  `turbo_embed_write_ranges`: a vector per chunk from one encoder pass;
- chunk rows: each chunk as a row of its own, `[CLS] chunk [SEP]`, in
  frames of as many rows as the model's `max_batch` allows.

Rows and ranges share one session. Each timed round runs the three once
each, in turn, starting one later each round, so a change of clock or
temperature falls on all three and their ratios hold on a shared GPU. The record
(`bench/src/ranges.rs`, `RangeRecord`) goes to `benchmarks/ranges/`,
named by machine, backend, precision, model and commit. Beside each
mode's times it gives `ranges_over_rows` and `chunk_rows_over_ranges`
(p50 over p50), the largest difference of a range over a whole row from
that row's vector (0 when they are the same bits), and the lowest cosine
of a chunk's range vector to its chunk row's vector, which reads the
chunk without the text around it.

On the RTX 4080 SUPER with all-MiniLM-L6-v2, 32 rows of 256 tokens and
chunks of 64 (four a row, 128 chunks):

| Precision | Rows p50 | Ranges p50 | One row per chunk p50 | Ranges over rows | One row per chunk over ranges |
| --- | --- | --- | --- | --- | --- |
| FASTEST (F16) | 1.5887 ms | 1.6026 ms | 1.8701 ms | 1.009 | 1.167 |
| MODEL (F32) | 8.3382 ms | 8.4094 ms | 7.8776 ms | 1.009 | 0.937 |

The GPU's SM clock was 2400 MHz at the median and its peak temperature
74 C, outside the bounds the absolute times are read against (a median
of at least 2600 MHz, at most 70 C): read the ratios, not the
milliseconds. A vector per chunk by ranges costs under 1 percent over
reading the rows. In F16, embedding each chunk as a row of its own
takes 17 percent longer than the ranges; in F32 it takes 6 percent
less. A range over a whole row gave the row's vector to the bit, and
the lowest cosine of a chunk's range vector to its chunk row's was
0.69.

On the Arc Pro B70 (Level Zero, own kernels) with the same bundle and
shape, at commit `68eda0ef`, the times are bimodal, so the records'
p50s do not read as the cost of the work:

| Precision | Mode | Min | p50 | Mean | p99 |
| --- | --- | --- | --- | --- | --- |
| FASTEST (F16) | Rows | 3.046 ms | 3.298 ms | 10.738 ms | 48.004 ms |
| FASTEST (F16) | Ranges | 3.068 ms | 3.277 ms | 10.761 ms | 47.245 ms |
| FASTEST (F16) | One row per chunk | 3.463 ms | 3.693 ms | 9.846 ms | 49.323 ms |
| MODEL (F32) | Rows | 12.870 ms | 50.438 ms | 44.766 ms | 61.938 ms |
| MODEL (F32) | Ranges | 12.435 ms | 49.534 ms | 43.427 ms | 60.564 ms |
| MODEL (F32) | One row per chunk | 14.194 ms | 51.858 ms | 48.096 ms | 83.111 ms |

At FASTEST most iterations take about 3.3 ms and some take about 45 ms
more; at MODEL most take the longer path, so its p50 of about 50 ms is
the stall and not the F32 cost, which the minimum (about 12.5 ms)
bounds better. A desktop client held the render engine about 65
percent busy throughout and is the likely cause; no other client used
the compute engine. The clock (xe, sampled every 100 ms) had a median
of 2800 MHz, its maximum, in both runs and never throttled; the
package peaked at 72 C (MODEL) and 70 C (FASTEST). At FASTEST, where
the p50 is on the fast path, the ranges' p50 is 1 percent under the
rows' and one row per chunk takes 13 percent longer than the ranges.
No ratio is read from the MODEL run. In both, a range over a whole row
gave the row's vector to the bit, and the lowest cosine of a chunk's
range vector to its chunk row's was 0.69. These figures want a re-run
with the render engine idle.

On the Apple M2 (Metal) with all-MiniLM-L6-v2 (the bundle sealed on the
M2, manifest `3c305237`, the same weights) and the same shape, at commit
`1b452912`, each run started once the 1-minute load was under 3 and the
GPU under 25 percent busy (2.2 and 2.8, both 0 percent); desktop
applications took the GPU back to 92 to 96 percent by the end of each,
which the means and p99s show:

| Precision | Mode | Min | p50 | Mean | p99 |
| --- | --- | --- | --- | --- | --- |
| FASTEST (F16) | Rows | 95.750 ms | 113.780 ms | 169.774 ms | 400.438 ms |
| FASTEST (F16) | Ranges | 95.082 ms | 113.108 ms | 168.972 ms | 403.228 ms |
| FASTEST (F16) | One row per chunk | 88.405 ms | 106.250 ms | 157.516 ms | 382.519 ms |
| MODEL (F32) | Rows | 139.990 ms | 260.662 ms | 310.770 ms | 858.923 ms |
| MODEL (F32) | Ranges | 139.201 ms | 257.735 ms | 306.992 ms | 786.837 ms |
| MODEL (F32) | One row per chunk | 126.085 ms | 232.940 ms | 277.596 ms | 737.865 ms |

The modes run in turn within each round, so the shared GPU falls on all
three and the ratios are what to read. The ranges' p50 is 0.6 percent
(FASTEST) and 1.1 percent (MODEL) under the rows', but an earlier pair
of runs at the same commit, under more load, gave 1.003 (ranges slower)
and 0.992: the ranges cost the same as the rows to within the M2's run
to run noise. One row per chunk takes 6 and 10 percent less than the
ranges here, 7 and 10 percent in the earlier runs (0.929 and 0.901), as
on CUDA at MODEL. The earlier records were not kept. A range over a whole row gave the row's vector
to the bit, and the lowest cosine of a chunk's range vector to its
chunk row's was 0.69.

On the Hailo-8 (HailoRT 4.23.0) and the Hailo-10H (HailoRT 5.1.1), each
on a Raspberry Pi 5, with all-MiniLM-L6-v2 (the bundles of the Hailo I8
reference records, manifests `f4256cb3` and `e57c4f36`) at commit
`89e6a6ae`, the HEFs' fixed sequence of 128 sets the shape: 32 rows of
128 tokens and chunks of 64, two a row, 64 chunks, the chunk rows in
one frame of 64:

| Device | Precision | Rows p50 | Ranges p50 | One row per chunk p50 | Ranges over rows | One row per chunk over ranges |
| --- | --- | --- | --- | --- | --- | --- |
| Hailo-8 | FASTEST (I8) | 94.451 ms | 94.454 ms | 174.086 ms | 1.000 | 1.843 |
| Hailo-8 | MODEL (I8) | 94.450 ms | 94.458 ms | 174.092 ms | 1.000 | 1.843 |
| Hailo-10H | FASTEST (I8) | 42.265 ms | 42.267 ms | 68.456 ms | 1.000 | 1.620 |
| Hailo-10H | MODEL (I8) | 42.160 ms | 42.104 ms | 68.287 ms | 0.999 | 1.622 |

Both precisions run the same I8 HEF, so the two rows of each device
are the same work measured twice. The ranges are pooled on the host as
each frame comes back (docs/hailo.md) and cost the same as the rows to
within 0.14 percent. Embedding each chunk as a row of its own takes 84
percent (Hailo-8) and 62 percent (Hailo-10H) longer than the ranges:
the device pays per padded frame, and the chunk rows are twice as many.
A range over a whole row gave the row's vector to the bit, and the
lowest cosine of a chunk's range vector to its chunk row's was 0.73
(Hailo-8) and 0.76 (Hailo-10H).

On the Intel NPU of an Arrow Lake Core Ultra 7 265T (Windows, driver
`0.15.21738`) with all-MiniLM-L6-v2 (the sealed bundle of the npu speed
records, manifest `da08a0f9`) at commit `db051412`, the IR's compiled
frame sets the shape: 1 row of 128 tokens and chunks of 64, two a row,
each chunk row in a frame of its own:

| Precision | Mode | Min | p50 | Mean | p99 |
| --- | --- | --- | --- | --- | --- |
| FASTEST (F16) | Rows | 3.598 ms | 3.927 ms | 3.902 ms | 4.151 ms |
| FASTEST (F16) | Ranges | 3.666 ms | 3.918 ms | 3.896 ms | 4.093 ms |
| FASTEST (F16) | One row per chunk | 7.331 ms | 7.774 ms | 7.767 ms | 8.074 ms |
| MODEL (F16) | Rows | 3.644 ms | 3.891 ms | 3.864 ms | 3.991 ms |
| MODEL (F16) | Ranges | 3.635 ms | 3.891 ms | 3.864 ms | 4.015 ms |
| MODEL (F16) | One row per chunk | 7.284 ms | 7.727 ms | 7.717 ms | 7.934 ms |

Both precisions run the same compiled F16 graph, so the two are the same
work measured twice. The host pools the ranges from the hidden states
the device hands back (docs/npu.md), and they cost the same as the row
to within 0.24 percent. A row per chunk is two compiled frames for one
and takes 98 to 99 percent longer than the ranges. A range over a whole row
gave the row's vector to the bit, and the lowest cosine of a chunk's
range vector to its chunk row's was 0.79.

## Part-of-speech records

`turbo-bench postag --model <file> --treebank <file.conllu> [--cpus <list>]
[--rounds <n>]`, in a build with `--features postag`, measures the
BiLSTM-CRF part-of-speech tagger (`analysis/postag/`) in its two
numerics, `Packed` (f32 on the CPU backend's packed GEMM) and
`JvmParity` (the f64 reference), on the syntactic words of a CoNLL-U
treebank. It is not an embed record and backs no capability cell, so
it goes to `benchmarks/records/postag/`, a directory `core/build.rs`
and the embed record tests do not read; `bench/tests/tree.rs` checks
each file there against its name and `turbo_bench::postag::check`. The
provenance is the embed record's: a clean, pushed commit the tool was
built from, checked before and after the run.

The record (`bench/src/postag/mod.rs`, `PosRecord`) names the model (its
ModelRef, the file's SHA-256 and size, and each numerics'
`config_hash`, which must differ), the treebank (file name, SHA-256,
sentences, words), the words each numerics tags as the treebank does,
the words they tag the same, and the largest difference between their
emission scores and between their marginal probabilities of a word's
tag. Then, per configuration (1, 8, 32 and 128 sentences per call over
the whole treebank; 32 per call over the sentences of 1 to 9, 10 to 24
and 25 or more words), each numerics' words per second (the median over
the passes) and the p50 and p95 of a call's time. Each round times every
configuration packed, parity, parity, packed, after one untimed warm
pass of each, so the ratio holds however the clock moves. The name is
machine, backend, the model file's hash and the commit:
`x86-64.cpu.postag.bilstm-crf.<model8>.<commit12>.json`.
docs/analysis.md ("BiLSTM-CRF numerics") reads the committed record.

## Tagger records

`turbo-bench tag --model <native-bundle-dir> --corpus <file.conllu>
[--device cpu|cuda[:n]|levelzero[:n]|metal[:n]]
[--precision exact|model|fastest] [--sentences-per-call <n>]
[--rounds <n>] [--cpus <list>]`, in a build with `--features postag`, is
the tagger mode every backend records through: it measures one tier of
the BiLSTM-CRF part-of-speech tagger, a device and a precision, on the
syntactic words of a CoNLL-U corpus. `--model` takes the bundle form
`turbo_bundle::postag::export` writes (`analysis/postag/README.md`,
"Bundle form"), verified before it is read. Archive-file inputs are
rejected. The CPU tiers are `exact` (the `JvmParity` f64 numerics, on the
bundle's F32 weights), `model` (the `Packed` numerics on
the same weights) and `fastest` (`Packed` on the bundle's F16 copy, so a
bundle is needed). A GPU, in a build with its backend's feature too, runs
the BiLSTMs on the device and the CRF in f64 on the host: `model` on the
F32 weights and, on cuda, `fastest` on the F16 copy. A tier the tagger
does not have, or a device the build does not list, is refused; nothing
falls back to the CPU. The records go to `benchmarks/records/tag/`, read by neither
`core/build.rs` nor the embed and postag record tests;
`bench/tests/tree.rs` checks each one against its name and
`turbo_bench::tag::check`. The provenance is the embed record's.

The record (`bench/src/tag/mod.rs`, `TagRecord`) names the model (its
ModelRef, the native F32 parameter-file SHA-256, the bundle manifest's
SHA-256, the weights and the tag count), the tier (device,
precision, numerics and the tagger's `config_hash`) and the corpus,
then the words tagged as the corpus does and two speeds, each words per
second with the p50 and p99 of a call's time: cold, the first pass of a
tagger loaded just before it, and warm, the median of `--rounds` passes
(3 by default) after it, every call of them in the percentiles. The
name is machine, backend, precision, the sentences per call, the source
file's hash and the commit:
`x86-64.cpu.tag.bilstm-crf.<precision>.s<n>.<source8>.<commit12>.json`.

## Throughput records

`turbo-bench lattice` (built with `--features lattice`) and
`turbo-bench grammar` (`--features grammar`) record characters per
second for the lattice tokenizer (`analysis/tokenize`) and the
English number, unit and time grammars (`analysis/grammar`), the
work the `lattice_throughput` and `grammar_bench` examples time.
They are not embed records and back no capability cell, so they go
to `benchmarks/records/throughput/`, a directory `core/build.rs` and
the embed record tests do not read; `bench/tests/tree.rs` checks each
file there against its name and `turbo_bench::throughput::check`. The
provenance is the embed record's: a clean, pushed commit the tool
was built from, checked before and after the run.

The lattice mode times, per published MeCab dictionary (`ipadic`,
`ko-dic`, `unidic`, from `--dictionaries` or
`target/turbo-goldens/models` as `turbo-goldens fetch-models` leaves
them), the tokenizer's analyze pass over its language's goldens
inputs repeated to at least 10 MiB, and with `--readings` also the
analyzer writing the readings layer through a document. The grammar
mode times find, lex, parse, parse with the unit rules, and time
mention finding over the number, quantity, money and temporal
goldens inputs. Each record (`bench/src/throughput/mod.rs`,
`ThroughputRecord`) names its subject (the dictionary, with its
manifest SHA-256 and load seconds, or the compiled-in English
grammars), the text (its source sets, bytes, characters and
SHA-256), and per phase the units produced, the median pass's
seconds over `--rounds` passes after one warm pass, and the
characters and bytes per second those divide into. A record holds
exactly the phases its mode times (the lattice readings phase only
with --readings), on the CPU device. A build with Cargo opt-level 0
refuses before loading inputs, whether debug assertions are enabled or
disabled. New records include `cargo_build`: Cargo's `PROFILE` (the
inherited debug/release family, also for custom profiles), `OPT_LEVEL`
for the benchmark crate, and its debug-assertion setting. These fields
describe that crate's Cargo settings, not every dependency's settings
or compiler flags. An optimized dev or custom build can measure; its
record is not labeled as a release run. The `command` names the
executable invocation with path placeholders, not an inferred Cargo
build command. The four historical records predate `cargo_build`; they
remain valid without it, and their recorded timings are unchanged.
The name is
machine, backend, mode, subject and commit:
`x86-64.cpu.throughput.lattice.ipadic.<commit12>.json`.

## Serving records

`turbo-bench serving` (built with `--features serving`) records what
request batching (docs/grpc.md, "Request batching") does to the gRPC
server's `ModelInfer` under concurrent callers: calls per second and
latency for 1, 8 and 64 clients (`--clients`), with batching off and
on. It is not an embed record and backs no capability cell, so it goes
to `benchmarks/records/serving/`, which `core/build.rs` and the embed
record tests do not read; `bench/tests/tree.rs` checks each file there
against its name and `turbo_bench::serving::check`. The provenance is
the embed record's: a clean, pushed commit the tool was built from,
checked before and after the run, and a build with Cargo opt-level 0
refuses before anything is loaded.

The tool starts one `turbo-kserve` server in its own process on a
loopback port and loads `--bundle`, an embedding bundle, twice on
`--device`: as the model `plain`, which does not batch, and as the
model `batched`, which has the `--batching` settings the command
names (`--max-queue-delay-us`, default 2000;
`--preferred-batch-sizes`; `--max-queued-rows`). Both sides so share
the library, the device, the build and the session settings
(`--sessions`, default 1; `--max-batch`, default the bundle's own).
The clients are closed loops in the same process, each on its own
connection: one text a call, the next call when the answer is back,
every call with `x-turbo-priority: bulk`, the lane in which a call
waits for a session on the model that does not batch. The texts are
the non-empty lines of the `en` and `multi` goldens inputs
(`analysis/goldens/data/inputs`) in name order, the same on every
machine; the record carries their count, bytes and SHA-256.

For each client count the two sides run in turn for `--rounds` rounds
(default 3), the side that goes first alternating. A round is
`--warm-seconds` (default 2) of calls that are not counted and then a
window of `--seconds` (default 10). A call counts when it began and
was answered inside the window. Each run of the record
(`bench/src/serving/mod.rs`, `ServingRecord`) is its side's median
round by calls per second and holds the calls, the window as
measured, calls per second, the latency a client saw (mean, p50 and
p99 in milliseconds), and the forward passes and rows the model ran
in the window. At each boundary the tool reads the count (passes)
and sum (rows) from the same `turbo_kserve_batch_size` histogram
(docs/metrics.md). The server renders both under one model lock, so
each pass contributes to both totals together. The tool divides
the change in rows by the change in passes to get rows per pass. A
record with a failed call, or with a client count measured on one
side only, is refused. The clients and the server share the
process's cores, so on the CPU device the figures include the
clients' own work. The name is machine, backend, mode, model and
commit: `x86-64.cuda.serving.batching.<model>-<manifest8>.<commit12>.json`.

## Session records

`turbo-bench sessions` (built with `--features serving`) records what a
GLiNER package's `sessions` setting (docs/gliner.md, "Sessions and limits
in the server") does to the gRPC server's `AnalyzeDocumentProgressive`
under concurrent streams: documents per second and latency for 1, 2 and
4 streams (`--streams`), the package served with 1 encoder session and
with 4 (`--sessions`, two or more counts). Like a serving record it
backs no capability cell; it goes to `benchmarks/records/sessions/`,
and `bench/tests/tree.rs` checks each file there against its name and
`turbo_bench::sessions::check`. The provenance is the embed record's: a
clean, pushed commit the tool was built from, checked before and after
the run, and a build with Cargo opt-level 0 refuses before anything is
loaded.

`--package` is a GLiNER package with a sealed `encoder-bundle/`; a
package without one runs on the CPU encoder with no sessions to count
and is refused. The tool first loads each side alone, in a server of its
own, and reads the memory in use on `--device` before the load and
after it: the two readings of a side (`sides`), from which the memory a
further session takes follows. They count every process on the device,
and are absent where the backend does not report free memory. It then
starts one `turbo-kserve` server in its own process on a loopback port
with the package loaded once for each session count, so every side
shares the library, the device, the build and the session limits
(`--max-batch`, default 0, one window an encoder run; `--max-seq`,
default the encoder bundle's own). The record carries the limits the
server's ModelMetadata reports, and names the package three ways: the
SHA-256 of its `gliner.json` (`package_sha256`, its `package` pin in
`analysis/pins/models.txt`), the digest the server gives the package as
served (`served_sha256`), and the encoder bundle's manifest
(`encoder.manifest_sha256`, its `bundle` pin). `analysis/pins/tests/tree.rs`
holds a committed record to both pins.

A stream is a closed loop in the same process on its own connection:
one document a call with the steps `turbo-sentdetect:rules`,
`turbo-tokenize:uax29-untyped`, `turbo:subwords` and `turbo:gliner` and
the labels of `--labels` (default `person,animal,place`), the next call
when the stream of the one before has ended. The documents are cut from
`demo/static/samples/texts/alice_in_wonderland.txt` between the lines
that open and close the book: whole paragraphs in order, a document
ending with the paragraph that takes it to 6,000 bytes, so each is
several GLiNER windows long. They are the same on every machine; the
record carries their count, bytes and SHA-256.

For each stream count the sides run in turn for `--rounds` rounds
(default 3), the side that goes first rotating. A round is
`--warm-seconds` (default 5) of documents that are not counted and then
a window of `--seconds` (default 30). A document counts when its call
began and its stream completed inside the window. Each run of the
record (`bench/src/sessions/mod.rs`, `SessionsRecord`) is its side's
median round by documents per second and holds the documents, the
window as measured, documents per second and the latency a stream saw
(mean, p50 and p99 in milliseconds). `host` holds the machine's logical
CPUs and its load averages read before the first round and after the
last, so a run on a machine doing other work shows it. A record with a
failed call, or with a stream count not measured on every side, is
refused. The streams and the server share the process's cores. The name
is machine, backend, mode, the sessions' `max_batch`, model and commit,
so records of one package at two batch limits lie side by side:
`x86-64.cuda.sessions.gliner-sessions.b<max_batch>.<model>-<package8>.<commit12>.json`.

## Tests

`bench/tests/` runs without docker or a GPU:

- `provenance.rs`: the refusals, in git repositories made in temporary
  directories with a bare origin.
- `records.rs`: the schema, the name, the parser's refusals and the
  SUPPORTED rule, on records made from a real measurement of the CPU
  backend on the small bundle. A reference program cannot run there, so
  the tests that need a measured reference give the record one whose
  figures are derived from that measurement; such a record is never
  written where the core reads records.
- `settings.rs`: what `library.settings` copies from a metal session's
  report, and the order the parser holds metal settings to.
- `tool.rs`: `turbo-bench record` run as a program. Its refusals, on
  trees made for the test: a tree it was not built from, a dirty tree, a
  bundle in `testdata/`, a reference neither named nor disabled, an
  unpinned image. And, only when this checkout is a clean commit on a
  branch of origin and the tool was built from it (otherwise the test
  prints why to stderr and skips, or fails when
  `TURBO_BENCH_REQUIRE_RECORD=1`, as CI sets it on pushes to main), a record made end to end on the CPU with a copy
  of the small bundle and TEI disabled, into a temporary directory:
  every field is checked against what the library, git and the bundle
  say, and the record backs nothing.
- `redaction.rs`: every runner through its own code, with `docker` a
  script that prints each program's canned report and TEI's API answered
  from a local socket, on directories under a path with a sentinel user
  name in it: the commands run name the real paths, and the records name
  only the placeholders.
- `tree.rs`: the committed records, range records and part-of-speech
  records against their names and checks, the paths the docs name,
  no host path in committed text, and the evaluation records under
  `analysis/eval/records` as clean text: UTF-8 with LF line ends, no
  host path, and no build tool output outside the logs.
- `runners.rs`: the reference programs' commands, argument by argument;
  their output parsed from examples in the form TEI, trtexec and
  benchmark_app print it; which programs each backend gets; and the
  cases recorded as not run.

What they cannot check is the programs themselves: a TEI, trtexec or
benchmark_app run needs docker and the images, trtexec an NVIDIA GPU,
and benchmark_app an Intel one.

## Hailo I8 reference records

I8 embedding conformance requires minimum cosine 0.93 against the bundle's
F32 reference. CPU Exact still requires cosine 0.9999 and maximum absolute
difference 1e-4. This is an I8 quality decision, not permission to run a
quantized HEF under Precision::Exact. Hailo continues to refuse Exact.

Build `turbo-bench` with `--features hailo` on the board and run, substituting
the bundle and native CLI locations:

```sh
turbo-bench record --bundle <bundle> --device hailo --precision model \
  --batch 32 --seq 128 --warmup 3 --iterations 20 \
  --hailort-bin <hailortcli> --work <scratch> --out <records>
```

The native runner uses HailoRT 4's `run` on Hailo-8 and HailoRT 5's
`run2 --mode full_async` on Hailo-10H. It verifies the bundle files, copies
the HEF into scratch, and writes F32 word embeddings and attention bias
from the same mixed token rows as the library. The receipt is checked
against the library's manifest, HEF, architecture, token hash and case list.
The native CLI binary is pinned by SHA-256; its version, commands and
runner hash are recorded. Only one attached Hailo device, a full 32-frame
burst and the HEF's fixed sequence length are accepted. Other shapes need
separate runner work; they are not inferred from these records.

One untimed native process precedes five measured five-second processes.
The reference time is `batch * 1000 / FPS` for each process. Its `p50_ms`
and `p99_ms` describe the median and upper aggregate service-time estimate
across those processes, **not individual request latency percentiles**.
`speed_ratio` compares library request p50 to that throughput-derived
service time. It is a measure of overhead relative to sustained native
throughput, not a claim that the two paths have identical latency scope.
The CLI includes F32 input conversion, but excludes host word gather,
tokenization, pooling and normalization. The library time includes token
write, host gather, inference, pooling and vector read. For 32 rows of 128
positions, the record counts 4,096 logical padded positions. In every
current verified Hailo-10H mode the library executes two frames per row,
so those 64 frames execute 8,192 token positions. The CLI service-time
estimate covers 32 frames, half as many frames as the verified library run. The CPU packs the live tokens.

Native output vectors are not read by this runner; conformance comes from
the library's real outputs against the F32 bundle reference. The separate
`hailo_evidence` example also compares the same rows directly against CPU
Exact and records that CPU's own F32 conformance. No mock device or
invented timing supplies these checks. Hailo-8L is not measured.

### Verified MiniLM on Hailo-10H, 2026-12-07

On a Raspberry Pi 5 with HailoRT and firmware 5.1.1, the default scheduler
submitted two frames per row and verified their outputs before pooling.

| Rows per call, precision (statistic) | Historical ms | Verified ms | Latency change | Verified p99 ms | Verified rows/s |
|---|---:|---:|---:|---:|---:|
| 32, Model (p50) | 42.85 | 74.37 | +73.6% | 75.60 | 430.9 |
| 32, Fastest (p50) | 42.99 | 74.44 | +73.2% | 76.89 | 430.7 |

Batch-32 used the same bundle, token rows, warmup (3) and measured calls
(20) as the October records below. Both precision settings compared 40
output vectors with F32 references and reproduced the October minimum
cosine (0.9367578756) and maximum absolute difference
(0.0638300).

The Linux Hailo-10H Model and Fastest capabilities use these default-mode
[Model](../benchmarks/records/hailo10h.hailo.verified-burst-32.embed.model.all-minilm-l6-v2-e57c4f36.209e7d174a79.json) and
[Fastest](../benchmarks/records/hailo10h.hailo.verified-burst-32.embed.fastest.all-minilm-l6-v2-e57c4f36.209e7d174a79.json) records.
The bench reads `TURBO_HAILO_EXECUTION_MODE` from the opened session.
An unset scheduler burst or `32` selects `verified-burst-32`.
Burst `1` and `direct` stay experimental because neither has a supporting benchmark record.

### Historical MiniLM records, 2026-10-24

The Hailo-10H row predates duplicate-frame verification and serves as
the batch-32 baseline above. The Hailo-8 records still back Model and Fastest.

The clean pushed build was `94a833f60389` on both boards. These are real
MiniLM runs on eight fitting reference cases cycled into 32 rows, 724
live tokens and 4,096 logical padded positions per Hailo pass. Conformance
checks all eight cases alone plus all 32 timed rows. No corpus text or
model weights are included in the receipts.

| Device | HailoRT | Library Model p50 / p99 ms | Library Fastest p50 / p99 ms | Native Model service-time p50 ms | Minimum F32-reference cosine |
|---|---|---:|---:|---:|---:|
| Hailo-8 | 4.23.0 | 94.4046 / 94.4923 | 94.4156 / 100.7251 | 76.7165 | 0.9356557854 |
| Hailo-10H | 5.1.1 | 42.8469 / 44.3788 | 42.9875 / 45.3751 | 168.9353 | 0.9367578756 |

The native Hailo-10H CLI result is slower than the library in this run.
The CLI includes its own F32 conversion and streaming overhead; these
measurements do not isolate the cause or claim the CLI is the fastest
possible HailoRT configuration. Its commands and five independent
throughput samples are preserved for reproduction.

The two historical Hailo-10H records are retained for comparison:

- `benchmarks/records/hailo10h.hailo.embed.fastest.all-minilm-l6-v2-e57c4f36.94a833f60389.json`
- `benchmarks/records/hailo10h.hailo.embed.model.all-minilm-l6-v2-e57c4f36.94a833f60389.json`

The two Hailo-8 records still back the MODEL and FASTEST capabilities:

- `benchmarks/records/hailo8.hailo.embed.fastest.all-minilm-l6-v2-f4256cb3.94a833f60389.json`
- `benchmarks/records/hailo8.hailo.embed.model.all-minilm-l6-v2-f4256cb3.94a833f60389.json`

A separate same-input CPU Exact comparison uses four CPU threads, three
warmups and 20 measured passes on each Raspberry Pi 5 host. These
comparison receipts are evidence, not additional capability records:

| Board / device | CPU Exact p50 ms | Hailo Model p50 ms | Minimum CPU Exact / Hailo cosine |
|---|---:|---:|---:|
| pi5-hailo8 / Hailo-8 | 329.7469 | 94.4036 | 0.9356558408 |
| pi5-hailo10h / Hailo-10H | 339.8066 | 42.7378 | 0.9367579579 |

See `docs/receipts/hailo-937/hailo8.json` and
`docs/receipts/hailo-937/hailo10h.json` for bundle, HEF, input, CLI and
build hashes, versions, timings and native throughput samples. Both CPU
runs reached cosine 0.9999999999982 and maximum absolute difference
3.4273e-7 against the F32 reference. Both Hailo boards beat their CPU at
this measured shape while clearing 0.93. This does not establish the
crossover at other windows or batch sizes, or alter dispatch policy.

The record tests check Hailo-8 and verified Hailo-10H Model/Fastest support,
the scheduler setting each Hailo-10H mode needs, exclusion of the
historical Hailo-10H records from promotion, Exact and Hailo-8L exclusions, the inclusive I8 floor, complete
case coverage, and padded token accounting. The opt-in `hailo_native`
test runs the real library on a board with `TURBO_HAILO_BUNDLE` and
`TURBO_HAILO_RECEIPT` set to the deployment bundle and a receipt written
by the native runner. It accepts the matching receipt and rejects
changed input/device hashes, case lists, shapes, sample durations and
invalid native timing or provenance fields.

The hardware test's command, required inputs, saved output and source
revision are recorded in [its receipt](receipts/hailo-937/native-test.md).
