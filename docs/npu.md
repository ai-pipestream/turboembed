# The npu backend

The `npu` backend runs embed sessions on Intel NPUs (the AI Boost tile
of Core Ultra parts) through the oneAPI Level Zero driver's graph
extension, the lowest level Intel exposes for the NPU: the loader's
`zeInitDrivers` with the NPU driver type, `zeDriverGetExtensionFunctionAddress`
for `ZE_extension_graph`, and the extension's own graph create,
initialize and execute. It is Rust in `core/src/npu.rs` and
`core/src/npu/`, and the core reaches it only through its
`turbo_backend` table (`include/turbo/turbo_backend.h`). It is off by
default: the `npu` feature of the `turbo` crate links it, and
`turbo_version()` then names `npu`. The Linux x86_64 and Windows
x86_64 release archives are built with that feature (docs/release.md).
On Windows the Intel NPU driver package installs the Level Zero
loader. On Linux the loader is the distribution's own package and the
NPU driver is Intel's separate linux-npu-driver release, and the user
needs access to `/dev/accel/accel0` (usually the `render` group);
[setup/intel-npu.md](setup/intel-npu.md) has both. Without the loader
the archive still runs on cpu.

On Linux, when the Level Zero loader cannot open or the initial
`zeInitDrivers` call returns `ZE_RESULT_ERROR_UNINITIALIZED`, the backend
uses sysfs to check whether a character device under `/dev/accel` is bound
to `intel_vpu`. Without such a node (a different driver, missing or
unreadable sysfs metadata, or no visible node at all) a machine is read
as one with no NPU: the backend lists no device and logs no warning,
whether the Level Zero loader itself cannot open or `zeInitDrivers`
returns `ZE_RESULT_ERROR_UNINITIALIZED`. That is also what a machine
with an NPU sees when the kernel's `intel_vpu` module did not bind, or
inside a container that was not given the node; give the container
`/dev/accel/accel0`, or check `intel_vpu`, before reading an empty list
as no hardware. With a visible `intel_vpu` node, a driver that does not
initialize is logged as a warning about access to the node, and a
loader that cannot open is logged with the system loader error.

It is not the `levelzero` backend. That one is the Intel GPU path: its
own kernels, compiled from OpenCL C to SPIR-V, on the loader's GPU
drivers. The two features are separate, list separate devices, and may
be on together; an Arrow Lake machine then lists its Arc GPU under
`levelzero` and its AI Boost under `npu`.

It loads `FORMAT_OPENVINO_IR` artifacts alone (docs/bundle.md): the
driver carries OpenVINO's NPU compiler and builds the graph from the
IR's xml and weights on the machine itself, so the library links no
OpenVINO and no ONNX Runtime, at build time or at run time. OpenVINO
appears in this tree only as a reference program the benchmark tool
runs in a container (docs/benchmarks.md); ONNX files in a bundle are
for the reference programs and the converters, never executed by the
core. A bundle of raw weights alone has no artifact for this backend
(`TURBO_E_BUNDLE_NO_ARTIFACT`), and nothing falls back to the CPU in
its place.

## Requirements

- To build: nothing of Level Zero. The loader is opened at run time.
- To run: the Level Zero loader (`ze_loader.dll` on Windows,
  `libze_loader.so.1` elsewhere, 1.10 or newer for `zeInitDrivers`) and
  Intel's NPU driver for it (on Windows the Intel NPU driver package;
  on Linux `intel/linux-npu-driver`'s `libze_intel_vpu.so` over the
  kernel's `intel_vpu` module and `/dev/accel`).
- A driver whose graph extension is 1.8 or newer and whose compiler is
  5.9 or newer. Model loading says plainly when either is older.
  The published graph header's current version is 1.20, and its
  function table is 33 pointers. Versions 1.17, 1.18 and 1.19 add no
  pointers, so a copy of that header that stops at 1.18 ends at
  `pfnEvict` (31 pointers, index 30). Version 1.20 appends
  `pfnGetArgumentProperties4` and `pfnGetArgumentNames`. This backend
  does not call that pair. A driver that advertises 1.17, which is
  what the Arrow Lake listing reported, is never read past the fields
  that version covers.

The loader is opened when the first runtime lists its devices, not when
the library loads, so a machine without it runs everything else as
usual and the backend lists no device.

## Building

```
cargo build -p turbo --release --features npu
```

No build variables: there is nothing to point at. Where the graph
extension exports the compiled blob, a load initializes that blob as a
`NATIVE` graph and keeps it for the process (Models, below).

## What it does

- **Devices.** `zeInitDrivers` is asked for NPU drivers alone. For each
  driver that lists `ZE_extension_graph` among its extensions, the
  extension's function table is taken; a driver that advertises the
  extension and then refuses the table is an error, not an absence.
  Each of the driver's devices of type NPU is then probed with the
  extension's `pfnDeviceGetGraphProperties`; a device is listed only
  when the probe answers, and one that does not answer is left out with
  nothing standing in for it. The version that gates later calls is the
  one `ZE_extension_graph` advertises. On a driver of 1.6 or newer the
  probe also calls `pfnDeviceGetGraphProperties2`. A
  `graphExtensionVersion` of 0 in either struct is the field left
  unwritten, not version 0.0, and the advertised version is kept. A
  non-zero device version older than the advertised one is the one
  used. No driver, no NPU device, or no graph
  extension lists nothing, and that is not an error. `kind` is
  `TURBO_DEVICE_NPU`, `unified_memory` 1 (the NPU computes over the
  host's memory), `memory_total` what the driver reports for the
  device, `memory_free` 0 (nothing reports it). `arch`, the label
  benchmark records are filed under, is from the PCI device id:
  `mtl-npu` (0x7d1d), `arl-npu` (0xad1d), `lnl-npu` (0x643e), `ptl-npu`
  (0xb03e), `intel-npu-<id>` for an Intel id not named yet.
  `runtime_version` is the loader's version and `driver_version` the
  driver's, in Intel's packing. When NPU hardware is seen and every
  device had to be skipped (no graph extension on its driver, or a
  probe that failed), listing is an error carrying each reason, never
  a quiet empty list on a machine that has the hardware. The list, or
  that error, is made the first time a runtime asks and kept for the
  life of the process: a driver fixed underneath a running process is
  seen by the next process, not this one.
- **Capability.** The backend reports embed as EXPERIMENTAL at
  `MODEL` and `FASTEST`, honoring `normalize`, `pooling` and
  `output_dim` (the core owns `truncate`, `max_tokens`,
  `prompt_role`, `quantization` and `int8_ranges`, and sets their bits
  itself, so `turbo_capability.options_honored` reads 0b11111111; the bit
  of `layers`, field 9, is clear, so it takes 0 or 1 alone). The reported
  dtype is `TURBO_DTYPE_F16`, the compute dtype the published npu
  recipes declare, which the backend knows without loading an
  artifact. `model_load` still reads the compiled graph, and
  `turbo_session_get_info` says what a session really resolved. The
  backend does not write SUPPORTED. The core does, in
  `decide_embedded` (`core/src/record/mod.rs`, docs/benchmarks.md).
  `Record::is_for` requires `rows.kind` `ROWS_MIXED`, the device
  arch, this build's OS, the backend, the task, the precision, and
  for npu `TURBO_NPU_GRAPH_FORMAT`. A matching record that falls
  short does not promote the cell. Two ROWS_MIXED MiniLM IR records
  are committed at `bc15354`, measured at library commit `99c9264`
  (Speed, below). They match arch `arl-npu`, `os` windows, backend
  `npu`, `TASK_EMBED`, `PRECISION_MODEL` and `PRECISION_FASTEST`,
  `DTYPE_F16`, library version `0.1.0`, and
  `TURBO_NPU_GRAPH_FORMAT=NGRAPH_LITE`, so `is_for` is true. Each is
  batch 1, seq 128, cases `[0, 1, 2, 3, 4, 5, 6, 7]`, `live_tokens`
  181: eight `[1, 128]` frames. `conformance.rows` is 16. The timed count
  is `rows.cases.len()` (8). The cases that fit seq are
  `conformance.rows` minus that count (8), and the rows list those
  eight distinct cases. OpenVINO was measured on the same rows.
  `falls_short` is none. On a Windows build of `0.1.0` whose device
  arch is `arl-npu` and whose graph format is `NGRAPH_LITE`,
  `decide_embedded` sets `MODEL` and `FASTEST` to SUPPORTED. The
  cell's graph format is the one `model_load` would create on the
  device: `NATIVE` where the graph extension exports the blob (Models,
  below), which AI Boost's does, else `NGRAPH_LITE`. Two ROWS_MIXED
  `NATIVE` MiniLM records, measured at library commit `db05141`, match
  the same cell with `TURBO_NPU_GRAPH_FORMAT=NATIVE` and do not fall
  short (Speed, below), so on that device `decide_embedded` sets
  `MODEL` and `FASTEST` to SUPPORTED, backed by
  `arl-npu.npu.native.embed.model.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json` and
  `arl-npu.npu.native.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`. The `NGRAPH_LITE` records above back the cell of a device
  whose extension does not export the blob.
  The bundle is not part of the cell key: the cell is the device, so
  the MiniLM records and the BGE records below are all for it, and
  the newest one that does not fall short backs it. `benchmark` is
  that record's file name, `cosine_floor` its
  `conformance.min_cosine`, and `speed_ratio` its own. With the
  committed records that is bge-large (Speed, below), whose
  `conformance.min_cosine` is 0.9996791858674714. The two
  ROWS_DENSE files are reference evidence. `is_for` skips them, so
  they do not bind. A cell with no mixed record for it stays
  EXPERIMENTAL and `reason` is `no benchmark record for this cell`:
  another arch (`mtl-npu`, `lnl-npu`, `ptl-npu`, `intel-npu-<id>`),
  or a build whose OS is not windows. A dtype of 0
  is not used to keep a record from matching.
  `EXACT` is UNSUPPORTED: a compiled graph computes in the dtype its
  IR fixed, never F32 throughout.
  Extractive QA is EXPERIMENTAL at MODEL and FASTEST. It uses a
  token-ID encoder and computes the span head on the host. The embed
  records do not qualify the QA cell. See
  [extractive-qa.md](extractive-qa.md) for the bundle and check.
- **Contexts.** A context is a Level Zero context on the device and one
  in-order immediate command list, used under the context's lock.
- **Buffers.** `HOST` only: memory the driver allocated
  (`zeMemAllocHost`, 64-byte aligned), which the device reads directly,
  exported as a `TURBO_HANDLE_HOST_PTR`. `PINNED`, `DEVICE` and
  `SHARED` are `TURBO_E_UNSUPPORTED`.
- **Models.** A `FORMAT_OPENVINO_IR` artifact to
  `OUTPUT_HIDDEN_STATES`, from `INPUT_TOKEN_IDS` or from
  `INPUT_EMBEDDINGS`. Anything else is refused, naming what. Before any
  compile is tried, the device's own graph properties are checked:
  NGRAPH_LITE must be among its graph formats, and the highest opset
  any of the IR's layers names must be within
  `maxOVOpsetVersionSupported`; either refusal says so in words. The
  IR's two verified files are then handed to the driver's compiler as
  the graph extension takes them: the `ZE_GRAPH_FORMAT_NGRAPH_LITE`
  container (the compiler's version, a block count of 2, then the xml
  and the weights, each behind its u64 size), with build flags naming
  each input's and output's precision and layout as `<name>:<value>`,
  the Parameter or Result name. OpenVINO's NPU adapter from compiler
  5.9 writes `<index>:<value>` in `get_parameters()` order. The flags
  here use the name. What those flags need, and
  nothing else, is read from the IR's xml: each Parameter's element
  type and rank, each Result's port precision and rank. The graph is
  created with `pfnCreate3` where the extension has it (1.12+), so a
  compile failure carries the compiler's own log in the
  `TURBO_E_RUNTIME` message, else `pfnCreate2`, and that
  `NGRAPH_LITE` graph is the one initialized.
  The load then initializes the compiled blob instead, when the graph
  extension exports it (`pfnGetNativeBinary2`,
  extension 1.7 or later, where the driver owns the view, or
  `pfnGetNativeBinary`, where the caller owns the buffer): the blob is
  copied, a new graph is created with `ZE_GRAPH_FORMAT_NATIVE` from
  those bytes and an empty build-flag string, that graph is
  initialized, and the `NGRAPH_LITE` graph is destroyed. The device's
  `graphFormatsSupported` is not read for this. Intel's driver sets it
  to `NATIVE` and then overwrites it with `NGRAPH_LITE` whenever its
  compiler loads (intel/linux-npu-driver,
  `umd/level_zero_driver/source/ext/graph.cpp`,
  `getDeviceGraphProperties`, the same in every tag from v1.5.0 to
  v1.38.0), and its graph create takes `NATIVE` either way. OpenVINO's
  NPU plugin imports a blob as `NATIVE` without checking the bit. So
  on a driver with a compiler bit `0x1` is always clear, and it says
  nothing about whether a `NATIVE` graph loads.
  A missing export, an empty blob, a driver refusal of the blob, or a
  `NATIVE` graph that fails to initialize is logged at debug and the
  `NGRAPH_LITE` graph is initialized instead: a load the compiled IR
  would have handled does not fail on the native path. A compile
  failure still fails the load.
  The order of those fallbacks is a plain table (`first` and `next` in
  `core/src/npu/graph/blob.rs`), tested over every outcome of every
  step. The refusals themselves are not run anywhere: the ignored
  device test (`core/tests/npu_native.rs`) takes only the paths a
  working driver takes (compile, export, a `NATIVE` create and
  initialize, and a later load from the kept blob). A missing or failing
  export, a refused fresh or kept blob, a `NATIVE` graph that fails to
  initialize, and the cleanup and cache updates on each are untested.
  The blob is kept in memory for the life of the process
  (`core/src/npu/graph/blob.rs`), so a later load of the same IR
  creates the `NATIVE` graph straight from it: no container is built
  and nothing is compiled. The key is the SHA-256 the manifest records
  for the xml and for the weights, which the core checked the files
  against before `model_load` (`turbo_backend_model.artifact_sha256`
  and `artifact2_sha256`), with the build flags, the compiler version,
  the driver version, and the device arch. Nothing is hashed in the
  backend. A caller whose description has no digests loads
  `NGRAPH_LITE`: hashing the weights again would cost more than the
  cache saves. A kept blob the driver refuses is dropped and the IR
  compiled again. Blobs carry the weights (hundreds of MB for a large
  model) and are held to 1 GiB in all, oldest out first. There is no
  on-disk copy: the only cache directory here is
  `TURBO_AUTOTUNE_CACHE`, which is opt-in and holds small JSON
  entries, not weights.
  On Arrow Lake (MiniLM, a release build) a first load costs about
  what an `NGRAPH_LITE` load does and a cached one about a sixth
  (device run, below), so `NATIVE` is the default and there is no
  switch for `NGRAPH_LITE`: the cell's graph format is predicted from
  the device before any session exists (`load_format`), and a session
  option could make the load differ from that prediction. The debug log
  names each load's steps and their times (`ir`, `key`, `lookup`,
  `container`, `compile`, `export`, `create`, `initialize`).
  Initialization (`pfnGraphInitialize`, or appended and
  synchronized, as the graph's properties ask) is the weights' move to
  the device. The
  compiled arguments are taken by name, `input_ids`, `attention_mask`
  and optionally `token_type_ids`, the names a BERT export gives; a
  graph whose input is named anything else is refused naming it, and
  no argument is ever assigned a role by position. Among several
  outputs only `last_hidden_state` is taken; a single output is the
  hidden states whatever its name. The compiled boundary is checked
  in full: ids, the mask and token types (where the graph takes them)
  are I64 or I32 of the same `[batch, seq]`, with device layout NC;
  the hidden states are FP32 or FP16 `[batch, seq, hidden]`, with
  device layout CHW. Those are the packed layouts the build flags
  asked for. A blocked or other device layout is refused, because the
  host writes packed rows. `hidden` equals the manifest's, and the
  compiled batch and seq equal `fixed_seq` and `fixed_batch`, which
  the manifest requires. The output precision is the session's
  compute dtype: FP16 is `DTYPE_F16` and FP32 is `DTYPE_F32`, and a
  manifest `compute_dtype` that names the other is refused.
  `turbo_session_get_info` reports that dtype. The NPU compiles static
  shapes: export the IR with the shape fixed and say it in the
  manifest, so the core caps sessions at it; a dynamic IR fails in the
  driver's compiler with its own message.
- **INPUT_EMBEDDINGS.** The host gathers each token's row from the
  `host_weights` artifact's `word_embeddings` table, F32
  `[vocab, hidden]`, and writes it as the graph's `word_rows` input
  `[batch, seq, hidden]`. Past the written length the frame repeats
  the first id. The mask becomes `attn_bias`
  `[batch, heads, seq, seq]`: 0 for a key the mask keeps and -100 for
  one it drops, the same value for every head and every query. Those
  are the input names the Hailo cut uses (`bundle/hailo/hef_compile.py`).
  A graph whose input is named anything else is refused, naming it.
  The device layout is CHW for the rows and NCHW for the bias, the
  packed layouts the build flags name. The host writes FP32 or FP16,
  whichever precision the compiler kept for that argument, and refuses
  any other. A token type other than 0 is
  `TURBO_E_UNSUPPORTED_OPTION`, naming the row and position, and the
  graph is not run: the cut folds type 0 in as a constant. Lookup is a
  host stage. The token-id path is unchanged.
- **The container is an implicit contract.** The graph extension's
  header defines NGRAPH_LITE's enum value and nothing about the
  buffer's layout: the bytes above are the contract between OpenVINO's
  NPU plugin (`serializeIR` in its compiler adapter) and the compiler
  in the driver, read from the plugin's source and pinned byte for
  byte in this backend's unit tests. The leading compiler version is
  what couples it: the compiler reads the buffer it is handed against
  its own version, which this backend takes from the same device probe
  the plugin uses. The accepted risk is that Intel changes the layout
  in a future compiler major version; the serializer side has been
  stable across compiler majors 4 through 7, a change would surface as
  a compile refusal carrying the compiler's own log (never a silent
  wrong answer), and the fix would be versioned here the way the
  plugin versions it.
- **Sessions.** Every byte a run touches is allocated when the session
  is made: one host buffer per graph input and one for the hidden
  states, a frame (`fixed_batch` rows of the compiled seq) each; the
  result vectors; and the session's copy of the rows. `embed_write`
  keeps the rows. A row whose token type is not 0 is
  `TURBO_E_UNSUPPORTED_OPTION`, naming the row and position, when the
  graph takes no token type input or when the artifact is
  `INPUT_EMBEDDINGS`. A row with no live token, which the core never sends,
  is `TURBO_E_INVALID_ARGUMENT` rather than a NaN from pooling over
  nothing. A run binds the session's buffers to the graph's arguments
  (argument values live on the graph, so runs on one model take turns),
  then per frame writes the inputs. A token-id graph writes each row's
  session tokens in the argument's own precision and leaves the rest of
  the compiled row zero. An embeddings graph writes the gathered word
  rows and the bias, and leaves unused rows zero. The execute is the
  whole compiled frame, including those zeros. `session_open` (and
  `session_create_tuned`) reports the format that frame was
  initialized as (`NGRAPH_LITE` or `NATIVE`) in
  `turbo_session_info.choices`. It does not measure
  kernels, and it does not read a cached choice or an environment
  variable: the graph that was created is the format, so a `NATIVE`
  load the driver refused says `NGRAPH_LITE`. The run
  appends `pfnAppendGraphExecute` on the
  context's immediate list, synchronizes, and pools each row's hidden
  states on the host (mean over the mask, the first token, or the last
  live one, summed in F64), cuts to `output_dim`, and normalizes when
  asked.
- **Late pooling and `cpu_threads`.** The session is made through
  `session_open`, and its vectors hold `max(max_batch, max_ranges)`
  rows. After `turbo_embed_write_ranges` the run encodes every row as
  usual, and as each frame comes back the host pools every range whose
  row is in that frame: the mean of the hidden states of the range's
  tokens whose mask is 1, summed in F64 in column order, cut to
  `output_dim`, normalized when asked, and written at the range's index.
  A range over a whole row gives that row's mean vector bit for bit.
  The device is not a CPU, so `turbo_session_desc.cpu_threads` must be
  0; any other value is `TURBO_E_UNSUPPORTED_OPTION` naming field 6.
- **What a result reports.** Stages: upload, encode and download on
  the device, pooling and normalize on the host. Lookup is on the
  device for a token-id graph and on the host for an embeddings graph,
  where the host does the gather. The vectors are `TURBO_PLACE_HOST`.
  `h2d_bytes` is the frames' input buffers (the gathered rows and the
  bias, for an embeddings graph), `d2h_bytes` the frames' hidden
  states. `host_allocs` and
  `device_allocs` are 0: the backend allocates nothing in a run. What
  the driver moves inside an execute is its own and is not counted.

## Bundles

A bundle runs on this backend when it carries a `FORMAT_OPENVINO_IR`
artifact whose `backends` lists `npu`: two files, the xml then its
weights, `compute_dtype` as the conversion fixed it, `graph_input`
`INPUT_TOKEN_IDS`, `graph_output` `OUTPUT_HIDDEN_STATES`, and the shape
compiled in as `fixed_seq` and `fixed_batch`. The MiniLM recipe's
`openvino-f16` artifact is that file: `backends: ["npu"]`, `fixed_seq`
128, `fixed_batch` 1, converted from `onnx-f32`. The driver's compiler,
not OpenVINO on the machine, builds it for the device at
`turbo_model_load`. `target` may name an `arch` label to pin an IR to
one NPU generation, or stay empty for any.

OpenVINO is used only while the bundle is made. The reference image
(`bundle/reference`, `openvino==2026.3.0`) runs
`onnx_to_openvino_ir.py`: `openvino.convert_model` on the F32 export,
a reshape of every rank-2 input to `[fixed_batch, fixed_seq]`, then
`openvino.save_model` with `compress_to_fp16=True`. That pass rewrites
Constant weights. It does not change the Result, so an IR saved that
way has a FP32 hidden-state port. The build flags copy that port into
`--outputs_precisions`, and the driver's compiler reports the output
argument at that precision. `model_load` then refuses a manifest
`compute_dtype` of `DTYPE_F16` with "the graph computes in DTYPE_F32".
That check stays. The script sets each output tensor to f16 with
`PrePostProcessor` before saving, which is the step OpenVINO's NPU
compile tool takes for an FP16 output (`-op FP16`). The saved Result
port is FP16, the flag names that Result (`last_hidden_state:FP16`),
and the script exits if a Result is anything else. The ids stay integer. That is the same weight
compression `ovc` performs
(`ovc onnx/model.onnx --input "input_ids[1,128],attention_mask[1,128],token_type_ids[1,128]" --compress_to_fp16=True --output_model openvino/model.xml`),
plus the output conversion and the opset lowering. The script is what
the tool runs, because it also writes the `produced_by` report. The
library never links OpenVINO.

`convert_model` fuses attention into `ScaledDotProductAttention`, an
opset 13 layer. The Arrow Lake driver reports
`maxOVOpsetVersionSupported` 11, and `model_load` refuses an IR whose
highest layer opset is above that. The script builds the subgraph
OpenVINO's `ScaledDotProductAttentionDecomposition` pass builds (the
Python package does not wrap that pass): MatMul, scale, mask, softmax,
MatMul, ops at opset 8 or below. After `save_model` it reads every
layer `version="opsetN"` the backend reads, and exits if any is above
the cap, naming the type. The cap is `--max-opset` (default 11). It
does not rewrite a layer's version attribute. The MiniLM
recipe's `reference.produced_by.container` is the image the seal
recorded:

`turbo-reference@sha256:994f2d1b0c61669a2cf3c3d89b1b6d58fe9b82b7560602801e0da69d83b5786a`

That string is `turbo-reference@` plus `docker image inspect --format "{{.Id}}" turbo-reference`
after `docker build -t turbo-reference bundle/reference` on the
machine that sealed the MiniLM bundle. The image contains
`onnx_to_openvino_ir.py` and OpenVINO 2026.3.0. A machine converts
when that id is present. The MiniLM pin stays `994f2d1b`.

On main, the MiniLM recipe pins
`turbo-reference@sha256:994f2d1b0c61669a2cf3c3d89b1b6d58fe9b82b7560602801e0da69d83b5786a`.
Commit `ab1d3d9` adds an `openvino-f16` artifact to `bge-small-en-v1.5`,
`bge-base-en-v1.5`, and `bge-large-en-v1.5`: `FORMAT_OPENVINO_IR` with
`openvino/model.xml` and `openvino/model.bin`, backend `npu`,
`INPUT_TOKEN_IDS`, `DTYPE_F16`, `fixed_batch` 1, `fixed_seq` 128,
produced from `onnx-f32`. The same commit repins each recipe's
`reference.produced_by.container` to the MiniLM image above. `bge-m3`
and `bge-m3-8192` pin
`turbo-reference@sha256:0e153c1db87c62f55ff6f918c7d8a0120c3d2e5d45d3f5a0336e81153c12dd6b`.
Only the bge-m3 recipes pin `0e153c1d`.

The three BGE v1.5 recipes also carry `openvino-embeddings-f16`, the
`INPUT_EMBEDDINGS` cut described under The embeddings cut, listed after
`openvino-f16`, so a load takes the token-id IR unless it names the
other. They pin
`turbo-reference@sha256:9655462999d56c8b4b38177d27a97aeec91bc586407e073035fb8301c0ece2db`,
an image built with the converter that cuts the BGE exports, and stage
the MiniLM calibration texts for the cut's check. `make` in that image
sealed all three, every conversion with `produced_by.reproducible` true.
Each cut records `calibration_texts` 180 and `onnx_cut_max_abs_diff` 0,
and `cut_max_abs_diff` is 0.00179 for bge-small, 0.00198 for bge-base
and 0.00298 for bge-large. Their NPU records are at the end of Speed,
below.

From the workspace root, on Linux or on Windows with Docker Desktop
(PowerShell; the same commands):

```
docker build -t turbo-reference bundle/reference
docker image inspect --format "{{.Id}}" turbo-reference
cargo run -p turbo-bundle -- make bundle/recipes/all-minilm-l6-v2.json <upstream-dir> <bundle-dir>
```

`<upstream-dir>` is a checkout of the model's repository at the commit
the recipe names (the tool fetches when it can; a directory already
holding those files is the offline path, bundle/README.md). The convert
step writes `openvino/model.xml` and `openvino/model.bin`, and the
embeddings cut writes `openvino/embeddings.xml` and
`openvino/embeddings.bin`. `make` then seals every conversion the
recipe names. The Hailo image the recipe pinned then
(`turbo-hailo-dfc@sha256:0972b97df2cfba9ba20abf9efa99a7f57ec675a00e6712a610f6cbd410a575b2`,
since rebuilt; docs/hailo.md) is built locally, and `bundle/hailo/Dockerfile` needs a wheel this
repository does not carry. That image was absent for the make that
sealed the other MiniLM artifacts, so the HEF was left out. That
make ran in `994f2d1b`, and `turbo-bundle verify` passed. The sealed
artifacts are `weights-f32`, `onnx-f32`, `onnx-f16`, `openvino-f16`,
and `openvino-embeddings-f16`. The reference and each conversion
record the pin above. `openvino-f16` has `produced_by.reproducible`
true. `openvino-embeddings-f16` records `cut_max_abs_diff` 0.00451
and `produced_by.reproducible` false: the two runs differed. That
seal is the bundle made here. It is not the hardware session. The
Arrow Lake session is recorded under Hardware. The weights, the
ONNX files, and both IRs are not in git.

A machine without Docker does not run the script on the host. Make
the bundle on a Linux machine that has the pinned image, and copy the
sealed bundle over. `seal` assembles a manifest from files a container
already wrote. Each conversion report names that image. A report with
no container, or with `container` `host`, is refused. `seal` opens
`<file>.report.json` first. For the token-id IR that name is
`model.xml.report.json` in the openvino directory. `report.json` in
that file's directory is used when the named report is absent. It does not leave the report in the bundle. A conversion
whose files are absent is omitted. A partial IR (the xml without the
weights, or the files without the report) is refused.

```
cargo run -p turbo-bundle -- seal bundle/recipes/all-minilm-l6-v2.json <upstream> <bundle>
```

`<bundle>` must not already hold a `manifest.json`. `seal` copies the
upstream files the remaining artifacts name, checks each recipe-local
file it still carries against its pin, fills `files` with sizes and
SHA-256, and verifies through the core.

### The embeddings cut

`openvino-embeddings-f16` is a second IR, `INPUT_EMBEDDINGS`,
`host_weights` `weights-f32`, the same frame (`fixed_seq` 128,
`fixed_batch` 1). The script cuts the export, checks the ONNX cut
against it, lowers the graph, saves the IR, and checks that saved IR
again. The container runs the same script with `--cut embeddings`. The
report `seal` opens for this artifact is:
`openvino\embeddings.xml.report.json`. It is not `openvino\report.json`.
That file is the token-id IR's report, and a seal of both files that
bound it here would be refused. The embeddings report must contain
`cut=embeddings` and `cut_max_abs_diff`. The token-id report must
contain neither.

The rows are the 180 texts of `all-minilm-l6-v2.calibration.jsonl` plus one
synthetic row with a mask hole. The ONNX cut, before lowering, must be within 1e-4 of the
export on a kept position. After `save_model` (`compress_to_fp16`,
FP16 Results, SDPA lowered to opset 11 or below) the saved IR is
compared the same way. `cut_max_abs_diff` is that second difference.
FP16 compression is not the 1e-4 ONNX tolerance. The saved IR must be
within 0.02. The MiniLM cut measured 0.00451 on these texts. The bias is
found as what every attention Softmax adds to its scores, whether the
export scales the query-key product before that add, as BGE's do, or the
query before the product, as MiniLM's does. Both
checks compile with `INFERENCE_PRECISION_HINT`
`f32`. The CPU plugin's default hint lowers the fused attention, and
the static cut then disagrees with the export by about 1e-2 on a kept
position. The script exits if either check is over its tolerance, if a
layer opset is above the cap, or if a Result is not FP16. The gathered
inputs stay FP32.

The recipe lists `openvino-f16` before `openvino-embeddings-f16`, and
both name `npu`. The loader takes the first artifact it can run, so a
bundle that contains both loads the token-id IR unless the load names
the other:

- `turbo_model_load_desc` with `turbo_model_desc.graph_input`
  `TURBO_GRAPH_INPUT_EMBEDDINGS` or `TURBO_GRAPH_INPUT_TOKEN_IDS`;
- else the `TURBO_NPU_GRAPH_INPUT` environment variable,
  `INPUT_EMBEDDINGS` or `INPUT_TOKEN_IDS`, read at each load on an npu
  device. Any other value fails the load with
  `TURBO_E_INVALID_ARGUMENT`. `turbo-bench`, `turbo-kserve` and the
  tests load through it.

The choice belongs to the load, not to a session: the graph is compiled
and its weights are placed when the model loads, and every session on
the model runs that graph. A bundle without the cut asked for is
`TURBO_E_BUNDLE_NO_ARTIFACT`, naming what each artifact has. The other
cut is never loaded in its place.
`seal` copies `weights/model.safetensors`, which is the host table.
Set `TURBO_TEST_BUNDLE` to an absolute path or a path relative to the
workspace root. The NPU, native NPU and conformance tests all use that
directory, even when Cargo starts in a member crate.

Hardware records that seal. Commit `5717dc5` records the
embeddings-sealed MiniLM on intel-npu: the npu tests passed 10,
including `a_run_reports_its_frames_and_where_each_stage_ran` with
lookup on the host, and conformance passed 3. Commit `6d904e7` records
that the IR compiled on AI Boost (`cut_max_abs_diff` 0.00451,
`turbo-bundle verify` exited 0). Verify and conformance passed. The
LOOKUP stage re-run is the receipt in `5717dc5`.

### DeBERTa-v2 encoder preflight

For GLiNER small v2.1, GLiNER2 base v1 and GLiREL large v0, run
`bundle/reference/deberta_ir.py` from the repository root in the
[reference image](../bundle/reference/Dockerfile). Mount the repository
and the verified encoder bundle read-only and give the output its own
writable parent directory. The bundle needs a single F32 safetensors
artifact and the reference IDs and lengths. Keep GLiREL and the
converted IR local under its [licence](glirel-relations.md).

```sh
python -m unittest bundle.reference.test_deberta_ir bundle.reference.test_deberta_probe
python -m bundle.reference.deberta_ir "$bundle" "$output/s256" --seq 256
python -m bundle.reference.deberta_ir "$bundle" "$output/s512" --seq 512
sha256sum "$output"/s{256,512}/cpu.json
```

Each run fixes the batch at one and folds the relative position indices
into constants for both attention terms in every layer. The ONNX step
keeps the mask within the driver's opset 11 limit. The saved IR takes
I32 `input_ids` and `attention_mask`, keeps F32 weights and returns F16
`last_hidden_state`. The script reloads the saved XML and BIN on the
OpenVINO CPU plugin with the F32 hint. It compares every live row with
the upstream PyTorch CPU encoder on the same unpadded IDs. Short cases
test padding, and longer cases use their first `fixed_seq` IDs. The
bundle must exercise both padded and full frames. The GLiNER row gates
in `analysis/gliner/tests/real_device.rs` apply here too, with maximum
absolute difference below 0.025 and minimum cosine at least 0.99999.

Each output directory contains the IR (`model.xml` and `model.bin`),
the packed IDs and upstream F32 live rows (`cases.npz`), and a CPU
receipt (`cpu.json`). The receipt records the model, shape, OpenVINO
version, per-case differences and SHA-256 digests of the manifest,
IR and replay data. Keep the two receipt digests from the exporter
separately. Treat replay data like the model weights.

### Probe the Intel driver on Windows

Copy each complete output directory to the Windows host. From the
repository root, use Python 3.12 with OpenVINO 2026.5.1 and NumPy 2.5.5,
the newest releases the probe has run with on the driver. The reference
image stays on OpenVINO 2026.3.0 for exporting, and each receipt records
the version that wrote it. Repeat for each shape with its own digest and
new report and log filenames.

```powershell
python -m pip install openvino==2026.5.1 numpy==2.5.5
$sha = Read-Host 'SHA-256 of s256/cpu.json from the exporter'
python -m bundle.reference.deberta_probe .\s256 .\s256.json --cpu-sha256 $sha *> .\s256.log
if ($LASTEXITCODE -ne 0) { throw 'Inspect s256.json and s256.log' }
```

The probe verifies all three files against the trusted CPU receipt.
It selects the Intel driver compiler, bypasses driver caching for
compilation and checks the compiler version and execution device on
both the fresh model and its reimported blob. It reads the compiler
type on the fresh model only, since a reimported blob does not report
one and keeps the compile it came from. The report includes the
host OS, driver and compiler versions, compile and in-memory import
times, and live-row differences for each case. The host CPU (F32 hint)
and both NPU runs use the first full frame for five warm-ups followed
by 50 synchronous calls. The median and 95th percentile include input
and output handling.

For a sealed GLiNER small v2.1 S256 export, the optional relative-shift
exporter folds c2p and p2c bucket selection into the constant projections.
It checks every head's indices, preserves the mask and copies the sealed
cases. It writes a new IR and CPU receipt in a fresh directory.

```powershell
python -m bundle.reference.deberta_relative_shift .\s256 .\s256-shift --cpu-sha256 $sha
```

Use the new receipt digest to run the intact Windows probe on the new IR.
Layer splitting expects the original gather graph.

The driver's compiler lowers every F32 layer to F16, and the residual
stream of GLiNER small v2.1 does not keep its rows through that. One
dimension of the normalised stream sits near -15 while the others stay
near unit size, and the last layer norm scales what the stream lost by
up to 3. `deberta_f16.py`
shows this without a device: it rounds each layer's result to F16 on the
CPU, once and to nearest, which is the best a device can do, and sets a
result below the smallest normal F16, 2^-14, to zero, since the NPU keeps
no subnormals. A graph
outside the row limits there is not expected to pass on the NPU. A graph
inside them still needs the physical run.

The compiler keeps a layer in F32 when two things hold together: the IR
marks the layer with OpenVINO's `DisablePrecisionConversion` attribute,
and the compile sets `EXECUTION_MODE_HINT` to `ACCURACY`. Either one
alone changes nothing. The mark is matched by layer name and type when
precision is lowered. The compiler turns a rank-3 MVN into its rank-4
form before that, so a mark on a rank-3 MVN is lost, and an unmarked
reshape between two marked layers is a step through F16.

The mark has two spellings, and which one a compiler reads depends on
its version. OpenVINO wrote it as `precise` before 2026.3. From 2026.3
it writes `DisablePrecisionConversion`, reads both, and never writes the
older one again. The compiler looks only for the older one up to 8.2 and
for either from 8.3. Intel's own builds of the compiler show this
without a device:

| Compiler | Shipped in | Marks it keeps in F32 |
| --- | --- | --- |
| 8.1 | OpenVINO 2026.2.1 | `precise` only |
| 8.2 | OpenVINO 2026.3.1 | none: its OpenVINO renames the mark before the compiler looks |
| 8.5 | OpenVINO 2026.5.1 | either |

The 32.0.100.4778 driver reports compiler 8.1. Its build reads marks
as the 8.1 above does: it keeps the stream in F32 only for an IR file
that still carries `precise`. The OpenVINO 2026.5.1 plugin rewrites the
model before it hands it to the driver, which drops that spelling, and
the 8.1 compiler then builds the same blob it builds for the unmarked
graph. The library sends the IR file as it is, so the older spelling
reaches the driver.

The stream exporter therefore moves the stream to rank 4,
`[1, seq, 3, 256]` for 768 units, with the opset2 MVN the compiler
imports as it is: the layer norms, their gain and bias, the residual
adds with the bias of the branch they close, and the embedding mask. It
marks each of those layers in both spellings, writing the file itself
because OpenVINO would keep only the newer one, and leaves the attention
and feed-forward branches in F16.

The rows of 256 are there for the driver's compiler. The 8.1 compiler
builds an F32 addition whose time depends on the shape. With the stream
as `[1, seq, 768, 1]` the 37 additions took 123 of the encoder's 159 ms.
One addition over 256 tokens of 768 units, alone in a graph, as the
NPU's profiler counted its time over the four processors that run it:

| Units as rows by columns | Busy ms, F32 addition |
| --- | ---: |
| 768 by 1 | 18 |
| 1 by 768 | 5.4 |
| 2 by 384 | 5.2 |
| 3 by 256 | 0.47 |
| 8 by 96 | 0.52 |
| 24 by 32 | 0.9 |
| 48 by 16 | 1.4 |

F32 subtraction and division are as slow as addition at 768 by 1. F32
multiplication and MVN take the same time in every shape, and so does
the whole encoder with the 8.5 compiler. The shape changes no row: every
figure of the sealed cases is the same in both.

It refuses a graph whose stream it cannot identify. It checks the saved
IR on the CPU against the sealed cases, checks it again with every
unmarked layer rounded to F16, and refuses to write an export outside the
limits in either. The receipt lists both sets of rows, the emulated rows
of the parent export, and the number of marked layers.

The F32 stream is not enough on its own. Three things the device does
inside the F16 branches still take the rows outside the limits, and the
emulation above shows the first and the third, so the stream exporter
refuses the relative-shift export as it stands. `deberta_kernels.py`
rewrites that export first. Each point was measured on the NPU with a
model of one layer, over every F16 input:

* A value below 2^-14 arrives as zero. A softmax weight under 6.1e-5 is
  such a value, and in a row of 256 keys the thin weights together carry
  a share the context needs. The Softmax kernel's rows also sum to
  between 0.996 and 1.002. The exporter builds softmax from
  `exp(x - max + 4)`, sums a row as a product with a column of ones,
  scales each weight by 256 over that sum, and multiplies the context by
  1 / 256 after its product. A weight then stays above zero down to
  about 1e-6 of the largest in its row, and 4, 256 and 1 / 256 are exact
  in F16.
* The Gelu kernel computes the tanh approximation whatever the layer
  asks for, and with a bias of its own: 69% of its results are the
  nearest F16. Exp and Sigmoid returned every result within one F16
  step. The exporter writes GELU as `x * sigmoid(a x + b x^3 + c x^5)`,
  which follows the exact function within 3e-5, folds `a` into the
  dense layer before it and `1 / a` into the one after, and holds the
  even part of the polynomial from `|x| = 8`, because the polynomial
  turns over at 8.35, crosses zero at 11.1, and the encoder drives
  units well past both.
* A scalar constant is rounded to F16 like any other value. The score
  scale `1 / sqrt(3 * 64)` becomes 3.5e-4 too small, on every score
  alike. The exporter scales the key projection so that the layer that
  scaled the keys multiplies by 1 / 16, and moves the rest into the two
  relative-position tables. The two layers that scaled the position
  scores are gone.

It also lets the mask select the kept positions directly instead of
their negation, and fills the others with the lowest finite F16 value.
It refuses a layout it does not recognise, checks the saved IR on the
CPU against the sealed cases, and writes its own receipt, which names
the parent export.

`deberta_calibrate.py` runs between those two. The kernels export is
exact in F32, and what is left on the device is rounding: every weight
and every result becomes an F16 value. The step changes how large those
errors come out on ordinary text. It fits constants to frames of such
text and adds one layer to each attention, a subtraction on the keys.

* Row offsets. Softmax ignores a value added to every score of a row,
  and F16 does not: a score near zero is kept forty times finer than one
  near eight, and the keys that get the attention sit at scores of size
  3 to 5 in GLiNER small. The step takes one vector from every key,
  after the layer that scales the keys, and another from every row of
  the content-to-position table. Each moves a whole row of scores by an
  amount that depends only on its query. Both are fitted by least
  squares so that the scores the calibration rows attend to come close
  to zero each time the device rounds them: as content score, as
  position score, as the sum of the position scores and as the total.
* Error feedback. The compiler rounds each weight of a dense layer to
  its nearest F16 value, and the errors of a row add up at random. The
  step rounds a layer one input column at a time and takes what a column
  lost out of the columns not yet rounded, in proportion to how the
  inputs of the calibration frames move together. Every weight it writes
  is an F16 value, so the compiler has nothing left to round. Five in
  six stay within one F16 step of their own value and none moves more
  than 5e-4.

It never scales a weight matrix down. A weight under 2^-14 arrives as
zero, and folding the keys' scale of 1 / 16 into their projection would
put one weight in eighty there.

The frames are `bundle/reference/calibration/gliner.frames`: 72 frames,
10,525 tokens, cut by `deberta_calibration.py` from 24 of this
repository's documents. Each text gives a full frame, a short one and
one laid out as GLiNER packs a request, with one of five label sets.
No sealed case and no text of the tables below is among them, and the
step does not read the sealed cases for the fit. It checks the saved IR
against them on the CPU and writes a receipt that names the parent
export, the digest of the frames, the share of the attended scores'
size that is left (0.17 for GLiNER small S256) and each layer's error
against nearest rounding (0.22 over all 36 layers).

An encoder shorter than 256 tokens takes the same file. A frame that is
too long for it is cut into pieces of the encoder's length, each between
the frame's first and last token, and the last piece ends where the frame
does, so every token is used. That gives 104 frames for 192 tokens, 135
for 128 and 220 for 64.

```powershell
python -m unittest bundle.reference.test_deberta_f16 bundle.reference.test_deberta_kernels bundle.reference.test_deberta_calibrate bundle.reference.test_deberta_stream
$shift = (Get-FileHash .\s256-shift\cpu.json -Algorithm SHA256).Hash.ToLower()
python -m bundle.reference.deberta_kernels .\s256-shift .\s256-kernels --cpu-sha256 $shift
$kernels = (Get-FileHash .\s256-kernels\cpu.json -Algorithm SHA256).Hash.ToLower()
python -m bundle.reference.deberta_calibrate .\s256-kernels .\s256-calibrated --cpu-sha256 $kernels --frames bundle\reference\calibration\gliner.frames
$calibrated = (Get-FileHash .\s256-calibrated\cpu.json -Algorithm SHA256).Hash.ToLower()
python -m bundle.reference.deberta_stream .\s256-calibrated .\s256-stream --cpu-sha256 $calibrated
```

The step was chosen on the emulation, which rounds every unmarked layer
to F16 on the CPU. Over 64 development texts that are neither
calibration frames nor rows of the tables below, held to the limits of
those tables:

| Export, emulated | Root mean square error | Texts outside the limits |
| --- | ---: | ---: |
| kernels, stream | 0.001198 | 15 of 64 |
| kernels, calibrated, stream | 0.001030 | 5 of 64 |

The error fell on 62 of the 64 texts, by 13% at the median. Eight of
the texts are packed as GLiNER requests, and those went from 3 outside
to none. The fit uses the CPU's own arithmetic, so another machine or
another OpenVINO version writes a slightly different `model.bin`. Name
an export by its receipt, and measure the one that will be used.

#### Without the calibration

The first of two sessions on Windows Arrow Lake (`Intel(R) AI Boost`,
driver 32.0.100.4778, OpenVINO 2026.5.1) ran exports without that step,
written by the commands above less the two calibration lines. It ran the
ten sealed GLiNER small v2.1 S256 cases, batch 1, on `NPU.0` and on the
CPU of the same machine. The
NPU rows were compiled by the 8.5 compiler that ships in the OpenVINO
plugin (`NPU_COMPILER_TYPE` `PLUGIN`), in accuracy mode, with the driver
cache bypassed. Each timing is 50 runs of the full frame after 5
warm-ups.

| Export | Device | p50 ms | p95 ms | Cases inside the limits | Worst row | Lowest cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sealed | CPU, F32 | 44.20 | 46.11 | 10 of 10 | 0.00779 | 0.99999995 |
| relative shift, stream | NPU | 26.43 | 26.93 | 1 of 10 | 0.05149 | 0.99999037 |
| relative shift, kernels, stream | NPU | 34.73 | 34.94 | 10 of 10 | 0.01857 | 0.99999887 |

The limits are a worst row under 0.025 and a cosine of at least 0.99999.
The CPU ran again after the NPU rows, at 43.84 ms (p95 46.06). The last
row compiled in 3.0 s. Its exports were written on that machine
by the commands above, and its `model.bin` has SHA-256
`021ef866ac7efa1013bea3eda6f905436913cb519c87b7419e6e494e114ff318`.
The margin to the row limit is small. Rounding decides which case comes
out worst: the emulation gives the same export 0.0195 on that machine
and 0.0212 on another CPU, and the device 0.0186.

The sealed cases are a small sample: only one of their texts fills the
frame. The same session therefore ran fourteen other texts on `NPU.0`,
none of which any step above was compared on: contract, clinical,
incident and narrative prose, German and French, a code fragment, a
table of figures, one phrase repeated to the end of the frame, and
short inputs. Seven of them fill the frame. Each was held to the same
limits against the sealed export's rows on the CPU, taken before their
last conversion to F16.

| Export | Device | Texts inside the limits | Worst row | Lowest cosine |
| --- | --- | ---: | ---: | ---: |
| sealed | CPU, F32 | 14 of 14 | 0.00781 | 0.99999995 |
| relative shift, stream | NPU | 0 of 14 | 0.07279 | 0.99997810 |
| relative shift, kernels, stream | NPU | 12 of 14 | 0.02704 | 0.99999763 |

The two texts outside are the German one, at 0.0259, and the repeated
phrase, at 0.0270. Both keep their cosine. The emulation had put the
first inside at 0.0217 and the second outside at 0.0297. So the kernels
export passes the sealed cases, and a text it has not seen can still
come out a little over the row limit.

#### With the calibration

The second session, on the same machine, driver and OpenVINO, ran the
export with the calibration step. The two NPU compilers are the 8.5 one
in the OpenVINO plugin, called through OpenVINO by `deberta_device.py`
below, and the 8.1 one in the driver, called by the library itself in
the Rust test described after it. The machine was otherwise idle. The NPU row
is the typical one of nine runs, whose p50 lay between 34.7 and 36.2 ms.
Two of them had a p95 near 45 ms, with the same p50.

| Export | Where | p50 ms | p95 ms | Compile s | Cases inside the limits | Worst row | Lowest cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sealed | CPU, F32, OpenVINO | 44.4 | 46.8 | 0.8 | 10 of 10 | 0.00779 | 0.99999995 |
| calibrated, stream | NPU, plugin's compiler | 34.8 | 35.2 | 3.0 | 10 of 10 | 0.01435 | 0.99999930 |
| calibrated, stream | NPU, the library with the driver's compiler | 39.6 | 47.0 | 3.1 | 10 of 10 | 0.01435 | 0.99999930 |

The CPU rows are OpenVINO's, and not the library's own CPU encoder,
which was not timed there. A request alone is therefore answered 1.28
times as fast as on that CPU with the plugin's compiler, and 1.12 times
as fast with the driver's. The worst row and the lowest cosine of the
two compilers agree to every digit shown. The driver's takes 5 ms more:
it still builds F32 additions slower, and makes copies that the 8.5
compiler does not.

The fourteen other texts ran once, on the calibrated export with the
plugin's compiler: 14 of 14 inside the limits, worst row 0.02258, lowest
cosine 0.99999824. That run came before the stream was laid out in rows
of 256. The German text and the repeated phrase, outside before, came to
0.0198 and 0.0226. The margin to the row limit stays small, and other
texts do cross it: two of the four in the library's row test, by up to
0.0269. What a server answers with these rows, beside the CPU's, is in
[On an Intel NPU](gliner.md#on-an-intel-npu).

What did not help: the NPU's turbo mode (34.7 ms), and more requests at
once. The NPU encodes at most 29.3 full frames a second with any
performance hint and any number of requests.

`deberta_device.py` is that check as one command. It holds an export to
the limits where `--on` says: `cpu`, in F32; `f16`, the emulation, which
needs no device; `plugin` or `driver`, the NPU with the compiler of that
name. Without frames it runs the export's sealed cases. With frames it
runs those texts against the sealed export on the CPU, taken before its
last conversion to F16. It writes a report with every text's rows, the
timing of the longest frame over 50 runs after 5 warm-ups, and for the
NPU the device, the driver, the compiler that built the blob and the
compile time. A text outside the limits fails the run after the report
is written. On the NPU it also refuses a blob built by the other
compiler, any execution device but the one NPU, and a marked export
whose accuracy-mode blob is the default-mode blob.
`--turbo` asks the driver for the NPU's turbo mode, for both of the
compiles whose blobs are compared, and the report records that it was
asked. It holds the driver's compiler to the marks too, so through
OpenVINO 2026.5.1 `--on driver` stops on this driver, as described below.

The fourteen texts are the files of `bundle/reference/held_out/texts`,
and `bundle/reference/held_out/gliner.frames` is what
`deberta_calibration --whole` cuts from them: the first 256 ids of each
text as the tokenizer encodes it. Do not fit or compare a step on them.

```powershell
python -m unittest bundle.reference.test_deberta_device
$sealed = (Get-FileHash .\s256\cpu.json -Algorithm SHA256).Hash.ToLower()
$stream = (Get-FileHash .\s256-stream\cpu.json -Algorithm SHA256).Hash.ToLower()
python -m bundle.reference.deberta_device .\s256-stream .\sealed-plugin.json --cpu-sha256 $stream --on plugin
python -m bundle.reference.deberta_device .\s256-stream .\held-out-plugin.json --cpu-sha256 $stream --on plugin --frames bundle\reference\held_out\gliner.frames --sealed .\s256 --sealed-sha256 $sealed
```

The rows of the two tables without the calibration were taken by scripts
typed in that session, before this command existed. With `--on f16` it
returns the
emulated figures quoted there for the export without calibration: 13 of
14 texts inside, the repeated phrase at 0.0297.

A machine with an NPU has a CPU and usually a GPU beside it, and an
indexing run can feed all three. `deberta_together.py` counts the
frames each of them encodes in a second, each alone and then all at
once. Every device named gets its own export and is compiled for that
device only. A device first has to keep its export's sealed cases
inside the limits, and every sixteenth frame it encodes under load is
held to them again, so a device is never counted for frames it gets
wrong. The NPU is compiled and checked as `deberta_device` does it.
The three share one power budget and one memory bus, so the total at
once is a measurement of its own and not the sum of the three alone.

```powershell
python -m unittest bundle.reference.test_deberta_together
python -m bundle.reference.deberta_together .\together.json --cpu .\s256 $sealed --cpu-hint throughput --gpu .\s256 $sealed --npu .\s256-stream $stream
```

`--gpu-precision f16` asks the GPU for F16, `--cpu-threads` leaves
cores to the threads that feed the other two, `--npu-compiler` names
the compiler as above, and `--npu-turbo` asks for turbo mode.

Full frames of 256 tokens a second in the second session, with the
sealed export on the CPU (throughput hint, five requests) and on the GPU
(F32), the calibrated one on the NPU, and every frame that was checked
inside the limits:

| Devices | CPU | GPU | NPU | Together |
| --- | ---: | ---: | ---: | ---: |
| CPU alone | 33.3 | | | 33.3 |
| GPU alone | | 25.2 | | 25.2 |
| NPU alone | | | 28.4 | 28.4 |
| CPU and GPU | 26.6 | 12.4 | | 39.0 |
| GPU and NPU | | 16.7 | 22.1 | 38.8 |
| CPU and NPU | 27.2 | | 13.2 | 40.4 |
| all three | 22.7 | 9.2 | 11.4 | 43.3 |

So all three give 1.3 times the frames of the CPU alone. With enough
requests waiting, the CPU alone does more than the NPU alone; the NPU's
gain is one request at a time, and the CPU it leaves free. The GPU has
to compute in F32: in F16 it puts 9 of the 10 sealed cases outside the
limits, on the sealed export and on the marked one.

#### Other encoders and 512 tokens

The same steps export GLiNER2 base v1, GLiREL large v0 and frames of 512
tokens. A third session on that machine ran their sealed cases, batch 1,
with the timing of the tables above. All three exports have the
calibration step, on the frames of 256 tokens that GLiNER small uses.

| Export | Where | p50 ms | p95 ms | Cases inside the limits | Worst row | Lowest cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GLiNER2 base, 256 | CPU, F32, OpenVINO | 88.4 | 90.7 | 10 of 10 | 0.00778 | 0.99999995 |
| GLiNER2 base, 256 | NPU, plugin's compiler | 67.9 | 70.7 | 10 of 10 | 0.01404 | 0.99999917 |
| GLiNER2 base, 256 | NPU, the library with the driver's compiler | 77.1 | 78.5 | 10 of 10 | not recorded | not recorded |
| GLiNER small, 512 | CPU, F32, OpenVINO | 105.1 | 108.6 | 10 of 10 | 0.00782 | 0.99999995 |
| GLiNER small, 512 | NPU, plugin's compiler | 100.1 | 102.0 | 10 of 10 | 0.02386 | 0.99999822 |
| GLiNER small, 512 | NPU, the library with the driver's compiler | 112.5 | 114.3 | 10 of 10 | not recorded | not recorded |
| GLiREL large, 256 | CPU, F32, OpenVINO | 289.6 | 296.9 | 5 of 5 | 0.00665 | 0.99999997 |
| GLiREL large, 256 | NPU, plugin's compiler | 193.8 | 195.2 | **4 of 5** | 0.07541 | 0.99997589 |
| GLiREL large, 256 | NPU, the library with the driver's compiler | 220.4 | 224.6 | **4 of 5** | 0.07541 | 0.99997589 |

GLiNER2 gains what GLiNER small does. Without the calibration step it
also keeps all ten cases (worst row 0.01428, 67.7 ms). A frame of 512
tokens gains nothing: attention costs four times what it does at 256, so
one frame of 512 takes the NPU longer than two of 256, which take about
70 ms. Its worst row is also close to the limit.

**GLiREL is faster on the NPU and outside the limits.** Its one text
that fills the frame has a row at 0.0754. `deberta_stream` refuses to
write the export for that reason, and the row was measured on a copy
written without that check. The cause is the model and not one layer.
Followed through the layers, the error of that row grows about a
hundredfold between layers 9 and 16, while the median row's stays level.
Rounding only the query projections to F16 already puts it outside, and
so does rounding only the keys or only the scores. The emulation shows
how often this happens, on the 72 calibration frames (10,525 rows), each
export against itself in F32:

| Export | Median row | 99% of rows below | Worst row | Rows outside | Frames outside |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLiNER2 base, no calibration | 0.0037 | 0.0156 | 0.0312 | 1 | 1 |
| GLiREL large, no calibration | 0.0044 | 0.0156 | 0.1953 | 9 | 8 |
| GLiREL large, calibrated | 0.0039 | 0.0156 | 0.2109 | 9 | 7 |

So the typical GLiREL row is as good as GLiNER2's, about one row in a
thousand is outside, and the calibration does not change that, even on
the frames it was fitted to. One frame in ten would miss the limits,
whatever the sealed cases say. What such a row does to the relations
GLiREL returns has not been measured.

#### Shorter frames

A graph costs its whole frame whatever a row holds, so the shorter
encoders are for the shorter texts. They are exported by the same steps,
with `--seq 192`, `128` or `64` in the first. A fourth session on that
machine (2026-12-31) ran each on its sealed cases, cut to the frame where
they are longer. There the graphs were cut from the sealed exports of 256
tokens, and their reference rows are their own on the CPU in F32. The
times are p50 and p95 in milliseconds of a full frame.

| Export | CPU, F32, OpenVINO | NPU, plugin's compiler | NPU, the library with the driver's compiler | Cases inside the limits | Worst row | Lowest cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLiNER small, 192 | 33.2, 35.3 | 22.2, 22.6 | 26.7, 26.9 | 10 of 10 | 0.01910 | 0.99999928 |
| GLiNER small, 128 | 22.9, 24.8 | 13.1, 13.6 | 15.4, 15.6 | 10 of 10 | 0.01463 | 0.99999934 |
| GLiNER small, 64 | 12.5, 13.6 | 8.3, 8.8 | 8.4, 8.5 | 10 of 10 | 0.02200 | 0.99999890 |
| GLiNER2 base, 192 | 65.6, 68.2 | 42.9, 43.9 | 51.6, 52.5 | 10 of 10 | 0.01291 | 0.99999928 |
| GLiNER2 base, 128 | 46.9, 63.9 | 25.0, 25.2 | 29.6, 29.9 | 10 of 10 | 0.01356 | 0.99999868 |
| GLiNER2 base, 64 | 25.1, 27.0 | 14.6, 15.2 | 15.9, 16.0 | 10 of 10 | 0.01314 | 0.99999921 |

The rows were read through the plugin's compiler. Through the driver's
they are inside the limits too: `core/tests/npu_deberta.rs` passes on all
six.

In the library a frame of 128 tokens takes two fifths of the time of one
of 256, and one of 64 a fifth. A package may hold them all, and the
library runs each row in the shortest that fits
([bundle.md](bundle.md#loader-rules)).

#### The library and the driver's compiler

Through OpenVINO the driver's 8.1 compiler does not see the marks, as
described above. The probe below, on the export without the calibration
in the first session, stops with
`the compiler ignored the precision marks`. The rows of the F16 graph it
built are outside the limits in 8 of 10 cases (worst row 0.0449, p50
32.5 ms).

The library hands the driver the IR file as it is, and the compiler
finds the older spelling. `core/tests/npu_deberta.rs` holds an export to
its sealed rows on that path: it loads the IR with the npu backend, reads
every live row, checks that the encoder ran on the device, and applies
the limits of the tables. Then it removes the marks and asks for other
rows, so a compiler that ignores them fails the test. It prints the time
of a full frame with one row read and with all of them.

```powershell
$env:TURBO_TEST_NPU_DEBERTA = (Resolve-Path .\s256-stream).Path
cargo test --release -p turbo --features npu --test npu_deberta -- --include-ignored --nocapture
```

The test calls the backend and not a served model. To serve the export,
add it to the package it was made from:

```sh
turbo-bundle npu-encoder ./gliner ./s256-stream arl-npu ./gliner-npu
```

The command takes a GLiNER or a GLiNER2 package and only the last export
of the chain above, whose receipt says that every case is inside the
limits in F16. It refuses a GLiREL package. The IR becomes an artifact
`openvino-arl-npu-s256` for that NPU generation, and `model_load` picks it
for `device=npu` on such a device. Run it again on the new package to add
an export of another length. The longest one comes first in the manifest,
and a second one of the same length is refused. See
[On an Intel NPU](gliner.md#on-an-intel-npu).

The probe compiles an IR that carries marks in accuracy mode and records
`precise_layers` and `execution_mode` in its report. An IR without marks
compiles as before. A reimported blob keeps the mode it was compiled
with. The marked layers run as F32 software kernels on the NPU, so read
the timings of the marked export as their own measurement.

A compiler that cannot read the marks reports nothing and builds the F16
graph. The probe therefore compiles a marked IR in the default mode
first and keeps that blob's digest under `default_mode`. When accuracy
mode then builds the same blob, the marks changed nothing, and the probe
fails with `the compiler ignored the precision marks` after the fresh
rows, which are then the rows of the unmarked graph. With the OpenVINO
2026.5.1 plugin and a driver whose compiler is older than 8.3, that is
the expected result. It is not a measurement of the marked export.

The library's own compile sends the marks. For an IR with marked
computing layers, `core/src/npu/ir.rs` appends
`--config EXECUTION_MODE_HINT="ACCURACY"` to the build flags, in the
spelling OpenVINO's plugin sends the driver. A mark on a constant asks
for nothing. It refuses an IR that marks a layer only in the newer
spelling when the device's compiler is older than 8.3, since that
compiler would lower the layer without a word.

For padded inputs, `--finite-mask` replaces the masked attention score
with the lowest finite F16 value before NPU compilation. The F32 minimum
would round to negative infinity in F16. With every key masked, softmax
can then produce NaNs that spread to live rows in the next layer. An
export from `deberta_kernels` already fills with that value. The option
checks it there and changes nothing.

To investigate a reset or zero rows, try `--layers-per-stage 2`. This
submits up to two complete encoder layers per call. Each stage runs
on the same NPU with the full padded frame and original attention mask.
The report gives each stage's maximum inference time and the time for
the entire chain including host transfers and intermediate row checks.
Use separate reports to isolate each change before combining them.

```powershell
python -m bundle.reference.deberta_probe .\s256 .\finite.json --cpu-sha256 $sha --finite-mask
python -m bundle.reference.deberta_probe .\s256 .\split.json --cpu-sha256 $sha --layers-per-stage 2
```

Both options operate on a copy of the verified IR. The file digests
identify the original export. The host CPU still runs that intact graph,
and the same reference rows and limits apply to each variant.

Read `cases` separately for `fresh`, `cached` and `cpu`. Match inputs by
`case` (starting at 1), since several inputs can have the same length.
Each completed comparison lists the metrics that missed their limits in
`failed_limits`. An empty list means both passed. A driver exception or
an invalid output such as a zero live row leaves the failing case and its
`inference_ms` in the report without a verdict. This wall time includes
host work and cannot establish whether the driver reset the device.

Keep the JSON and full log together, including any refused operator.
A missing NPU, compiler substitution, failed import or live rows outside
the CPU limits cause a nonzero exit. The CPU limits are a diagnostic
check pending measurement of device-specific bounds. This probe does
not test Level Zero loading, logits, decoding or serving. The production
packages still refuse the NPU for these encoders.

## Windows notes

The machine this backend is for first (an Arrow Lake laptop with Intel
AI Boost) runs Windows: the loader is `ze_loader.dll`, installed with
Intel's driver package, and the AI Boost driver advertises
`ZE_extension_graph` 1.17 there; the device lists as
`Intel(R) AI Boost`, arch `arl-npu`. Nothing else differs: the same
tests, the same environment variables,
`cargo test -p turbo --features npu` from a shell whose PATH finds
`ze_loader.dll`. A machine where Device Manager shows "Intel(R) AI
Boost" but the backend lists nothing has a loader or NPU driver
problem, and the tests say so by failing.

The sealed test bundles under `testdata/` are verified by size and
SHA-256 on every load, so their bytes must come out of a checkout
exactly as committed: `.gitattributes` marks them `-text`, which keeps
`core.autocrlf` from rewriting their line endings. A Windows clone
made before that file existed holds rewritten copies (tokenizer.json
reads 742346 bytes against the manifest's 711661); refresh them once
with `git rm -r --cached testdata && git checkout -- testdata`, or
reclone.

The same rewrite breaks `make` and `seal` on the recipe's calibration
file. `bundle/recipes/*.jsonl` is marked `-text` for the same reason:
`stage` hashes those bytes, and the MiniLM pin
`bde646a9a523e6dbb93315343bd363890ef31510625aee4a2e8c7a6fda65c3b4` is
the LF file in the commit. A checkout that turned the line endings into
CR LF hashes to
`9e6ac4eb099b4934d86adb2af92fdc3d5817b84ecd9d7bf1445d1b832d37d940` and
is refused. A clone made before that attribute existed holds the
rewritten copy; refresh it once, from the repo root:

```
git rm --cached bundle/recipes/all-minilm-l6-v2.calibration.jsonl
git checkout -- bundle/recipes/all-minilm-l6-v2.calibration.jsonl
```

or reclone.

## Testing on an NPU machine

From the workspace root. Every test in `core/tests/npu.rs` that needs a
device fails when the backend lists none: a build with the npu backend
that finds no NPU has run nothing on one. `TURBO_TEST_REQUIRE_NPU=0`
lets such a test pass with a line saying it was skipped, for a host
that has no NPU.

For conformance, use a sealed BERT bundle with an NPU IR and
`FORMAT_SAFETENSORS` weights. The reference encoder needs the weights
to check token vectors and sparse terms. Use the absolute bundle path
for the commands below.

```
# The full suite includes CPU conformance on the bundled fixtures.
env -u TURBO_TEST_REQUIRE_NPU -u TURBO_TEST_DEVICE -u TURBO_TEST_BUNDLE \
    cargo test -p turbo --features npu

export TURBO_TEST_REQUIRE_NPU=1

# The NPU-only tests, with a bundle that has an OpenVINO IR whose
# backends lists npu, and conformance on it (docs/conformance.md):
TURBO_TEST_BUNDLE=<bundle-dir> \
    cargo test -p turbo --features npu --test npu -- --include-ignored
TURBO_TEST_BUNDLE=<bundle-dir> TURBO_TEST_DEVICE=npu \
    cargo test -p turbo --features npu --test conformance -- --include-ignored
# The whole crate with the NPU named: the NPU tests run on it, and the
# GPU-only device tests (device_lstm, device_mlm, head_bilstm_device) say
# the npu backend has no form of their op and were skipped:
TURBO_TEST_BUNDLE=<bundle-dir> TURBO_TEST_DEVICE=npu \
    cargo test -p turbo --features npu
# The NATIVE graph against the compiled IR, and the blob cache, with
# each load's steps and times (add --release for representative times):
TURBO_TEST_BUNDLE=<bundle-dir> \
    cargo test -p turbo --features npu --test npu_native -- --include-ignored --nocapture
```

`a_run_reports_its_frames_and_where_each_stage_ran` reads the loaded
artifact. Lookup is `TURBO_STAGE_HOST` when that artifact is
`INPUT_EMBEDDINGS` and `TURBO_STAGE_DEVICE` when it is
`INPUT_TOKEN_IDS`. Upload, encode and download stay on the device.
Pooling and normalize stay on the host. The loader takes the first
`npu` artifact, so a bundle that lists `openvino-f16` first reports
lookup on the device, and with
`TURBO_NPU_GRAPH_INPUT=INPUT_EMBEDDINGS` set, lookup on the host.
`each_cut_runs_when_it_is_named_and_an_absent_one_is_refused` loads
each cut by `turbo_model_desc.graph_input` and compares the two.
With the variable at `INPUT_EMBEDDINGS`, the extractive QA conformance
test checks instead that its bundle, which has the token-id graph alone
(docs/extractive-qa.md), is refused.

On Windows, run the full suite in a fresh PowerShell session before
setting the NPU requirement for conformance. The device-specific tests
still fail if no NPU is present. The full suite also checks the CPU on
fixtures that have no NPU artifact.

```powershell
cargo test --locked -p turbo --features npu
$env:TURBO_TEST_BUNDLE = Read-Host 'Absolute path to the sealed NPU bundle'
$env:TURBO_TEST_REQUIRE_NPU = '1'
$env:TURBO_TEST_DEVICE = 'npu'
cargo test --locked -p turbo --features npu --test conformance -- --include-ignored --nocapture
```

Use a separate shell for the CPU comparison.

## The LSTM for the taggers

The npu backend has no form of `turbo::device::lstm::Lstm`, and
`Device::parse` refuses `npu`. The CPU packed path is faster: on the 20
processors of a Core Ultra 7 265T it runs the sentence BiLSTM at the
tagger's default sizes about twice as fast as static OpenVINO graphs on
that chip's NPU in calls of 32 to 256 sentences, and 12 times as fast for
one sentence. The NPU also computes in F16 alone
(`docs/receipts/bilstm-npu-860/`).

## Host-only blocker

GitHub Actions does not run this backend on an NPU. The `test (npu)`
step in `.github/workflows/ci.yml` is `cargo test -p turbo --features npu`
on `ubuntu-24.04`. That machine has no Intel NPU driver and no
`/dev/accel` node. The job does not pass `--include-ignored` and sets
`TURBO_TEST_REQUIRE_NPU=0`, which lets the tests that find no device
say they were skipped.

What that job does run: the library tests that need no device (the IR
container, the build flags, the host gather, and the native descriptor)
and the integration tests that return when the backend lists nothing.
A missing device is a skip line, not a measured session.

What it does not run: the five tests in `core/tests/npu.rs` and the
one in `core/tests/npu_native.rs` marked
`needs an Intel NPU and TURBO_TEST_BUNDLE with an OpenVINO IR for it`.
Those stay ignored, and so does the one in `core/tests/npu_deberta.rs`,
which needs an Intel NPU and an exported encoder in
`TURBO_TEST_NPU_DEBERTA`. Conformance with `TURBO_TEST_DEVICE=npu` is the
ignored test in `core/tests/conformance.rs`, and this job does not
include it. `turbo-bench` is not pointed at an NPU in that job either.

There is no self-hosted NPU runner in this workflow. A green `test (npu)`
on `ubuntu-24.04` is not a device run, and it is not coverage of the graph
the driver compiles.

## Hardware

Commit `d1007c3`, on Windows Arrow Lake. The device lists as
`Intel(R) AI Boost`, arch `arl-npu`, loader 1.28.2, driver
`0.15.21738`. An earlier listing on that machine advertised graph
extension 1.17. The bundle that ran was a host seal of the MiniLM
`openvino-f16` IR (`container` `host`, `reproducible` false). That
host path is gone: a conversion report must name the pinned image,
and the copied reference under `bundle/reference/out/` is not in
this tree.

```
set TURBO_TEST_REQUIRE_NPU=1
set TURBO_TEST_BUNDLE=<bundle>
cargo test -p turbo --features npu --test npu -- --include-ignored
```

10 passed.

`TURBO_TEST_BUNDLE` stays set from the command above.

```
set TURBO_TEST_DEVICE=npu
cargo test -p turbo --features npu --test conformance -- --include-ignored
```

3 passed. One of the three is the `FORMAT_SAFETENSORS` case, which this
backend skips. The numerical proof is the two tests that match the
reference.

Commit `5717dc5` records an embeddings-sealed MiniLM on intel-npu.
`cargo test -p turbo --features npu --test npu -- --include-ignored`
with `TURBO_TEST_REQUIRE_NPU=1` passed 10, and none failed.
`a_run_reports_its_frames_and_where_each_stage_ran` passed: lookup was
on the host. Conformance with `TURBO_TEST_DEVICE=npu` passed 3. The
tokenizer file hashed to
`be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`.
That run is the `ZE_GRAPH_FORMAT_NGRAPH_LITE` graph.

Commit `6d904e7` records that `openvino-embeddings-f16` compiled on
AI Boost (`cut_max_abs_diff` 0.00451, `turbo-bundle verify` exited 0).

Commit `383a7d1` records the same intel-npu machine again. Arrow Lake, the
device listed as `Intel(R) AI Boost`, driver `0.15.21738`.
`TURBO_TEST_REQUIRE_NPU=1` and
`cargo test -p turbo --features npu --test npu -- --include-ignored`
passed 10, and none failed. The driver reported
`graphFormatsSupported` `0x2`, which is `ZE_GRAPH_FORMAT_NGRAPH_LITE`.
Bit `0x1`, `ZE_GRAPH_FORMAT_NATIVE`, was not set, and the load
initialized the lite graph: the tree at that commit read the bit. The
driver clears that bit whenever its compiler loads (Models, above),
so it did not mean `NATIVE` was refused. `model_load` no longer reads
it; `NATIVE` is chosen wherever the extension exports the blob.

The `NATIVE` path at `e72057c1` was run on the same machine with
`core/tests/npu_native.rs`. The `NATIVE` graph's rows matched the
`NGRAPH_LITE` graph's exactly (max gap 0), the first `NATIVE` load
was `compiled` and the second `cache`. In that debug build the loads
took 3945 ms (`NGRAPH_LITE`), 6107 ms (`NATIVE` compiled) and 5469 ms
(`NATIVE` cached). That build hashed both IR files again for the key
and built the container before looking the blob up; neither is done
now. Debug times are not representative: the core's SHA-256 check of
the files and the IR read run unoptimized.

At `3deea5b4` the same test ran in a release build on the same machine,
with these times in ms (max gap 0 for both `NATIVE` loads):

| Load | Total | Steps |
| --- | --- | --- |
| `NGRAPH_LITE` | 1117.4 | compile 911.3 |
| `NATIVE`, first (`compiled`) | 1074.8 | compile 880.6, export 11.5, create 0.1, initialize 21.4 |
| `NATIVE`, second (`cache`) | 169.4 | backend 22.8: create 0.1, initialize 22.3 |

The compile is the load; export and create are a few ms. A cached load
skips it, and the rest of its 169.4 ms is the core's and the listing's.

Two ROWS_DENSE npu speed records are committed at `00aa734`,
measured at library commit `febfed530`. They are MiniLM
(`all-MiniLM-L6-v2`) `INPUT_TOKEN_IDS` F16, batch 1, seq 128, case
8, on Windows Arrow Lake. The device is `Intel(R) AI Boost`, arch
`arl-npu`. Settings are `TURBO_NPU_GRAPH_FORMAT=NGRAPH_LITE` and
`TURBO_NPU_GRAPH_INPUT=INPUT_TOKEN_IDS`. The files are
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.all-minilm-l6-v2-da08a0f9.febfed530b66.json`
and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.all-minilm-l6-v2-da08a0f9.febfed530b66.json`.
`rows.kind` is `ROWS_DENSE`. `Record::is_for` requires
`ROWS_MIXED`, so these files are reference evidence and do not bind
a cell.

Two ROWS_MIXED records of the same MiniLM IR are committed at
`bc15354`, measured at library commit `99c9264`. Batch 1, seq 128,
cases 0 through 7, `live_tokens` 181. `machine.os` is windows.
Settings are the same `NGRAPH_LITE` and `INPUT_TOKEN_IDS`. The
device driver in both files is Level Zero `0.15.21738`. The files
are
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json`
and
`benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json`.
OpenVINO was measured on those eight frames. Library version is
`0.1.0` and `compute_dtype` is `DTYPE_F16`. `conformance.rows` is
16, so eight reference cases fit seq 128 and `rows.cases` lists
each of them. `is_for` matches and `falls_short` is none.
They are for the `MODEL` and `FASTEST` cells of a Windows build of
library `0.1.0` whose device arch is `arl-npu` and whose graph format
is `NGRAPH_LITE`. The newest record for a cell backs it, which with
the BGE records below is bge-large's. The numbers are in Speed,
below. `EXACT` stays UNSUPPORTED. Another arch stays EXPERIMENTAL.
The product path is the Level Zero graph
extension and `FORMAT_OPENVINO_IR`. `benchmark_app` is the reference
control on the static IR (`openvino/model.xml`).

Twelve ROWS_MIXED and ROWS_DENSE npu speed records for
`bge-small-en-v1.5`, `bge-base-en-v1.5`, and `bge-large-en-v1.5` are
committed at `e56bb0b`, `de964e7`, and `15631ce`, measured at library
commits `ab1d3d9`, `e56bb0b`, and `de964e7`. Each model is
`INPUT_TOKEN_IDS` F16, batch 1, seq 128, on Windows Arrow Lake. The
device is `Intel(R) AI Boost`, arch `arl-npu`. Settings are
`TURBO_NPU_GRAPH_FORMAT=NGRAPH_LITE` and
`TURBO_NPU_GRAPH_INPUT=INPUT_TOKEN_IDS`. The six ROWS_MIXED files are
for the same `arl-npu` `MODEL` and `FASTEST` cells as the MiniLM ones,
since the model is not part of the cell key. The newest, bge-large's,
backs them. The six ROWS_DENSE
files are case 8 reference evidence. `Record::is_for` requires
`ROWS_MIXED`, so the dense files do not bind a cell. The npu backend
has no EXACT tier, so no EXACT records exist. The numbers are in Speed,
below. Another arch stays EXPERIMENTAL.

Earlier intel-npu timings were one two-token text at shape
`[1, 128]` each, TEI was `not_run`, and `benchmark_app` either
exited 1 or was disabled. Those files are not in this tree. A
number with no comparison is not a record here. The output-precision
check is unchanged: FP16 is `DTYPE_F16`, FP32 is `DTYPE_F32`, and a
manifest `compute_dtype` that names the other is refused.

## Speed

Thirty npu speed records are committed: sixteen `NGRAPH_LITE`
records for MiniLM and the three BGE models, two `NATIVE` MiniLM
records, and twelve library-only `NATIVE` records of the BGE models'
embeddings graph. The harness is `turbo-bench`
with `--features npu` (docs/benchmarks.md). It measures the library
on `--device npu`. OpenVINO `benchmark_app` is the kernel reference.
TEI's CPU image is the end-to-end baseline. Both are references only.
The product path is the Level Zero graph extension and
`FORMAT_OPENVINO_IR`. The library does not run ONNX and it does not
link OpenVINO. The measured machine is intel-npu (Windows Arrow Lake,
device `Intel(R) AI Boost`, arch `arl-npu`). TEI was `--no-tei`. The
OpenVINO side is the static IR (`-m openvino/model.xml`).

The two ROWS_MIXED records, committed at `bc15354` and measured at
library commit `99c9264`, are batch 1, seq 128, cases 0 through 7,
`live_tokens` 181, `computed_tokens` 1024. They are for the `arl-npu`
windows `NGRAPH_LITE` `MODEL` and `FASTEST` cells, which the newer
bge-large records back. The two
ROWS_DENSE records, committed at `00aa734` and measured at library
commit `febfed530`, are case 8 at the same shape. They stay in the
tree as reference evidence. `Record::is_for` requires `ROWS_MIXED`,
so the dense files do not bind a cell.

The model is `sentence-transformers/all-MiniLM-L6-v2`, the one the
other optimized paths record. The published shape on the token-id seal
(`openvino-f16`) is `--batch 1 --seq 128`. That artifact's
`fixed_batch` is 1 and its `fixed_seq` is 128. One library frame is
one `benchmark_app` request of `[1, 128]`. The tool refuses any other
shape for an npu load, including the shape it would pick when
`--batch` and `--seq` are omitted. Mixed rows on that frame cycle
every reference case that fits 128, each padded into its own
`[1, 128]` request. OpenVINO times the same cases, one request each.
The two ROWS_MIXED files above are that pass: cases 0 through 7,
`live_tokens` 181, eight frames. The library p50 is the sum of those
frames, about 30 ms. A single `[1, 128]` frame of case 0 was about
3.7 ms. Those thin files were withdrawn and are not in the tree.

`PRECISION_MODEL` and `PRECISION_FASTEST` are two cells at that same
shape. `--precision model` on mixed rows is filed as
`arl-npu.npu.ngraph-lite.embed.model.b1.`. `--precision fastest` on
mixed rows is filed as `arl-npu.npu.ngraph-lite.embed.fastest.b1.`.
The same precisions with `--rows dense` add `-dense` after the
precision, before `.b1`. On this IR both sessions compute in the compiled F16
graph. A record of one precision does not fill the other. `EXACT`
is `UNSUPPORTED` and is not a speed cell.

`timing.computed_tokens` for a single frame of this cell is 128: the
device executes the compiled frame, and the zeros after the live
tokens are part of that frame. The count is compiled frames times
`fixed_seq`. The mixed files committed below run every reference
case that fits 128, each in its own `[1, 128]` frame, so the count
is 8 times 128, which is 1024. `--batch` stays 1.

`library.settings` names `TURBO_NPU_GRAPH_FORMAT` and
`TURBO_NPU_GRAPH_INPUT`. The input is the loaded artifact's, which is
the one the variable of that name asked for when it was set. The format
is the graph the load created.
The `NGRAPH_LITE` records, made before `NATIVE` was the default, carry
`ngraph-lite` after `npu` in their file names. A load that creates the
graph from the native blob writes `TURBO_NPU_GRAPH_FORMAT=NATIVE` and
is filed as `native`, as the two `db05141` records are. That record
is a different cell. A load the driver refuses the blob for writes
`NGRAPH_LITE`. The device chooses the format; an environment variable
does not change it. A ranges file (`benchmarks/ranges/`) names no
graph format; its settings do. The two at `db05141`,
`arl-npu.npu.ranges.model.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`
and
`arl-npu.npu.ranges.fastest.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`,
are `NATIVE`: batch 1, seq 128, chunks of 64, case 8. Rows p50 3.8908
ms and 3.9274 ms, ranges over rows 1.0001 and 0.9977, one row per
chunk over ranges 1.986 and 1.984, and a range over a whole row is
the row's vector exactly (max abs diff 0).

An embeddings-sealed copy (`openvino-embeddings-f16`,
`INPUT_EMBEDDINGS`) is the host-gather path. `benchmark_app -d NPU`
compiles the static token-id IR, which is not that cut. The tool
refuses a `speed_ratio` for the embeddings artifact. A library-only
record is `--no-tei` and `--no-openvino` together, and its
`speed_ratio` stays null.

Labels. The machine in a published record is the device arch, `arl-npu`
on this part, and the device name the driver reports. Do not put a
hostname in the record; the tool rewrites host paths, and a home
directory is refused. Write-ups name the part `intel-npu` or
`arl-npu`, or Machine A, B, or C when more than one host is in view.

On Linux the container is given `/dev/accel/accel0` unless
`--openvino-accel` names another node. Several NPUs are refused,
because `-d NPU` is OpenVINO's first device and the command has no
per-device index.

`benchmark_app -d NPU` is given `openvino/model.xml` (the bin sits
beside it), not `onnx/model.onnx`. The prior blocker on intel-npu
was a compile failure: the report said IR serialized API found 8.1,
expected 8.2, and NPU-VCL returned
`ZE_RESULT_ERROR_INVALID_NULL_POINTER`. The IR file was not the
versioned party. The OpenVINO NPU plugin re-serializes the graph for
the driver, and the library already compiles this same IR through
the Level Zero graph extension. That mismatch was the OpenVINO
package and the NPU driver compiler out of step. It is resolved for
the measured cells. They were timed with OpenVINO nightly 2026.5.0
(`2026.5.0-23311-786052d995f`). The binding driver string is the
Level Zero version the records report, `0.15.21738`.
`benchmark_app` compiled the static IR (`-m openvino/model.xml`)
and wrote a kernel measurement. Passing the dynamic ONNX file
instead fails earlier, at `core.cpp:120`, and that file is not the
NPU reference input.

The full-case-set files, both `NGRAPH_LITE` and `INPUT_TOKEN_IDS`,
`DTYPE_F16`, `ROWS_MIXED`, library version `0.1.0`, `machine.os`
windows, driver `0.15.21738`. `conformance.min_cosine` is
0.999996097954919, above the F16 floor of 0.999, and OpenVINO was
measured on the same eight frames. `rows.cases` is
`[0, 1, 2, 3, 4, 5, 6, 7]` and `live_tokens` is 181.
`conformance.rows` is 16, so they cover 8 of 8 reference cases that
fit seq. `falls_short` is none, so they are for the `arl-npu`
windows `NGRAPH_LITE` `MODEL` and `FASTEST` cells.
The files, committed at `bc15354` and measured at library commit
`99c9264`:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json`:
  library p50 30.2244 ms, 261.2454192860806 rows/s; OpenVINO IR p50
  30.22 ms; `speed_ratio` 1.0001455989410986.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json`:
  library p50 29.9935 ms, 262.28463787892775 rows/s; OpenVINO IR p50
  30.259999999999998 ms; `speed_ratio` 0.9911929940515533.

On a Windows build of library `0.1.0` whose device arch is `arl-npu`
and whose graph format is `NGRAPH_LITE`, `MODEL` and `FASTEST` are
SUPPORTED. The newest matching record backs each cell, so
`turbo_capability.benchmark` is
`arl-npu.npu.ngraph-lite.embed.model.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json` for `MODEL`
and
`arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`
for `FASTEST`. `cosine_floor` is 0.9996791858674714, and
`speed_ratio` is that record's. `reason` is empty. Another
arch and a build whose OS is not windows stay EXPERIMENTAL with
`no benchmark record for this cell`.

A load on AI Boost is predicted `NATIVE` (Models, above), and its
cells are backed by the two `NATIVE` ROWS_MIXED MiniLM records,
measured at library commit `db05141` on the same machine (driver
`0.15.21738`, OpenVINO `2026.5.0-23311-786052d995f` on the same eight
frames, `--no-tei`). Batch 1, seq 128, cases 0 through 7,
`live_tokens` 181, `conformance.rows` 16, `conformance.min_cosine`
0.999996097954919, `falls_short` none. On a Windows build of library
`0.1.0` whose device arch is `arl-npu` and whose graph format is
`NATIVE`, `MODEL` and `FASTEST` are SUPPORTED, and these are the only
`NATIVE` records with a reference program, so they back the cells:

- `benchmarks/records/arl-npu.npu.native.embed.model.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`:
  library p50 30.0209 ms, 263.0843436238007 rows/s; OpenVINO IR p50
  30.08 ms; `speed_ratio` 0.9980352393617021.
- `benchmarks/records/arl-npu.npu.native.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json`:
  library p50 29.9576 ms, 267.0839229767358 rows/s; OpenVINO IR p50
  30.1 ms; `speed_ratio` 0.9952691029900333.

The dense files are the same settings and the same static IR, case
8. They do not bind:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.all-minilm-l6-v2-da08a0f9.febfed530b66.json`:
  library p50 3.9668 ms, about 252.93 rows/s; OpenVINO IR p50 3.82 ms;
  `speed_ratio` about 1.038.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.all-minilm-l6-v2-da08a0f9.febfed530b66.json`:
  library p50 3.97 ms, about 251.27 rows/s; OpenVINO IR p50 3.87 ms;
  `speed_ratio` about 1.026.

The BGE token-id seals use the same shape and settings. Each model has
two ROWS_MIXED files for the `MODEL` and `FASTEST` cells, and two
ROWS_DENSE files that do not bind. The newest mixed files, bge-large's,
back the cells. The npu backend has no EXACT tier, so no EXACT
records exist.

`bge-small-en-v1.5` (`BAAI/bge-small-en-v1.5`), committed at `e56bb0b`,
measured at library commit `ab1d3d9`, cases 0 through 7, `live_tokens`
181, `computed_tokens` 1024, `DTYPE_F16`, `ROWS_MIXED`, library version
`0.1.0`, `machine.os` windows, driver `0.15.21738`. `conformance.min_cosine`
is 0.9999971877963036:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`:
  library p50 54.4216 ms, 146.85366167535852 rows/s; OpenVINO IR p50
  54.52 ms; `speed_ratio` 0.9981951577402787.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`:
  library p50 54.080499999999994 ms, 147.55331292554203 rows/s; OpenVINO
  IR p50 54.52 ms; `speed_ratio` 0.9919387380777694.

Dense reference evidence, case 8:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`:
  library p50 6.9042 ms, 145.07147236228872 rows/s; OpenVINO IR p50 6.87
  ms; `speed_ratio` 1.0049781659388646.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json`:
  library p50 6.9062 ms, 144.6802901968325 rows/s; OpenVINO IR p50 6.87
  ms; `speed_ratio` 1.005269286754003.

`bge-base-en-v1.5` (`BAAI/bge-base-en-v1.5`), committed at `de964e7`,
measured at library commit `e56bb0b`, cases 0 through 7, `live_tokens`
181, `computed_tokens` 1024, `DTYPE_F16`, `ROWS_MIXED`, library version
`0.1.0`, `machine.os` windows, driver `0.15.21738`. `conformance.min_cosine`
is 0.999987270221037:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`:
  library p50 107.0687 ms, 74.21637779379553 rows/s; OpenVINO IR p50
  107.20000000000002 ms; `speed_ratio` 0.9987751865671641.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`:
  library p50 107.27069999999999 ms, 73.764727686881 rows/s; OpenVINO IR
  p50 107.15999999999998 ms; `speed_ratio` 1.0010330347144458.

Dense reference evidence, case 8:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`:
  library p50 13.5734 ms, 73.17402007639001 rows/s; OpenVINO IR p50 13.5
  ms; `speed_ratio` 1.005437037037037.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json`:
  library p50 13.606200000000001 ms, 72.94838857739117 rows/s; OpenVINO
  IR p50 13.58 ms; `speed_ratio` 1.0019293078055966.

`bge-large-en-v1.5` (`BAAI/bge-large-en-v1.5`), committed at `15631ce`,
measured at library commit `de964e7`, cases 0 through 7, `live_tokens`
181, `computed_tokens` 1024, `DTYPE_F16`, `ROWS_MIXED`, library version
`0.1.0`, `machine.os` windows, driver `0.15.21738`. `conformance.min_cosine`
is 0.9996791858674714:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`:
  library p50 323.12330000000003 ms, 24.681533098611542 rows/s; OpenVINO
  IR p50 322.96 ms; `speed_ratio` 1.0005056353728017.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`:
  library p50 320.53249999999997 ms, 24.864098355112777 rows/s; OpenVINO
  IR p50 322.86 ms; `speed_ratio` 0.9927909930000618.

Dense reference evidence, case 8:

- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`:
  library p50 41.6858 ms, 23.55128093002972 rows/s; OpenVINO IR p50
  40.59 ms; `speed_ratio` 1.0269967972406997.
- `benchmarks/records/arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json`:
  library p50 40.89340000000001 ms, 24.2899285709714 rows/s; OpenVINO IR
  p50 40.32 ms; `speed_ratio` 1.0142212301587303.

The same three models' embeddings graph (`openvino-embeddings-f16`,
`TURBO_NPU_GRAPH_INPUT=INPUT_EMBEDDINGS`), from the bundles the recipes
make, measured at library commit `c1a0b96` on the same machine and
driver with the `NATIVE` format. Each is library-only (`--no-tei
--no-openvino`), so `speed_ratio` is null and it backs no cell. The
graph is slower than the token-id one on every model: its `MODEL` mixed
p50 is 11% over the record above on bge-small, 14% on bge-base and 5%
on bge-large, so token ids stay first in the recipes. On bge-large it
is the closer of the two to the fp32 reference. All are batch 1, seq
128, `DTYPE_F16`; mixed rows are cases 0 through 7 and dense rows are
case 8.

`bge-small-en-v1.5`, `conformance.min_cosine` 0.9999968637368213:

- `benchmarks/records/arl-npu.npu.native-embeddings.embed.model.b1.bge-small-en-v1-5-d8a58c1a.c1a0b96f028a.json`:
  library p50 60.5283 ms, 132.195690271777 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.fastest.b1.bge-small-en-v1-5-d8a58c1a.c1a0b96f028a.json`:
  library p50 61.0491 ms, 131.15674453188475 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.model-dense.b1.bge-small-en-v1-5-d8a58c1a.c1a0b96f028a.json`:
  library p50 7.4519 ms, 132.9976207390638 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.fastest-dense.b1.bge-small-en-v1-d8a58c1a.c1a0b96f028a.json`:
  library p50 7.633 ms, 129.3655287049495 rows/s.

`bge-base-en-v1.5`, `conformance.min_cosine` 0.9999893140234114:

- `benchmarks/records/arl-npu.npu.native-embeddings.embed.model.b1.bge-base-en-v1-5-1612ec49.c1a0b96f028a.json`:
  library p50 121.6703 ms, 65.4268523497093 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.fastest.b1.bge-base-en-v1-5-1612ec49.c1a0b96f028a.json`:
  library p50 121.8906 ms, 65.28505802515555 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.model-dense.b1.bge-base-en-v1-5-1612ec49.c1a0b96f028a.json`:
  library p50 14.926200000000001 ms, 67.06305852210858 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.fastest-dense.b1.bge-base-en-v1-1612ec49.c1a0b96f028a.json`:
  library p50 15.3077 ms, 65.47091675487509 rows/s.

`bge-large-en-v1.5`, `conformance.min_cosine` 0.9998875650416208:

- `benchmarks/records/arl-npu.npu.native-embeddings.embed.model.b1.bge-large-en-v1-5-a52899c9.c1a0b96f028a.json`:
  library p50 339.1282 ms, 23.50921289099654 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.fastest.b1.bge-large-en-v1-5-a52899c9.c1a0b96f028a.json`:
  library p50 337.7388 ms, 23.503104566947155 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.model-dense.b1.bge-large-en-v1-5-a52899c9.c1a0b96f028a.json`:
  library p50 42.2825 ms, 22.915601473124855 rows/s.
- `benchmarks/records/arl-npu.npu.native-embeddings.embed.fastest-dense.b1.bge-large-en-v1-a52899c9.c1a0b96f028a.json`:
  library p50 42.3204 ms, 23.627639925069193 rows/s.
