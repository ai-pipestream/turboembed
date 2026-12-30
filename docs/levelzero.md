# The levelzero backend

The `levelzero` backend runs embed sessions on Intel GPUs through the
oneAPI Level Zero driver. It is Rust in `core/src/levelzero.rs` and
`core/src/levelzero/`, with its kernels in OpenCL C in
`core/levelzero/encoder.cl`, which `core/build.rs` compiles to SPIR-V and
the library carries. The core reaches it only through its `turbo_backend`
table (`include/turbo/turbo_backend.h`). It is off by default: the
`levelzero` feature of the `turbo` crate links it, and `turbo_version()`
then says `0.1.0 levelzero cpu`. Its devices come before the CPU's.

## Requirements

- To build: clang 20 or newer, whose own SPIR-V backend compiles OpenCL
  C to SPIR-V (`--target=spirv64`) and takes `--spirv-ext`, for the
  Intel sub-group extension the kernels use. The build asks clang its
  version: an older one is refused with that reason, and to clang 20,
  which otherwise hands its output to `llvm-spirv`, it adds
  `-fintegrated-objemitter` (Ubuntu 24.04's `clang-20` builds it, and
  clang 21). Nothing of Level Zero is needed at build
  time without `levelzero-onednn`.
- To run on Linux: the Level Zero loader (`libze_loader.so.1`, 1.10 or newer) and
  Intel's GPU driver for it (`libze_intel_gpu.so.1`, the compute runtime,
  at Level Zero 1.9 or newer for in-order immediate lists), with the
  kernel's `xe` or `i915` driver bound to the GPU and
  the user able to open its render node (the `render` group).
- A GPU with 2D block reads and writes (`cl_intel_subgroup_2d_block_io`:
  Xe2 and later, such as the B70, and Xe-HPC), which the kernels are
  built with. An older part, such as the Arc A-series, is listed, and
  its capability cells say UNSUPPORTED with that reason, from the IP
  version the driver gives (`ZE_extension_device_ip_version`); a driver
  that gives none leaves the cell as it would be, and the module's build
  says why no session runs.
- A GPU whose driver computes in F64: the encoder sums the L2 norm in
  F64. A device without it is listed, and its capability cell
  says UNSUPPORTED with that reason.

The loader is opened when the first runtime lists its devices, not when
the library loads, so a machine without it runs everything else as
usual and the backend lists no device.

## Building

```
cargo build -p turbo --release --features levelzero
```

| Variable | Meaning |
|---|---|
| `TURBO_CLANG` | The clang that compiles the kernels. Unset: `clang` on the `PATH`. |
| `TURBO_LEVELZERO_CHOICES` | At run time: forces the session's kernel choice (Kernel choices, below). |
| `TURBO_LEVELZERO_PROFILE` | At run time: every context times each kernel and copy on the device, and logs the totals at debug level when it is released. With `levelzero-onednn`, oneDNN's queue is opened with profiling too, and each of its primitives is counted under `onednn matmul MxKxN` (with `bias`, `residual`, `gelu` or `f32` where they apply) or `onednn layer norm MxN`, timed from its SYCL event. A profiled run allocates on the host to name what it times. |

The driver builds the SPIR-V for the device the first time a context
needs a kernel, when a model or session is made; that build is not part
of any run.

### Windows

Install the Intel graphics driver for the GPU. The backend opens
`ze_loader.dll` and asks for GPU drivers. An Intel NPU on the same
machine uses the [npu backend](npu.md#windows-notes). Finding the loader
or listing the NPU alone does not confirm that an Arc GPU can run the
encoder. Check the GPU requirements above.

Some Windows builds of clang 20 and newer omit SPIR-V.
Check for `spirv64` in `clang.exe --print-targets`. Without it, the
kernel build can fail with `Unknown command line argument
'--spirv-ext=+SPV_INTEL_subgroups'`.

For a compiler with that target, install [MSYS2](https://www.msys2.org/)
and install clang in its CLANG64 shell.

```sh
pacman -S --needed mingw-w64-clang-x86_64-clang
```

In PowerShell, set `TURBO_CLANG` to that compiler, adjusting the path
to the MSYS2 installation. The build uses this compiler for the OpenCL kernels.
Keep the MSVC Rust toolchain for the library and server.

```powershell
$env:TURBO_CLANG = Join-Path $env:SystemDrive "msys64\clang64\bin\clang.exe"
& $env:TURBO_CLANG --print-targets | Select-String spirv64
$env:TURBO_TEST_DEVICE = "levelzero"
$env:TURBO_TEST_REQUIRE_LEVELZERO = "1"
cargo build --locked -p turbo --release --features levelzero
cargo test --locked -p turbo --features levelzero --test levelzero devices::listed_devices_match_the_driver -- --nocapture
cargo test --locked -p turbo --features levelzero
```

The device test compares the PCI IDs from the loader with the backend
listing. It prints each GPU name, architecture, loader and driver
versions. The free memory field is zero when Sysman cannot report it.
The Windows driver reads its debug settings from the registry. The
backend leaves those settings alone.

### oneDNN for the linear layers

With the `levelzero-onednn` feature, the linear layers of a batch of
more than 8 tokens may run on oneDNN's kernels instead of the backend's
own, at every precision; which ones a session runs is its `linear` choice
(Kernel choices, below). At FASTEST oneDNN runs on the matrix engines in
F16, as OpenVINO's kernels do: the Q, K and V projection, the
feed-forward input with its GELU, and the two projections back to the
hidden width with their residual added, each followed by oneDNN's
LayerNorm; the last layer's hidden states are then widened to F32 for the
pooling. In F32 (MODEL and EXACT) it runs the same four matrix products
in F32, reading each layer's weights as they are stored, `[out, in]`; the
projections back to the hidden width add their bias and residual there,
and the backend's LayerNorm follows from that one array. For a hidden width that is a multiple of 64 up to 1024, the F32
LayerNorm after a projection holds each token's row in registers, so it
reads the row from memory once instead of once per pass. oneDNN runs on the backend's own device,
context and memory through a SYCL queue of its own, which the backend
orders against its command list by events. The F16 weights are
transposed once more at load, into the plain layout OpenVINO hands
oneDNN: left to choose, oneDNN pads and keeps the rows, and runs 2%
slower from that on a B70 on bge-base and bge-large. Everything else,
the attention above all, is the backend's.

The build needs the oneAPI compiler (`TURBO_ICPX`, else `icpx` on the
`PATH`, with its environment set), oneDNN's headers and library, and
Level Zero's headers (`ze_api.h`) and loader
(`libze_loader.so`, which `onednn.cpp` links), from the oneAPI
installation or the distribution's Level Zero development package; it
makes `libturbo_onednn.so` in the build directory. The library is not
linked against it: it opens it at run time, first at the path it was
built at and then by name through the dynamic linker's search
(`LD_LIBRARY_PATH`), so any binary built with the feature (`turbo-bench`
run straight from `target/release`, say) finds it on the machine that
built it, and a binary moved elsewhere finds a copy put on the library
path. `libturbo_onednn.so` needs oneDNN and the SYCL runtime from the
oneAPI installation; the compiler's lib directory is written into it as
a run-time path, oneDNN's own directory is not, so a program run outside
the oneAPI environment (`source /opt/intel/oneapi/setvars.sh`) finds
`libdnnl.so` through `LD_LIBRARY_PATH`. Where the library or oneDNN
cannot open on a device, the backend's own kernels run the linear
layers, and the log says why; `turbo-bench` built with
`levelzero-onednn` prints that warning as one line on `stderr` when a
measured `levelzero` session falls back to the own kernels.

oneDNN builds a kernel (a primitive) for one shape, its tokens included,
which takes host memory and, for a shape whose kernel oneDNN has not
compiled, tens of milliseconds. So oneDNN runs a batch at its tokens
rounded up to a bin: a multiple of 16 up to 2048 tokens, then of a 128th
of the next power of two (32 up to 4096, 64 up to 8192, and so on), at most
the session's `max_batch` times `max_seq`. The context keeps the
primitives it builds for every session on it, so their number is bounded
by the bins, and only the first run at a bin builds any: that run counts
them in its `host_allocs`, and later runs at the bin allocate nothing.
(Built for every bin when a session is made instead, the same primitives
ran 0.6% to 1% slower on a B70, so they are not.) The rows of a bin past
the batch's tokens are computed into scratch no other kernel reads, a row
at a time, so they change no vector; a batch computes at most 15 rows
more than it holds up to 2048 tokens, and at most a 64th more past that.

What the feature changes in the contract: where a session runs oneDNN, a
row's bits depend on the rows around it, since oneDNN's kernel for a batch
sums in its own order and the few-token kernels in theirs. The backend's
own kernels, forced with `linear=own`, keep a row's bits the same alone
and among others.

On Linux, starting oneDNN also starts the driver's Sysman half
(`zesInit`), which SYCL calls on Xe2 GPUs and newer. Intel's driver
closes its render node twice there, up to release 26.48 at least, and a
file or a connection that another thread of the process opens between the
two can get the same number and be closed with it. So the backend calls
`zesInit` first, on a thread of its own whose `close` calls are held back
until it is done and then made once per number
(core/src/levelzero/sysman.rs). The driver does that work once per
process, so nothing is left for SYCL's call. Holding the calls takes
seccomp's user notification (Linux 5.0). Where a sandbox refuses it, SYCL
starts Sysman unguarded and the log warns of the fault: a host then runs
its first session before it opens connections. A sandbox that ends a
process or a thread on a call it does not list has to list `seccomp`, or
answer it with an error: for systemd's `SystemCallFilter=`, add `seccomp`
to the list or set `SystemCallErrorNumber=EPERM`.

### Kernel choices

A session reports one choice in `turbo_session_get_info`'s `choices`
(docs/autotune.md): which kernels run its linear layers past 8 tokens,

```
linear=onednn;forced=
```

`linear=own` is the backend's kernels, `linear=onednn` oneDNN's; `forced=`
names `linear` when the environment fixed it. A build without the
feature, or a device where oneDNN does not open, has one path and reports
no choices unless the environment names one. A session nothing forces or
tunes runs oneDNN where it runs, except F32 DeBERTa-v2, which defaults to
`linear=own` (avoiding a non-deterministic F32 GEMM bug in Intel oneDNN
v3.9.1 on Arc Pro B70; F16 DeBERTa-v2 at `FASTEST` still defaults to
`linear=onednn` and `TURBO_LEVELZERO_CHOICES=linear=onednn` remains
available). On a B70, oneDNN is the
faster at each precision, row mix and model measured (all-MiniLM-L6-v2,
bge-small, bge-base, bge-large, at 32 rows of 256 tokens and in mixed
rows), but for all-MiniLM-L6-v2's mixed rows at FASTEST, where the two
are within 2% of each other.

`TURBO_LEVELZERO_CHOICES`, read when a session is made, forces the item
it names (`linear=own` or `linear=onednn`); a line a session reported,
`forced=` and all, forces the same kernels back. `linear=onednn` where
oneDNN does not run is `TURBO_E_UNSUPPORTED_OPTION`, and any other item
is `TURBO_E_INVALID_ARGUMENT`.

### Autotuning

A session made with `turbo_session_desc.tuning` ON or RETUNE (or
`TURBO_AUTOTUNE=on` or `retune`) where both kernels run times them when
it is made and runs the faster; docs/autotune.md has the switches, the
cache and what holds across backends. It is off by default, and a forced
choice is never timed.

How: on the session's own memory, under the context's lock, with rows of
`max_seq` tokens, ids 1, as many as fill 8192 tokens (all of the
session's rows when it holds fewer). Each variant runs the encoder's
first layer once untimed, which builds its kernels, then five times timed
from the host, each run waited for. The least time ranks, and the
challenger replaces the incumbent (the cached choice, else the default)
only when 5% faster. A variant whose median is more than 25% above its
least is timed again while the budget lasts, up to three times in all;
still apart, the device is shared or throttling, and the session keeps
the incumbent, reports `default`, is not cached, and an INFO line says
so. The budget (docs/autotune.md) counts the timed runs alone; past it,
what is left is not timed. A measured session reports `measured` and logs
at INFO `levelzero device <n>: linear layers chosen in <ms> ms: <choice>
(<bin>, a layer: own <ms> ms, onednn <ms> ms)`.

## What it does

- **Devices.** One per GPU the loader's GPU drivers list, in their order,
  read once per process. `device_info` gives the driver's name for the
  device, `unified_memory` for an integrated GPU, the loader's version as
  `runtime_version`, and the driver's as `driver_version` (Intel's
  packing of it, `1.3.37020`, else the number the driver reports).
  `memory_total` is the device memory a context may allocate;
  `memory_free` is read on each call through DRM on Linux and Sysman
  elsewhere. A value of 0 can mean the reading is unavailable. `arch`, the label benchmark records are
  filed under, is from the PCI device id: `b70` for 0xe223, and
  `intel-<id>` for a device not named yet.
- **Capability.** Embed is EXPERIMENTAL at every precision, honoring
  every field of `turbo_embed_options`; `layers` (field 9) reads the
  earlier layers of the BERT, RoBERTa, ModernBERT, nomic-bert and
  DeBERTa-v2 encoders on a range write (Range pooling, below). MODEL
  and EXACT compute in F32. FASTEST uses F16 on the matrix engines (XMX)
  when the hidden and intermediate widths are multiples of 32. If a finite
  linear weight rounds to F16 infinity, FASTEST logs a warning when first
  detected and uses F32 for the whole encoder. Other widths also use F32.
  `turbo_session_get_info` reports the selected dtype. A model stored in
  F16 or BF16 computes from an F32 copy at EXACT and
  FASTEST; its session at MODEL is refused (`TURBO_E_UNSUPPORTED_OPTION`,
  field 3), as on the CPU.
- **Contexts.** A context is a Level Zero context on the device and one
  in-order immediate command list, used under the context's lock. The
  encoder's kernels are built into one module per context, on first
  need, and shared by its models and sessions.
- **Buffers.** `DEVICE` is `zeMemAllocDevice` memory, `PINNED` host memory
  the driver allocated (`zeMemAllocHost`), which the device reads
  directly, `HOST` pageable memory aligned to 64 bytes, `SHARED`
  `zeMemAllocShared` memory. Import takes a `TURBO_HANDLE_ZE_USM` (aux the
  context's `ze_context_handle_t`, which must be this context's: a USM
  pointer is valid only in its own) as any placement the memory is, and a
  `TURBO_HANDLE_HOST_PTR` as `HOST`, or as `PINNED` or `SHARED` when the
  driver allocated it so; the driver is asked what the memory is. Export
  gives the USM pointer and the context's handle for memory the driver
  allocated, and the host pointer of `HOST`, `PINNED` and `SHARED`
  buffers. Any other kind is `TURBO_E_UNSUPPORTED`, naming it.
- **Models.** Loading copies every tensor, in the dtype it is stored in,
  into one device allocation. The first session makes the rest, on the
  device, shared by every later one and freed with the model: an F16 or
  BF16 model's F32 copy; each layer's Q, K and V weights and biases side
  by side, for one projection; and the linear layers' weights transposed
  to [inputs, outputs]. Transposition uses F16 for XMX sessions and F32 for
  F32 sessions that use the tiled linear kernel.
- **Sessions.** Every byte a run touches is allocated when the session is
  made, for its `max_batch` rows of `max_seq` tokens: device scratch, the
  output buffer, host staging the device reads, and the session's own
  kernel objects. `embed_write` packs the rows, wherever they are, on the host into the
  staging: each row's positions through its last live token, one after
  another, as ids, positions, types and mask, with a table of where each
  row starts and how long it is. The padding after a row's last live
  token is never computed; no output depends on it. Rows in device memory
  are refused (`TURBO_E_INVALID_ARGUMENT`): the core reads and checks
  every row on the host before the backend sees it. The run computes on
  the device over the packed tokens: the embedding lookup, which reads the
  packed rows from the staging over the bus, and its LayerNorm in one
  kernel; per layer one projection for Q, K and V with their biases, one
  attention kernel (scaled dot products over the keys whose mask is 1,
  with an online softmax; for a model of limited lookahead,
  `architecture.lookahead`, a query's keys stop that many past it, each
  kernel's walk over the keys ending at its last query's band), the
  attention output projection, a residual
  and LayerNorm kernel, the feed-forward input with GELU (erf) in its
  epilogue, the feed-forward output (its sums split four ways over its
  terms where the kernels below split them), and a kernel that adds the
  parts, the residual and the LayerNorm; then one kernel pools (mean over the mask, the first token,
  or the last live one) and cuts to `output_dim`, and when asked another
  normalizes. The LayerNorms run a sub-group per token, or a group per
  token below 256 tokens. In F32 the linear layers run on the vector
  engines from the transposed weights: a sub-group computes 8 tokens by
  32 outputs, a group 4 x 2 of them, a 2D block read handing each lane
  its outputs' weights and each token's terms loaded once for the whole
  sub-group, so every multiply-add takes its term as a scalar operand;
  each output adds its products in term order. With 8 tokens or fewer, a
  group of up to 8 sub-groups computes 32 outputs from the untransposed
  weights, each summing an equal share of the terms. A model whose widths
  are not multiples of 32 runs 8 tokens by 64 outputs a sub-group from
  the untransposed weights. Attention for head widths 32, 64 and 128
  keeps each query and its running context in registers and streams the
  row's keys and values through local memory.

  At FASTEST the linear layers run on the matrix engines (DPAS), both
  operands arriving by 2D block reads already in the instruction's
  layout: the activations as rows, the transposed weights through the
  read's VNNI transform. A sub-group computes 16 tokens by 32 outputs, 32
  terms a step, and a group of 8 by 2 sub-groups shares its rows of both
  in cache; with 8 tokens or fewer, 8 tokens by 32 outputs, 4 sub-groups a
  group. For a hidden width of 768 or more (a multiple of 64: bge-base,
  bge-large) a sub-group computes 32 tokens by 64 outputs and a group is
  4 by 1 sub-groups, twice the products for each byte read; the kernels
  are built with the driver's compiler choosing each kernel's register
  file size, and that tile takes the large one. A layer's sums are never
  split, so each output is summed in one order at every batch size. The LayerNorms write the hidden states in F16
  too, for the layers that read them, and the LayerNorm-fused projections
  keep the residual stream in F16 alone; the feed-forward input writes F16,
  and so does the Q, K and V projection for the head widths whose
  attention runs on the matrix engines. The attention output and the feed-forward output each
  take their residual and LayerNorm in their own epilogue: a sub-group
  computes 16 tokens by 32 outputs (32 by 64 for the wide models), and a
  group the whole hidden width for up to 4 blocks of those tokens (as
  many as 64 sub-groups and the kernel's largest group hold, which the
  driver is asked; one block below a full group's tokens), so each block
  after the first reads the weights from cache; the rows' sums meet in
  local memory. For a hidden width over 2048 the LayerNorm kernel follows
  them instead. For the narrow models, from 4096 tokens the
  whole feed-forward block runs as one kernel laid out the same way: each
  group works through the intermediate width a hidden width at a time,
  its sub-groups writing their slice of the GELU'd middle in F16 to local
  memory and then adding its products into their outputs, so the middle
  never goes through global memory (at 32 x 256 it would be 25 MB, more
  than a B70's 24 MB cache). It computes what the two kernels do, bit for
  bit; it needs the intermediate width to be a multiple of the hidden
  width and its blocks' middle to fit the group's local memory. The
  wide models run the block as two kernels at every batch: measured on
  a B70, the one kernel is the slower of the two ways for them, with
  their middle through memory and all. Attention for head widths 32
  and 64 runs on the matrix engines: a sub-group takes 16 queries, a lane
  each, and walks the row's keys 32 at a time (K and V by 2D block
  reads); a group's 4 sub-groups take consecutive blocks of queries, so
  they read the row's keys and values from cache between them. For head
  width 64, when the longest row has 128 tokens or more, a group of 8
  sub-groups stages each 32-key tile of K and V in local memory once and
  its sub-groups read it from there, which on a B70 takes 13 to 15% off
  the attention of bge-base and bge-large; on shorter rows and on head
  width 32 the plain kernel is the faster one and runs. Both store a
  query's context as whole 64-byte lines, and every attention kernel
  walks the batch's rows newest first, since the projection wrote them
  in order and a batch's projections can outgrow the cache: on a B70
  the two together take another 16% off the attention of bge-base at
  32 rows of 256, with the same bits. Other
  widths write an F16 context from the kernels above. The run waits for the queue before it returns, and
  leaves the vectors in the session's `DEVICE` buffer:
  `turbo_result_buffer` hands out that memory, and `turbo_result_read`
  copies it back.
- **Session limits.** Beyond the model's own, one refusal comes from the
  device, for a head width other than 32, 64 or 128: a `max_seq` whose
  attention scores do not fit the local memory the device gives one
  work-group, less what its driver keeps for the kernel's own reductions
  (4 bytes per token plus the head's width and the partial sums; 128 KiB
  less 4 KiB on a B70, so about 31500 tokens) is
  `TURBO_E_UNSUPPORTED_OPTION` naming field 2.
- **Range pooling.** Sessions are made through `session_open`, which
  takes the whole `turbo_session_desc`. The device is not a CPU, so a
  `cpu_threads` other than 0 is refused with
  `TURBO_E_UNSUPPORTED_OPTION` naming field 6. `turbo_embed_write_ranges`
  packs the rows as `embed_write` does and copies the ranges, 12 bytes
  each (row, start, end), into the staging after the row table; the
  staging has room for `max_ranges` of them from the start. The run
  encodes every row once, then one pooling kernel, in place of the row
  pooling, reads the ranges over the bus as the lookup reads the rows and
  writes one vector per range: the mean over the range's tokens whose
  mask is 1, cut to `output_dim`, then normalized when asked by the same
  kernel as a row. A range stops at its row's last live token, past which
  nothing was computed and every position is masked. Its sums run as the
  row pooling's do from the range's first column, so a range over a whole
  row gives that row's vector bit for bit, and a range's vector does not
  depend on the other rows of the batch. The output buffer holds
  max(`max_batch`, `max_ranges`) vectors of `hidden` F32, allocated with
  the session; a run allocates nothing. A plain write after a range
  write, or the reverse, replaces it. A range write with `layers` T
  above 1 (`turbo_embed_write_layer_ranges`) pools each range from each
  of the last T layers in the one pass: after each of those layers but
  the last, the same pooling kernel writes its block of the output from
  the layer's F32 states, before the next layer runs, and the last block
  is the plain range write's, bit for bit. At FASTEST, where the
  residual stream is F16, each layer a block reads also writes its states
  to F32, as the last layer does for the pooling; a ModernBERT's
  final_norm is applied to each block's states, as to the last layer's.
  Normalization then runs over the T blocks at once. T times the ranges
  is at most `max_ranges`, which the core checks
  (`core/tests/ranges/layers.rs`).
- **The span head.** The table sets `token_head`, so an extractive QA
  model is loaded with its span head (`turbo_backend_model.head`: the
  `[2, hidden]` weight and then the bias, F32, copied to the device in an
  allocation of their own), and a range write to it asks for the head
  (`rows.head`). The run then pools each range's whole vector,
  unnormalized, into the projections' scratch, which is free after the
  last layer and holds `max_batch * max_seq` vectors, and `span_head`
  computes each range's start and end logits from it, a sub-group per
  logit, the products and sums in F64 as the CPU path's head does, into
  the output buffer as `[ranges, 2]` F32. A window's read is then 8 bytes
  a token, where the hidden states were 3 KB a token at RoBERTa-base's
  768 (`core/tests/levelzero_qa.rs`).
- **Failures.** The driver's immediate list cannot finish or be destroyed
  after an append to it fails. Every append signals an event of the
  context's, so when one fails the call waits for the event of the last
  append that succeeded, which the in-order list signals after all the
  work before it, and frees nothing before then. It then sets that list
  aside, gives the context a new one, logs a warning, and returns the
  failure.
- **Numerics.** In F32 the arithmetic follows the CPU encoder where order
  matters: LayerNorm takes the mean, then the variance about it (summed
  in F32 here, as on CUDA, and in F64 on the CPU), softmax is taken
  from the largest live score (online, rescaling as a larger one
  arrives), mean pooling sums in position order, the L2 norm is summed in
  F64 and floored at 1e-12. Products and sums round separately except in
  the linear layers' and attention's multiply-adds. Cosine against the
  fp32 reference must reach 0.9999. At FASTEST the linear layers take F16
  operands; where the projections take their LayerNorm in their epilogue
  the residual stream between layers is F16, and the last layer's output
  is written in F32 as well for the pooling; the
  feed-forward block's middle and the attention context are F16, the
  block's GELU taking erf from a polynomial within 4.5e-5 of it; for
  head widths 32 and 64 attention takes F16 operands, its softmax in base
  2 on the device's native exponential, and for other widths it runs as
  in F32 and rounds its context to F16. Every sum and the softmax are F32, and so are the LayerNorms in
  the projections' epilogues; cosine must reach 0.999.
- **What a result reports.** Stages: tokenize on the host for text,
  upload fused into the lookup kernel, which reads the packed rows over
  the bus, lookup, encode, pool and (when asked) normalize on the device,
  and no download: the vectors stay where
  they are. `h2d_bytes` is what the lookup reads over the bus: 4 bytes per
  packed token for each of ids, positions, mask and (when given) types,
  8 per row for the table, and 12 per range after a range write. `d2h_bytes` is 0 after the run and grows by
  each read. `host_allocs` and `device_allocs` are what
  the backend allocated on the running thread during the run; a run
  allocates nothing, cold or warm, but for oneDNN's primitives the first
  time a context runs a bin of tokens (oneDNN for the linear layers,
  above).

### DeBERTa-v2

A `FAMILY_DEBERTA_V2` model runs in F32 at MODEL and EXACT, and in F16 at
FASTEST when `hidden` and `intermediate` are multiples of 32 and no finite
linear weight rounds to F16 infinity (falling back to F32 otherwise). MODEL
requires weights stored in F32; EXACT and FASTEST accept F32, F16, and BF16
weights. At FASTEST on XMX (`compute_dtype` `TURBO_DTYPE_F16`), all four linear
projections per layer run in F16 on XMX or oneDNN with F32 sums and F32
LayerNorms, while the relative-position table, relative projections, and
disentangled attention (`deberta_attention_half`,
`deberta_attention_{32,64,128}_half`) compute scores, softmax, and value sums
in F32 between F16 QKV and F16 context tensors.
The kserve server serves sealed GLiNER, GLiNER2, and GLiREL packages at
`PRECISION_FASTEST` on Level Zero (`server/src/state/gliner.rs`), backed by
the Arc Pro B70 parity and per-shape timing receipt
(`docs/receipts/deberta-fastest-2921/b70-levelzero.md`).
F32 DeBERTa-v2 (`MODEL` and `EXACT`) defaults to `linear=own` instead of
oneDNN so Intel oneDNN v3.9.1's non-deterministic F32 GPU GEMM cannot corrupt
outputs; F16 `FASTEST` stays on `linear=onednn` where it is deterministic
and faster.
The CPU encoder (`core/src/deberta`) is the reference. The first
session makes, beside the fused projections, the relative table
LayerNormed and each layer's query, key and value projection of it
(shared keys), once for the model. A session holds the bucket of every
distance a row of its `max_seq` tokens spans, made when it is made. The
lookup is the word row LayerNormed, zero at a masked position, with no
position or type rows. A visible query's score of a visible key is
`(q_i . k_j + q_i . pos_key[b] + k_j . pos_query[b]) / sqrt(3 head_dim)`,
`b` the bucket of `i - j`, over visible keys alone; a masked query attends
evenly to its row's every position, as upstream's mask leaves it. For
head widths 32, 64 and 128 attention is tiled
(`deberta_attention_32`, `_64`, `_128`): a work-item per query, 128, 64
or 32 queries of a row and head a group, an online softmax in registers,
and the row's keys and values streamed through local memory 32 at a time
(16 at width 128) with the relative rows the block's distances reach,
whose count the kernel holds as the group's queries plus the block's
keys less one. Past the log buckets' midpoint a distance may skip a row,
so a model whose buckets climb steeply reaches more rows than that: the
session, from its bucket table, finds the most rows any query tile and
key block of its `max_seq` reach, and takes the tiled kernel only where
they fit (GLiNER-small's 256 buckets over 512 positions reach 95 of the
95 at width 64), the general one otherwise. For any other width it is
`deberta_attention`, a group per query, head and
row, reading every key and relative row from global memory. The linear
layers, LayerNorms and pooling are the BERT encoder's (F32 at MODEL and
EXACT, F16 XMX at FASTEST), with oneDNN's linear layers where they run.

`core/tests/levelzero_deberta.rs` holds the device to the CPU on the same
bundle at MODEL, within 1e-4 of every value, on the kernel a session
picks and on the general kernel forced (`use_general_attention`, with
`internals`): the tiny model of `core/tests/deberta_load.rs`, generated
ones of head width 32 and 128, and one at GLiNER-small's size (hidden
768, 12 heads, 6 layers, 256 buckets), over mixed lengths with padding on
either side and masked holes, a row of one token and one of 512, mean,
CLS and last-token pooling, and token ranges.

On the B70 (2026-10-26, `TURBO_SPEED_RUNS=7`, the GLiNER-small-sized
model at MODEL, the CPU, an AMD Ryzen 9 9950X on all its threads,
interleaved with the device on the tiled and the general attention;
milliseconds a pass, min / median / max):

| Batch x tokens | CPU | levelzero, tiled | levelzero, general |
| --- | ---: | ---: | ---: |
| 32 x 128 | 1176.3 / 1308.3 / 1326.0 | 92.6 / 96.3 / 133.2 | 116.1 / 167.5 / 174.7 |
| 8 x 512 | 864.0 / 968.3 / 1326.7 | 183.4 / 225.0 / 245.3 | 302.8 / 400.6 / 499.0 |

The GPU clock's median was 2800 MHz (2200 at the lowest), the package at
most 67 C and memory 66 C, with no throttling; another client held the
render engine about half busy, and none other the compute engines. With
the tiled attention a pass is 1.7 times as fast as with the general at 32
x 128, and 1.8 times at 8 x 512.

### ModernBERT and nomic-bert

A `FAMILY_MODERNBERT` or `FAMILY_NOMIC_BERT` model (docs/bundle.md)
runs in F32 at MODEL and EXACT. At FASTEST, where the hidden and
intermediate widths are multiples of 32, its linear layers run on the
matrix engines (the `linear_dpas` kernels) from activations narrowed to
F16 and the layers' weights transposed to F16 once for the model, with
F32 sums and F32 everywhere between them. The narrowing saturates at
F16's largest finite value, as cuda and metal do: an activation past
65504 (a gated middle product of 90000) becomes +/-65504, not infinity,
and NaN stays NaN. With other widths FASTEST
computes in F32, as the BERT path does, and the session's compute dtype
says which. The CPU encoder (`core/src/cpu/encoder/rotary`) is the
reference. Loading copies the core's cos/sin table to the device beside
the weights; the first session copies a nomic-bert's gate (fc12) and up
(fc11) side by side into one feed-forward input, as ModernBERT's `Wi`
already is. That copy is kept beside the original tensors for the
model's life, as BERT's fused Q, K and V are: 2 x intermediate x hidden
F32 values a layer, about 226 MB for nomic-embed-text-v1.5. The layer loop (`core/src/levelzero/encoder/rotary.rs`) runs
the linear layers without biases on `linear_sg` (`linear` where a width
is not a multiple of 16) or, at FASTEST, `linear_dpas`, and these kernels
of encoder.cl between them: `rotary_embed` (the word row, plus the type
row for nomic-bert, LayerNormed with or without a bias), `rotary_rope` (Q
and K turned in place, column c of a head with column c + head/2, by the
token's column in its row), the attention (on a sliding-window layer
query i reads only the keys within `attention_window / 2` of it, and a
masked key is skipped, never weighed by zero), `rotary_gated` (GELU by erf or SiLU of the gate times up),
`rotary_norm` (a LayerNorm into a second buffer, for ModernBERT's
pre-norm layers), `rotary_add` (the residual) and `rotary_narrow`. RoPE
and the gated MLP fused into the products' epilogues, as the CPU does
them, are not done yet.

At heads 32, 64 or 128 wide (both bundles' 64) the attention is
`rotary_attention_<width>`, the tiled kernels' shape: a work-item per
query, 256 queries a group, the row's keys and values streamed through
local memory 64 at a time under an online softmax, so each key and value
is read once per group rather than once per query; a windowed layer's
group walks only the keys some query of its own reaches. Other widths
take `rotary_attention`, the general kernel's shape, a group per query
whose lanes each sum the context over every key of the row. On the B70
(2026-10-31, TURBO_LEVELZERO_PROFILE, modernbert-base at MODEL) the
longest attention launch of a pass went from 16.9 to 0.43 ms on one row
of 1,022 tokens, from 43.5 to 1.13 ms on Re-DocRED's eight longest
documents (511 to 469 words), and from 133 to 2.3 ms at 8 x 1,022; the
whole pass from 8.2 to 5.9 ms on a row of 126 tokens and from 542 to 126
ms on those eight documents.

On the B70 (2026-10-31, `rotary_speed` in core/tests/levelzero_rotary.rs,
ignored by default: `TURBO_SPEED_BUNDLE` a real bundle, MODEL and FASTEST
interleaved, `TURBO_SPEED_RUNS=7`, three rounds, each round timing the
general attention kernel then the tiled one; milliseconds a pass, the
best of 21 / the median of the three rounds' medians, general -> tiled):

| Bundle, batch x tokens | MODEL | FASTEST |
| --- | ---: | ---: |
| modernbert-base, 8 x 128 | 46.4 / 92.0 -> 24.5 / 29.0 | 29.4 / 78.7 -> 9.1 / 9.8 |
| modernbert-base, 8 x 512 | 716.5 / 755.3 -> 95.9 / 175.5 | 575.3 / 741.0 -> 37.8 / 81.5 |
| nomic-embed-text-v1.5, 8 x 128 | 36.7 / 82.3 -> 21.8 / 26.0 | 22.7 / 31.3 -> 7.9 / 8.0 |
| nomic-embed-text-v1.5, 8 x 512 | 831.8 / 923.0 -> 137.2 / 173.3 | 734.6 / 829.3 -> 32.3 / 38.1 |

CI jobs and a training run shared the host (one-minute load average 10
to 14) and other clients the device, so the medians spread and the best
passes are the comparable figures.

Before the tiled kernel, with the host's one-minute load average at 20
to 88, most of a pass at 8 x 512 was attention, which FASTEST leaves in
F32; nomic-embed-text-v1.5 at MODEL, the one fused [2 *
intermediate, hidden] feed-forward input against main's two [intermediate,
hidden] products, six interleaved rounds of 10 a side: best 51.0 ms
against 50.7 at 8 x 128, and 1137.5 against 1194.6 at 8 x 512 (medians
117 to 153 and 1410 to 1597 on both).

## The LSTM for the taggers

`turbo::device::lstm::Lstm` on `Device::LevelZero(n)` is the batched
LSTM of `turbo::cpu::lstm` on an Intel GPU, for the analysis crates'
sequence taggers. It is a Rust surface, not part of the backend
table. core/src/levelzero/lstm.rs holds one context per listed device,
shared by every LSTM on it, and runs the kernels `lstm_project` and `lstm_step` of
core/levelzero/encoder.cl. The weights and a gathered run's table are
copied to the device once, and the copy is waited for. A run stages its
rows (or its table row ids), lengths and starts in pinned memory, then
appends to the context's in-order queue, under its lock: the copies,
one product for every row's input projections, one launch per step over
the sequences still running (every direction at once), and the copy of
the states back. It then waits once. A non-finite gate or state is
refused at the end of the run with INVALID_ARGUMENT, as the CPU form
refuses it. `core/tests/device_lstm.rs` holds it to the CPU form at 1e-5
with `TURBO_TEST_DEVICE=levelzero`, and fails when the LSTM cannot be
made there.

## Benchmark records

`benchmarks/records/b70.levelzero.embed.*.2cb395364fa9.json` are the
levelzero backend's records (docs/benchmarks.md) for all-MiniLM-L6-v2
(manifest `0f17adc4`) and bge-base-en-v1.5 (manifest `0ecbae3e`), made at
library commit `2cb39536` with the `levelzero-onednn` feature on an Intel
Arc Pro B70, Linux 7.3 with the xe driver, Level Zero driver `1.3.39122`
(the `libze-intel-gpu1` and `intel-opencl-icd` 26.27.39122.14 packages,
IGC 2.40.14) and loader 1.32.0, oneDNN 3.9 from oneAPI 2025.3. The GPU
clock was pinned at 2200 MHz for the runs (`min_freq` and `max_freq`
under the xe driver's `tile0/gt0/freq0` set to 2200). These records were
made before a record carried the clock; a record made since has it in
`device.clock` (docs/benchmarks.md). 32 rows of 256 tokens, 20 untimed and 200 timed runs,
oneDNN's linear layers at every precision (`linear=onednn`). The
reference is OpenVINO 2026.4's `benchmark_app` on the same GPU
(`openvino/ubuntu24_dev@sha256:91a9411e9c8aecdbb8a35426c9d1f1938c5680eca977da9e7b9cf519e5e0f21a`);
TEI was not run. p50 in ms, with the earlier records at `b63bd467`
(driver `1.3.37020`) beside them:

| Model | Rows | FASTEST | MODEL | EXACT | OpenVINO at FASTEST | at `b63bd467`: FASTEST, MODEL, EXACT |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | mixed | 0.905 | 2.844 | 2.823 | 4.44 | 0.902, 2.839, 2.844 |
| all-MiniLM-L6-v2 | dense | 3.106 | 13.711 | 13.710 | 4.37 | 3.035, 13.635, 13.626 |
| bge-base-en-v1.5 | mixed | 2.480 | 9.769 | 9.813 | 18.09 | 2.491, 9.865, 9.871 |
| bge-base-en-v1.5 | dense | 16.943 | 94.395 | 94.269 | 18.24 | 16.678, 94.026, 94.098 |

The library's lowest cosine against each bundle's reference vectors is
at least 0.99999885 at FASTEST, the same values as at `b63bd467`, and
0.9999999999 at MODEL and EXACT. The dense FASTEST rows are 2.3%
(MiniLM) and 1.6% (bge-base) slower than at `b63bd467` and the rest
within 1%. In one interleaved session on this driver and clock,
`b63bd467` was no faster than main at dense FASTEST, which is
consistent with a driver or runtime effect rather than a library
change; those paired runs are not committed as records. On this
machine a p50 moves by up to 4% between sessions at the same clock, so
a comparison between builds is made interleaved in one session.

### Per-kernel profile

`benchmarks/logs/2204-levelzero/` holds `TURBO_LEVELZERO_PROFILE` runs of
`the_profile_of_a_real_bundle` (core/tests/levelzero/conformance.rs) at
FASTEST, 32 rows of 256 tokens, 5 untimed and 20 timed runs, for the same
two bundles. They were made at library commit `7f7d61a2` with `levelzero-onednn`
on the same B70, on Intel's compute-runtime 26.40.40196.8 (Level Zero
driver `1.18.40196`, IGC 2.42.6, gmmlib 22.10.2, loader 1.35.0) and
oneDNN 3.9.1. The clock was pinned at 2200 MHz, and `act_freq`, sampled
every 20 ms during each run, never read below 2200. Each log's header
names its versions and command. `summary.tsv` has every line of the
three rounds. Device milliseconds per run, the median of three rounds
(the 20 timed runs and the 5 untimed ones together, divided by 25):

| Line | all-MiniLM-L6-v2 | bge-base-en-v1.5 |
|---|---|---|
| oneDNN matmul, feed-forward in + GELU | 0.842 | 5.064 |
| oneDNN matmul, feed-forward out + residual | 0.721 | 3.694 |
| oneDNN matmul, Q K V | 0.440 | 2.920 |
| oneDNN matmul, attention output + residual | 0.291 | 1.352 |
| attention | 0.474 | 2.151 |
| oneDNN LayerNorm | 0.127 | 0.721 |
| copies (`zeCommandListAppendMemoryCopy`, with the first run's uploads) | 0.146 | 0.672 |
| the embedding lookup | 0.077 | 0.208 |
| the last feed-forward output and LayerNorm | 0.034 | 0.090 |
| pooling, normalization | 0.029 | 0.008 |
| `narrow_f16_transposed` (the weights' conversion at load, 48 launches for bge-base) | 0.016 | 0.122 |
| sum of the lines | 3.20 | 17.00 |
| wall time of a profiled run | 3.606 | 17.995 |

A profiled run is slower than an unprofiled one: timing every
primitive costs time on the host (MiniLM's record p50 is about 3.1 ms).
So the gap between the sum and a profiled run's wall time is an upper
bound on the time the device spends between kernels, not a measure of
it: about 0.41 ms for MiniLM and 1.0 ms for bge-base. Between rounds the
matmuls, attention and the smaller kernels move by under 0.01 ms, the
copies by 0.012 to 0.016 ms, and oneDNN's LayerNorms by up to 0.05 ms.

## Testing on a machine with an Intel GPU

From the workspace root. Every test in `core/tests/levelzero*.rs` that
needs a device fails when the backend lists none: a build with the
levelzero backend that finds no GPU has run nothing on one.
`TURBO_TEST_REQUIRE_LEVELZERO=0` lets such a test pass with a line
saying it was skipped, for a host that has no Intel GPU, or whose first
listed GPU has no 2D block reads (an Arc A-series card or an integrated
Xe-LPG GPU, say). That skip line gives the reason, and it is the only
refusal that skips a listed device: a GPU refused for any other reason
fails the test with or without the variable. So a green run with the
variable at 0 on a machine with such a GPU has run no encoder on it.
Naming the device with
`TURBO_TEST_DEVICE=levelzero` does not turn the opt-out off: the encoder
tests that pick the first listed device themselves (in `levelzero.rs`,
`levelzero_boundaries.rs`, `levelzero_lstm.rs`, `levelzero_qa.rs`,
`levelzero_rerank.rs`, `lookahead.rs` and `ranges`) still skip on such a
GPU, while the tests that take their device from `TURBO_TEST_DEVICE`
(DeBERTa, rotary, quantize) fail on it with the reason. Tests that only
list the device or move buffers on it run on such a GPU either way.
Some tests run only under `TURBO_TEST_DEVICE=levelzero` and say they
were skipped without it, so a green run with neither variable set is not
a full device run. `TURBO_TEST_REQUIRE_LEVELZERO=1` fails those tests
when `TURBO_TEST_DEVICE` is not set; set both on a
machine with an Intel GPU.

```
export TURBO_TEST_REQUIRE_LEVELZERO=1

# Everything, with the levelzero-only tests in core/tests/levelzero.rs.
# The device tests shared with other backends (DeBERTa, rotary, quantize)
# pick their device from TURBO_TEST_DEVICE, and fail under
# TURBO_TEST_REQUIRE_LEVELZERO without it:
TURBO_TEST_DEVICE=levelzero cargo test -p turbo --features levelzero

# The levelzero-only tests, with what they print (the device, the largest
# difference from the f64 encoder and the CPU):
cargo test --release -p turbo --features levelzero --test levelzero -- --nocapture

# Conformance on the small sealed bundle (docs/conformance.md):
TURBO_TEST_DEVICE=levelzero cargo test --release -p turbo --features levelzero --test conformance -- --nocapture

# On a real bundle, made with turbo-bundle (bundle/README.md): conformance,
# and one run at the bundle's max_batch x max_seq against the CPU.
TURBO_TEST_BUNDLE=<bundle-dir> TURBO_TEST_DEVICE=levelzero \
    cargo test --release -p turbo --features levelzero --test conformance -- --include-ignored --nocapture
TURBO_TEST_BUNDLE=<bundle-dir> \
    cargo test --release -p turbo --features levelzero --test levelzero -- --include-ignored --nocapture

# One run longer than the compute engine's job timeout (A lost device, below):
TURBO_TEST_DEVICE=levelzero cargo test --release -p turbo --features levelzero --test levelzero_long_run -- --nocapture

# DeBERTa-v2 against the CPU, and its speed (DeBERTa-v2, above):
TURBO_TEST_DEVICE=levelzero cargo test --release -p turbo --features levelzero --test levelzero_deberta -- --nocapture
TURBO_TEST_DEVICE=levelzero TURBO_SPEED_RUNS=7 \
    cargo test --release -p turbo --features levelzero --test levelzero_deberta deberta_speed -- --ignored --nocapture
```

`TURBO_TEST_DEVICE=levelzero` picks the first device the levelzero
backend lists, and the conformance test fails when it lists none. The
tests in `core/tests/levelzero.rs` also check the listing against the
Intel GPUs the kernel drives, from `/sys/class/drm`, and read device
memory from the caller's side through the loader, so they need no other
tool.

### A lost device (0x70000001)

A call that fails with `0x70000001 (device lost)` can indicate a device hang,
reset, removal, or driver update, as defined by the
[Level Zero API](https://github.com/oneapi-src/level-zero/blob/master/include/ze_api.h).
The status alone does not identify the cause. Stop using any affected
context, release its resources and the context, and create a new one only
once the device is available again. Device removal or an ongoing driver
problem may prevent recreation; it is not a guaranteed recovery.

On the Arc Pro B70 under `xe`, the kernel log names each one seen:
`Engine reset: engine_class=ccs, ... state=0x29`, then
`Timedout job ... in <process>`. Neither line says a run was too long:

- The compute runtime does not submit a kernel job per launch or per run.
  It keeps one job open and feeds it, and starts another after two seconds
  of use or once the queue has gone idle: a whole `train-relation` on
  Re-DocRED, some hundred thousand launches, was 75 jobs. The `seqno` in
  the log counts those, from 4294967169 for a queue's first.
- Its queues are long-running ones, to which the driver applies no job
  timeout, so the engine's `job_timeout_ms`
  (`/sys/class/drm/card0/device/tile0/gt0/engines/ccs/job_timeout_ms`,
  5000 ms) does not bound a run. `core/tests/levelzero_long_run.rs` holds
  one run of over twice that, and the driver prints `Timedout job` for
  such a queue only after the engine reset.
- State `0x29` is a queue the kernel was suspending (registered, disable
  pending, suspended). The firmware resets the engine when a context does
  not leave it within `preempt_timeout_us` (640 ms) of being asked to.
  The kernel suspends the runtime's queues when it rebinds their memory,
  and whenever another client's job needs the render and compute engines,
  which are one group: each frame a desktop client draws is one such
  suspend.

What keeps a context on the engine is a page fault. The runtime
makes its address spaces ones whose page faults the kernel recovers. In
that mode the kernel may evict a client's host-memory buffers while they
are idle (its shrinker, under memory pressure), and the device pages them
back in by faulting when it next touches them; and it is these queues the
kernel suspends for other clients' jobs. A suspend that lands while a
fault is being served does not complete, and 640 ms later the engine is
reset. The buffers are the runtime's own as much as the backend's: the
2 MB buffers it stages every read of device memory through, its command
buffers, and a session's packed rows.

So a loss needs a context idle long enough under memory pressure to be
evicted, then work on it while a desktop client draws. `train-relation`
is that: its test pass follows minutes of training on the CPU, and both
the first reports and a soak lost the device there, in `buffer_read`, the
first copy to fault. With the kernel's shrinker run by hand during the
training of a 640-document `train-relation` (`echo 2 >
/proc/sys/vm/drop_caches`, as root), three runs of four lost the device:
768 faults on one staging buffer, one for each hardware thread of the
copy, a suspend during them, and the reset 641 ms after it.

The backend therefore turns the runtime's recoverable page faults off:
once it has opened the loader, and before `zeInitDrivers` starts the
drivers, it sets `NEOReadDebugKeys=1` and `EnableRecoverablePageFaults=0`
in the process's environment, and a context's debug log line says so. A
process with no loader gets nothing set, and an `npu`-only build never
sets them. The kernel then rebinds evicted buffers
itself before the queue runs again and does not suspend the queue for
other clients' jobs. With them off, six runs of six of that
reproduction completed with no fault and no suspend of the queue, at the
same speed (ModernBERT-base, 8 rows of 512 tokens at MODEL: 100.4 ms a
pass before, 100.0 ms after) and the same vectors. The backend needs no
faulting memory: every buffer it hands the device is the driver's own.

- A caller that sets `EnableRecoverablePageFaults` itself, to anything,
  keeps its value, and `NEOReadDebugKeys` is then not touched; `-1` is the
  runtime's default, with the faults on.
- A caller that sets `NEOReadDebugKeys` to anything but `1` keeps it, and
  `EnableRecoverablePageFaults` is not set either: turning the keys on
  would switch on every other debug key in that environment. The log line
  says the faults were left on.
- The variables are written with `setenv`, which is not safe while
  another thread of the process is in `getenv` or `setenv` (a JVM host's
  native threads, for one). The first `turbo_runtime_create` that opens
  the loader must not race such a thread; a host that cannot promise
  that sets `EnableRecoverablePageFaults` itself, and nothing is written.
- The runtime reads the variables when it starts. A process that has
  already loaded it another way (OpenCL, SYCL, oneDNN on its own) before
  the first `turbo_runtime_create` keeps what it started with; set the
  two variables in that process's environment instead.
- `NEOReadDebugKeys=1` has the runtime read its other switches from the
  environment too, where a process has any set.
- Shared-system USM, where the device reads any host address, needs the
  faults. The backend does not use it.

What did not lose the device, with the faults on (a B70, 2026-11-09):
single runs of 12 s, 31 s and 77 s; launches of several seconds each; two
and three processes computing at once; a render client drawing 60 frames
a second during runs; a process stopped for 13 s in the middle of a pass;
and 14 whole `train-relation` runs under that render client before the
fifteenth was lost.

All nine resets on that machine on 2026-10-26, six of them in
`levelzero_loads`, fell within the four days a desktop client (snap-store)
was running; one sample, minutes before it stopped, had it at 61% of the
render engine. After it stopped, 1,400 runs of the loads at once passed
(`docs/receipts/levelzero-1433/`). A render client is what the suspends
need, which fits; no load was recorded at those reset times.

Check the kernel log and the other clients on the card before
reading a lost device as a defect here.
