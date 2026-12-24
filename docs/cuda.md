# The CUDA backend

The `cuda` backend runs embed sessions on NVIDIA GPUs through the CUDA
runtime, with GEMMs of its own; with the `cuda-cublas` feature it links
cuBLAS as well, to measure them against and to check them in the tests.
It is C++ and CUDA in `core/cuda/`,
compiled by `core/build.rs` with nvcc into a static library that libturbo
links, and the core reaches it only through its `turbo_backend` table
(`include/turbo/turbo_backend.h`). It is off by default: the `cuda`
feature of the `turbo` crate links it, and `turbo_version()` then says
`0.1.0 cuda cpu`. Its devices come before the CPU's.

## Requirements

- Linux or Windows x86_64, with the NVIDIA driver loaded and a GPU it
  lists. Windows builds with MSVC (Windows, below).
- To build: the CUDA toolkit, 12.x or 13.x: nvcc, the runtime's
  headers and `libcudart_static.a` in its library directory, and with
  `cuda-cublas` the cuBLAS headers and `libcublas.so` as well.
- To run: the NVIDIA driver alone. The runtime is linked in, so the
  driver must support the toolkit's CUDA version the library was built
  with (for 13.x, a 580 driver or newer; for 12.x, 525 or newer). A
  build with `cuda-cublas` needs the toolkit's `libcublas.so.<major>` on
  the machine as well.
- A host C++ compiler nvcc accepts (gcc or clang on Linux, MSVC on
  Windows, C++17).
- A GPU whose architecture the build targets. The default is sm_89, an
  RTX 4080 (sm_89) for example. The highest architecture built also
  carries its PTX, which a newer GPU compiles when the library loads; an
  older one is listed, and its capability cell says UNSUPPORTED with the
  reason.

## Building

```
export TURBO_CUDA_ROOT=/usr/local/cuda        # the toolkit's directory
cargo build -p turbo --release --features cuda
```

| Variable | Meaning |
|---|---|
| `TURBO_CUDA_ROOT` | The toolkit's directory, with `bin/nvcc`, `include/` and the libraries in `lib64/`, `lib/`, `targets/<arch>-linux/lib/` or `lib/<arch>-linux-gnu/`. A distribution's packaged toolkit (nvcc in `/usr/bin`) works with `TURBO_CUDA_ROOT=/usr`. Unset: `CUDA_PATH`, then `CUDA_HOME`, then `/usr/local/cuda`. |
| `TURBO_CUDA_ARCH` | The SM architectures to compile for, comma separated as nvcc numbers them: `89`, or `86,89,120`. Default `89`. |
| `NVCC_CCBIN` | nvcc's own: the host compiler it runs, when the default is not one it accepts. |

At run time, `TURBO_CUDA_CUBLAS`, read when a session is made, hands the
GEMMs it names to cuBLAS, for measuring the backend's own against it: a
comma-separated list of `qkv`, `out`, `ffn1` and `ffn2` (the attention
output and the two feed-forward GEMMs), or `all`. cuBLAS's product then
goes through a kernel doing the same epilogue, and such a session runs
its launches one by one instead of as a graph. Unset, cuBLAS computes
nothing. In a build without `cuda-cublas` a session naming any GEMM for
it is refused (`TURBO_E_UNSUPPORTED`, naming the feature).
`TURBO_CUDA_TILE`, read the same way, picks the GEMMs' output
tile for every GEMM: `64x64`, `128x64`, `128x128`, `128x128-16x8`, `cs` or `kt`
(128 × 128 over 128 threads of 16 × 8 outputs each for the FMA
kernels, where the other tiles give a thread 8 × 8; plain `128x128` on
the tensor cores), and for the tensor cores `128x128-4w` (four warps of
64 × 64), `256x128` (eight such warps; `128x128-4w` for a GEMM with an
F32 output) or `8w`, the eight-warp tiles, FASTEST's F32-sums shapes: `128x128`
over warps of 32 × 64 for the QKV and first feed-forward GEMMs and
`128x64` for the other two (the FMA kernels take `128x64` for these
three). FASTEST's default is `ctk`, F16 sums over a block's whole k on
CUTLASS's mainloop, described with the `f16k` tiles below. F16 on the tensor cores also takes `sw`, `sw8w` and `sw256`, the
swizzled kernel: stage rows of 64 bytes with 16-byte chunk c of row r
at c ^ ((r >> 1) & 3) in place of rows padded to 80 bytes, so three
stages of 128 × 128 take 48 KB and two blocks share an SM; the loads
running STAGES - 1 steps ahead across the end of a tile, so the next
tile's first stages load while a tile is finished; and the epilogue from
registers (F32 a float2 a lane, F16 gathered by shuffles into 16-byte
stores), with no pass through shared memory. On warps of 64 × 64 and
32 × 96 the mainloop is software-pipelined: the fragments of the next
16 values of k are read while the MMAs of the current 16 run, the next
step's first after a step's last, so a step's barrier comes before its
last MMAs rather than before its first reads. The eight-warp mix's
shapes wait at each step's barrier instead: there the pipeline measured
slower, with or without registers to spare.
`sw` is 128 × 128 over four warps of 64 × 64 for every GEMM; `sw256` the same but 256 × 128 over eight such warps
for the first feed-forward GEMM, one block to an SM; `sw8w` the
eight-warp mix's shapes at three and four stages; `swrow` is `sw8w` but
the attention output and second feed-forward GEMMs on 64 × 384 tiles,
whole rows, over eight warps of 32 × 96, one block to an SM: their
epilogue adds the bias and the residual and runs the LayerNorm on the
rows in registers (each lane's values of a row summed, then the quad's
by shuffles, then the four warps across the row in warp order through
shared memory; the mean, then the variance about it), writing the F32
hidden states and their F16 copy once, with no LayerNorm kernel after
it. It sums in another order than the separate kernel, so its vectors
agree with the default's within FASTEST's bound, not bit for bit; a
hidden width over 384 takes `sw8w`. The other precisions take `128x64`
for these. Unset, F32 operands on the FMA kernels take `kt` (described
below), F16 operands on the FMA kernels and TF32 take `128x64`,
and F16 on the tensor cores `8w`. On an RTX 4080 at 32 × 256, `8w` is faster than the
four-warp tiles (`128x128-4w` with `256x128` for the first feed-forward
GEMM): about 0.73 against 0.83 ms on mixed rows and 3.5 against 3.9 ms
on full rows. EXACT is about 4% slower with `128x128-16x8` than with
`128x64`.
A tile shares the
work among the blocks at other points, so the vectors agree within the
precision's bound, not bit for bit; only the time should differ.
`TURBO_CUDA_ATTENTION=split`, read the same way, gives the sessions
that compute attention with FMAs the kernel that splits each query's
keys among four warps (a lane per query, 64 queries to a block, the
partial softmaxes merged in a fixed order), for measuring against the
default. The default computes QKᵀ and PV as register tiles over 64
queries to a block (`fma-tiled`), or 32 (`fma-tiled32`, which
`TURBO_CUDA_ATTENTION=tiled32` forces): a block of 32 queries covers a
row in twice the blocks, each loading the row's keys and values again,
so it is faster when a run leaves the device room and slower when the
run fills it. Unforced, a run of 256 packed tokens or fewer (the `le256`
bin) takes `fma-tiled32` and the bins above it `fma-tiled`; either way a
tile with 32 live queries or fewer is computed as a 32-query tile, and
both give the same bits, every sum in the same order. FASTEST's attention on the tensor cores (heads 32 or 64 wide)
runs 128 queries to a block of eight warps, so each chunk of keys and
values in shared memory serves 128 queries; the keys and values go a
chunk at a time (64 keys at heads of 32, 32 at heads of 64) through
three buffers filled by `cp.async`, the next two chunks loading while
this one's products and softmax run, with one barrier to a chunk, and
a block loads its next item's queries and first two chunks during an
item's last. A chunk whose keys are all the row's and none masked
(every chunk of a full row, all but the last of others) takes a path
that tests no key against the row's end or the mask. The scores and
the output are summed in F16 on the tensor cores, F16 sums within a
chunk as the `ctk` tile's: each score's F16 sum of the head's products
is widened to F32 for the softmax, and the output's F16 sums are
rescaled in F16 and widened once at the end; the running maximum and
the row's sum are F32. On an RTX 4080 SUPER at 32 x 256 full rows and
twelve heads the F16 sums took the kernel from 48 to 36 µs a launch at
heads of 32 and, with the chunk of 32 keys, from 106 to 67 at heads of
64 (96 with F32 sums and the smaller chunk alone); TensorRT's fused
attention takes 32 and 56 at the same shapes. The softmax is taken in
base 2: the running
maximum is of the unscaled scores, and each probability is
`ex2.approx` of one fused multiply-add, the score times the scale
times log2 e less the maximum's. `ex2.approx` is within 2 ulp of F32,
below the F16 rounding the probabilities take for P V.
The output's F16 sums carry their error across every key of a row, so
a session whose max_seq is over 4096 takes F32 cross-chunk sums of the
output by default (`mma128-acc32`): each chunk's head products for the
scores and its 32 or 64 key products for the output are summed in F16 on
the tensor cores (full rate on GeForce, where F32 tensor-core
accumulation is half rate) and widened to F32 at the end of the chunk,
where the running output is rescaled and accumulated in F32. On
nomic-embed-text-v1.5 at FASTEST, 8 rows of 8192 synthetic tokens
against the CPU, the whole-row F16 sums (`mma128`) gave 1 - lowest
cosine 1.41e-3, over FASTEST's bound of 1e-3 (1.5e-4 at 4096 tokens),
while `mma128-acc32` gives 1.1e-6 (docs/receipts/cuda-1461/) at the
same speed as `mma128` (on an RTX 4080 SUPER, 51.1 ms median at 1 x
8192 and 377.6 ms at 8 x 8192 against 61.6 and 493.8 ms with F32
tensor-core accumulation throughout, and 47.4 and 405.7 ms against 56.5
and 454.5 ms on ModernBERT-base).
`TURBO_CUDA_ATTENTION=128` (or a `TURBO_CUDA_CHOICES` line naming
`mma128`) still gives such a session the whole-row F16 sums, for
measuring. `TURBO_CUDA_ATTENTION=acc32` forces `mma128-acc32` at any
length, and `TURBO_CUDA_ATTENTION=exact` keeps F32 tensor-core
accumulation throughout and the earlier softmax as well, the
scores scaled before the maximum is taken and `exp2f` for each
probability, which gives the earliest bits; the default agrees with
each within FASTEST's bound. Both widths fit two blocks to an SM.
`TURBO_CUDA_ATTENTION=fa32`, for measuring, gives
heads of 32 the same kernel with two tiles of 16 queries to a warp over
four warps, so each fragment of keys and values read from shared memory
feeds four products in place of two, at two blocks of four warps to an
SM (shared memory holds it to two). It gives the default's bits; heads
of 64 keep the default. On an RTX 4080 SUPER at 32 x 256 full rows the
kernel, with two buffers and `exp2f`, took 324 µs a pass against 398
for the earlier kernel of 64 queries to four warps, which
`TURBO_CUDA_ATTENTION=64` still gives; the two round differently, so
their vectors agree within FASTEST's bound, not bit for bit. `TURBO_CUDA_LAYER_NORM=fused`, read the same way, has the
N = hidden GEMMs' epilogue run the LayerNorm in place of the default's
kernel of its own after the GEMM (see Pipeline; the bits are the same
either way, and on an RTX 4080 the separate kernel is faster).
`TURBO_CUDA_F16_ACCUMULATE=1`, read the same way, gives FASTEST's GEMMs
on the tensor cores F16 accumulators (`mma.sync.m16n8k16` with an F16
C and D), `8w`'s tiles (`sw8w`'s with `TURBO_CUDA_TILE=sw8w`, and
whatever other tile it names): each 64 terms
of k are summed in F16, and each such sum is added into the F32
accumulators, in k's order, the chunks counted from k 0 so a tile's
sums do not depend on which blocks share it. F16 accumulation is twice
the tensor cores' F32 rate on GeForce cards. It is off by default; the
CUDA tests hold it to FASTEST's bound, cosine 0.999, and print the
cosine and largest absolute difference they measure.
`TURBO_CUDA_TILE=f16k` goes further: FASTEST's GEMMs sum
in F16 over the whole of a block's k, with no F32 accumulators but the
stream-K partial products and their total (TensorRT's F16 GEMMs), on the
swizzled kernel at 128 × 128 over four warps of 64 × 64, four stages, one
block to an SM; `f16k3` is the same at three stages, two blocks to an SM;
`f16krow` is `f16k3` but the attention output and second feed-forward
GEMMs as `swrow` takes them, 64 × 384 whole rows with the residual and
the LayerNorm in their epilogue (`f16k3`'s tile for hidden states wider
than 384); `f16k256` is `f16k3` but QKV and GELU at 256 × 128 over
eight warps of 64 × 64, one block to an SM.
`TURBO_CUDA_TILE=ct` runs the GEMMs' k loop on CUTLASS's sm80 threadblock
mainloop (`MmaMultistage` and its iterators, the headers under
`core/cuda/cutlass/`, BSD-3-Clause, the README's Licence section) inside a kernel of
this backend's: 128 × 128 × 32 tiles at three stages over four warps of
64 × 64, two blocks to an SM, F16 operands and F32 sums, with the
swizzled kernel's tile schedule, partial products and epilogues; `ctk`
is `ct` with F16 sums over the whole of a block's k, as `f16k3`, and
gives `f16k3`'s bits. Both need K a multiple of 8 (the mainloop's loads
are 16 bytes) and take the `8w` and `f16k3` tiles otherwise. `ctk` is
FASTEST's default (`f16k3` where K is not a multiple of 8): on an RTX
4080 SUPER it measured 12% faster than `f16k3` and 35% faster than `8w`
on dense input at a reference cosine of 0.999998, three orders of
magnitude inside FASTEST's bound. `ct` and `ctk` are candidates the
tuner measures; the other whole-k tiles are not.
`TURBO_CUDA_TILE=cs` runs F32 operands on the same mainloop's SIMT form
(`MmaMultistage` over `MmaSimt`): 256 × 128 × 8 tiles at three stages
over eight warps of 64 × 64, each lane 16 × 8 outputs, one block to an
SM, F32 FMAs in k order, the FMA kernel's class at MODEL and EXACT,
with the FMA kernel's schedule, partial products and epilogue. Any K.
It needs cp.async (sm_80 and newer) and is the FMA kernel's `128x64`
below that or for F16 operands. The FMA kernel's own tiles fall behind
as a model widens: on an RTX 4080 SUPER, bge-large at MODEL on dense
32 × 256 took 290 ms against TensorRT's 186 with TF32 off. On
bge-large at 8192 tokens the tuner's per-GEMM timings put `cs` 6-13%
under the FMA `128x64` on the attention output and feed-forward GEMMs
and 4% behind the FMA `128x128` on QKV; forced for every GEMM it took
29% off that run, left bge-base within noise and cost bge-small 4%. Of
128 × 128 over warps of 32 × 64 at four stages and at three, and this
shape, the tuner picked only this one. It is a candidate the tuner
measures for F32 operands.
`TURBO_CUDA_TILE=kt` is the F32 default: the FMA kernel with both
operands transposed in shared memory. Both operands are k contiguous in
global memory (the activations `[M, K]`, the weight `[N, K]`), and the
FMA kernel's own tiles keep them so in shared memory, a lane reading
four k values of each of its rows and columns. `kt` reads each stage of
16 values of k as 16-byte loads of four k values of a row into
registers and stores them to shared memory one value at a time,
transposed: k rows of 128 values of A and 64 of the weight, padded by 4
so a warp's stores fall in distinct banks. A lane then reads, for each
k, its 8 rows of A and 8 columns of the weight as four 16-byte reads
(one wavefront each across the warp) for 64 FMAs. Two stages: the next
stage's loads are in flight in registers while this one's FMAs run, and
are stored after them, one barrier a stage. 128 × 64 tiles over four
warps of 32 × 64, each lane 8 × 8 outputs as 2 × 2 blocks of 4 × 4
(rows 16 apart, columns 32 apart), three blocks to an SM, F32 FMAs in k
order; the FMA kernel's stream-K schedule and partial products, and its
epilogue storing each lane's runs of four outputs 16 bytes at a time.
Any K (a K that is not a multiple of four is read one value at a time)
and any device; F16 operands take `128x64`. On an RTX 4080 SUPER, the
least of 15 rounds of four launches per GEMM at MiniLM's, bge-base's and
bge-large's shapes from 128 to 8192 tokens puts it level with cuBLAS's
F32 SGEMM (`CUBLAS_PEDANTIC_MATH`, no epilogue) and under the FMA
`128x64` at 8192 tokens by 10-26% (bge-base's QKV 0.98 against 1.31 ms,
its first feed-forward GEMM 1.31 against 1.78). The second feed-forward
GEMM at 8192 tokens of k = 3072 or 4096 is the exception under
stream-K: the equal shares keep every block's rows of A in flight at
once, more than L2 holds, and it ran 1.93 ms against 1.35 with whole
tiles at bge-base's shape, 6.3 against 2.39 at bge-large's; so that
GEMM takes whole tiles from the le16k bin where its k is 3072 or more.
At 2048 tokens and below stream-K is the faster. End to end against
main's default on the same card, interleaved (MODEL, 32 × 256): dense
MiniLM 16% faster, bge-small 16%, bge-base 17%, bge-large 13%; mixed
rows 13-16%; EXACT on bge-base and bge-large 16% and 10%; FASTEST
unchanged.
Each F16 sum rounds to 11 bits all along k, so the error grows with k: on
uniform operands in [-1, 1] the CUDA tests print it against cuBLAS for
F32 sums, sums over 64 and whole-k sums side by side, and hold the last
within 1e-2 of the largest value. A tile's sums depend on where the
blocks sharing it split its k, so its bits depend on the grid (the same
from run to run on one device). The other precisions take `128x64`.
`TURBO_CUDA_POOL=columns` gives the pooling of a thread per column, for
measuring against the default. `TURBO_CUDA_SK_STEPS`, read the same way, is the fewest k steps
a GEMM's block takes before the GEMM runs on fewer blocks (a count from
1 to 64; 4 when unset), for measuring how finely the work is shared, or
`tiles`: whole tiles to a block, so no tile is split between blocks and
no block waits on another's partial product (the blocks then share the
tiles, not the k steps, evenly). Unset, F16 on the tensor cores takes
whole tiles for the QKV and first feed-forward GEMMs in the bins of
more than 1024 tokens (on the whole-k F16 sums a split tile's partial
products cost more than whole tiles' idle SMs: 9% of a mixed-length run
on an RTX 4080 SUPER), for the attention output GEMM in the bins of
more than 4096 tokens, and there for the second feed-forward GEMM too
when its k is 3072 or more (at 16384 tokens of k = 4096 the split costs
16% of a run), and stream-K elsewhere. Like the tile, it moves where the sums
split, so the vectors agree within the bound, not bit for bit.

A GEMM's block that finishes a tile waits for the blocks that computed
its other k steps. Should one never arrive (the device running a later
block before an earlier one could leave it waiting), the wait gives up
after about a second, and the run fails with `TURBO_E_RUNTIME` instead
of hanging; a session whose GEMM kernels fit fewer blocks to an SM than
they were built for logs a warning when it is made.

### Kernel choices

A session's kernels are chosen per bin of packed tokens (up to 256,
1024, 4096, 16384, and past 16384), and `turbo_session_get_info`
reports them in `choices` as one line, the bins the session has first:

```
le256:qkv=8w/sk4,out=8w/sk4,ffn1=8w/sk4,ffn2=8w/sk4,attn=mma128,ln=separate;le1k:...;pool=groups;forced=
```

Each GEMM (`qkv`, `out`, `ffn1`, `ffn2`) names its tile as
`TURBO_CUDA_TILE` spells it (`acc16-8w` and `acc16-sw8w` being the
F16 accumulators' eight-warp and swizzled eight-warp tiles), then its
stream-K (`sk<steps>` or `tiles`), then `/tf32` when it computes in TF32;
`attn` is `fma-tiled`, `fma-tiled32`, `fma-split`, `mma64`, `mma128`,
`mma128-exact`, `mma128-fa32` or `mma128-acc32`; `ln` is
`separate` or `fused`; `pool` is `groups` or `columns`. The names are of
the kernels that run: a tile the session's operands or device do not
take is reported as the one that runs in its place. `forced=` lists the
knobs (`tile`, `sk`, `tf32`, `attn`, `ln`, `pool`) the environment
fixed; `tuned` says `default`, `forced` when every knob was or a tuned
session's every GEMM tile was, and `measured` or `cache` for a tuned
session (below).

`TURBO_CUDA_CHOICES`, read when a session is made after the switches
above, forces the items it names, over them: the line a session
reported gives a session of the same kernels, so the same bits. It may
name fewer items (`all:qkv=sw8w/tiles` forces the first GEMM of every
bin, a GEMM's stream-K may be left out) and leaves the rest as they
were. A bin the session does not have is left out, with a DEBUG line,
so one line forces sessions of any size. An unknown item or value is
`TURBO_E_INVALID_ARGUMENT` naming it.

A kernel is allowed a precision by the numeric class it computes in:
F32 FMAs at EXACT and MODEL; at FASTEST F16 operands with F32 sums and,
by the decision of 2026-09-26 that made `ctk` the default, F16 sums
within a chunk (the `acc16-` tiles, the `f16k` and `ctk` tiles, whose
chunk is a block's whole k, and the `mma128` attention's scores and
output), and F32 FMAs for a model past F16's range.
TF32 is in no precision's set: by the decision of 2026-10-25 it
stays out of MODEL. On an RTX 4080 SUPER it ran MODEL's GEMMs 9 to 17%
faster on all-MiniLM-L6-v2 and bge-small, -base and -large, and kept
MODEL's cosine bound, but it broke MODEL's largest absolute difference
of 1e-4 on all-MiniLM-L6-v2 (1.437e-4) and bge-large (1.296e-4), and
passed on bge-small (9.32e-5, 1.07x of margin) and bge-base (7.89e-5,
1.27x). A kernel of it
forced through `TURBO_CUDA_CHOICES` is `TURBO_E_UNSUPPORTED_OPTION`
naming field 3 and the kernel, unless its experiment's switch is set for
the session (`TURBO_CUDA_TF32=1` at MODEL), which widens that session's
set. A session computes in its precision's classes, and in another only
where a kernel it chose computes in it: a switch the line overrides
widens nothing.

### Autotuning

A session made with `turbo_session_desc.tuning` ON or RETUNE (or
`TURBO_AUTOTUNE=on` or `retune`, when the desc leaves it to the
environment) times its GEMMs' kernel variants when it is made and runs
the fastest; docs/autotune.md has the switches, the cache and what
holds across backends. It is off by default.

What is timed: each token bin's four GEMMs, each over the tiles its
precision's classes allow: at FASTEST on tensor cores `ctk`, `8w`,
`sw8w`, `ct`, `acc16-8w` and `acc16-sw8w`; on the FMA kernels `128x64`,
`128x128-16x8`, `128x128` and `64x64`, `kt` for F32 operands, and
`cs` for F32 operands on sm_80 and newer; with `TURBO_CUDA_TF32=1` at
MODEL, `128x64/tf32` and `128x128/tf32` too. The other tiles, and the
`f16k` tiles, are forced only. A GEMM whose tile a switch forces is not
timed. Stream-K, attention, the LayerNorm and the pooling keep their
defaults. Measured on an RTX 4080 SUPER (2026-10-25), one knob at
a time against the default at 32 x 256 dense rows (`le16k`) and 32
short rows (`le1k`) on the same four models, no attention, LayerNorm
or pooling choice beat the default by more than the noise at FASTEST.
At MODEL, `ln=fused` was 0.6 to 1.1% faster at `le16k` on hidden 384
and 21 to 23% slower at `le1k`, and `pool=columns` had no consistent
sign, so timing them would buy about 1% in one bin.

How: after the session's memory is allocated and cleared, under the
context's lock, on its stream and its own buffers. Each bin, those
nearest a mixed batch first (`le4k`, `le1k`, `le16k`, `le256`,
`gt16k`), gets rows of its upper edge's tokens (the session's size when
smaller, 32768 at most past 16384) in the lengths of a mixed batch, ids 1
and types 0; the first runs the whole encoder once, which loads the
modules and brings the clocks up. Each variant of a GEMM of the first
layer is launched once untimed, then timed five times with event pairs,
and five more while the times are more than 10% apart, up to 15. The
least time ranks, and a variant replaces the incumbent (the cached
choice, else the default) only when 5% faster, so measuring again on
the same device keeps the choice. When the first incumbent's five times
have a median more than 25% above their least, it is timed again, up to three times in all,
since a cold device's clocks may still be coming up; still apart, the
device is shared or throttling: the session keeps its incumbents, is
not cached, and the log says so. A
variant that cannot launch here is not timed, and an INFO line says so
once. The graphs are captured from the choices after the memory is
cleared again.

The budget is `tuning_budget_ms`, else `TURBO_AUTOTUNE_BUDGET_MS`, else
150 ms, or 750 ms with a disk cache (`TURBO_AUTOTUNE_CACHE`); past it,
what is left is not timed, and DEBUG lines name it. The context's lock
is held that long, so the context's other sessions wait: a server that
makes sessions while it serves makes them on a context of their own, or
with tuning off. A session whose GEMMs cuBLAS computes
(`TURBO_CUDA_CUBLAS`) is not tuned and takes no cached choice: it
reports `default`, and an INFO line says why. Nor is a session whose
every GEMM's tile is forced (`TURBO_CUDA_TILE`, or `TURBO_CUDA_CHOICES`
naming each), since the tuner times tiles (each with its other
stream-K choice, unless that knob is forced too): it reports `forced`,
and an INFO line says so.

A measured session reports `tuned` MEASURED and `tune_ms`, and logs at
INFO `cuda device 0: kernels chosen in <ms> ms for <n> token bins:
<choices> (<bin>: the GEMMs of a layer <ms> ms, the incumbents <ms> ms;
...; <n> not timed)`; each variant's least and median time is a DEBUG
line. A session of the same device, driver, build, bundle, precision
and size then takes the choice unmeasured, `tuned` CACHE, unless it
forces or widens something: only a measured session with nothing
forced and no experiment's class run is cached, and an INFO line says
why another measured session was not.

What the first tuned session costs, on an RTX 4080 with
all-MiniLM-L6-v2 at 32 rows of 256 tokens (bins up to 16384) and the
default 150 ms budget without a disk cache:

| Precision | `tune_ms` | Not timed |
|---|---|---|
| FASTEST | 14 ms | 0 |
| EXACT | 100 ms | 0 |

Measured with:

```sh
TURBO_TEST_REQUIRE_CUDA=1 TURBO_TEST_BUNDLE=<all-MiniLM-L6-v2 bundle> \
    cargo test --release -p turbo --features cuda --test cuda_tuning the_first_tuned_session_s_cost \
    -- --include-ignored --nocapture
```

The library links the toolkit's static runtime, so it needs no CUDA
library at run time: the driver alone. With `cuda-cublas` it links the
toolkit's shared `libcublas.so.<major>` as well, with the toolkit's
library directory as its run path. That run path covers this package's
own library and tests only: a binary elsewhere that links the `turbo`
rlib with that feature finds cuBLAS through `LD_LIBRARY_PATH` or a run
path of its own. Without a driver, or with no GPU, the
backend lists no device and the runtime is made as usual. With a driver
older than the runtime, it lists none and the runtime's log says why.

### Windows

nvcc drives MSVC's `cl.exe` there, so the build runs in a shell with
the Visual Studio environment set (a "Developer PowerShell for VS
2022", or `vcvars64.bat`): `cl.exe` and `lib.exe`, which archives the
objects, are found on PATH. The toolkit's installer sets `CUDA_PATH`,
which serves as the root; the libraries are read from `lib\x64`
(`cudart_static.lib`, and `cublas.lib` with `cuda-cublas`).

```
$env:TURBO_CUDA_ROOT = $env:CUDA_PATH
cargo build -p turbo --release --features cuda
```

The runtime is linked in as on Linux, so `turbo.dll` needs the driver
alone (`dumpbin /dependents` lists no CUDA DLL). With `cuda-cublas`,
cuBLAS's DLL is found through PATH. The host code's few gcc extensions
are spelled for both compilers in `core/cuda/portable.h`. CI's
`windows-cuda` lane builds this on a hosted runner without a GPU; the
GPU tests run on a Windows machine with an NVIDIA card.

## What it does

- **Devices.** One per GPU the runtime counts, in its order.
  `device_info` is read on each call: name, memory total and free now
  (`cudaMemGetInfo`), `unified_memory` for an integrated GPU, the
  runtime's version, and the driver's as its kernel module version and
  the CUDA version it supports (`580.82.07, CUDA 13.0`). `arch`, the
  label benchmark records are filed under, is the device name's model,
  derived by one rule: the name's words without the vendor's and brand's
  (NVIDIA, GeForce, Tesla, Quadro, GPU, Generation), up to a memory size
  or form factor (80GB, PCIe, SXM4, HBM3, NVL), in lower case letters and
  digits. `NVIDIA GeForce RTX 4080` is `rtx4080`, `NVIDIA A100-SXM4-80GB`
  is `a100`, `NVIDIA GeForce RTX 4070 Ti SUPER` is `rtx4070tisuper`,
  `NVIDIA RTX 6000 Ada Generation` is `rtx6000ada`.
- **Capability.** Embed is EXPERIMENTAL at every precision, honoring
  every field of `turbo_embed_options`; `layers` (field 9) reads the
  earlier layers of the BERT, RoBERTa, ModernBERT, nomic-bert and
  DeBERTa-v2 encoders on a range write, and `layer_alone` (field 10)
  one of them alone (Range pooling, below). MODEL and
  EXACT compute in F32
  with F32 FMAs. `TURBO_CUDA_TF32=1`, read when a session is made, puts
  MODEL's GEMMs on the tensor cores of sm_80 and newer instead: they
  round their F32 operands to TF32 and accumulate in F32
  (`mma.sync.m16n8k8`); EXACT stays F32 FMAs throughout. It is off by
  default until measured: on an RTX 4080 the tensor cores' TF32 peak is
  the F32 FMAs' peak. Either way the session reports F32. The CUDA
  tests hold TF32 to F32's cosine, 0.9999, but not to its largest
  absolute difference of 1e-4 (docs/conformance.md), which TF32's
  10-bit operands need not reach.
  Attention at MODEL is EXACT's FMA kernel; a TF32 attention would be a
  follow-up. FASTEST computes in F16: its GEMMs take F16 weights and activations and
  accumulate in F32 on the tensor cores, attention takes F16 queries,
  keys and values the same way, and everything else (the hidden states,
  residuals, LayerNorm, softmax, pooling) stays F32. The cell says F32
  or F16 accordingly. A model stored in F16 or BF16 computes in F32 from
  a converted copy at EXACT; its session at
  MODEL is refused (`TURBO_E_UNSUPPORTED_OPTION`, field 3), as on the
  CPU. A model with a GEMM weight past F16's range (65504) computes in
  F32 at FASTEST too, with a warning in the log, its GEMMs as MODEL's
  (TF32 with `TURBO_CUDA_TF32=1`), and `turbo_session_get_info`
  reports F32 for it.
- **Contexts.** A context is a stream and a cuBLAS handle on its device,
  with a 32 MiB cuBLAS workspace of its own, so a GEMM `TURBO_CUDA_CUBLAS`
  hands to cuBLAS never allocates.
  The stream, the handle and its workspace are used under the context's
  lock. The calling thread's current device is set for each call and put
  back after it.
- **Buffers.** `DEVICE` is `cudaMalloc` memory, `PINNED` page-locked host
  memory (`cudaMallocHost`), `HOST` pageable memory aligned to 64 bytes,
  `SHARED` managed memory (`cudaMallocManaged`). Import takes a
  `TURBO_HANDLE_CUDA_PTR` (aux the device ordinal, which must be the
  context's) as `DEVICE` or `SHARED`, and a `TURBO_HANDLE_HOST_PTR` as
  `HOST`, or as `PINNED` or `SHARED` when the memory is page-locked or
  managed; the driver is asked what the memory is. Export gives the
  CUDA pointer of `DEVICE` and `SHARED` buffers and the host pointer of
  `HOST`, `PINNED` and `SHARED` ones. Any other kind is
  `TURBO_E_UNSUPPORTED`, naming it.
- **Models.** Loading copies every tensor, in the dtype it is stored in,
  into one device allocation, each layer's Q, K and V weights back to
  back so one GEMM makes the three projections. An F16 or BF16 model's
  F32 copy is made on the device by its first session (an F16 session
  reads its biases, LayerNorms and embeddings from it too), shared by
  every later one, and freed with the model. An F32 or BF16 model's GEMM
  weights are rounded to F16 into one more allocation by its first
  FASTEST session, laid out the same way and shared the same way; an F16
  model's FASTEST sessions read its own weights. These copies are made
  by `turbo_session_create`, never by a run.
- **Sessions.** Every byte a run touches is allocated when the session is
  made, for its `max_batch` rows of `max_seq` tokens: device scratch, the
  output buffer and page-locked staging for the rows; and the run is
  captured into a CUDA graph, instantiated and uploaded to the device:
  one graph per bin of packed tokens (up to 256, 1024, 4096, 16384 and
  more; the bins past `max_batch` × `max_seq` do not exist for the
  session) whose kernel choices differ, all bins sharing one graph when
  they choose alike, as they do unless their choices were forced apart.
  The process captures one graph at a time, and a context's cuBLAS
  handle is released only between captures: `cublasDestroy`
  synchronizes the device, which would invalidate a capture running on
  another thread, on any context.
  With more than one graph, `embed_write` counts the packed tokens on
  the host and the run launches its bin's graph; with one, it counts
  nothing.
  `embed_write` hands the rows over laid out at the run's own width,
  each array's rows back to back and the arrays one after another, so
  only the entries the caller passed are sent. When every array is in
  page-locked (a `PINNED` buffer's) or managed memory with its rows back
  to back, each goes to the device in one contiguous copy from there,
  and the write waits for them, since that memory is the caller's again
  when the call returns. Otherwise the write copies them into the
  session's page-locked staging on the host, and the run's first kernel
  reads them from there over the bus: nothing is queued on the stream
  ahead of the run's graph.
  Rows in device memory are refused (`TURBO_E_INVALID_ARGUMENT`): the core
  reads and checks every row on the host before the backend sees it.
  The run computes the rows packed, as the CPU does: each row's
  positions up to its last live token, one row after another, so padding
  past that token is never computed by any GEMM, LayerNorm, GELU or
  attention. Positions are the row's own column indices; attention skips
  masked keys, and no pooling reads past the last live token, so no
  vector changes. It waits for the stream before it returns, and leaves
  the vectors in the session's `DEVICE` buffer: `turbo_result_buffer`
  hands out that memory, and `turbo_result_read` copies it back on the
  context's stream.
- **Pipeline.** A run is one CUDA graph launch and one wait at its end.
  The graph holds 4 + 5 × layers kernels (34 for MiniLM's 6 layers;
  4 + 7 × layers with the LayerNorms apart, see below),
  captured when the session is made and never again: nothing about a
  run's shape is a launch argument. (A range write that reads earlier
  layers runs a second graph of its own, captured at the first one:
  Range pooling, below.) The first kernel, `fetch_rows`,
  brings the rows from the staging when the write left them there. The
  second, `pack_rows`, reads the mask and writes the run's packing to
  device memory: each row's length (1 + its last live position) and
  first packed token, the packed token count, each token's row, a key
  bias of -1e30 for masked tokens inside a row, and the rows ordered by
  length, longest first, with the attention work items each starts. The
  two kernels' arguments, the rows' shape, the embed options and the
  entries to fetch, are set in the graph
  (`cudaGraphExecKernelNodeSetParams`) before a launch where they differ
  from the last one's; nothing is copied for them. Every later kernel
  reads the token count there and is launched for the session's
  `max_batch` × `max_seq` tokens, capped at what the device holds at
  once, its blocks looping over the work there is and leaving when there
  is none. Then the embedding lookup and its LayerNorm, a warp per
  packed token. Per layer:
  1. one GEMM of the Q, K and V projections together, `[tokens, hidden]`
     by `[3 × hidden, hidden]`, their biases added in its epilogue, each
     head's written apart (`[3][heads][tokens][head_dim]`) so attention
     reads a row's keys contiguously;
  2. attention, rows longest first: the row's keys and values for the
     head go through shared memory, the whole row at once up to a chunk
     (64 keys for the FMA kernel, 256 on the tensor cores), the softmax
     carried from one block of keys to the next by its running largest
     score (flash attention's rescaling), with no mask read but the key
     bias of a row that has masked tokens. EXACT and MODEL take 64
     queries of one head of one row to a block of 128 threads (32 in the
     `le256` bin, or where a tile has 32 live queries or fewer) and
     compute QKᵀ and then PV as register tiles, each thread 8 (or 4)
     queries by 4 keys and then the same queries by head_dim / 16 values,
     Q and K coalesced through 4 × 4 register transposes and XOR-swizzled
     in shared memory, every sum in the order of the head's values or the
     keys' positions.
     FASTEST with heads of 32 or 64 computes QKᵀ and PV with `mma.sync`
     on the tensor cores, 128 queries to a block (or 64 with `mma64`),
     softmax in F32. For a BERT or RoBERTa of limited lookahead
     (`architecture.lookahead`), a query reads every key before it and at
     most that many after it, in every layer: each attention kernel's
     walk over the keys stops at its last query's band, and a key past a
     query's own band is masked as a masked key is, which is how a
     ModernBERT's sliding window runs, with the reach before the query
     and after it apart (`AttnArgs.back`, `window`). A model with no
     band launches the kernels with the window off, as before. Heads
     wider than 64 have no attention kernel here, with a band or
     without, and such a model is refused at load;
  3. the attention output GEMM, with its bias, the residual and
     LayerNorm in its epilogue: each tile's finishing block adds the
     bias and the residual into the hidden states and counts the tile
     done for its block of rows; the block that finishes the last of a
     block of rows' tiles then normalizes those rows, a warp per row
     holding it in registers, two rows at a time (writing an F16 copy
     too for an F16 session). The sums are those of the separate
     LayerNorm kernel in the same order, so the bits are the same (at
     FASTEST, those of the F32 residual stream, below);
  4. the feed-forward input GEMM, its bias and GELU in its epilogue:
     `erff` at an F32 output; where it writes F16 (FASTEST) GELU's tanh
     form on the hardware tanh, or `erff` or erfc from a fit with
     `TURBO_CUDA_GELU=erf` or `poly` (below);
  5. the feed-forward output GEMM, with its bias, the residual and
     LayerNorm, as in 3.

  That fused epilogue runs only with `TURBO_CUDA_LAYER_NORM=fused` and
  hidden widths up to 512. By default, the attention output and
  feed-forward output GEMMs take the product alone and then a kernel of
  their own for the bias, residual and LayerNorm, a warp per token.
  The fused one is slower because of its end: one block normalizes all
  of a block of rows (128) with its four or eight warps, two rows at a
  time, each pair waiting on its reads from L2 and on its reductions,
  while the separate kernel spreads the rows over every SM. That tail
  sits on each launch's critical path and costs more than the launch it
  saves: on an RTX 4080's mixed run, 0.88 ms at FASTEST against 0.73,
  1.98 at EXACT (four warps to a block) against 1.69.

  Last, one kernel pools each row, a block of 384 threads per row: a
  thread per four columns, and for the mean up to eight groups of such
  threads, each adding a contiguous run of the row's live tokens in
  position order with eight 16-byte loads in flight, the groups' sums
  then added in group order. It cuts to `output_dim` and normalizes,
  writing the vector once. `TURBO_CUDA_POOL=columns`, and hidden
  widths past 1536, take instead the kernel of a thread per column,
  adding every token in turn.
  The GEMMs are the backend's own, their bias, GELU and head-major
  layout applied in the epilogue. At FASTEST they take F16 operands with
  `mma.sync.m16n8k16` and F32 accumulators, 32 values of k to a step
  through a `cp.async` pipeline, eight warps to a block: 128 × 128 tiles
  of warps of 32 × 64 at two stages for the QKV and first feed-forward
  GEMMs, the widest, and 128 × 64 tiles of warps of 32 × 32 at three
  for the other two, two blocks to an SM either way. The outputs are staged
  through shared memory to be stored 16 bytes at a time. At MODEL with
  `TURBO_CUDA_TF32=1`, on sm_80 and newer, the same kernel takes F32
  operands, 16 values of k to
  a step (the same 64 bytes of each row), rounds each fragment it reads
  from shared memory to TF32 (`cvt.rna.tf32.f32`) and multiplies with
  `mma.sync.m16n8k8`, F32 accumulators, 128 × 64 tiles over eight warps
  of 32 × 32 and three stages, two blocks to an SM, for every GEMM
  (`TURBO_CUDA_TILE=128x128` for the other; its F32 output tile fits
  one block to an SM). Otherwise, at MODEL and EXACT, they take F32
  operands with F32 FMAs (no TF32), each thread 8 × 8 outputs of a
  128 × 64 tile, 16 values of k to a step, both operands transposed into
  shared memory through registers (`kt`; see `TURBO_CUDA_TILE` for the
  other tiles). Devices before sm_80 take the
  FMA kernels at every precision.
  The token count changes with every batch, so no
  fixed tiling fills the device; a GEMM whose choice splits tiles is
  scheduled stream-K instead. It launches as many blocks as the device
  holds at once and gives each an equal, contiguous share of the work,
  counted as tiles × steps of k. A GEMM whose choice is whole tiles
  (`tiles`, the default for the QKV and first feed-forward GEMMs from
  the `le4k` bin up, and from `le16k` for the attention output GEMM and
  for the second feed-forward GEMM at a k of 3072 or more; the tuner
  times each tile with the other stream-K choice as well)
  launches a block for each tile of the session's
  largest M, so the device's scheduler hands the tiles out as blocks
  finish; a block past the run's tiles exits at once. (A persistent
  grid of equal shares cost 10-20% of the mainloop at 768-wide shapes
  on an RTX 4080 SUPER.) A tile whose steps fall to two or more blocks is finished
  by the block holding its last step, which adds the others' partial
  products from a workspace, in a fixed order, and runs the epilogue.
  Each block works through its share from the end, so the partial
  products it owes come first, and a block only waits on blocks started
  before it. Every kernel of the graph asks for the same split of the
  SMs' memory, the most shared memory, so the device need not change it
  between kernels.
- **Session limits.** Beyond the model's own, a `max_batch` over 65535
  is refused (`TURBO_E_UNSUPPORTED_OPTION`, field 1). A row may be as long
  as the model's positions: attention streams longer rows' keys through
  shared memory a chunk at a time. A model is refused when it is loaded
  (`TURBO_E_UNSUPPORTED`) for a head wider than 64 values, a hidden width
  over 2048, or a hidden or intermediate width not a multiple of 8.
- **Numerics.** An F32 session is F32 throughout: every GEMM output is
  a sum, in a fixed order, of chains of F32 FMAs over consecutive steps
  of k. An F16 session rounds its GEMMs' and attention's inputs to F16
  and accumulates in F32. Its GELU at an F32 output takes `erff`. At an
  F16 output it takes GELU's tanh form, 0.5 x (1 + tanh(sqrt(2 / pi) (x +
  0.044715 x^3))), on the hardware tanh (`tanh.approx.f32`, within 2^-11
  of tanh): within 4.7e-4 of GELU, which moves the F16 rounding on about
  a tenth of the values by one ulp, at a sixth of `erff`'s cost in the
  GEMM's epilogue (on an RTX 4080 SUPER at 32 x 256 full rows, `erff`
  was 13 µs of the feed-forward input GEMM's 86 µs launch). The embedding
  vectors stay within FASTEST's bound of the reference by three orders
  of magnitude (`min_cosine` in the records). `TURBO_CUDA_GELU=erf`, read
  when a session is made, gives an F16 output's GELU `erff`, the earlier
  bits; `TURBO_CUDA_GELU=poly` erf from a fit (`tanh` names the default):
  0.5 x (2 - erfc(z)) for x >= 0 and 0.5 x erfc(z) below, z = |x| /
  sqrt 2, so the negative side has no cancellation, with erfc(z) =
  t P(t) exp(-z^2), t = 1 / (1 + p z), the form of Abramowitz and Stegun
  7.1.26 with a sixth term, fit to erfc's relative error (6.5e-7 for z
  up to 4). It is within 2.4e-7 of GELU for |x| <= 8, and rounded to F16
  it is GELU rounded to F16 for every F16 value there but ten that lie
  within 2e-3 of an ulp of a tie (tests/cuda_gelu.rs, on the host). An
  exponential, a reciprocal and multiply-adds, without `erff`'s branch;
  on an RTX 4080 SUPER at 32 x 256 full rows it takes the same time as
  `erff` on the default tiles and 5% less on `sw8w`'s GELU launch, whose
  `erff` instance spills registers. At FASTEST the hidden states between
  one LayerNorm and the next are kept in F16 alone, the copy the GEMMs
  read: each LayerNorm adds the GEMM's F32 product and its bias to the F16
  residual in F32, normalizes, and writes F16; the pooling reads the F16
  copy too, so the F32 hidden states are never written. `TURBO_CUDA_RESIDUAL=f32`,
  read when a session is made, keeps the F32 residual stream as well, the
  earlier bits, for measuring against the default (`f16` names the
  default); the LayerNorm epilogues (`TURBO_CUDA_LAYER_NORM=fused`, `swrow`,
  `f16krow`) read the F32 stream and keep it. On the tensor cores the
  attention output and feed-forward output GEMMs write their product
  with its bias in F16 (1.5 KB a token in place of 3), which their
  LayerNorm kernel reads in place of the F32 product and the bias;
  `TURBO_CUDA_PRODUCT=f32`, read the same way, keeps the F32 product and
  the kernel's bias, the earlier bits (`f16` names the default). A GEMM
  cuBLAS runs (`TURBO_CUDA_CUBLAS`) keeps the F32 product. The arithmetic follows the
  CPU encoder where order matters: LayerNorm takes the mean, then the
  variance about it
  (in F32 here, F64 on the CPU), softmax subtracts the largest live
  score (a running one, rescaling what was summed before it, where the
  CPU takes the row's largest first), mean pooling sums in position
  order, the L2 norm is summed in F32 and floored at 1e-12. No reduction
  uses atomics. Where the GEMMs split k among blocks depends on the
  packed token count and the number of blocks the device holds, so the
  same rows in the same batch on the same device give the same bits,
  and results agree across batches and devices within the precision's
  bound. (The packing counts rows into length bins with integer atomics;
  that changes which block computes a row, never what it computes.)
  Against the fp32 reference, F32 must reach cosine 0.9999 and a largest
  absolute difference of 1e-4, F16 cosine 0.999 (docs/conformance.md).
- **Range pooling.** `turbo_embed_write_ranges` sends the rows as
  `embed_write` does, and its ranges, three `uint32` each as
  `turbo_token_range` lays them out, right after the rows' arrays: into
  the page-locked staging, where `fetch_rows` brings them to the device
  in the same copy as the rows, or, when the rows went to the device
  straight from the caller's page-locked memory, from the staging in one
  more copy, since the caller's ranges are ordinary memory. The device's
  rows region and the staging have room for the session's `max_ranges`
  of them, made with the session. The count travels in the run's
  arguments to `pack_rows`, which writes it beside the packing, so the
  graph captured when the session was made serves a range run too. The
  run encodes every row once, and the pooling kernel then writes one
  vector per range, in range order, in place of one per row: the mean of
  the final hidden states over the range's tokens whose mask is 1, cut
  to `output_dim`, then normalized when `normalize` says so. A range
  stops at its row's last live token, since the columns after it are
  padding that is never computed. The range is pooled by the row's own
  kernel (the groups of tokens, or a thread per column), its groups
  split over the range's tokens as a row's are over the row's, so a
  range over a whole row gives that row's vector bit for bit, and the
  same range over the same rows gives the same bits whatever else the
  batch holds. The session's output buffer holds
  max(`max_batch`, `max_ranges`) vectors of `hidden` F32, made with the
  session, so a range run allocates nothing either. A range write with
  `layers` T above 1 (`turbo_embed_write_layer_ranges`) pools each range
  from each of the last T layers in the one pass, into the same buffer as
  `[T, ranges, output_dim]`. Its run is a second graph for each choice of
  kernels, captured at the session's first such write and kept with it:
  the first graph's kernels, with the pooling kernel after every layer
  too. Each pooling is told how many layers follow its own, and finds in
  the run's arguments whether the run reads its layer and which block is
  its: a layer before the last T returns at once. The earlier layers are
  pooled from the states the final pooling reads of the last (the F16
  residual stream where FASTEST keeps that alone), each vector cut and
  normalized as the last block's. A ModernBERT's final_norm goes over
  each earlier layer read first, into the buffer of the GEMM product the
  residual has just taken (`norm_into`, which also returns at once for a
  layer not read), so every block is on the final states' scale. The
  final layer's block is the last, from the kernel and the states of the
  plain range write, so it is that write's vectors bit for bit, and each
  block is within docs/conformance.md's bounds of the CPU's
  (`core/tests/ranges/layers.rs`). A run with `layers` 0 or 1 launches
  the first graph, which is as it was: no kernel is added to it. With
  `layer_alone` (field 10, whose bit the cell sets) the write asks for
  the first of the T layers alone, and the run is the model cut after
  that layer: graphs of the first L - T + 1 layers and the final
  pooling, captured at the first write that asks for that depth and
  kept until a write asks for another, which replaces them. Nothing
  after that layer is launched, a ModernBERT's last add takes its
  final norm there as it does at the model's end, and the vectors are
  block 0 of the T-layer write bit for bit on the sealed test bundles
  (`core/tests/ranges/alone.rs`). The
  device is a GPU, so `cpu_threads` (field 6 of `turbo_session_desc`) is 0 alone: any
  other value is `TURBO_E_UNSUPPORTED_OPTION` naming field 6.
- **The span head.** The table sets `token_head`, so an extractive QA
  model is loaded with its span head (`turbo_backend_model.head`: the
  `[2, hidden]` weight and the bias, F32, copied to the device with the
  weights), and a range write to it asks for the head (`rows.head`). The
  run pools each range's full vector, unnormalized, as above, and
  `span_head` then computes each range's start and end logits, a warp
  per logit, the products and sums in F64 as the CPU path's head does,
  into a `[max_ranges, 2]` buffer made with the session, which the run
  hands out in place of the vectors. A window's read is then 8 bytes a
  token, where the hidden states were 3 KB a token at RoBERTa-base's 768.
  The kernel is in every graph of a model with a head and returns at once
  in a run that does not ask for it.
- **What a result reports.** Stages: tokenize on the host for text,
  upload, lookup, encode and pool on the device, normalize fused into the
  pooling kernel when it runs, and no download: the vectors stay where
  they are. `h2d_bytes` is the rows sent by the write, 4 bytes per token
  for each of ids, mask and (when given) types, and 12 bytes per range
  for a range write. `d2h_bytes` is 0 after the
  run and grows by each read. `host_allocs` and `device_allocs` are what
  the backend allocated on the running thread during the run, counted
  where it allocates; a run allocates nothing, cold or warm. The first
  run of a shape may still load kernels the driver has not loaded yet
  (CUDA loads modules lazily); `core/tests/cuda_runs.rs` holds warm runs to an
  unchanged free-memory figure too.

### DeBERTa-v2

A `FAMILY_DEBERTA_V2` model runs in F32 at MODEL and EXACT, and in F16 at
FASTEST. MODEL requires weights stored in F32; EXACT accepts F32, F16, and BF16
weights and computes in F32. MODEL returns `TURBO_E_UNSUPPORTED_OPTION` on
field 3 when `TURBO_CUDA_TF32=1` selects TF32 on a device with compute
capability 8.0 or newer. At FASTEST the QKV, attention-output, FFN-input, and
FFN-output GEMMs run in F16 on tensor cores with F32 accumulation, exact `erff`
GELU in F32, F32 residual stream and LayerNorms, F32 relative-position
LayerNorm and projections, and F32 disentangled attention (`compute_dtype`
`TURBO_DTYPE_F16`); if any finite linear weight overflows F16 (`> 65504`), the
backend logs a warning and computes the session in F32 (`TURBO_DTYPE_F32`).
Head
widths go up to 128. The model loads as a BERT does, its layers after the
six `TURBO_DEBERTA_*` tensors. The first session makes the relative
table LayerNormed and each layer's fused Q, K and V projection of it, once
for the model. A session holds the bucket of every distance a row of its
`max_seq` tokens spans. `cuda/deberta.cu` has the lookup (the word row
LayerNormed, zero at a masked position) and attention: a visible query's
score of a visible key is
`(q_i . k_j + q_i . pos_key[b] + k_j . pos_query[b]) / sqrt(3 head_dim)`,
`b` the bucket of `i - j`, over visible keys alone, and a masked query
attends evenly to its row's every position. For head widths 32, 64 and
128 the attention is tiled, a thread per query, with keys, values and
the relative rows a block of them reaches in shared memory, but only where
every query tile and key block of the session's rows reaches no more
relative rows than the kernel stages (past the log buckets' midpoint a
distance may skip a row); otherwise it is the general kernel, a block per
query and head. The GEMMs, LayerNorms and pooling are the BERT encoder's,
in the session's graph.

`core/tests/cuda_deberta.rs` holds the device to the CPU on the same
bundle at MODEL, within 1e-4 of every value, on the kernel a session
picks and on the general kernel forced (`use_general_attention`, with
`internals`), over the shapes and cases of `core/tests/levelzero_deberta.rs`.
`core/tests/cuda_deberta_fastest.rs` holds FASTEST to the CPU across head
widths 32, 64, and 128, tiled and general attention, F32/F16/BF16 stored
weights, token ranges, and F16 linear-weight overflow fallback.

On the RTX 4080 SUPER (2026-10-26, `TURBO_SPEED_RUNS=7`, the
GLiNER-small-sized model at MODEL, the CPU, an AMD Ryzen 9 9950X3D on all
its threads under other load, interleaved with the device on the tiled
and the general attention; milliseconds a pass, min / median / max):

| Batch x tokens | CPU | cuda, tiled | cuda, general |
| --- | ---: | ---: | ---: |
| 32 x 128 | 674.9 / 712.9 / 755.5 | 17.4 / 17.5 / 18.2 | 29.9 / 31.0 / 31.7 |
| 8 x 512 | 537.2 / 566.1 / 667.4 | 27.5 / 28.2 / 28.5 | 79.3 / 81.3 / 83.3 |

The SM clock's median was 2610 MHz, the GPU at most 54 C, while another
process held the device too. With the tiled attention a pass is 1.8 times
as fast as with the general at 32 x 128, and 2.9 times at 8 x 512.

### ModernBERT and nomic-bert

A `FAMILY_MODERNBERT` or `FAMILY_NOMIC_BERT` model (docs/bundle.md)
runs at MODEL in F32 FMAs and at FASTEST in F16 operands with F32 sums
on the tensor cores, with the CPU encoder (`core/src/cpu/encoder/rotary/`)
as the reference. Its weights must be F32. `core/cuda/rotary.h` has the plan;
`core/cuda/rotary.cpp` the load, `core/cuda/rotary.cuh` the device parts.

At load the family's tensors go into BERT's slots, so the copies, the
layout and the F16 weights are the BERT model's: Q, K and V from the
fused `Wqkv` with each head's Q and K rows taken pair-adjacent, `(i,
i + d/2)` for `i` under `d/2`; a gated MLP's gate row `j` and up row `j`
side by side, one `[2 intermediate, hidden]` weight; a zero vector for
every absent bias; ModernBERT's final norm in the unused position table's
slot. The core's cos/sin table (`rope_table`) is copied to the device as
it is: the backend computes no trigonometry.

The QKV GEMM's epilogue (`EPI_QKV_ROPE`) adds the zero bias, rotates each
Q and K pair by the table's cos and sin at the token's position (its
column in its row) and the layer's base, global or local, and stores
head-major as BERT's. The first feed-forward GEMM, twice the intermediate
width, writes `act(gate) * up` to a buffer one intermediate wide
(`EPI_GATED_*`): GELU by `erff` at F32 and at F16 the session's GELU
(`TURBO_CUDA_GELU`, the tanh form by default; `erf` and `poly` take
`erff`), SiLU by `expf` or `__expf`. At an F16 output `gated_of` clamps
the product to `[-65504, 65504]` before rounding to F16 so an activation
product past F16's finite range saturates rather than rounding to
infinity (`NaN` stays `NaN`), as Metal and Level Zero do, and the second
feed-forward GEMM sums in F32 (`f32_sums_of` in `canonical_tile`) and
writes the F32 product (`EPI_PLAIN`), since summing `intermediate` terms
of up to `65504` overflows F16 sums and an F16 product.
The epilogues are in the FMA
kernels, the transposed FMA kernel and the tensor-core kernel; a session
that names a swizzled or CUTLASS tile (`TURBO_CUDA_TILE`, or the tuner's
candidates) runs these two GEMMs on the tensor-core kernel's default or
the transposed FMA kernel in its place. `TURBO_CUDA_CUBLAS` is refused,
and the LayerNorms are kernels of their own (`TURBO_CUDA_LAYER_NORM`
is ignored).

Attention takes a window per layer: a ModernBERT layer `l` with
`l % global_every` not 0 reads, for query `i`, the keys `j` with
`|i - j| <= attention_window / 2`. Every attention kernel reads only the
chunks of keys that some query of its block can see, and masks the band's
edges as it masks a masked key; the FMA tiled attention (`fma-tiled`
and `fma-tiled32`) takes a chunk wholly inside the row and the block's band,
with no masked key, without per-key bounds or mask tests, and the
attention of 128 queries on the tensor cores also skips, per warp, a
chunk outside the warp's band and takes a chunk wholly inside it as an
unmasked one. A query that sees no live key (a pad at the start of a
left-padded row, in a local layer) reads nothing: its context is 0, as on
the CPU.

ModernBERT is pre-norm: the residual stays in F32 in `x`; after each
residual add a kernel writes the sum to `x` and its LayerNorm to the rows
the next GEMM reads (`xn` in F32, `x16` in F16); layer 0's attention reads
the embeddings; the last add takes the final norm in place. nomic-bert is
post-norm in BERT's order, with the token-type row at the lookup and
BERT's F16 residual stream at FASTEST.

`core/tests/cuda_rotary.rs` holds the device to the CPU at MODEL within
1e-4 on the tiny sealed bundles (ModernBERT's window 8 over rows of up to
64 tokens, with left padding and holes) on each GEMM kernel and both FMA
attentions, at FASTEST and TF32 to the cosine floor of 0.999, a
generated ModernBERT of head width 64 and window 128 over rows of up to
256 tokens on each tensor-core attention and at 4097 tokens on
`fma-tiled` and `mma128-acc32`, and the 32/64-wide `overflow_modernbert`
and `overflow_nomic` bundles (whose layer 0 gated middle product passes
`65504` while every weight stays in `[-30, 30]`) finite and near the CPU
by cosine at FASTEST across every kernel choice and row shape.

## The LSTM for the taggers

`turbo::device::lstm::Lstm` (core/src/device/) is the batched LSTM of
`turbo::cpu::lstm` on a GPU, for the analysis crates' sequence taggers. It is a Rust surface, not a part of the backend table: the taggers
never load a model through `turbo_model_load`. core/cuda/lstm.cu holds its
kernels. The weights and a gathered run's table are copied to the device
once; a run copies its rows (or its table row ids) in, makes every row's
input projections in one product, then runs one kernel per step over the
sequences still running and every direction at once, and copies the
states out. A non-finite gate or state is refused at the end of the run,
as INVALID_ARGUMENT, as the CPU form refuses it. `core/tests/device_lstm.rs`
holds it to the CPU form at 1e-5; with `TURBO_TEST_DEVICE=cuda` it runs
on the GPU and fails when the LSTM cannot be made there.

At FASTEST (`Lstm::new_at` with `Precision::Fastest`) the input and
recurrent weights are rounded to F16 on the device once, when the LSTM is
made, and the F32 copies freed; the products read them as F16 and sum in
F32, and the gates, cells and states stay F32. No bits are claimed: the
same test holds FASTEST within the F16 tier's 1e-2 of the CPU form at
MODEL (9.2e-4 on an RTX 4080 SUPER). A weight past F16's range (65504 in
magnitude) would round to infinity, so a model with one is refused at
FASTEST with INVALID_ARGUMENT when the LSTM is made, checked on the host. The CPU form has no F16 weights, so FASTEST on the
CPU is refused with UNSUPPORTED.

On an RTX 4080 SUPER (`docs/receipts/bilstm-cuda-860/`) the BiLSTM-CRF
tagger at MODEL runs 2.8 times as many words a second as one CPU thread at
256 sentences a call and 2.0 times at 32, and is slower than it at one
sentence. Sixteen threads of that machine's CPU are faster at 1 and 32
sentences and level at 256. FASTEST is no faster than MODEL there. On UD
English EWT r2.18's test split both tiers and the CPU get 94.90% of the
words right.

## The MLM head for SPLADE

`turbo::device::mlm::MlmHead` (`core/src/device/mlm.rs`) runs SPLADE's
masked language model head and `relu` peak pooling (`turbo::mlm::MlmHead`)
on an NVIDIA GPU, backing `SparseAnnotator` in `analysis/embed`
and `ANALYZE_OUTPUT_SPARSE_TERMS` and `AnalyzeQuery.splade_targets` in
`server`. `core/cuda/mlm.cu` holds its kernels. Transform and vocabulary
decoder weights stay in device memory; a run checks active hidden states
for finiteness, computes `dense` + GELU (`erff`) + LayerNorm (mean and
variance summed in F64), streams the vocabulary decoder in bounded token
chunks, reduces each document span's peak `relu(logit)` on the device, and
downloads `[num_spans, vocab]` peaks over PCIe. Non-finite hidden states
and non-finite logits return `INVALID_ARGUMENT`, matching the CPU head.
`core/tests/device_mlm.rs` holds MODEL within `1e-5` and FASTEST within
`1e-2` of the CPU head. At FASTEST, transform and decoder weights are
narrowed to F16 on construction (refusing weights past `65504` in magnitude
with `INVALID_ARGUMENT` on the host) while biases, LayerNorm parameters
and sums stay F32.

## Testing on a GPU machine

With `TURBO_CUDA_ROOT` set as above, from the workspace root.
Every test in `core/tests/cuda_*.rs` that needs a device fails when the
backend lists none: a build with the cuda backend that finds no GPU has
run nothing on one. `TURBO_TEST_REQUIRE_CUDA=0` lets such a test pass
with a line saying it was skipped, for a host that has no GPU.
Some tests run only under `TURBO_TEST_DEVICE=cuda` and say they were
skipped without it, so a green run with neither variable set is not a
full device run. `TURBO_TEST_REQUIRE_CUDA=1` fails those tests when
`TURBO_TEST_DEVICE` is not set; set both on a GPU machine.

Set `BUNDLE` to the absolute path of a sealed embedding bundle such as
MiniLM or ModernBERT. Set `DEBERTA` to the absolute path of the
`encoder-bundle` directory in a GLiNER package such as
`urchade/gliner_small-v2.1`. The DeBERTa comparison runs batches of up to
eight rows of 512 tokens. MiniLM's 256-token limit is too short.

```sh
export TURBO_TEST_REQUIRE_CUDA=1
export TURBO_TEST_DEVICE=cuda

# Everything, with the CUDA-only tests in core/tests/cuda_*.rs. The checks
# against cuBLAS (the GEMMs against its products, the F16 sums, the GEMMs
# handed to it) run with cuda-cublas, and say they were skipped without:
TURBO_TEST_DEVICE=cuda cargo test -p turbo --features cuda,cuda-cublas

# The CUDA-only tests, with what they print (the device, the largest
# difference from the f64 encoder and the CPU), in release too for the
# largest shape:
cargo test --release -p turbo --features cuda --test 'cuda_*' -- --nocapture

# Conformance on the small sealed bundle (docs/conformance.md):
cargo test --release -p turbo --features cuda --test conformance -- --nocapture
# ... at FASTEST (F16, held to the F16 bound) and EXACT:
TURBO_TEST_PRECISION=fastest \
    cargo test --release -p turbo --features cuda --test conformance -- --nocapture
TURBO_TEST_PRECISION=exact \
    cargo test --release -p turbo --features cuda --test conformance -- --nocapture

# On a real bundle, made with turbo-bundle (bundle/README.md): conformance,
# and one run at the bundle's max_batch x max_seq against the CPU.
TURBO_TEST_BUNDLE="$BUNDLE" \
    cargo test --release -p turbo --features cuda --test conformance -- --include-ignored --nocapture
TURBO_TEST_BUNDLE="$BUNDLE" \
    cargo test --release -p turbo --features cuda --test 'cuda_*' -- --include-ignored --nocapture \
    --skip real_bundle_f16_vs_f32_parity_memory_and_speed

# Run the DeBERTa comparison once with the matching encoder.
TURBO_TEST_BUNDLE="$DEBERTA" \
    cargo test --release -p turbo --features cuda --test cuda_deberta_fastest -- \
    --ignored --nocapture --exact real_bundle_f16_vs_f32_parity_memory_and_speed

# Conformance again with its sessions tuned (tests/common's session_desc
# asks for tuning ON), at each precision as above:
TURBO_TEST_TUNING=1 \
    cargo test --release -p turbo --features cuda --test conformance -- --nocapture
```

`TURBO_TEST_DEVICE=cuda` picks the first device the cuda backend lists,
and the conformance test fails when it lists none. The tests in
`core/tests/cuda_devices.rs` that need no device (the table, the arch labels)
run everywhere the feature builds.

## The trainer's kernels

The encoder trainer (`trainer/`) has CUDA kernels of
its own in `trainer/cuda/train.cu`, with the C API in `train.h`: the
forward and backward ops of the CPU encoder (`trainer/src/encoder`) one
for one, launched by `trainer/src/encoder/cuda` in the CPU's order. They
share nothing with the inference backend above but the toolkit:
training keeps every activation for backward, accumulates gradients
over sequences and needs transposed products, none of which the graph
captured for inference does. `trainer/build.rs` builds them for the
`cuda` feature as `core/build.rs` builds the backend (`TURBO_CUDA_ROOT`,
`TURBO_CUDA_ARCH`, the static cudart), and for the `cuda-shim` feature
as plain C++ on the host through `trainer/cuda/shim.h`, where a launch
is loops over its threads: the kernels are written for that (no shared
memory, barriers or atomics; each output owned by one thread, summed in
a fixed order), so CI runs them against the CPU encoder on every
change, and a device gives the same bytes every run.

On a GPU machine:

```
export TURBO_TEST_REQUIRE_CUDA=1
cargo test --release -p turbo-trainer --features cuda --test encoder_cuda -- --nocapture
# The ModernBERT-base shape, one sequence of 128 tokens, timed against
# the CPU on one thread:
cargo test --release -p turbo-trainer --features cuda --test encoder_cuda -- --ignored --nocapture
```

The first leg's GEMM is register-tiled over global memory; a tiled one
comes once the path is proven on the device.

## Recording a benchmark

Embed stays EXPERIMENTAL here until a benchmark record backs the cell:
one made by `turbo-bench` on the GPU, with TensorRT and
text-embeddings-inference measured on the same token rows
(docs/benchmarks.md, which has the command).
