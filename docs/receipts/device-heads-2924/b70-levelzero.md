# GLiNER, GLiNER2 and GLiREL device heads on Intel Arc Pro B70 (#2924)

Device: Intel Arc Pro B70 Graphics (`levelzero:0`, PCI `0x8086:0xe223`, `libze1 1.35.0`, `libze-intel-gpu1 26.40.40196.8-0`, `libdnnl3.6 3.12.1+ds-3`), Linux x86_64, release builds (`--release --locked`) with `TURBO_TEST_DEVICE=levelzero` and `TURBO_TEST_REQUIRE_LEVELZERO=1`.

## Implementation Summary

- **`core/levelzero/heads.cl`**: OpenCL C 3.0 head kernels compiled to SPIR-V (`OUT_DIR/levelzero_heads.spv`) by `core/build.rs`, keeping `encoder.cl` separate so encoder-only sessions avoid head compile time. All reductions use pure local memory with no fixed subgroup-width assumption; LayerNorm uses FP64 when `cl_khr_fp64` is available.
  - Shared: `head_zero_u32`, `head_check_finite`, `head_gemm_nt_f32` (`[16, 16, 1]`, 64x64 tile), `head_score_factored_pairs` (`[16, 16, 1]`, 32x32 tile), `head_bilstm_step` (`[16, 8, 1]`).
  - GLiNER: `head_build_token_features`, `head_reduce_token_spans`, `head_compact_candidates`.
  - GLiNER2: `head_argmax_counts`, `head_gru_fields`, `head_instance_mha`, `head_residual_layernorm`, `head_concat_two_rows`, `head_build_gliner2_span_pairs`.
  - GLiREL: `head_mean_label_pairs`, `head_gather_entity_words`, `head_add_two_bias_relu`.
- **`core/src/levelzero/heads/{mod,gliner,gliner2,glirel}.rs`**: Shared `HeadCtx` per device ordinal, grow-only device/pinned buffers, non-finite flag checks (`INVALID_ARGUMENT`), and device-side threshold compaction for GLiNER.
- **`core/src/device/{gliner,gliner2,glirel}.rs` and `analysis/embed/src/encoder/mod.rs`**: Dispatches `Device::LevelZero(ordinal)` through an `Inner { Cuda, LevelZero }` enum and reports `heads=levelzero:N` from `device_heads_target()`.
- **Bugs fixed during B70 verification**:
  - `head_gru_fields` used `for (int j = wy; j < D; j += 8)` with `barrier(CLK_LOCAL_MEM_FENCE)` inside the loop, causing divergent barriers when `D` is not a multiple of 8 (such as `D = 36` in `device_gliner2`, `6.69e-3` error). Changed to `for (int j0 = 0; j0 < D; j0 += 8)` with `if (j < D)` guards around memory/math ops.
  - `GlirelHead::run_pass(..., None, ...)` returned without synchronizing the queue, allowing `run_pairs` to overwrite `w.stage_up` on the CPU while the H2D DMA for `rows` was still in flight (reproduced `8/10` on concurrent `device_sessions`). Added `ctx.c.sync(&mut q)` in the `None` branch; verified `20/20` consecutive passes.

## Parity Verification

| Suite | Feature set | Precision | Runs | Result / Max diff |
| --- | --- | --- | ---: | --- |
| `turbo` `device_gliner` | `levelzero-onednn` | F32 | 2/2 | PASS (`<= 1e-4`, all 3 modes + compaction + refusals) |
| `turbo` `device_gliner2` | `levelzero-onednn` | F32 | 2/2 | PASS (`<= 1e-4`, multi-task GRU + MHA + LN) |
| `turbo` `device_glirel` | `levelzero-onednn` | F32 | 2/2 | PASS (`<= 1e-4`, split vs `run_full`) |
| `turbo-gliner` `device` + `device_sessions` | `levelzero-onednn` | F32 | 4/4 | PASS (rows `7.15e-7`, logit `1.49e-8`, 8-win `9.31e-9`) |
| `turbo-relation` `device` + `device_mixed` + `device_sessions` | `levelzero-onednn` | F32 | 20/20 stress | PASS (`gliner2` `3.37e-6`, `glirel` `3.58e-7`, `20/20` concurrent) |
| `turbo-schema-extract` `device` | `levelzero-onednn` | F32 | 1/1 | PASS |
| `turbo-gliner` `real_device` (`urchade/gliner_small-v2.1`) | `levelzero` | `model` & `exact` | 5/5 + 3/3 | PASS (`short_docs` 8/1 **`0e0`**, `backend_table` **`9.537e-5`**, `min_cosine 1.000000000`, `windows` 8/1 **`4.005e-5`**, same 91 and 270 entities) |
| `turbo-relation` `device_real` (`fastino/gliner2-base-v1`) | `levelzero-onednn` | `model` (50) & `exact` (20) | 2/2 | PASS (rows `2.10e-5`, `min_cosine 1.000000000`, scaled logit `1.98e-5`, `900/900` best spans, `450/450` relations) |
| `turbo-relation` `device_real` (`jackboyla/glirel-large-v0`) | `levelzero-onednn` | `model` (50) & `exact` (20) | 2/2 | PASS (rows `2.38e-5`, `min_cosine 1.000000000`, scaled logit `1.47e-5`, raw `4.10e-5`, `2600/2600` pair labels) |

Note on `levelzero-onednn` with `urchade/gliner_small-v2.1` F32: the encoder-side oneDNN F32 path (`levelzero-onednn`) showed `1.819e-2` batch-8 vs batch-1 on `short_documents` and `1.106e-4` on `backend_table` vs CPU, whereas pure OpenCL (`levelzero`, same `#2924` head kernels) produced `0e0` and `9.537e-5`. That difference is outside the head kernels and left for a separate oneDNN investigation.

## Timing on Arc Pro B70 (`f32 (model)`, `p50` ms)

### 1. GLiNER (`urchade/gliner_small-v2.1`, `real_checkpoint_timing`)

Baseline (`cpu` heads, `levelzero-onednn`, 30 reps) vs Level Zero heads (`levelzero-onednn` and `levelzero`, 50 reps):

| Shape (tokens) | Before `score_packed` (CPU heads) | Before `enc` | After `levelzero-onednn` total | After `enc` | Total speedup | Head speedup | After `levelzero` total | After `enc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64w, 4l` (75) | 10.40 | 1.45 | **3.39** | 1.40 | **3.07x** | **4.50x** | 3.92 | 1.87 |
| `64w, 32l` (131) | 12.23 | 2.75 | **4.66** | 2.69 | **2.62x** | **4.81x** | 5.10 | 3.03 |
| `128w, 4l` (139) | 20.19 | 3.13 | **5.19** | 2.78 | **3.89x** | **7.08x** | 5.49 | 3.05 |
| `128w, 32l` (195) | 21.87 | 4.04 | **6.30** | 3.75 | **3.47x** | **6.99x** | 6.58 | 4.01 |
| `384w, 4l` (395) | 66.35 | 12.58 | **16.35** | 10.17 | **4.06x** | **8.70x** | 16.76 | 10.54 |
| `384w, 32l` (451) | 67.78 | 12.53 | **18.28** | 11.31 | **3.71x** | **7.93x** | 30.72 | 22.01 |

Short-document throughput (`real_checkpoint_short_documents_timing`, 64 documents):
- `levelzero-onednn`: **459.4 docs/s** (1 row/run, p50 `139.13 ms`), **621.6 docs/s** (8 rows/run, p50 `102.86 ms`).
- `levelzero`: **342.2 docs/s** (1 row/run, p50 `186.74 ms`), **580.1 docs/s** (8 rows/run, p50 `110.25 ms`).

### 2. GLiNER2 and GLiREL (`device_real`, `levelzero-onednn`, `50` reps `model`, `20` reps `exact`)

| Checkpoint | Precision | CPU encoder p50 (ms) | Level Zero p50 (ms) | Speedup vs CPU |
| --- | --- | ---: | ---: | ---: |
| `fastino/gliner2-base-v1` | `model` | 21.119 | **5.844** | **3.61x** |
| `fastino/gliner2-base-v1` | `exact` | 20.634 | **5.694** | **3.62x** |
| `jackboyla/glirel-large-v0` | `model` | 33.686 | **5.356** | **6.29x** |
| `jackboyla/glirel-large-v0` | `exact` | 33.648 | **5.345** | **6.30x** |

### 3. Stage timings on the B70

These measurements compare the Level Zero encoder with host heads at
`4d34a2d58487031a333f4ede833c1eb06411fd2d` and with device heads at
`814c39988594b635fc092dcf8165dea6756597e1`. Each entry is a median in milliseconds
over 50 calls after one warm-up. The host also ran builds, so timings across
runs include load variation. Compare full calls within a table. Separate
stage medians need not sum to the median of the total.

Both builds used the sealed checkpoints above, F32 model precision and
the same command with the package paths set.

```sh
TURBO_TEST_REQUIRE_LEVELZERO=1 TURBO_TEST_DEVICE=levelzero TURBO_TEST_PRECISION=model \
  GLINER_REPS=50 DEVICE_REPS=50 cargo test --locked --release \
  -p turbo-gliner -p turbo-relation --features turbo/levelzero-onednn \
  --test stage_profile -- --ignored --test-threads=1 --nocapture
```

The encoder column includes the transfer of selected rows to the host.
For GLiNER, the device head includes copies of the logits. The total covers
a packed window through decoding. For each relation model, the profiler
times the host stages separately on both builds. The stage columns below
use the host-head build. The last two columns measure the public
`model.extract` call on each build, including prompt creation and decoding.
They do not isolate individual device kernels.

#### GLiNER

| Input / words / labels / IDs | Encoder (host heads) | Projection | BiLSTM | Boundary MLP | Span representation | Span score | Decode | Encoder (device heads) | Device head | Decode (device heads) | Total (host heads) | Total (device heads) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| packed / 64 / 4 / 75 | 1.949 | 0.421 | 1.034 | 2.062 | 5.325 | 0.100 | 0.008 | 1.855 | 1.548 | 0.003 | 10.972 | 3.406 |
| packed / 64 / 32 / 131 | 3.094 | 0.849 | 1.032 | 2.062 | 5.272 | 0.195 | 0.025 | 3.011 | 1.588 | 0.020 | 12.601 | 4.628 |
| packed / 128 / 4 / 139 | 3.245 | 0.630 | 2.043 | 4.071 | 10.337 | 0.207 | 0.013 | 3.022 | 1.967 | 0.007 | 20.646 | 4.999 |
| packed / 128 / 32 / 195 | 4.141 | 1.065 | 2.037 | 4.104 | 9.572 | 0.418 | 0.052 | 3.974 | 2.044 | 0.042 | 21.444 | 6.079 |
| packed / 384 / 4 / 395 | 9.635 | 2.056 | 6.860 | 14.666 | 53.433 | 0.841 | 0.040 | 8.856 | 4.101 | 0.024 | 88.816 | 12.976 |
| packed / 384 / 32 / 451 | 21.580 | 2.634 | 6.869 | 15.624 | 66.072 | 1.981 | 0.361 | 20.362 | 4.446 | 0.154 | 117.210 | 24.971 |

#### GLiNER2

| Input / words / labels / IDs | Encoder (host heads) | Span representation | Count GRU and queries | Span score | Decode | Encoder (device heads) | Total (host heads) | Total (device heads) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| case 0 / 13 / 3 / 50 | 3.714 | 4.368 | 4.329 | 1.625 | 0.007 | 3.496 | 16.299 | 6.585 |
| case 1 / 13 / 2 / 41 | 3.596 | 4.512 | 3.064 | 1.241 | 0.006 | 3.414 | 12.999 | 6.442 |
| case 2 / 11 / 2 / 37 | 3.525 | 3.978 | 4.426 | 1.126 | 0.008 | 3.383 | 13.264 | 8.059 |
| synthetic / 65 / 4 / 120 | 4.927 | 15.111 | 7.166 | 3.869 | 0.042 | 4.266 | 32.720 | 7.458 |
| synthetic / 129 / 8 / 240 | 9.658 | 17.557 | 4.758 | 5.416 | 0.083 | 9.233 | 36.707 | 12.998 |
| synthetic / 257 / 16 / 479 | 42.142 | 27.831 | 7.873 | 15.397 | 0.338 | 42.156 | 94.686 | 45.855 |

#### GLiREL

| Input / words / labels / IDs | Encoder (host heads) | Label projection | BiLSTM | Entity representation | Pair score | Encoder (device heads) | Total (host heads) | Total (device heads) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| case 0 / 30 / 5 / 51 | 9.407 | 0.669 | 2.697 | 1.331 | 1.197 | 9.372 | 13.527 | 11.942 |
| case 1 / 13 / 3 / 24 | 8.859 | 0.529 | 1.245 | 1.315 | 0.885 | 8.833 | 12.054 | 11.248 |
| case 2 / 13 / 4 / 26 | 8.855 | 0.548 | 1.277 | 1.306 | 1.031 | 8.767 | 12.230 | 11.201 |
| synthetic / 65 / 4 / 79 | 9.908 | 0.841 | 5.687 | 1.388 | 1.061 | 9.919 | 15.192 | 12.719 |
| synthetic / 129 / 8 / 155 | 17.176 | 1.279 | 11.006 | 2.483 | 2.200 | 17.111 | 27.054 | 20.515 |
| synthetic / 257 / 16 / 306 | 33.477 | 2.333 | 21.548 | 4.300 | 5.605 | 33.490 | 52.875 | 38.296 |
