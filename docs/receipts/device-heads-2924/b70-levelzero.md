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
