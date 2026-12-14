# GLiNER, GLiNER2 and GLiREL device heads on CUDA (#2924)

Base commit for unmodified host-head baselines: `aa7bd3ee404af37aa8f652c18051418d8736e339`.
Device: NVIDIA GeForce RTX 4080 SUPER (`cuda:0`, 80 SMs, 64 MB L2, driver `620.73.04`, SM clock `2610` to `2760 MHz` under load), host AMD Ryzen 9 9950X3D (16 cores, 32 threads), Linux x86_64, release builds (`--release --locked`) with `TURBO_TEST_DEVICE=cuda` and `TURBO_TEST_REQUIRE_CUDA=1`. A resident background server process held ~6.89 GiB VRAM and 10% to 31% GPU utilization during both baseline and post-change runs.

## Architectural Summary

Stage-by-stage profiling on the RTX 4080 SUPER showed that once the DeBERTa-v3 encoder ran on CUDA, host-side head execution accounted for **90% to 95%** of GLiNER latency (64 to 384 words), **85% to 88%** of GLiNER2 latency (64 to 256 words), and **68% to 73%** of GLiREL latency (64 to 256 words):

1. **Factored bilinear-MLP fusion (`core/cuda/span_heads.cuh`, `core/cuda/span_scorer.cuh`)**:
   All three models score pairs `(a, b)` via `dot(W_last * ReLU(W_first * [left_a; right_b] + b_first) + b_last, query_q)`. Splitting `W_first` into `[W_left, W_right]` at load time projects `left_f` and `right_f` once per word or entity (`O(N)`) instead of once per span (`O(N * max_width)`), and transposing `W_last` folds it into `query_q` (`O(Q)`). One shared-memory tiled CUDA kernel (`score_factored_pairs_kernel`) fuses `ReLU(left_f[a] + right_f[b] + b_first) . folded_query[q] + folded_bias[q]` directly into `[pairs, queries]` (or `[queries, spans]`) logits without materializing `[spans, 4H]` intermediate buffers.
2. **Multi-SM `float4` BiLSTM (`bilstm_step_fast`) & GPU BiLSTM wiring for GLiREL**:
   - On CUDA, `bilstm_step_fast` partitions hidden units across `ceil(H / 8) * 2` thread blocks (`64` blocks at `H = 256`, `96` blocks at `H = 384` across all 80 SMs), broadcasting the previous step's state through shared memory and reading `u_hh` from the 64 MB L2 cache via 128-bit `float4` loads.
   - In `turbo-relation`, GLiREL's host-only `Direction` loop is replaced by `turbo::device::lstm::Lstm`, so GLiREL's BiLSTM also executes on GPU for `LevelZero` and `Metal` sessions while retaining zero-allocation `Scratch` reuse on `Device::Cpu`.
3. **Device-resident head pipelines (`turbo::device::{gliner, gliner2, glirel}`)**:
   - `GlinerHead` (`core/cuda/gliner.cu`): uploads projection, optional prompt MLP, BiLSTM, boundary MLPs (`Marker` MLP, `Marker` Linear, and `Token`-level modes) once at model load. `Model::predict` and `GlinerAnnotator::annotate_batch` use `GlinerHead::score_threshold` to compact only threshold-passing `(span_idx, label, logit, score)` candidates on device, avoiding multi-megabyte `[spans, labels]` D2H transfers and host `Candidate` allocations.
   - `Gliner2Head` (`core/cuda/gliner2.cu`, `core/cuda/gliner2_kernels.cuh`): batches `count_pred`, pre-projected `count_lstm_v2` GRU steps, the two-layer 4-head post-norm query transformer (using F64 mean/variance in LayerNorm to match `Norm::apply`), the three-layer `out_projector`, boundary MLPs, and factored span scoring across all relation labels (`Gliner2Relations`) or schema span tasks (`Gliner2Extractor`) in one call.
   - `GlirelHead` (`core/cuda/glirel.cu`): runs projection, BiLSTM, label marker mean + prompt MLP, entity `SpanMarkerV1` gather/MLP, and factored `[pairs, labels]` scoring. `GlirelRelations::extract` and `RelationScorer::score` execute `GlirelHead::run_full` to keep intermediate word BiLSTM and label representations on the GPU with zero host round-trips.
4. **Lock-free-during-compute workspace pooling & placement reporting**:
   - Each loaded model pools up to `32` reusable device `Work` handles (`MAX_SESSIONS_PER_MODEL = 32`), each owning a private `cudaStreamNonBlocking` stream and grow-only device buffers. Mutex locks are held only for `Vec::pop` and `Vec::push`, never across kernel launches or stream synchronization.
   - `ExecutionParts` in `turbo-kserve` reports `encoder=cuda:N recurrent=cuda:N heads=cuda:N` for GLiNER and GLiNER2 packages on CUDA (`heads=cpu:0` on Level Zero, Metal, Hailo, and CPU).

## F32 Numerical Parity (`<= 1e-4`)

Reproduction commands (with `<gliner_pkg>`, `<gliner2_pkg>`, `<gliner2_bundle>`, `<gliner2_ckpt>`, `<glirel_pkg>`, `<glirel_spm>` pointing to local converted artifacts):

```sh
GLINER_PACKAGE=<gliner_pkg> TURBO_TEST_DEVICE=cuda TURBO_TEST_REQUIRE_CUDA=1 \
  TURBO_TEST_PRECISION=model cargo test --release --locked -p turbo-gliner \
  --features turbo/cuda --test real_device the_real -- --ignored --nocapture

GLINER2_BUNDLE=<gliner2_bundle> GLINER2_PACKAGE=<gliner2_pkg> GLINER2_CHECKPOINT=<gliner2_ckpt> \
  GLIREL_PACKAGE=<glirel_pkg> GLIREL_SPM=<glirel_spm> DEVICE_REPS=20 \
  TURBO_TEST_DEVICE=cuda TURBO_TEST_REQUIRE_CUDA=1 TURBO_TEST_PRECISION=model \
  cargo test --release --locked -p turbo-relation -p turbo-schema-extract \
  --features turbo/cuda --test device_real -- --ignored --nocapture
```

Every run passed at both `model` and `exact` precision:

| Suite | Checkpoint | Runs | Max logit diff vs CPU | Decoded output parity |
| --- | --- | ---: | ---: | --- |
| `turbo-gliner` `real_device` | `urchade/gliner_small-v2.1` | 5 `model` + 5 `exact` | `9.54e-5` (`5.72e-5` 8/run vs 1/run; `5.36e-6` short docs) | Identical entities (`270/270` windows, `91/91` short docs) |
| `turbo-relation` `device_real` (GLiNER2) | `fastino/gliner2-base-v1` | 20 `model` + 20 `exact` | `9.37e-6` scaled | `360/360` best spans held, `180/180` extracted relations identical |
| `turbo-relation` `device_real` (GLiREL) | `jackboyla/glirel-large-v0` | 20 `model` + 20 `exact` | `6.62e-6` scaled | `1040/1040` pair labels held, extracted relations identical |
| `turbo-schema-extract` `device_real` | `fastino/gliner2-base-v1` | 20 `model` + 20 `exact` | `1.01e-5` scaled | `660/660` decisions held, `480/480` values decoded identical |

## Before vs After Stage Profiles on RTX 4080 SUPER (`p50` ms, `50` reps)

### 1. GLiNER (`urchade/gliner_small-v2.1`, `stage_profile`, `GLINER_REPS=50`)

| Shape (tokens) | Before `encoder_d2h` | Before `proj` | Before `bilstm` (CUDA) | Before `boundary` | Before `span_rep` | Before `span_score` | Before `total` | After `encoder_d2h` | After `device_heads` | After `decode` | After `total` | Whole-call speedup | Head speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64w, 4l` (75) | 1.915 | 0.903 | 1.386 | 3.749 | 13.797 | 0.088 | 21.849 | 1.515 | 1.099 | 0.003 | **2.617** | **8.35x** | **18.1x** |
| `64w, 32l` (131) | 2.667 | 2.337 | 1.441 | 3.553 | 14.236 | 0.254 | 25.004 | 2.105 | 1.182 | 0.020 | **3.309** | **7.56x** | **18.5x** |
| `128w, 4l` (139) | 2.600 | 1.135 | 2.416 | 7.129 | 26.826 | 0.168 | 41.298 | 2.170 | 1.329 | 0.007 | **3.508** | **11.77x** | **28.3x** |
| `128w, 32l` (195) | 3.164 | 2.111 | 2.523 | 6.609 | 26.906 | 0.506 | 41.363 | 2.554 | 1.454 | 0.042 | **4.054** | **10.20x** | **26.6x** |
| `384w, 4l` (395) | 5.203 | 1.964 | 6.809 | 19.669 | 69.299 | 0.440 | 105.784 | 4.239 | 2.340 | 0.019 | **6.750** | **15.67x** | **41.9x** |
| `384w, 32l` (451) | 5.166 | 2.680 | 6.583 | 15.473 | 65.467 | 2.012 | 97.238 | 4.627 | 2.711 | 0.137 | **7.597** | **12.80x** | **34.0x** |

### 2. GLiNER `real_checkpoint_timing` (`50` reps, min / p50 / mean / p99 ms) & Short-Document Throughput

| Shape (tokens) | Before `cuda score_packed` | After `cuda score_packed` | After `cuda encoder` | `score_packed` p50 speedup |
| --- | ---: | ---: | ---: | ---: |
| `64w, 4l` (75) | `14.30 / 22.56 / 25.29 / 54.85` | `2.89 / 2.96 / 3.01 / 3.76` | `1.60 / 1.62 / 1.66 / 1.86` | **7.62x** |
| `64w, 32l` (131) | `16.53 / 26.20 / 28.15 / 75.88` | `3.63 / 3.82 / 3.82 / 4.76` | `2.22 / 2.33 / 2.37 / 2.68` | **6.86x** |
| `128w, 4l` (139) | `25.81 / 40.59 / 40.17 / 71.96` | `3.83 / 3.89 / 4.00 / 4.33` | `2.29 / 2.37 / 2.43 / 2.87` | **10.43x** |
| `128w, 32l` (195) | `28.39 / 43.78 / 43.87 / 75.45` | `4.39 / 4.63 / 4.68 / 6.39` | `2.70 / 2.78 / 2.83 / 3.20` | **9.46x** |
| `384w, 4l` (395) | `67.70 / 84.63 / 87.49 / 127.72` | `7.08 / 7.32 / 7.41 / 8.62` | `4.45 / 4.53 / 4.62 / 5.39` | **11.56x** |
| `384w, 32l` (451) | `65.71 / 81.05 / 82.61 / 110.73` | `8.10 / 8.41 / 8.49 / 9.41` | `4.77 / 4.97 / 5.00 / 5.74` | **9.64x** |

Short-document batch throughput (`real_checkpoint_short_documents_timing`, 64 documents, `GLINER_REPS=20`, exercising device threshold compaction in `GlinerAnnotator::annotate_batch`):
- `1 row/run`: **152.0 docs/s** (`p50 421.27 ms`) -> **519.9 docs/s** (`p50 123.15 ms`, **3.42x**)
- `8 rows/run`: **176.3 docs/s** (`p50 333.74 ms`) -> **955.8 docs/s** (`p50 66.89 ms`, **5.42x**)

### 3. GLiNER2 (`fastino/gliner2-base-v1`, `stage_profile`, `DEVICE_REPS=50`, p50 ms)

| Shape (tokens) | `encoder_d2h` | Host `span_rep` | Host `count_gru_queries` | Host `span_score` | Host `staged_total` | After `model.extract` (CUDA heads) | Whole-call speedup | Head speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_case_0` (`13w, 3l`, 50) | 3.471 | 2.426 | 2.204 | 0.807 | 9.168 | **5.711** | **1.61x** | **2.54x** |
| `synth_64w_4l` (`65w, 4l`, 120) | 4.734 | 9.681 | 3.339 | 2.158 | 20.363 | **6.947** | **2.93x** | **7.06x** |
| `synth_128w_8l` (`129w, 8l`, 240) | 6.902 | 17.251 | 6.010 | 5.330 | 35.579 | **9.598** | **3.71x** | **10.64x** |
| `synth_256w_16l` (`257w, 16l`, 479) | 10.125 | 35.407 | 16.095 | 24.305 | 87.836 | **13.886** | **6.33x** | **20.66x** |

On `device_real` (3 short parity texts, `DEVICE_REPS=20`), `Gliner2Relations::pass` dropped from `p50 8.443 ms` to **`p50 4.868 ms`** (`model`) / **`4.733 ms`** (`exact`).

### 4. GLiREL (`jackboyla/glirel-large-v0`, `stage_profile`, `DEVICE_REPS=50`, p50 ms)

| Shape (tokens) | `encoder_d2h` | Host `proj+labels` | Host `bilstm` | Host `entity_rep` | Host `pair_score` | Host `staged_total` | After `model.extract` (CUDA heads) | Whole-call speedup | Head speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_case_0` (`30w, 5e, 20p, 5l`, 51) | 6.626 | 0.929 | 2.929 | 2.045 | 1.554 | 14.343 | **8.563** | **1.67x** | **3.98x** |
| `synth_64w_8e_4l` (`65w, 56p`, 79) | 7.443 | 1.149 | 6.286 | 2.439 | 1.469 | 19.132 | **9.771** | **1.96x** | **5.02x** |
| `synth_128w_16e_8l` (`129w, 240p`, 155) | 12.349 | 1.668 | 11.848 | 4.048 | 2.977 | 33.279 | **13.751** | **2.42x** | **14.93x** |
| `synth_256w_32e_16l` (`257w, 992p`, 306) | 16.809 | 3.587 | 25.975 | 6.608 | 6.844 | 61.519 | **20.121** | **3.06x** | **13.50x** |

On `device_real` (3 short parity texts, `DEVICE_REPS=20`), `GlirelRelations::pass` dropped from `p50 8.464 ms` to **`p50 6.151 ms`** (`model`) / **`6.041 ms`** (`exact`).

## Remaining Scope for #2924

- Intel Arc Pro B70 (`levelzero`) head kernels and stage-by-stage timing receipt remain to be implemented and measured on an Arc Pro B70 host (GLiREL's BiLSTM is already wired onto `turbo::device::lstm::Lstm` for `LevelZero` and `Metal`).
