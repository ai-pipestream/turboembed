# DeBERTa-v2 F16 (`PRECISION_FASTEST`) on CUDA and Level Zero (#2921)

Device measured: NVIDIA GeForce RTX 4080 SUPER (`sm_89`, driver 620.73.04,
16,376 MiB VRAM, `TURBO_CUDA_ROOT=/usr`), host AMD Ryzen 9 9950X3D (16 cores,
32 threads). During the release measurements the GPU SM clock ran at 2,610 MHz
(memory clock 11,251 MHz, P2, 36.2 C before to 42.8 C after). Live Intel Arc
Pro B70 (`levelzero`) measurements are recorded in [`b70-levelzero.md`](b70-levelzero.md);
Jetson Orin Nano (`sm_87`) measurements remain for its hardware runner.

## Computation contract at `TURBO_PRECISION_FASTEST`

- **CUDA (`core/cuda/`)**: QKV, attention-output, FFN-input, and FFN-output
  projections run F16 tensor-core GEMMs (`ct`, `8w`, or `sw8w`) from F16 linear
  weights and F16 input activations with **F32 accumulation**, exact `erff`
  GELU in F32, F32 residual stream and F32 LayerNorms, F32 relative-position
  LayerNorm and fused Q/K/V relative projections, and F32 disentangled
  attention (`c2c`, `c2p`, `p2c`, softmax, and value aggregation). If any
  finite linear weight overflows F16 (`> 65504`), the backend logs a warning
  and runs the session in F32 (`compute_dtype = TURBO_DTYPE_F32`); otherwise
  it reports `TURBO_DTYPE_F16`.
- **Level Zero (`core/src/levelzero/encoder/`, `core/levelzero/encoder.cl`)**:
  the kernels and host path exist: when `hidden` and `intermediate` are
  multiples of 32 and no finite linear weight overflows F16, QKV,
  attention-output, FFN-input, and FFN-output run F16 XMX / oneDNN linear
  layers with F32 accumulation, F32 LayerNorms, F32 relative-position
  projections, and F32 disentangled attention (`deberta_attention_half`,
  `deberta_attention_{32,64,128}_half`), reporting `TURBO_DTYPE_F16` (falling
  back to F32 otherwise). The kserve server refuses `PRECISION_FASTEST` on
  Level Zero until the live Arc B70 and Jetson receipts below are recorded;
  the path stays in the core for that run.
- **Server (`server/src/state/gliner.rs`)**: Sealed GLiNER and GLiNER2 packages
  carrying `encoder-bundle/` and `encoder-seal.json` serve at
  `PRECISION_FASTEST` on `cuda`, reporting `PRECISION_FASTEST`
  and `DTYPE_F16` in `Capabilities` and `ModelMetadata`. Backends that compute
  DeBERTa-v2 only in F32 (`cpu`, `metal`), in I8 (`hailo`), or without a
  device receipt (`levelzero`), and legacy packages without `encoder-bundle/`,
  refuse `PRECISION_FASTEST` with `TURBO_E_UNSUPPORTED_OPTION`.

## Converted checkpoint digests

Converted and verified with `turbo-bundle` (`gliner-convert`,
`gliner2-convert`, `glirel-convert`):

| Checkpoint | Source revision | Layers, hidden, intermediate | Package manifest SHA-256 | `encoder-bundle/manifest.json` SHA-256 |
| --- | --- | --- | --- | --- |
| `urchade/gliner_small-v2.1` | `4e091416cf7c3481db542c2a3d26156916f3a47f` | 6, 768, 3072 | `fda86c26561d20252d48a4e412e40b9ddef507ddaa78a51dc698d37ddbde92e0` | `dccbf450e697ee4c40c5667197588c4e63271c5534238f9cf373880af50d0bef` |
| `fastino/gliner2-base-v1` | `f9634218e53580c56edf0de97ca1a7d3f1c2354e` | 12, 768, 3072 | `1acd280ce52dabc8f0297a3f93f3d26ba0cff5a86238043a836cf63d2cfcf94d` | `03dad19c3578229cdf43bcf89f8f3c57129c696b66939d93ebbd5db5a998c7de` |
| `jackboyla/glirel-large-v0` | `40a523e12a8432d6da364cf2a195a28755ff04d3` | 24, 1024, 4096 | `70107e6a4c5579f5379f496d6405ab3a1c1469cbe18377ddeb9d1d886c5698fc` | `ee46883b4047b0bde705b37de0ed46a666247362f7e6e91e9856e63352ee49af` |

## Real-checkpoint F16 (`PRECISION_FASTEST`) vs F32 parity on RTX 4080 SUPER

Measured against the F32 CPU package encoder (`real_device` in `turbo-gliner`
and `device_real` in `turbo-relation`) and against CUDA `PRECISION_MODEL` F32
(`real_bundle_f16_vs_f32_parity_memory_and_speed` in
`core/tests/cuda_deberta_fastest.rs`):

| Checkpoint | Encoder row `max_abs_diff` | Encoder row `min_cosine` | Head logit diff (raw / scaled) | Head sigmoid prob `max_abs_diff` | Decoded entity / relation agreement vs F32 |
| --- | ---: | ---: | ---: | ---: | --- |
| `urchade/gliner_small-v2.1` | `1.801e-2` (fixture) / `2.073e-2` (256-tok) | `0.999999167` / `0.999998391` | `2.430e-2` raw | `3.983e-3` | 91/91 exact on 19 short docs; 244/244 batch-8 vs batch-1; exact on real sentences; 1 overlapping NMS tie on 48x-repeated synthetic cycle (`(185, 194, 14)` CPU logit `3.80568` vs `(185, 186, 14)` CPU logit `3.80504`, delta `0.00064`) |
| `fastino/gliner2-base-v1` | `5.201e-3` (fixture) / `3.526e-3` (256-tok) | `0.999999302` / `0.999999881` | `5.531e-1` raw / `4.123e-3` scaled | `7.914e-4` | 180/180 relations exact across 20 runs of all 3 fixture cases; 340 best spans held |
| `jackboyla/glirel-large-v0` | `7.018e-3` (fixture) / `4.500e-3` (256-tok) | `0.999999633` / `0.999999881` | `4.116e-3` raw / `2.555e-3` scaled | `5.133e-4` | 100% extracted relations exact across 20 runs of all fixture cases; 1,040 pair labels held |

Note on `GELU_ERF`: using exact `erff` GELU in the DeBERTa-v2 F16 FFN1 epilogue
instead of `tanh.approx.f32` reduced `fastino/gliner2-base-v1` scaled logit
difference from `4.965e-2` to `4.123e-3` (12.0x) and `jackboyla/glirel-large-v0`
scaled logit difference from `1.571e-2` to `2.555e-3` (6.1x) with no latency
increase.

## Encoder latency: CUDA F32 (`MODEL`) vs CUDA F16 (`FASTEST`) on RTX 4080 SUPER

30 interleaved timed runs after 1 warmup run (`TURBO_SPEED_RUNS=30`,
`real_bundle_f16_vs_f32_parity_memory_and_speed`), milliseconds per pass
(`min / p50 / mean / p99`):

| Checkpoint | Shape (`batch x seq`) | CUDA `MODEL` (F32) ms | CUDA `FASTEST` (F16) ms | p50 speedup |
| --- | --- | ---: | ---: | ---: |
| `urchade/gliner_small-v2.1` (6L, 768/3072) | `1 x 128` | 1.430 / 1.438 / 1.455 / 1.690 | 1.230 / 1.236 / 1.303 / 1.802 | **1.16x** |
| `urchade/gliner_small-v2.1` (6L, 768/3072) | `1 x 384` | 2.556 / 2.673 / 2.681 / 3.109 | 1.993 / 1.999 / 2.030 / 2.400 | **1.34x** |
| `urchade/gliner_small-v2.1` (6L, 768/3072) | `1 x 512` | 4.628 / 4.643 / 4.707 / 5.157 | 3.850 / 3.861 / 3.942 / 4.183 | **1.20x** |
| `urchade/gliner_small-v2.1` (6L, 768/3072) | `8 x 128` | 4.308 / 4.344 / 4.424 / 4.870 | 2.608 / 2.628 / 2.715 / 2.931 | **1.65x** |
| `urchade/gliner_small-v2.1` (6L, 768/3072) | `8 x 512` | 26.311 / 26.601 / 26.693 / 27.326 | 19.278 / 19.487 / 19.600 / 21.215 | **1.37x** |
| `fastino/gliner2-base-v1` (12L, 768/3072) | `1 x 128` | 2.688 / 2.740 / 2.807 / 3.169 | 2.302 / 2.339 / 2.412 / 2.696 | **1.17x** |
| `fastino/gliner2-base-v1` (12L, 768/3072) | `1 x 384` | 5.093 / 5.299 / 5.320 / 5.895 | 3.978 / 4.026 / 4.109 / 4.858 | **1.32x** |
| `fastino/gliner2-base-v1` (12L, 768/3072) | `1 x 512` | 9.264 / 9.449 / 9.514 / 10.250 | 7.697 / 7.890 / 7.901 / 8.422 | **1.20x** |
| `fastino/gliner2-base-v1` (12L, 768/3072) | `8 x 128` | 8.587 / 8.818 / 8.907 / 9.843 | 5.174 / 5.201 / 5.287 / 5.800 | **1.70x** |
| `fastino/gliner2-base-v1` (12L, 768/3072) | `8 x 512` | 52.947 / 53.486 / 53.609 / 55.643 | 38.489 / 39.126 / 39.088 / 39.763 | **1.37x** |
| `jackboyla/glirel-large-v0` (24L, 1024/4096) | `1 x 128` | 6.210 / 6.330 / 6.435 / 7.218 | 5.280 / 5.379 / 5.448 / 5.880 | **1.18x** |
| `jackboyla/glirel-large-v0` (24L, 1024/4096) | `1 x 384` | 17.642 / 17.920 / 17.950 / 19.363 | 13.569 / 13.764 / 13.894 / 14.372 | **1.30x** |
| `jackboyla/glirel-large-v0` (24L, 1024/4096) | `1 x 512` | 22.532 / 22.934 / 22.992 / 23.892 | 16.715 / 16.841 / 16.996 / 17.867 | **1.36x** |
| `jackboyla/glirel-large-v0` (24L, 1024/4096) | `8 x 128` | 27.060 / 28.024 / 28.064 / 29.299 | 14.825 / 15.616 / 15.614 / 16.501 | **1.79x** |
| `jackboyla/glirel-large-v0` (24L, 1024/4096) | `8 x 512` | 159.849 / 161.656 / 161.605 / 163.743 | 106.821 / 107.774 / 107.932 / 109.426 | **1.50x** |

End-to-end single-text relation passes (`device_real`, 20 interleaved reps,
p50):

- `fastino/gliner2-base-v1`: CUDA `MODEL` (F32) `9.066 ms` -> CUDA `FASTEST`
  (F16) `6.881 ms` (**1.32x** faster end-to-end including host relation heads).
- `jackboyla/glirel-large-v0`: CUDA `MODEL` (F32) `7.465 ms` -> CUDA `FASTEST`
  (F16) `6.737 ms` (**1.11x** faster end-to-end including host BiLSTM and pair
  heads).

## GPU weight memory footprint

Linear GEMM weight traffic per pass drops by **50%** (`2 bytes/elem` vs
`4 bytes/elem`) at `PRECISION_FASTEST`:

| Checkpoint | Linear GEMM weights (F32 -> F16) | F32-stored bundle VRAM (`stored` + `relative`) | Additional `narrowed` F16 GEMM weights + `1x512` session | F16-stored bundle VRAM (`stored` F16, zero `narrowed`) |
| --- | ---: | ---: | ---: | ---: |
| `urchade/gliner_small-v2.1` | `162.00 MiB` -> `81.00 MiB` (-50%) | `540.00 MiB` + `56.00 MiB` (incl. `1x512` F32 sess) | `+102.00 MiB` (`81.00 MiB` weights + F16 sess) | `270.00 MiB` `stored` (-50% stored VRAM) |
| `fastino/gliner2-base-v1` | `324.00 MiB` -> `162.00 MiB` (-50%) | `713.12 MiB` + `82.38 MiB` (incl. `1x512` F32 sess) | `+186.00 MiB` (`162.00 MiB` weights + F16 sess) | `356.56 MiB` `stored` (-50% stored VRAM) |
| `jackboyla/glirel-large-v0` | `1,152.00 MiB` -> `576.00 MiB` (-50%) | `1,674.69 MiB` + `178.00 MiB` (incl. `1x512` F32 sess) | `+606.00 MiB` (`576.00 MiB` weights + F16 sess) | `837.34 MiB` `stored` (-50% stored VRAM) |

## Reproduction commands

```sh
TURBO_CUDA_ROOT=/usr TURBO_TEST_DEVICE=cuda TURBO_TEST_REQUIRE_CUDA=1 \
  TURBO_TEST_BUNDLE=<package-dir>/encoder-bundle TURBO_SPEED_RUNS=30 \
  cargo test --release --locked -p turbo --features cuda \
  --test cuda_deberta_fastest real_bundle -- --ignored --nocapture --test-threads=1

TURBO_CUDA_ROOT=/usr GLINER_PACKAGE=<gliner-small-package> \
  TURBO_TEST_DEVICE=cuda TURBO_TEST_REQUIRE_CUDA=1 TURBO_TEST_PRECISION=fastest \
  GLINER_REPS=30 cargo test --release --locked -p turbo-gliner --features turbo/cuda \
  --test real_device -- --ignored --nocapture --test-threads=1

TURBO_CUDA_ROOT=/usr GLINER2_PACKAGE=<gliner2-base-package> \
  GLIREL_PACKAGE=<glirel-large-package> GLIREL_SPM=<deberta-v3-large-spm.model> \
  TURBO_TEST_DEVICE=cuda TURBO_TEST_REQUIRE_CUDA=1 TURBO_TEST_PRECISION=fastest \
  DEVICE_REPS=20 cargo test --release --locked -p turbo-relation --features turbo/cuda \
  --test device_real -- --ignored --nocapture --test-threads=1
```
