# GLiNER, GLiNER2, GLiREL and Schema Extraction on RTX 4080 SUPER (#2918, #4057)

Base commit: `7295557679809d0ad13ef7df1e3b0e522ee10157` (2026-12-18).
Hardware: NVIDIA GeForce RTX 4080 SUPER (16376 MiB VRAM, driver `620.73.04`,
CUDA toolkit `12.4`), host CPU AMD Ryzen 9 9950X3D (32 threads).
All runs are release builds (`--release --locked`) with
`TURBO_TEST_DEVICE=cuda` and `TURBO_TEST_REQUIRE_CUDA=1`, so any run that
falls back to CPU fails.

## Verified Real Packages and Digests

Every real checkpoint comes from the zoo cache and passed
`turbo-bundle gliner-verify`, `gliner2-verify`, and `glirel-verify` with exit
code 0 before any test ran.

| Package | Upstream revision | Licence | File | SHA-256 |
|---|---|---|---|---|
| `urchade/gliner_small-v2.1` | `4e091416cf7c3481db542c2a3d26156916f3a47f` | Apache-2.0 | `gliner.json` | `fda86c26561d20252d48a4e412e40b9ddef507ddaa78a51dc698d37ddbde92e0` |
| `urchade/gliner_small-v2.1` | `4e091416cf7c3481db542c2a3d26156916f3a47f` | Apache-2.0 | `encoder-seal.json` | `5422ba7d6681e10e5b25c3f746786a23dc5acdaa7687ba62765baf46c695b6b3` |
| `urchade/gliner_small-v2.1` | `4e091416cf7c3481db542c2a3d26156916f3a47f` | Apache-2.0 | `encoder-bundle/manifest.json` | `dccbf450e697ee4c40c5667197588c4e63271c5534238f9cf373880af50d0bef` |
| `fastino/gliner2-base-v1` | `f9634218e53580c56edf0de97ca1a7d3f1c2354e` | Apache-2.0 | `encoder/deberta.json` | `1acd280ce52dabc8f0297a3f93f3d26ba0cff5a86238043a836cf63d2cfcf94d` |
| `fastino/gliner2-base-v1` | `f9634218e53580c56edf0de97ca1a7d3f1c2354e` | Apache-2.0 | `encoder-seal.json` | `7ac31fb723c210541b265bd9e21749fb80970c6edff8facc0de1d545b470ba03` |
| `fastino/gliner2-base-v1` | `f9634218e53580c56edf0de97ca1a7d3f1c2354e` | Apache-2.0 | `encoder-bundle/manifest.json` | `03dad19c3578229cdf43bcf89f8f3c57129c696b66939d93ebbd5db5a998c7de` |
| `jackboyla/glirel-large-v0` | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC-BY-NC-SA-4.0 | `glirel.json` | `70107e6a4c5579f5379f496d6405ab3a1c1469cbe18377ddeb9d1d886c5698fc` |
| `jackboyla/glirel-large-v0` | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC-BY-NC-SA-4.0 | `encoder-seal.json` | `55b8264f136bcf224b23d8875ffaf27e1b1bd87df7072672f8e4802d5b8b6c99` |
| `jackboyla/glirel-large-v0` | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC-BY-NC-SA-4.0 | `encoder-bundle/manifest.json` | `999c75957f18c63cc8026097ff63e61b68c999cb947788df88733a0806bca472` |

## Parity (5x MODEL and 5x EXACT)

Five consecutive runs at `TURBO_TEST_PRECISION=model` and five consecutive runs
at `TURBO_TEST_PRECISION=exact` passed with identical numbers on every run.
Every packed id sequence, entity/relation decision, and decoded span that
the comparison covered matched the CPU path. The GLiNER served comparison
in these historical runs excluded rows within `1e-4` of the `0.5` threshold
on each side independently, so these runs do not support any claim about
near-threshold divergences; that claim needs a retake with the unfiltered
comparison, which counts near-threshold decision divergences explicitly.

### Library suites

| Model | Test | Precision | Runs | Largest diff vs CPU (bound `1e-4`) | Decisions held |
|---|---|---|---|---|---|
| GLiNER (`gliner_small-v2.1`) | `turbo-gliner --test real_device` | `model`, `exact` | 5 + 5 | rows `4.77e-5` (min cosine `1.000000000`), logits `9.54e-5` | all decoded entities identical |
| GLiNER2 (`gliner2-base-v1`) | `turbo-relation --test device_real` | `model`, `exact` | 5 + 5 | scaled logits `9.37e-6` | 18 best spans, 9 relations per run |
| GLiREL (`glirel-large-v0`) | `turbo-relation --test device_real` | `model`, `exact` | 5 + 5 | scaled logits `6.62e-6` | 52 pair labels per run |
| Schema extraction (`gliner2-base-v1`) | `turbo-schema-extract --test device_real` | `model`, `exact` | 5 + 5 | scaled logits `1.01e-5` | 33 decisions, 24 values per run |

### Server gRPC suites and placement read-back

Both explicit `cuda:0` and `device=select` selected
`NVIDIA GeForce RTX 4080 SUPER` (`cuda:0`) and read back identical placement in
both `Capabilities` and `ModelMetadata`:
`encoder=cuda:0`, `recurrent=cuda:0`, `heads=cuda:0` for GLiNER, GLiNER2, and
GLiREL.

| Model | Test | Precision | Runs | Largest diff vs CPU | Notes |
|---|---|---|---|---|---|
| GLiNER (`turbo:gliner`) | `turbo-kserve --test gliner_real_served` | `model`, `exact` | 5 + 5 | logit `1.19e-5` | entities matched across `cuda:0` and `select` outside the excluded near-threshold band (see above) |
| GLiNER2 (`turbo:zero-shot-relations`) | `turbo-kserve --test gliner_real_served` | `model`, `exact` | 5 + 5 | score `0.00e0` | identical relations across `cuda:0` and `select` |
| GLiREL (`turbo:zero-shot-relations`) | `turbo-kserve --test glirel_real_served` | `model` | 3 cases x (`cuda:0`, `select`) | case 0 `7.90e-7` (100 pairs), case 1 `1.46e-6` (60 pairs, 8 > 0.5), case 2 `5.36e-7` (48 pairs, 4 > 0.5) | identical predictions across `cuda:0` and `select` |

## Timings (50 reps after warm-up, CPU and CUDA interleaved, `model`)

### Host and GPU conditions during the timing window

- Sampled at 0.5 s intervals (429 samples) over the timing run:
  - GPU SM clock: min `240` MHz, p50 `2610` MHz, max `2775` MHz
  - GPU temperature: min `41.3` C, p50 `44.2` C, max `49.6` C
  - GPU utilization: min `0%`, p50 `12%`, max `94%`
  - GPU memory used: min `6770` MiB, p50 `7706` MiB, max `9028` MiB (of `16376` MiB)
- Other GPU tenants at start: desktop compositor / browser GPU processes and two
  local background parser services holding ~1804 MiB VRAM at 0% GPU compute
  utilization before the run started.
- Host load average at start: `17.41` (1 min), `22.07` (5 min), `14.85` (15 min)
  on 32 hardware threads.

### Library `real_checkpoint_timing` (`urchade/gliner_small-v2.1`, 50 reps)

| Shape (words, labels, packed ids) | Scope | CPU min / p50 / mean / p99 (ms) | CUDA min / p50 / mean / p99 (ms) | CPU p50 / CUDA p50 |
|---|---|---|---|---|
| 64w, 4l (75 ids) | encoder | `8.94 / 10.28 / 10.57 / 13.92` | `1.60 / 1.61 / 1.62 / 1.74` | `6.39x` |
| 64w, 4l (75 ids) | `score_packed` | `19.71 / 20.85 / 21.59 / 27.35` | `3.01 / 3.04 / 3.06 / 3.18` | `6.86x` |
| 64w, 32l (131 ids) | encoder | `14.53 / 15.97 / 15.92 / 17.09` | `2.23 / 2.25 / 2.25 / 2.33` | `7.10x` |
| 64w, 32l (131 ids) | `score_packed` | `26.42 / 27.25 / 27.47 / 29.60` | `3.73 / 3.77 / 3.80 / 4.76` | `7.23x` |
| 128w, 4l (139 ids) | encoder | `14.70 / 16.90 / 16.82 / 19.57` | `2.30 / 2.31 / 2.32 / 2.42` | `7.32x` |
| 128w, 4l (139 ids) | `score_packed` | `34.28 / 37.87 / 38.24 / 43.77` | `3.95 / 3.99 / 4.02 / 4.25` | `9.49x` |
| 128w, 32l (195 ids) | encoder | `17.86 / 21.39 / 21.39 / 25.73` | `2.69 / 2.73 / 2.74 / 2.88` | `7.84x` |
| 128w, 32l (195 ids) | `score_packed` | `39.92 / 43.95 / 44.18 / 49.37` | `4.50 / 4.57 / 4.62 / 5.45` | `9.62x` |
| 384w, 4l (395 ids) | encoder | `33.71 / 40.72 / 40.98 / 52.37` | `4.43 / 4.52 / 4.55 / 4.97` | `9.01x` |
| 384w, 4l (395 ids) | `score_packed` | `96.37 / 103.96 / 105.44 / 116.12` | `7.14 / 7.27 / 7.33 / 8.20` | `14.30x` |
| 384w, 32l (451 ids) | encoder | `41.89 / 47.06 / 47.49 / 61.15` | `4.78 / 4.83 / 4.89 / 5.58` | `9.74x` |
| 384w, 32l (451 ids) | `score_packed` | `102.09 / 109.84 / 110.50 / 134.64` | `8.14 / 8.30 / 8.48 / 9.55` | `13.23x` |

### Library relation and schema-extraction passes (50 reps, `DEVICE_REPS=50`)

| Pass | CPU min / p50 / mean / p99 (ms) | CUDA min / p50 / mean / p99 (ms) | CPU p50 / CUDA p50 |
|---|---|---|---|
| GLiNER2 relations (3 texts) | `15.97 / 17.68 / 17.69 / 20.44` | `4.71 / 4.89 / 5.00 / 5.37` | `3.61x` |
| GLiREL relations (3 texts) | `28.95 / 35.15 / 41.49 / 61.28` | `5.80 / 5.89 / 6.27 / 7.13` | `5.97x` |
| Schema extraction (4 texts) | `16.87 / 30.65 / 28.74 / 39.14` | `5.09 / 6.42 / 5.99 / 6.92` | `4.78x` |

### End-to-end gRPC `AnalyzeDocumentProgressive` latency (50 reps, interleaved)

| Pipeline step and input | CPU min / p50 / mean / p99 (ms) | CUDA min / p50 / mean / p99 (ms) | CPU p50 / CUDA p50 |
|---|---|---|---|
| `turbo:gliner` (64w, 4l) | `20.39 / 22.38 / 22.49 / 25.31` | `3.51 / 3.64 / 3.66 / 4.26` | `6.15x` |
| `turbo:gliner` (128w, 4l) | `35.59 / 38.56 / 38.65 / 43.28` | `4.41 / 4.64 / 4.72 / 7.33` | `8.31x` |
| `turbo:gliner` (384w, 4l) | `96.56 / 104.36 / 104.14 / 112.10` | `7.65 / 8.08 / 8.10 / 10.17` | `12.92x` |
| `turbo:zero-shot-relations` (GLiNER2 case 0) | `20.59 / 23.24 / 23.02 / 26.06` | `5.26 / 5.39 / 5.44 / 5.76` | `4.31x` |

## Config-Reload Package Warm Pass on CUDA (#4057)

Verified via `server/tests/package_warm_device.rs` (`--release --features cuda`)
with `sessions=2`:

- Tiny fixtures: GLiNER first post-reload call `1.08 ms` (steady p50 `0.32 ms`),
  GLiNER2 first post-reload call `0.80 ms` (steady p50 `0.66 ms`).
- Real checkpoints (`gliner_small-v2.1` + `gliner2-base-v1`): GLiNER first
  post-reload call `3.11 ms` (steady p50 `2.23 ms`), GLiNER2 first post-reload
  call `4.60 ms` (steady p50 `4.45 ms`).
- Warming passes contributed zero counts to `turbo_kserve_steps_total`.
- A reload whose warm pass failed (`max_seq=4`) was refused with
  `TURBO_E_CAPACITY`, leaving the prior warmed GPU sessions serving without
  interruption.
