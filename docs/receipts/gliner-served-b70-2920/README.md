# GLiNER, GLiNER2, GLiREL and Schema Extraction on Arc Pro B70 (#2920, #4057)

Base commit: `7295557679809d0ad13ef7df1e3b0e522ee10157` (2026-12-18).
Hardware: Intel Arc Pro B70 (`0000:03:00.0`, PCI ID `0x8086:0xe223`, kernel
`xe` driver on Linux `7.3.0-15-generic`, `libze1 1.35.0`,
`libze-intel-gpu1 26.40.40196.8-0`, `libdnnl3.6 3.12.1+ds-3`, oneAPI 2025.3),
host CPU AMD Ryzen 9 9950X (32 threads).
All runs are release builds (`--release --locked`) with `--features levelzero-onednn`
(or `--features turbo/levelzero-onednn` for analysis crates),
`TURBO_TEST_DEVICE=levelzero`, and `TURBO_TEST_REQUIRE_LEVELZERO=1`, so any
run that falls back to CPU fails.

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
| `jackboyla/glirel-large-v0` | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC-BY-NC-SA-4.0 | `encoder-seal.json` | `7fdfff8233e0a28b729f457ac7d13424b6c5e0c621fb7e48327228b399653c1c` |
| `jackboyla/glirel-large-v0` | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC-BY-NC-SA-4.0 | `encoder-bundle/manifest.json` | `ee46883b4047b0bde705b37de0ed46a666247362f7e6e91e9856e63352ee49af` |

## Parity (5x MODEL and 5x EXACT)

Five consecutive runs at `TURBO_TEST_PRECISION=model` and five consecutive runs
at `TURBO_TEST_PRECISION=exact` passed across all four library suites and the
served gRPC suites.
Every packed id sequence, entity/relation decision, and decoded span that
the comparison covered matched the CPU path. The GLiNER served comparison
in these historical runs excluded rows within `1e-4` of the `0.5` threshold
on each side independently, so these runs do not support any claim about
near-threshold divergences; that claim needs a retake with the unfiltered
comparison, which counts near-threshold decision divergences explicitly.

### Library suites

| Model | Test | Precision | Runs | Worst diff across 5 runs (bound `1e-4`) | Decisions held |
|---|---|---|---|---|---|
| GLiNER (`gliner_small-v2.1`) | `turbo-gliner --test real_device` | `model` | 5 | rows `4.39e-5` (min cosine `1.000000000`), logits `8.39e-5` | all decoded entities identical |
| GLiNER (`gliner_small-v2.1`) | `turbo-gliner --test real_device` | `exact` | 5 | rows `4.53e-5` (min cosine `1.000000000`), logits `6.87e-5` | all decoded entities identical |
| GLiNER2 (`gliner2-base-v1`) | `turbo-relation --test device_real` | `model` | 5 | scaled logits `1.75e-5` | 18 best spans, 9 relations per run |
| GLiNER2 (`gliner2-base-v1`) | `turbo-relation --test device_real` | `exact` | 5 | scaled logits `1.53e-5` | 18 best spans, 9 relations per run |
| GLiREL (`glirel-large-v0`) | `turbo-relation --test device_real` | `model` | 5 | scaled logits `1.28e-5` | 52 pair labels per run |
| GLiREL (`glirel-large-v0`) | `turbo-relation --test device_real` | `exact` | 5 | scaled logits `1.14e-5` | 52 pair labels per run |
| Schema extraction (`gliner2-base-v1`) | `turbo-schema-extract --test device_real` | `model` | 5 | scaled logits `2.14e-5` | 33 decisions, 24 values per run |
| Schema extraction (`gliner2-base-v1`) | `turbo-schema-extract --test device_real` | `exact` | 5 | scaled logits `1.80e-5` | 33 decisions, 24 values per run |

### Server gRPC suites and placement read-back

Both explicit `levelzero:0` and `device=select` selected
`Intel(R) Arc(TM) Pro B70 Graphics` (`levelzero:0`) and read back matching
per-part placement in `Capabilities` and `ModelMetadata`:

- GLiNER: `encoder=levelzero:0`, `recurrent=levelzero:0`, `heads=cpu:0`
- GLiNER2: `encoder=levelzero:0`, `recurrent=cpu:0`, `heads=cpu:0`
- GLiREL: `encoder=levelzero:0`, `recurrent=levelzero:0`, `heads=cpu:0`

| Model | Test | Precision | Runs | Largest diff vs CPU | Notes |
|---|---|---|---|---|---|
| GLiNER (`turbo:gliner`) | `turbo-kserve --test gliner_real_served` | `model`, `exact` | 5 + 5 | logit `1.93e-5` (`model`), `2.03e-5` (`exact`) | entities matched across `levelzero:0` and `select` outside the excluded near-threshold band (see above) |
| GLiNER2 (`turbo:zero-shot-relations`) | `turbo-kserve --test gliner_real_served` | `model`, `exact` | 5 + 5 | score `0.00e0` | identical relations across `levelzero:0` and `select` |
| GLiREL (`turbo:zero-shot-relations`) | `turbo-kserve --test glirel_real_served` | `model` | 3 cases x (`levelzero:0`, `select`) | case 0 `3.87e-7` (100 pairs), case 1 `9.84e-7` (60 pairs, 8 > 0.5), case 2 `2.68e-6` (48 pairs, 4 > 0.5) | identical predictions across `levelzero:0` and `select` |

## Timings (50 reps after warm-up, CPU and Level Zero interleaved, `model`)

### Host and GPU conditions during the timing window

- Sampled at 0.5 s intervals (540 samples) over the timing run:
  - GT requested clock (`cur_freq`): min `1200` MHz, p50 `1200` MHz, max `2800` MHz (`rp0_freq` = `2800` MHz, `rpn_freq` = `400` MHz)
  - GT actual clock (`act_freq`): min `0` MHz (RC6 idle between CPU legs), max `2800` MHz
  - Package temperature (`hwmon` `pkg`): min `55.0` C, p50 `57.0` C, max `60.0` C
  - VRAM temperature (`hwmon` `vram`): min `58.0` C, p50 `58.0` C, max `60.0` C
- Other DRM render clients present on `/dev/dri/renderD128`: idle desktop
  compositor/browser processes and an idle `ovms` daemon (card entered RC6
  `act_freq=0` between bursts).
- Host load average: before `9.75 / 17.74 / 11.38`, during run 1-min load
  `6.21` to `17.92` (p50 `15.17`), after `11.19 / 11.91 / 10.54` on 32 hardware
  threads.

### Resolution of the 64-word anomaly

The earlier B70 receipt (`docs/gliner.md`) left out the 64-word rows because
the 64-word encoder p50 had exceeded the 128-word p50 when run without a
per-shape warm-up on a busy card (~55% render load). With per-shape warm-up
enabled at the disclosed base commit `7295557679` (not current `main`), the anomaly does not reproduce:
B70 encoder p50 scales strictly monotonically with packed sequence length
(`1.45 ms` at 75 ids, `2.76 ms` at 131 ids, `3.15 ms` at 139 ids, `4.11 ms` at
195 ids, `11.93 ms` at 395 ids, `12.50 ms` at 451 ids).

On Level Zero, GLiNER projection and span heads currently run on CPU
(`heads=cpu:0`, tracked in #2924), which accounts for the remaining gap between
`encoder` (`11.93 ms`) and `score_packed` (`69.39 ms`) at 384 words.

### Library `real_checkpoint_timing` (`urchade/gliner_small-v2.1`, 50 reps)

| Shape (words, labels, packed ids) | Scope | CPU min / p50 / mean / p99 (ms) | Level Zero min / p50 / mean / p99 (ms) | CPU p50 / Level Zero p50 |
|---|---|---|---|---|
| 64w, 4l (75 ids) | encoder | `8.70 / 10.76 / 10.77 / 14.73` | `1.42 / 1.45 / 1.46 / 1.61` | `7.42x` |
| 64w, 4l (75 ids) | `score_packed` | `19.97 / 21.27 / 21.56 / 27.53` | `9.57 / 10.39 / 10.43 / 13.11` | `2.05x` |
| 64w, 32l (131 ids) | encoder | `13.89 / 15.60 / 15.50 / 17.31` | `2.72 / 2.76 / 2.80 / 3.60` | `5.65x` |
| 64w, 32l (131 ids) | `score_packed` | `25.03 / 26.89 / 27.19 / 31.93` | `11.56 / 12.43 / 12.63 / 15.11` | `2.16x` |
| 128w, 4l (139 ids) | encoder | `14.03 / 15.74 / 15.93 / 18.72` | `3.04 / 3.15 / 3.15 / 3.31` | `5.00x` |
| 128w, 4l (139 ids) | `score_packed` | `34.07 / 36.20 / 36.44 / 40.11` | `18.53 / 20.24 / 20.22 / 23.01` | `1.79x` |
| 128w, 32l (195 ids) | encoder | `18.92 / 20.92 / 21.08 / 25.79` | `3.80 / 4.11 / 4.11 / 4.37` | `5.09x` |
| 128w, 32l (195 ids) | `score_packed` | `38.98 / 42.35 / 42.70 / 49.49` | `20.19 / 22.30 / 22.58 / 26.23` | `1.90x` |
| 384w, 4l (395 ids) | encoder | `38.48 / 42.57 / 42.81 / 49.18` | `8.50 / 11.93 / 11.45 / 14.11` | `3.57x` |
| 384w, 4l (395 ids) | `score_packed` | `97.29 / 103.02 / 103.69 / 113.34` | `62.02 / 69.39 / 69.31 / 76.36` | `1.48x` |
| 384w, 32l (451 ids) | encoder | `42.12 / 47.98 / 48.24 / 53.01` | `9.45 / 12.50 / 12.13 / 15.04` | `3.84x` |
| 384w, 32l (451 ids) | `score_packed` | `102.14 / 106.71 / 106.77 / 113.49` | `60.88 / 68.10 / 67.69 / 74.04` | `1.57x` |

### Library relation and schema-extraction passes (50 reps, `DEVICE_REPS=50`)

| Pass | CPU min / p50 / mean / p99 (ms) | Level Zero min / p50 / mean / p99 (ms) | CPU p50 / Level Zero p50 |
|---|---|---|---|
| GLiNER2 relations (3 texts) | `14.48 / 16.83 / 17.01 / 21.10` | `5.46 / 5.93 / 6.01 / 7.02` | `2.84x` |
| GLiREL relations (3 texts) | `25.38 / 27.36 / 33.75 / 50.49` | `5.34 / 5.56 / 6.07 / 7.37` | `4.92x` |
| Schema extraction (4 texts) | `16.33 / 28.30 / 26.76 / 35.13` | `5.37 / 9.90 / 9.12 / 11.29` | `2.86x` |

### End-to-end gRPC `AnalyzeDocumentProgressive` latency (50 reps, interleaved)

| Pipeline step and input | CPU min / p50 / mean / p99 (ms) | Level Zero min / p50 / mean / p99 (ms) | CPU p50 / Level Zero p50 |
|---|---|---|---|
| `turbo:gliner` (64w, 4l) | `19.69 / 23.27 / 23.82 / 30.81` | `10.54 / 11.52 / 11.88 / 15.76` | `2.02x` |
| `turbo:gliner` (128w, 4l) | `36.17 / 41.09 / 41.69 / 53.92` | `19.73 / 22.74 / 23.34 / 37.55` | `1.81x` |
| `turbo:gliner` (384w, 4l) | `95.57 / 108.43 / 108.50 / 128.04` | `60.77 / 71.86 / 71.13 / 81.27` | `1.51x` |
| `turbo:zero-shot-relations` (GLiNER2 case 0) | `15.68 / 18.50 / 19.39 / 26.13` | `6.38 / 6.68 / 6.96 / 11.89` | `2.77x` |

## Config-Reload Package Warm Pass on Level Zero (#4057)

Verified via `server/tests/package_warm_device.rs`
(`--release --features levelzero-onednn`) with `sessions=2`:

- Tiny fixtures: GLiNER first post-reload call `15.40 ms` (steady p50
  `0.29 ms`), GLiNER2 first post-reload call `1.25 ms` (steady p50 `0.89 ms`).
- Real checkpoints (`gliner_small-v2.1` + `gliner2-base-v1`): reload warmed
  both packages on Level Zero before swap; GLiNER first post-reload call was
  `56.13 ms` (steady p50 `2.39 ms`) and GLiNER2 first post-reload call was
  `47.10 ms` (steady p50 `4.52 ms`). The ~45-55 ms first-call delta on
  `levelzero-onednn` reflects oneDNN primitive creation for the served input's
  distinct sequence length after the short `"warm"` probe warmed the Level Zero
  context, SPIR-V kernels, and session buffers prior to swap.
- Warming passes contributed zero counts to `turbo_kserve_steps_total`.
- A reload whose warm pass failed (`max_seq=4`) was refused with
  `TURBO_E_CAPACITY`, leaving the prior warmed Level Zero sessions serving
  without interruption.
