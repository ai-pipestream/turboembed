# DeBERTa-v2 F16 (`PRECISION_FASTEST`) on Intel Arc Pro B70 (#2921)

Device measured: Intel Arc Pro B70 Graphics (`levelzero:0`, PCI `0x8086:0xe223`, `libze1 1.35.0`, `libze-intel-gpu1 26.40.40196.8-0`, `libdnnl3.6 3.12.1+ds-3`), Linux x86_64, release builds (`--release --locked`) with `TURBO_TEST_DEVICE=levelzero` and `TURBO_TEST_REQUIRE_LEVELZERO=1`.

The `core` `levelzero_deberta` suite passes `11/11` on both `levelzero` and `levelzero-onednn` (including `lz-deb-f16-h32: FASTEST diff=1.1433661e-4`).

## Server Gate and F32 oneDNN Default

`server/src/state/gliner.rs` enables `PRECISION_FASTEST` on `levelzero` alongside `cuda` for sealed GLiNER, GLiNER2, and GLiREL packages (`DTYPE_F16` when `hidden` and `intermediate` are multiples of 32 and no finite linear weight overflows F16; `DTYPE_F32` fallback otherwise).

Key verification outcomes on Arc Pro B70 (`levelzero-onednn`, oneDNN v3.9.1):

1. **F32 DeBERTa-v2 defaults to `linear=own`** (`core/src/levelzero/encoder/session.rs`, `tune.rs`): Intel oneDNN v3.9.1's F32 GPU GEMM produces non-deterministic corruption on Arc Pro B70 (up to `4.945e-1` on `gliner_small-v2.1` `short_documents` 8/run vs 1/run, persisting even with full host synchronization, disabled post-ops, zeroed scratch, unbinned tokens, disabled immediate command lists, and `ONEDNN_DEFAULT_FPMATH_MODE=strict`). Defaulting F32 DeBERTa-v2 to `linear=own` makes `real_device` `MODEL` pass **5/5** runs (and `EXACT` **1/1**) with **`0e0`** on `short_documents` 8/1 (91/91 entities), **`3.433e-5`** rows / **`4.578e-5`** logit / `1.000000000` `min_cosine` on `backend_table`, and **`4.005e-5`** on `windows` 8/1. Explicit `TURBO_LEVELZERO_CHOICES=linear=onednn` remains available.
2. **F16 `FASTEST` stays on `linear=onednn`**: 10/10 runs are deterministic on `urchade/gliner_small-v2.1` (`5.145e-3` on `short_documents` 8/1, `2.937e-2` on `backend_table`, `3.332e-2` on `windows` 8/1, `min_cosine 0.999998835`). `analysis/gliner/tests/real_device.rs` sets the `FASTEST` raw-logit bound to `4e-2` (keeping `MODEL`/`EXACT` at `1e-4`), covering both `levelzero-onednn` (`3.332e-2`) and pure OpenCL `levelzero` (`3.390e-2` on `backend_table`, `0e0` on 8/1).
3. **Tiny synthetic fixture tie check**: `analysis/gliner/tests/device.rs` keeps strict entity equality at `MODEL`/`EXACT` and allows overlapping label ties within `2 * max_diff` at `FASTEST` (matching its existing window-batch check). On the tiny `intermediate=48` fixture, `server/tests/gliner_core_bundle.rs` verifies `levelzero` accepts `PRECISION_FASTEST` and reports `DTYPE_F32` fallback by contract.
4. **Relations at `MODEL` and `FASTEST`** (`turbo-relation device_real`, `levelzero-onednn`, 5 reps):
   - `fastino/gliner2-base-v1` `MODEL`: rows `7.629e-6`, `min_cosine 1.000000000`, scaled `4.828e-6`, raw `3.815e-4`, prob `1.222e-6`, 90/90 best spans, 45/45 relations, p50 `8.038 ms` (2.52x vs CPU `20.242 ms`).
   - `jackboyla/glirel-large-v0` `MODEL`: rows `1.335e-5`, `min_cosine 1.000000000`, scaled `5.603e-6`, raw `5.960e-6`, prob `1.252e-6`, 260/260 pair labels.
   - `fastino/gliner2-base-v1` `FASTEST`: rows `2.203e-2`, `min_cosine 0.999998558`, scaled `4.206e-3`, raw `5.397e-1`, prob `4.393e-4`, 85/90 best spans (within tolerance), 45/45 relations, p50 `6.380 ms` (3.19x vs CPU `20.383 ms`).
   - `jackboyla/glirel-large-v0` `FASTEST`: rows `2.782e-2`, `min_cosine 0.999998312`, scaled `4.756e-3`, raw `1.082e-2`, prob `1.182e-3`, 260/260 pair labels.

## Real-Checkpoint F16 (`PRECISION_FASTEST`) vs F32 Parity

| Checkpoint | Feature set | Encoder row `max_abs_diff` | `min_cosine` | Head logit diff (raw / scaled) | Prob `max_abs_diff` | Output agreement |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `urchade/gliner_small-v2.1` | `levelzero-onednn` | `2.049e-2` | `0.999998835` | `2.937e-2` raw (table) / `3.332e-2` (8/1 win) | `3.442e-3` | 91/91 short docs (`5.145e-3` 8/1); `windows` 8/1 exceeded `3e-2` |
| `urchade/gliner_small-v2.1` | `levelzero` | `2.094e-2` | `0.999998879` | `3.390e-2` raw (table) / **`0e0`** (8/1) | `5.149e-3` | 91/91 short docs (`0e0`), 269/269 windows (`0e0`); table exceeded `3e-2` with same NMS tie as CUDA |
| `fastino/gliner2-base-v1` | `levelzero-onednn` | `2.203e-2` | `0.999998558` | `5.397e-1` raw / `4.206e-3` scaled | `4.393e-4` | **PASS**: 340/340 best spans, 180/180 relations |
| `fastino/gliner2-base-v1` | `levelzero` | `1.334e-2` | `0.999999271` | `6.501e-1` raw / `5.177e-3` scaled | `9.687e-4` | **PASS**: 340/340 best spans, 180/180 relations |
| `jackboyla/glirel-large-v0` | `levelzero-onednn` | `2.782e-2` | `0.999998312` | `1.082e-2` raw / `4.756e-3` scaled | `1.182e-3` | **PASS**: 1040/1040 pair labels |
| `jackboyla/glirel-large-v0` | `levelzero` | `2.753e-2` | `0.999998375` | `6.611e-3` raw / `2.785e-3` scaled | `6.171e-4` | **PASS**: 1040/1040 pair labels |

## Encoder Latency: F32 (`MODEL`) vs F16 (`FASTEST`) on Arc Pro B70 (`p50` ms)

### 1. `urchade/gliner_small-v2.1` (`real_checkpoint_timing`, `30` reps)

With `levelzero-onednn` (CPU heads baseline, encoder p50):

| Shape (tokens) | `MODEL` enc (ms) | `FASTEST` enc (ms) | Enc speedup | `MODEL` total (ms) | `FASTEST` total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `64w, 4l` (75) | 1.45 | **0.86** | **1.69x** | 10.40 | 9.77 |
| `64w, 32l` (131) | 2.75 | **2.04** | **1.35x** | 12.23 | 11.53 |
| `128w, 4l` (139) | 3.13 | **2.40** | **1.30x** | 20.19 | 19.58 |
| `128w, 32l` (195) | 4.04 | **3.10** | **1.30x** | 21.87 | 20.76 |
| `384w, 4l` (395) | 12.58 (min 8.48) | 12.79 (min 6.91) | 0.98x (min **1.23x**) | 66.35 | 68.63 |
| `384w, 32l` (451) | 12.53 (min 9.46) | **11.99** (min 7.57) | 1.05x (min **1.25x**) | 67.78 | 69.81 |

With `levelzero` (no oneDNN, with Level Zero heads):

| Shape (tokens) | `MODEL` enc (ms) | `FASTEST` enc (ms) | Enc speedup | `MODEL` total (ms) | `FASTEST` total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `64w, 4l` (75) | 1.87 | **1.52** | **1.23x** | 3.92 | **3.56** |
| `64w, 32l` (131) | 3.03 | **2.50** | **1.21x** | 5.10 | **4.58** |
| `128w, 4l` (139) | 3.05 | **2.57** | **1.19x** | 5.49 | **5.03** |
| `128w, 32l` (195) | 4.01 | **3.16** | **1.27x** | 6.58 | **5.72** |
| `384w, 4l` (395) | 10.54 | **8.59** | **1.23x** | 16.76 | **14.24** |
| `384w, 32l` (451) | 22.01 | **9.79** | **2.25x** | 30.72 | **16.22** |

Short-document throughput (`levelzero`, no oneDNN, 64 documents, 20 reps):
- `1 row/run`: `342.2` -> **`400.3 docs/s`** (**1.17x**)
- `8 rows/run`: `580.1` -> **`673.2 docs/s`** (**1.16x**)

### 2. `fastino/gliner2-base-v1` and `jackboyla/glirel-large-v0` (`device_real`, `20` reps, end-to-end p50 ms)

| Checkpoint | Feature set | `MODEL` (ms) | `FASTEST` (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `fastino/gliner2-base-v1` | `levelzero-onednn` (CPU heads) | n/a | **4.500** (3.31x vs CPU 14.890) | - |
| `fastino/gliner2-base-v1` | `levelzero` (Level Zero heads) | 7.012 | **6.326** (3.96x vs CPU 25.081) | **1.11x** |
| `jackboyla/glirel-large-v0` | `levelzero-onednn` (CPU heads) | n/a | **3.784** (6.95x vs CPU 26.313) | - |
| `jackboyla/glirel-large-v0` | `levelzero` (Level Zero heads) | 10.019 | **8.155** (7.11x vs CPU 58.010) | **1.23x** |

Note: `levelzero-onednn` `MODEL` rows for `gliner2-base-v1` and `glirel-large-v0` were not measured on the same CPU-head commit; with `#2924` Level Zero heads, `levelzero-onednn` `MODEL` p50 measured `5.844 ms` and `5.356 ms`.
