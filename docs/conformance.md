# Conformance

A backend conforms for a bundle when its vectors match the bundle's
reference: the outputs of the upstream pipeline, in fp32 on a CPU, that
the bundle carries (docs/bundle.md, `reference`). The check is one test,
`core/tests/conformance.rs`. It uses only the C interface, so the same
test runs on every backend linked into the build.

## Running it

```
TURBO_TEST_BUNDLE=<bundle-dir> TURBO_TEST_DEVICE=<device> \
    cargo test --release -p turbo --test conformance -- --nocapture
```

- `TURBO_TEST_BUNDLE`: the bundle directory, absolute or relative to
  the workspace root (the directory with the top `Cargo.toml`), wherever
  cargo is run from. Unset, the small sealed bundle in
  `testdata/tiny-bert-bundle`. Whatever it names,
  `the_rotary_bundles_match_upstream` also runs the sealed
  `testdata/tiny-modernbert-bundle`, `testdata/tiny-modernbert-silu-bundle`
  (ModernBERT with a SiLU gate, as Granite Embedding 97M multilingual R2
  has) and `testdata/tiny-nomic-bundle` on the selected device when its backend runs those families (CPU,
  CUDA, Level Zero and Metal do), and skips them on any other.
- `TURBO_TEST_DEVICE`: a runtime device index, or a backend name
  (`cpu`, `cuda`, ...) for the first device that backend lists. Unset,
  the CPU. A backend behind a feature needs it on the command line too:
  `--features cuda` for `cuda` (docs/cuda.md), `--features levelzero`
  for `levelzero` (docs/levelzero.md), `--features metal` for `metal`
  (docs/metal.md), `--features hailo` for `hailo` (docs/hailo.md),
  `--features npu` for `npu` (docs/npu.md), whose bundle must carry an
  OpenVINO IR artifact listing `npu` in its `backends`.
- `TURBO_TEST_REQUIRE_<BACKEND>`: a nonempty value other than `0`
  requires an explicit `TURBO_TEST_DEVICE` on that backend. A runtime
  index must resolve to that backend too. With `TURBO_TEST_REQUIRE_NPU=1`,
  set `TURBO_TEST_DEVICE=npu` and name a BERT bundle with an NPU IR
  and `FORMAT_SAFETENSORS` weights for the reference encoder. Clear the
  requirement before a CPU comparison. Naming an unavailable device
  fails even with the requirement unset.
- `TURBO_TEST_PRECISION`: the session's precision, `model`, `fastest`
  or `exact`. Unset, `model`. The tolerance is the one for the compute
  dtype the session reports, so `fastest` on a backend that computes it
  in F16 is held to the F16 row below.

With `--ignored` it also runs `a_real_bundle_matches_its_reference`,
which fails unless `TURBO_TEST_BUNDLE` is set, so a run meant for a real
bundle cannot pass on the small one by accident. `--nocapture` prints,
for each way of writing, the rows compared, one minus the lowest cosine
and the largest absolute difference.

## What it checks

On the device, the bundle is loaded and one session is made at
`TURBO_TEST_PRECISION` (`TURBO_PRECISION_MODEL` unless it says
otherwise) with the model's `max_batch` and `max_seq`.
Then:

1. Ids. Every reference case, encoded by the bundle's tokenizer with
   its prompt role, gives the reference's ids exactly.
2. Capacity. A case whose ids are longer than the session's `max_seq`
   (a fixed-shape artifact's, say) is refused with `TURBO_E_CAPACITY`,
   through `turbo_embed_write_text` and `turbo_embed_write_tokens`
   both, and is not compared. It is never cut differently on one
   device.
3. Vectors, for every other case, four ways: `turbo_embed_write_text`
   one case at a time with the case's prompt role;
   `turbo_embed_write_text` with every case in batches of `max_batch`,
   each text carrying its prefix; `turbo_embed_write_tokens` with the
   reference's ids one at a time; and the same in full batches, padded
   with the pad id and mask 0.

Every vector must be within the tolerance for the compute dtype
`turbo_session_get_info` reports: its cosine against the reference at
least the lowest cosine, and, where the table gives one, no value
further from the reference's than the largest absolute difference.

| Compute dtype | Lowest cosine | Largest absolute difference |
|---|---|---|
| F32 | 0.9999 | 1e-4 |
| F16, BF16 | 0.999 | not bounded |
| I8 | 0.93 | not bounded |

The F32, F16 and BF16 rows are `turbo::record::tolerance`, the rule a
benchmark record is held to as well (docs/benchmarks.md). The I8 row is
the test's own (`I8_MIN_COSINE` in `core/tests/common/conformance.rs`): a Hailo
session computes in int8, and a benchmark record of int8 has no
tolerance.

`a_fixed_shape_refuses_the_cases_it_cannot_hold` runs the same check on
the small bundle with its artifact fixed at 32 tokens, so the capacity
path is exercised on every build.

For MiniLM S128 on Hailo-10H, set `TURBO_TEST_BUNDLE` to the sealed
bundle with manifest SHA-256
`db765c26659e79ee95e603cddc6b932172cc07a9d0803725a441d7ff21da34f1`.
It includes the raw BERT weights for the reference encoder and a HEF
calibrated on 218 texts with 16-bit residual adds and normalization,
which takes one row of attention bias and was compiled with Dataflow
Compiler 5.5.0 (`docs/hailo.md`). The bundle before it, manifest
`95b891c032d691559e724d25ac71b75bf7c90434bb3286931bef7ff63857e6cb`,
was compiled with 5.4.0 and gives the same output bytes. An earlier one,
manifest
`3beb33a01117e3690519873db3b00c511cd0b6d1c4dd843cfe801e99eb8f33f9`,
takes a row for every query, still loads, and gives the same cosines.
On the benchmark bundle with manifest prefix `e57c4f36`, 28 of 181
tokens score below the 0.93 cosine minimum. A benchmark pin identifies
the input used for timing. It does not certify token accuracy.

## Other outputs

The same run checks the outputs besides pooled vectors, on the same
device and at the same precision (`core/tests/conformance/tasks.rs`).
Token vectors and sparse weights are held, row by row, to the table
above for the compute dtype the session reports. Rerank scores and QA
logits are held to the score bounds below instead.

The `hailo` and `npu` backends cannot load the small raw-weight fixtures.
Hailo does not offer extractive QA. For token vectors and sparse
weights, the device loads the compiled artifact in `TURBO_TEST_BUNDLE`
and the f64 BERT encoder reads the same bundle's `FORMAT_SAFETENSORS`
weights. The NPU requires this bundle and range writes. On Hailo, when
there is no bundle the reference encoder can read, the checks print the
reason and skip. A failure to load a selected bundle fails the check.

Backends that load raw weights run the small fixtures and, when given a
BERT bundle with raw weights, the named bundle too. The additional QA
check uses a seeded head over the f64 encoder's states for each window
and checks the resulting logits against the compute dtype table and the
individual score bounds below. The NPU runs this QA check at MODEL and
FASTEST with a token-ID IR from the named bundle and the span head on
the host. The check requires an IR that returns hidden states and accepts
BERT token types. See [extractive-qa.md](extractive-qa.md) for the recipe
and command.

| Check | Through | Against |
|---|---|---|
| `rerank_scores_match_upstream` | `turbo_rerank_write_pairs`, one pair a write and `max_batch` pairs a write | the transformers scores in `testdata/tiny-rerank-reference` |
| `extractive_qa_logits_match_upstream` | `turbo::qa::ExtractiveQa` on the selected backend and ordinal, one window a run and `max_batch` windows a run | the transformers start and end logits in `testdata/tiny-qa-reference` for the tiny model, or the seeded span head over f64 token states for a named encoder |
| `token_vectors_match_the_reference_encoder_and_pool_to_upstream` | `turbo_embed_write_ranges` with one range a token, `TURBO_NORMALIZE_NONE`, one row a write and full batches | the f64 encoder (`PlainBert` in `core/tests/common`) for each token and the bundle's upstream sentence vector after the model's pooling (mean, CLS or last) and normalization (none or L2) |
| `sparse_weights_match_the_reference_encoder` | the token vectors above, through an MLM head and the max-log pool on the host, as `turbo-embed`'s sparse encoder reads them | the same head and pool over the f64 encoder's states |

The small bundle has no trained MLM head, so the sparse check builds one
on its hidden width with the decoder tied to the word embeddings; the
head's arithmetic is held to numpy in `core/tests/mlm.rs`. The head and
the pool run on the host, so the check covers the device's token states
only, not a sparse path that runs on the device.

### Scores

A cosine over a run of scores does not see the run rescaled, and a
rescale changes which QA answers win over the null score. So every
rerank score and every QA start or end logit is bounded on its own: its
difference from the reference's is at most the bound times the run's
scale, the largest reference value in magnitude
(`core/tests/conformance/scores.rs`).

| Compute dtype | Largest difference, as a fraction of the scale |
|---|---|
| F32 | 1e-4 |
| F16 | 1e-2 |
| F16 on Metal | 1e-3 |
| BF16 | 4e-2 |
| I8 | 0.15 |

The F32 bound is the one `core/tests/rerank.rs` and
`core/tests/qa_inference.rs` hold the CPU to. The F16, BF16 and I8
bounds were set from each format's precision; the measurements below
are the largest difference each device gave, as a fraction of the
scale, at FASTEST. A bound is kept at least three times the largest
difference measured for its dtype on its devices (the F16 bound is 3.0
times CUDA's 3.3e-3 on BGE reranker base, the largest in the table); a
device run that fails one is to be looked at before the bound is
changed.

| Device | Compute dtype | Small rerank | Small QA | MS MARCO MiniLM L6 v2 | BGE reranker base |
|---|---|---:|---:|---:|---:|
| Level Zero, Arc Pro B70 | F16 | 1.5e-3 | 5.7e-4 | 4.9e-4 | 9.0e-4 |
| Level Zero with oneDNN, Arc Pro B70 | F16 | 2.1e-3 | 1.1e-3 | 4.2e-4 | 4.6e-4 |
| Metal, Apple M2 | F16 | 2.3e-5 | 1.0e-5 | not run | not run |
| CUDA, RTX 4080 SUPER | F16 | 1.8e-3 | 9.4e-4 | 2.6e-3 | 3.3e-3 |

The small rerank and QA columns are this check, at
`TURBO_TEST_PRECISION=fastest`; the two real rerankers are
`core/tests/levelzero_rerank.rs` and `core/tests/cuda_rerank.rs` with
`TURBO_TEST_RERANK_BUNDLES` (docs/reranking.md), which hold FASTEST to
the same bound. Level Zero
computes in F32 or F16 only, so it measures no BF16 or I8 bound. The
Level Zero rows were run on compute-runtime 26.27.39122.14, loader
1.32.0 and oneAPI 2025.3.

CUDA's row is FASTEST as a session makes it by default: F16 GEMM
operands, the tensor cores' attention with its F16 probabilities, the
tanh form of GELU, and the hidden states and GEMM products between
LayerNorms kept in F16 (docs/cuda.md). Those choices are most of the
difference: with `TURBO_CUDA_ATTENTION=exact`, `TURBO_CUDA_GELU=erf`,
`TURBO_CUDA_RESIDUAL=f32` and `TURBO_CUDA_PRODUCT=f32` together, the
two rerankers give 6.6e-4 and 1.2e-3, Level Zero's order; any one of
the four alone leaves the larger of the two between 2.4e-3 and 3.3e-3. CUDA computes in
F32 or F16 only, so it measures no BF16 or I8 bound. At MODEL the small
rerank and QA checks give 2.2e-7 of the scale on CUDA, and the two
rerankers are within 7.6e-6 of their reference scores.

Metal's F16 row is the same with every linear and attention kernel
`TURBO_METAL_CHOICES` can force, so F16 on Metal has its own bound,
about F16's machine epsilon (9.8e-4), some 40 times the larger. Metal
offers neither BF16 nor I8.

The decisions are checked too:

- Rerank: every two pairs come out in the reference's order, unless the
  reference's two scores are within twice the bound of each other,
  where the bound cannot tell them apart.
- Extractive QA: each case gives the reference's best span, or no
  answer where the reference gives none, with `turbo::qa::decode` and
  the default null threshold on both, unless the reference's best span
  is within four times the bound of its second span or of the null
  score (each is the sum of two logits).

`--nocapture` prints how many pairs and cases were decided and how many
were too close to say.

A check is skipped, with the reason printed, when the device does not
offer what it needs: `turbo_runtime_capability` reports the task
`TURBO_CAP_UNSUPPORTED` (rerank, extractive QA), or
`turbo_embed_write_ranges` is `TURBO_E_UNSUPPORTED` (token vectors,
sparse). A skip passes; a check the device offers and fails is a
failure.
