# Native DeBERTa encoder foundation

The Rust `turbo::deberta` API executes the
shared-key DeBERTa-v3 encoder used by GLiNER2. It returns hidden states for
extraction heads without Python, ONNX or an external inference engine.

This CPU implementation establishes the equations and the checkpoint
boundary. On top of it now sit the GLiNER span heads (`turbo-gliner`),
the GLiREL relation scorer (`turbo-relation`) and GLiNER2 schema
decoding (`turbo-schema-extract`); the span and schema work is built
on this encoder. SaT (`turbo-sat`) is separate: it
runs on the generic encoder token-state path with an XLM-R/RoBERTa
bundle, not on this DeBERTa encoder.

## Supported computation

- Word embeddings, embedding LayerNorm and input masking.
- Shared query/key projections of LayerNorm-normalized relative embeddings.
- Content-to-content, content-to-position and position-to-content attention,
  with signed logarithmic distance buckets and the common `sqrt(3 * head_dim)`
  scale. The position-to-content gather is transposed as in Transformers.
- Stable masked softmax, value aggregation, residual LayerNorm, GELU feedforward
  and output residual LayerNorm for each layer. Dropout is disabled at inference.
- Explicit token and prompt position selection through checked immutable linear
  projections. Both use the same encoder output; padding positions are errors.
  Callers supply model-specific heads. These projections are not substitutes
  for a checkpoint's nonlinear span or schema heads.

The encoder uses immutable model weights and one workspace per call, allocated
once and reused by every layer and head. `encode` retains only the final
output; `encode_layers` also retains embedding and intermediate outputs for
parity tests.

Execution is CPU code over the CPU backend's packed matrix kernels
(`core/src/cpu/kernels/dense.rs`: AVX-512, AVX2 or portable, chosen at run
time). Only visible positions are computed. Visible queries attend only to
visible keys, and buckets depend only on position differences, so visible rows
come out bit for bit the same whatever padding or masked IDs surround them.
Every masked position has the same hidden state: zero after the embedding,
then a uniform attention row over all positions, from upstream's finite mask
minimum. One shared row is computed for all of them. Per head, c2c, c2p and
p2c are products against keys and against only the relative rows the
sequence's distances reach, gathered by bucket. The shared-key relative projections depend on weights alone. They are made once
at load when all layers fit in 1 GiB, and otherwise per call for the reached
rows, with the same bits. Sealed `FAMILY_DEBERTA_V2` core bundles also run on
the CUDA, Level Zero, and Metal device backends (`docs/cuda.md`,
`docs/levelzero.md`, `docs/metal.md`), including F16 linear projections at
`TURBO_PRECISION_FASTEST` on CUDA with F32 accumulation,
LayerNorm, softmax, and relative-position terms. The Level Zero FASTEST
kernels exist in the core, but the server refuses `PRECISION_FASTEST` on
Level Zero until a real device receipt exists
(`docs/receipts/deberta-fastest-2921/README.md`).

## Threads and batches

Each encoder owns a pool of threads, made at load: `TURBO_CPU_THREADS` when
set, else one per processor the process may run on, as for a CPU session
(docs/cpu.md); `Encoder::with_threads` sets the count, 1 to 1024. `encode`
splits one sequence's products into tiles and its attention into heads,
each tile and head one task of the pool. `encode_batch` takes rows of IDs
and masks and runs each row as one task, on one thread, returning a result
per row; a row that fails fails alone. Every tile, head and row is computed
the same on any thread, so the bits do not depend on the thread count, on
the batch a row is in, or on which thread took it
(`core/tests/deberta_threads.rs`). Calls made at once on one encoder share
it: one takes the pool and the others run on their own thread, with the
same bits. A server that calls one encoder from several request threads
at once therefore gets the pool for one call at a time, and the other
calls run single-threaded; an encoder per worker, or `encode_batch`,
keeps the pool busy instead. LayerNorm, the embedding lookup and the masked row stay on the
calling thread.

Latency at DeBERTa-v3 shapes on synthetic weights, on one thread and on
every processor, one sequence a call and batches of 16:

```
cargo test --release --locked -p turbo --test deberta_speed -- --ignored --nocapture
```

## Configuration and package contract

`core/src/deberta/config.rs` defines the supported profile and named limits.
The converter accepts F32 safetensors for `deberta-v2` configuration with
`share_att_key=true`, both `c2p` and `p2c`, relative embedding LayerNorm,
GELU, no absolute input positions, and no type embeddings. It rejects
convolution, separate positional keys, differing embedding width, unsupported
attention-head width and recurrent `z_steps`. It does not reinterpret such
checkpoints as BERT or discard unsupported architecture settings.

Each required tensor must have the exact shape and finite values. Configurations,
token IDs (including padding IDs), mask lengths and context limits are checked
before indexing. Empty/all-masked sequences are errors. Hidden values for masked
query rows follow upstream behavior, including uniform attention when the whole
query row is masked; projection selection still excludes padding.

`bundle/src/deberta/mod.rs` converts tensor names to a canonical sorted F32
safetensors file. Prefix removal is explicit: `encoder.` for GLiNER2, `-` for
an unprefixed DebertaV2Model checkpoint. Conversion copies only encoder weights.
Other task heads remain in the source checkpoint and can be loaded explicitly
through `TokenPromptProjections::from_safetensors` when they are linear.

The package contains `deberta.json` and `weights.safetensors`. Metadata includes
format version, validated configuration, source repository, exact 40-character
revision, licence and weight SHA-256. It is a separate encoder package for the
Rust API, not an existing libturbo session manifest. The loader verifies the
digest before constructing an encoder. Metadata is limited to 64 KiB, weights
to 2 GiB. Conversion requires a new output directory and never overwrites an
existing package. A write failure leaves an incomplete directory; loading it
fails until the complete manifest and matching weights are present.

```
turbo-bundle deberta-convert encoder_config.json model.safetensors encoder. fastino/gliner2-base-v1 f9634218e53580c56edf0de97ca1a7d3f1c2354e Apache-2.0 native-encoder
turbo-bundle deberta-verify native-encoder
```

The caller obtains token IDs and masks, loads `PackageManifest::load`, calls
`Encoder::encode`, and passes visible positions to the token/prompt heads.
Future extraction tasks can share that single encoder result.

## Independent numerical reference

The fixture in `core/tests/fixtures/deberta` holds seeded random weights
(seed 20261028) under the tensor names of GLiNER2's DeBERTa-v3 encoder,
reduced to 2 layers, hidden width 32, 2 heads, intermediate width 48, 16
vocabulary rows and 16 relative rows. No value comes from a checkpoint:
until 2026-10-28 it held slices of `fastino/gliner2-base-v1`, which is now
local-only by its training data (docs/licences.md). This is a reduced
numerical fixture, not a usable checkpoint or evidence of extraction
quality.

The reference is Hugging Face Transformers 4.57.1 `DebertaV2Model` in evaluation
mode with CPU PyTorch. `provenance.json` records the seed and the reference
versions. `bundle/reference/deberta/build_fixture.py` reproduces the weights and expected
outputs; its adjacent requirements file pins the reference environment.
Install the CPU PyTorch wheel from its official CPU index, then the other
requirements, and run the script with a new output directory. Only fixture
production uses Python. Tests and inference are native Rust and offline.

Five sequences cover singleton input, bidirectional positions, padding,
noncontiguous masks and distances beyond the linear bucket region. Tests compare
embedding output, each encoder layer and linear token/prompt outputs, and allow
2e-5 for CPU numerical variation. This does not replace full-width, full-depth checkpoint validation
before shipping an extraction model. The next integration should add that
record plus tokenizer/prompt, span and schema-head parity.

Run:

```
cargo test --locked -p turbo --test deberta -- --nocapture
cargo test --locked -p turbo-bundle --test deberta
```

Boundary tests reject invalid dimensions, missing/truncated tensors, non-finite
weights, digest changes, unsupported profiles, bad token IDs, masks and projection
positions. Conversion is deterministic, package reload preserves encoder output,
and existing output directories remain untouched.
