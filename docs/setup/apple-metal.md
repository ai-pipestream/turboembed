# Apple silicon (Metal)

The `metal` backend runs on the GPU of Apple silicon Macs through Metal.
The host side is Objective-C++ compiled with the Xcode command line
tools; the kernels are carried in the library as source and compiled by
Metal for the GPU when a context is made. Backend reference:
[../metal.md](../metal.md).

## Prerequisites

- An Apple silicon Mac (M1 or later) on macOS 14 or later.
- The Xcode command line tools (clang, the macOS SDK, `xcrun`). Xcode
  itself and its offline `metal` compiler are not needed.
- Rust, through rustup, from an arm64 shell (not under Rosetta).

```
scripts/setup/metal.sh             # check
scripts/setup/metal.sh --install   # start Apple's installer for the command line tools
```

An Intel Mac, a Mac with an AMD GPU, or macOS before 14 lists its GPU,
reports its capability cell as UNSUPPORTED with the reason, and refuses
a context.

## Build

```
cargo build --release -p turbo --features metal
```

The library is `target/release/libturbo.dylib`; `turbo_version()`
returns `0.1.0 metal cpu`. The build fails on any target but macOS.

## A bundle

Any bundle with a `FORMAT_SAFETENSORS` artifact whose `backends` lists
`metal` (every recipe's `weights-f32`): see [bundles.md](bundles.md).
The reference container runs under Docker Desktop on the Mac, or make the
bundle on Linux and copy the directory over.

## Conformance

```
export TURBO_TEST_REQUIRE_METAL=1

TURBO_TEST_DEVICE=metal cargo test --release -p turbo --features metal --test conformance -- --nocapture

TURBO_TEST_BUNDLE=models/bundles/all-minilm-l6-v2 TURBO_TEST_DEVICE=metal \
    cargo test --release -p turbo --features metal --test conformance -- --include-ignored --nocapture
TURBO_TEST_BUNDLE=models/bundles/all-minilm-l6-v2 \
    cargo test --release -p turbo --features metal --test metal -- --include-ignored --nocapture
```

## Tiers

MODEL and EXACT compute in F32. FASTEST uses F16 operands and F32 sums
for eligible linear layers. In those layers, attention scores and the
product with V use F16 operands with F32 sums for head widths up to 128.
Wider heads use F32 attention. The residual stream, softmax (including its
running maximum and sum), layer normalization and pooling stay in F32.
DeBERTa-v2 refuses FASTEST with `TURBO_E_UNSUPPORTED_OPTION` (precision
field 3). Use EXACT for that family, or MODEL when its weights are
stored in F32.

If a finite linear weight overflows when converted to F16, its entire
encoder layer runs in F32 on the same Metal GPU. When any layer uses F16
linear kernels, `turbo_session_get_info` reports F16 (10) in
`compute_dtype`. With automatic kernel selection, if every encoder layer
needs F32, FASTEST reports F32 (12). Forcing an F16 linear kernel in
that case returns `TURBO_E_UNSUPPORTED_OPTION` (precision field 3).

Metal refuses MODEL for weights stored in F16 or BF16
(`TURBO_E_UNSUPPORTED_OPTION`, precision field 3). EXACT and FASTEST
widen them once to an F32 copy that they share, and FASTEST then
computes the model as it computes an F32 one, by the rules above. A
BF16 weight can be outside F16's range; an F16 weight cannot.

Embedding conformance follows the reported dtype. F16 requires cosine
similarity of at least 0.999 to the reference, with no absolute-error
limit. F32 requires at least 0.9999 and a largest absolute difference
of at most 1e-4.

The committed records for an M2 (`benchmarks/records/m2.metal.*`) cover
all-minilm-l6-v2 at each tier, measured against text-embeddings-inference
running on Metal on the same Mac.

## Environment

`TURBO_METAL_CHOICES` overrides kernel selection at session creation.
For example, `TURBO_METAL_CHOICES=linear=h64` forces an F16 linear kernel
for FASTEST. Leave the variable unset for automatic selection. A forced
kernel the session's precision does not allow (any `linear` item but
`linear=f32`, or any `attn` item, at MODEL or EXACT; `linear=f32` at
FASTEST) is refused with `TURBO_E_UNSUPPORTED_OPTION` (precision field
3); an item the backend does not know is `TURBO_E_INVALID_ARGUMENT`.
[../metal.md](../metal.md) (Kernel choices) lists the items.

## Limits

- Apple GPUs have no F64. Encoder sums that use F64 on the CPU use F32 on Metal.
- Hidden and intermediate widths must be multiples of 8; another model
  is refused at load.
- For models whose heads take the narrow attention kernel, `max_seq` is
  bounded by the GPU's threadgroup memory: about 8000 tokens.
- A session's scratch must fit one Metal buffer.

## Serving

`cargo build --release -p turbo-kserve --features metal`, then
[../grpc.md](../grpc.md). For GLiNER and GLiNER2 packages on Metal, see
[../gliner.md#device-and-precision-in-the-server](../gliner.md#device-and-precision-in-the-server).
