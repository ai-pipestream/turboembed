# GLiNER2 relation scorer

`turbo_relation::Gliner2Relations` runs the relation
extraction of a GLiNER2 checkpoint on the native DeBERTa-v3 encoder
(docs/deberta.md), with no Python, ONNX or external inference engine.
It is a `RelationScorer` for `ZeroShotRelationAnnotator` and also
extracts relations on its own, as the reference does.

The checkpoint is `fastino/gliner2-base-v1` at
`f9634218e53580c56edf0de97ca1a7d3f1c2354e` (Apache-2.0). The zoo lists it
as `fastino-gliner2-base-v1` and fetches it by digest; it is the
default relation scorer, but local-only by its training data (unreleased,
GPT-4o labelled; docs/licences.md, decision 2026-10-28): fetched from its
publisher only after the user accepts its card's terms, never bundled. GLiREL's checkpoints and code are CC BY-NC-SA 4.0
(docs/licences.md). The zoo lists `jackboyla/glirel-large-v0` as the
local-only `jackboyla-glirel-large-v0`, fetched only after the user runs
`turbo-zoo accept CC-BY-NC-SA-4.0`, and docs/glirel-relations.md runs it.

## What runs

The code is in `analysis/relation/src/gliner2/`, written from GLiNER2's
inference path (`fastino-ai/GLiNER2` at
`ca4f68235b50fe4c3ecf3876851d748fe4b15c6c`):

- `words`: GLiNER2's word splitter (URLs, e-mail addresses, handles,
  hyphen- or underscore-joined words, single characters), lower-cased,
  with byte offsets in the original text. Its classes and full lowercase
  mappings follow CPython 3.12 (Unicode 15.0), including its final-sigma
  rule. The splitter implements the reference's `re.IGNORECASE` pattern
  without a regular expression engine. The text
  gets a final `.` when it lacks sentence punctuation.
- `prompt`: a schema per relation label, `( [P] <label> ( [R] head [R]
  tail ) )`, joined by `[SEP_STRUCT]`, then `[SEP_TEXT]` and the words,
  each element tokenized on its own with the checkpoint's SentencePiece
  model; no `[CLS]` or `[SEP]`.
- `heads`: the count head on each label's `[P]` vector; the
  `count_lstm_v2` query head (a GRU over position rows from each `[R]`
  vector, two post-norm transformer layers of width 128 across the two
  fields, an MLP); the `SpanMarkerV0` span head over each word's first
  subword, factored as the reference's `score_queries` factors it.
- Decoding: for each instance, the head and the tail are each the span
  of highest score (the logistic of the logit) at or above the
  threshold, ties to the earliest start and then the shortest; an
  instance with both is a relation.

As a scorer, a pair of mentions scores, under a label, the best over
the label's instances of the lower of its head span's and its tail
span's scores. A mention that is not a run of whole words no longer than
the checkpoint's `max_width` (8) scores 0. Each scorer pass checks the full
prompt (text, labels, and special tokens) against the encoder's
`max_sequence` (512 subwords for this checkpoint) and returns
`RelationError::OverLimit` (`encoder max_sequence`) if it is too long.

`ZeroShotRelationAnnotator` skips scoring when no candidate pairs qualify.
Each `RelationLabel` (and gRPC `OpenRelationLabel`) may carry an optional RFC
3987 absolute concept `iri` and `scheme` identifier, which are validated before
scoring, copied onto every produced `Relations` row, `Edges<Entities, Entities>`
tag set, `Evidence<Relations>` record, and typed `RelationAnnotation`, and keep
identically named relation labels from different schemes distinct. Domain and
range constraints match either an entity's kind name or its concept `iri`.
When `within_sentence` is true and a `Sentences` layer is present, an
overflow triggers retries only for sentences with candidate pairs. If a
sentence prompt is still too long, the annotator recursively halves its
label list. The overflow fails the step with `OverLimit` (`TURBO_E_CAPACITY`
in the gRPC step failure) if sentence retries are unavailable or if a
one-label sentence prompt still exceeds the limit. A split-label prompt can
score a pair differently from one pass with all labels.

### Checking ambiguous predictions in long documents

When GLiNER2 has to read a sentence in isolation, it can miss a clue in
the next sentence. In Chapter I of *Pride and Prejudice*, for example,
the comparison of Lizzy with Jane and Lydia is followed by a reference
to Lizzy’s sisters.

During sentence retries, the annotator checks positive predictions in
questions and pairs that pass the requested thresholds and kind constraints
for more than one label, in either direction. It scores the same pairs and
labels once more with one adjacent sentence. For a question, it uses the
preceding sentence when available. A reply can repeat the premise without
confirming it. For other sentences, or a question at the start of the
document, it chooses the neighbor with fewer entity mentions, preferring
the preceding sentence on a tie and skipping neighbors with two or more
mentions. Only the original sentence supplies candidate endpoints.

For each affected prediction the lower of the two scores must meet the
original threshold. Symmetric labels accept support in either direction.
Extra context can remove a prediction but cannot add one. If no neighbor
qualifies or the wider prompt exceeds the encoder limit, the original
sentence scores stand. Other inference errors still fail the step.

This check can cost one extra model pass per ambiguous sentence. It does
not apply to documents that fit in a single pass, to the standalone
GLiNER2 decoder, or to GLiREL. The remaining links are model predictions
and can still be wrong.

## Conversion, packaging and loading

`turbo-bundle gliner2-convert <encoder-config.json> <gliner2_config.json>
<model.safetensors> <added_tokens.json> <spm.model> <repo> <revision>
<license> <new-dir>` converts a GLiNER2 checkpoint in pure Rust into a
self-contained package carrying:

- `encoder/`: the native DeBERTa-v3 encoder (`deberta.json`,
  `weights.safetensors`).
- `encoder-bundle/`: the sealed `FAMILY_DEBERTA_V2` core encoder bundle
  carrying the exact same weights, SentencePiece tokenizer (`spm.model`)
  with GLiNER2's special tokens, and pure-Rust reference output.
- `encoder-seal.json`: binds `encoder/` and `encoder-bundle/` artifacts by
  SHA-256 and provides structured room for device-specific encoder
  artifacts (such as OpenVINO IR at fixed shapes or Hailo HEF per target).
- `model.safetensors`, `spm.model`, `added_tokens.json` and `config.json`.

For `fastino/gliner2-base-v1` revision
`f9634218e53580c56edf0de97ca1a7d3f1c2354e`, append
`--upstream-tokenizer /path/to/tokenizer.json` to the conversion command
to use the publisher's fused unknown ID in relation and schema prompts.
Use the [tokenizer from that checkpoint](https://huggingface.co/fastino/gliner2-base-v1/blob/f9634218e53580c56edf0de97ca1a7d3f1c2354e/tokenizer.json).
Conversion and loading check its SHA-256, the head checkpoint, and the raw
SentencePiece model. The converter writes the publisher bytes alongside
a wrapped `config.json`. Older readers reject the wrapped configuration.
The opt-in covers unknown-piece emission only. The core encoder bundle
and packages converted without the option keep raw SentencePiece behavior.

On filesystems that support hard links, the native and bundle weights can
share one file. In-place edits through either path affect both. Preserve hard
links when copying the package to retain the disk savings.

`turbo-bundle gliner2-verify <directory>` validates all digests, head
tensors and the embedded `encoder-bundle/` and `encoder-seal.json`
against `encoder/`.

`Gliner2Relations::open_package_on(package, options)` (and
`open_package(package)` for `EncoderOptions::default()`) loads both heads
and the embedded core encoder bundle from the single package directory.
`Gliner2Relations::load(encoder_package, checkpoint, id, revision)` also
remains available for legacy two-directory checkpoints. Only
`counting_layer: count_lstm_v2` and `token_pooling: first` are read; any
other configuration is refused by name.

## On a device and in the server

`turbo-kserve` serves GLiNER2 packages from a single `--model bundle=` path
across CPU, CUDA, Level Zero, Metal, Hailo and Intel NPU when
`encoder-bundle/` is present and has an encoder for that backend; legacy packages without `encoder-bundle/` run on the CPU encoder at
F32 and refuse other devices. See
[Device and precision in the server](gliner.md#device-and-precision-in-the-server).
`turbo-bundle npu-encoder` adds the NPU's encoder to a package, which then
reads at most 256 tokens a pass, prompt included
([On an Intel NPU](gliner.md#on-an-intel-npu)).

In the Rust library API, `Gliner2Relations::open_package_on` opens the
embedded `FAMILY_DEBERTA_V2` core bundle on the device `EncoderOptions`
names (cpu, cuda, levelzero, metal, hailo, npu), checking `encoder-seal.json` and
requiring tensor-for-tensor equality with `encoder/`. A missing backend
artifact returns `TURBO_E_UNSUPPORTED_OPTION` naming the backend; any
weight mismatch is refused as invalid. Only the rows the heads read come
back from the device, as one-token ranges of the range write: each word's
first subword and the label markers. On CUDA and Level Zero, `count_pred`, the
`count_lstm_v2` GRU and two-layer query transformer, boundary MLPs and
factored span scoring execute on that GPU (`turbo::device::gliner2`,
`recurrent_device()`, `heads_device()`,
`docs/receipts/device-heads-2924/README.md`,
`docs/receipts/device-heads-2924/b70-levelzero.md`), cutting a 257-word,
16-label pass on an RTX 4080 SUPER from 87.8 ms to 13.9 ms at p50 (largest
scaled logit difference 9.4e-6 against the CPU encoder). On Metal, Hailo
and NPU the heads stay on the host. `execution()` names where the encoder ran.
`DebertaEncoder::open_bound` and `Gliner2Relations::load_with` remain
available when passing an external conformance bundle built from
`bundle/recipes/gliner2-base-v1-encoder.json`.
`analysis/relation/tests/device.rs` holds a device to the CPU encoder over
`testdata/tiny-deberta-bundle`, with every count equal and every logit
within 1e-4. On Metal (Apple M2) these tests and the real checkpoint's
pass at `model` and `exact`; the figures are in
docs/receipts/gliner2-metal-920.

## Parity

`analysis/relation/reference/gliner2/build_fixture.py` (pinned in its
`requirements.txt`) writes both fixtures; only fixture production uses
Python.

- `analysis/relation/tests/gliner2_reduced.rs`: seeded random weights in the
  checkpoint's shapes, the encoder core/tests/fixtures/deberta's and the heads
  at width 32 (no checkpoint value), on fixed token sequences, against
  GLiNER2's own layer classes: count logits, counts, queries and span
  logits within 2e-5. It runs in every test run.
- `analysis/relation/tests/gliner2_real.rs`: the full checkpoint, fetched through the zoo
  and packaged on first use, against GLiNER2's `extract_relations` on
  three texts: identical input ids and instance counts, the same
  relations with the same byte offsets, confidences within 1e-4; then the
  scorer behind the annotator, with the model in the evidence. It is
  ignored by default for its 834 MB download:
  `cargo test --release -p turbo-relation --test gliner2_real -- --ignored`.

## Speed

Single-threaded, release, one pinned core. The reference is GLiNER2 on
torch 2.14.1 CPU with one thread.

The heads by themselves, measured the same way in both: the reference's
`count_pred`, `count_embed` and the span head's `score_queries` timed
around each call during `extract_relations`; the native span
projections, count and query heads and span logits on a stored encoder
output. Best of 7 rounds of 5, repeated three times in alternating
order. Every row is from the timing machine (x86_64, Zen 5, AVX-512, a
128 MB L3 cache):

| per text | reference heads | native, AVX-512 | native, AVX2 |
|---|---|---|---|
| the three parity texts (37 to 50 subwords) | 10.4 to 10.5 ms | 3.6 to 3.8 ms (0.34 to 0.37x) | 6.0 to 6.7 ms (0.57 to 0.63x) |
| a 42-word text, 3 labels | 18.0 to 18.1 ms | 7.5 to 7.8 ms (0.42 to 0.44x) | 13.5 to 13.6 ms (0.75x) |

The AVX2 column is the native AVX2 kernel with AVX-512 switched off,
against torch still on AVX-512. A cache this large flatters code that
rereads weights. On a second x86_64 machine with AVX-512 and a smaller
cache, timing GLiNER2's head classes directly at the same shapes, the
same heads run at 0.88 to 0.98x the reference with AVX-512 and 1.03 to
1.1x with AVX2.

The timings above and below are historical measurements of the earlier
head implementation. They have not been rerun for the buffer-reuse change.
Current projections (`analysis/relation/src/projection.rs`) use shared
`turbo::cpu::Matrix` panels and handle partial rows without padded input
copies. The last span layer folds into every query of a relation in one
pass over its weights.

End to end, on the same machine and core, with the same method:
`extract_relations` against `Gliner2Relations::extract` on the three
parity texts, the reference's encoder timed with hooks around its module
and ours on its own:

| per text | reference | native | ratio |
|---|---|---|---|
| end to end | 196.7 to 196.9 ms | 41.0 to 41.7 ms | 0.21x |
| encoder | 185.2 to 185.5 ms | 36.8 to 36.9 ms | 0.20x |
| everything else (tokenization, heads, decoding) | 11.4 to 11.8 ms | 4.1 to 4.8 ms | 0.36 to 0.41x, each round with its own reference |

The native encoder, which computes only the visible positions
(docs/deberta.md), is about nine tenths of the native time.

## Reusing head buffers

`heads::Heads` exposes `spans_into`, `queries_of_into` and
`logits_all_into` with caller-owned `turbo_relation::Scratch` and output
storage. Retain them between calls to reuse projection capacity. A span
output can start as `heads::Spans::default()`; fill it with `spans_into`
before scoring it. The allocating methods remain available.

The ordinary relation pass reuses scratch and query storage across labels,
and it and the allocating methods leave their scratch to the next call. A
projection of at least 8 Mi multiply-adds is split over up to four threads,
fewer when `TURBO_CPU_THREADS` says so. On a Raspberry Pi 5 (stage_profile,
medians of 20) that takes the span projections of 65 words from 76.5 to 26.4
ms and a call with their 4 labels from 417 to 371 ms, and a call with 257
words and 16 labels from 1,968 to 1,757 ms. Its projections use
`turbo::cpu::Matrix`, including partial tiles, without padded input copies.
The `reused_head_buffers` test checks warmed span and logit execution,
including empty and shorter inputs. Recurrent and attention temporaries in
query construction remain local allocations, and returned per-label scores
still own their storage. This change does not claim an allocation-free
end-to-end encoder request.
