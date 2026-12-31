# GLiREL relation scorer

`turbo_relation::GlirelRelations` runs GLiREL's zero-shot
relation classification on the native DeBERTa-v3 encoder
(docs/deberta.md), with no Python, ONNX or external inference engine. It
is a `RelationScorer` for `ZeroShotRelationAnnotator`, and it also
predicts relations on its own, as the reference does. GLiNER2
(docs/gliner2-relations.md) is the default relation scorer; GLiREL is an
opt-in.

The checkpoint is `jackboyla/glirel-large-v0` at
`40a523e12a8432d6da364cf2a195a28755ff04d3`, CC BY-NC-SA 4.0
(docs/licences.md). Nothing in this repository ships, bundles or
redistributes it or anything converted from it. The zoo lists it as the
local-only `jackboyla-glirel-large-v0` and fetches it from its
publisher's address only after the user has run `turbo-zoo accept
CC-BY-NC-SA-4.0`. Its tokenizer is `microsoft/deberta-v3-large`'s
`spm.model` (MIT), listed as `microsoft-deberta-v3-large-tokenizer`
with the base model's `config.json`.

## From the checkpoint to a package

The checkpoint is a `torch.save` file (`pytorch_model.bin`).
`turbo-bundle glirel-convert <pytorch_model.bin> <config.json>
<spm.model> <repo> <revision> <license> <new-dir>` reads it as data and
writes a package:

- `encoder/`: the DeBERTa-v3-large encoder as a native package. Its
  configuration is the base model's `config.json` with the vocabulary
  the checkpoint resized it to (128,005 rows).
- `encoder-bundle/`: the sealed `FAMILY_DEBERTA_V2` core encoder bundle
  carrying the exact same weights, SentencePiece tokenizer (`spm.model`)
  with GLiREL's added special tokens, and pure-Rust reference output.
- `encoder-seal.json`: binds `encoder/` and `encoder-bundle/` artifacts by
  SHA-256 and provides structured room for device-specific encoder
  artifacts (such as OpenVINO IR at fixed shapes or Hailo HEF per target).
- `heads.safetensors`: every other tensor, under its checkpoint name.
- `glirel.json`: the repository, revision and licence; the SHA-256 of
  `pytorch_model.bin`, recorded as the relations' provenance; the
  digests of the heads and of the `spm.model` the package was written
  with; and the ids of `[CLS]`, `[SEP]` and `[REL]`.

On filesystems that support hard links, the native and bundle weights can
share one file. In-place edits through either path affect both. Preserve hard
links when copying the package to retain the disk savings.

`turbo-bundle glirel-verify <directory>` validates all digests, head
tensors and the embedded `encoder-bundle/` and `encoder-seal.json`
against `encoder/`.

The reader (`bundle/src/torch/`) takes only `torch.save`'s zip form, with
stored entries and each entry's CRC-32 checked. It reads `data.pkl` with
a stack machine that runs no code: it accepts 23 opcodes and five
globals (`collections.OrderedDict`, `torch.FloatStorage`,
`torch.HalfStorage`, `torch.BFloat16Storage`, and
`torch._utils._rebuild_tensor_v2`), and it builds only a dict of
contiguous F32, F16, or BF16 tensors from them. What it copies through the pickle's memo is charged against a budget of 65,536 values, and values nest at most 32 deep, so a pickle that doubles a tuple at every level is refused before it grows. Every offset the archive gives is checked before it is added to or read at. Anything else is refused by name: the
non-zip format, another global or opcode, another dtype, or a tensor
outside its storage. `turbo-bundle torch-convert` writes the same
tensors as one safetensors file. On the real checkpoint, all 420 tensors
equal what `torch.load(weights_only=True)` gives.

GLiREL's tokenizer adds `[FLERT]` as a special token, then `[REL]`,
`[E]` and `[/E]`, after the SentencePiece pieces and `[MASK]`. The
converter checks that the checkpoint's vocabulary is exactly that long,
and takes `[REL]` from that position.

## What runs

The code is in `analysis/relation/src/glirel/`, written from GLiREL's
inference path (`jackboyla/GLiREL` at
`1f485a268c2144cdc0221bcf0b24152f93c0a155`):

- `words`: the text's words, as Python's `re` matches
  `\w+(?:[-_]\w+)*|\S`. A word character is a letter, a number or `_`.
  Marks and joiners are words of their own. Case is kept. The classes
  are CPython 3.12's, which carries Unicode 15.0
  (`turbo_unicode::python`): a letter or number assigned since is a
  word of its own, as it is for the reference.
- `prompt`: `[CLS]`, `[REL] <label>` for each label, `[SEP]`, the words
  and `[SEP]`. Each label and each word is tokenized on its own, and
  each is read at its first subword.
- `heads`: `token_rep_layer.projection` (1024 to 768) on the rows read;
  a bidirectional LSTM (384 per direction) over the words; each label is
  the prompt MLP on the mean of its `[REL]` row and its label row; each
  entity is `SpanMarkerV1` on its first and last word; each ordered pair
  of entities is the pair MLP on the two. The pair layer's first matrix
  splits into head and tail columns, applied once per entity, and its
  last folds into each label.
- A pair's score for a label is the logistic of the dot product of the
  pair and the label. `extract` returns, for every ordered pair of
  distinct entities, each label scoring above the threshold.

As a scorer, a mention scores 0 if its span does not start where a word
starts and end where a word ends. The text is limited to GLiREL's
`max_len` (512 words) and to the encoder's `max_sequence` (512 subwords),
and fails with the limit named.

## On a device and in the server

`turbo-kserve` serves GLiREL packages (`glirel.json`) from a single `--model`
`bundle=` path or `LoadBundle` across CPU, CUDA, Level Zero and Metal
when `encoder-bundle/` and `encoder-seal.json` are present. A Hailo also
needs the encoder compiled to a HEF. No GLiREL encoder has one yet and none
has run there, so `device=hailo[:N]` is refused with
`TURBO_E_UNSUPPORTED_OPTION` naming the backend. `device=npu[:N]` is refused
too: exported for the Intel NPU, GLiREL's encoder runs faster than on the
CPU, and about one row in a thousand misses the accuracy limits
([npu.md](npu.md#other-encoders-and-512-tokens)). Legacy packages
without `encoder-bundle/` run on the CPU encoder at F32 (`device=cpu` or
`device=select`) and refuse any explicit non-CPU device with
`TURBO_E_UNSUPPORTED_OPTION`. See
[Device and precision in the server](gliner.md#device-and-precision-in-the-server).

In `AnalyzeDocumentProgressive`, `turbo:zero-shot-relations` scores the
document's default `Entities` layer using whichever `TASK_RELATION` package
`relation_model` names: either a served GLiNER2 package or a served GLiREL
package. Sharing one step and one request schema keeps downstream graph
consumers invariant: both scorers take pre-identified entity mentions and
caller relation labels, and both write `Relations`,
`Edges<Entities, Entities>` and `Evidence<Relations>` with the package's
`ModelRef` and `Execution` provenance.

A sealed GLiREL package pools `sessions` sibling encoder sessions via
`GlirelRelations::with_sessions(sessions)` and bounds prompts by `max_seq`
(`Capabilities` `context_limit` and `schema.max_prompt_subwords`,
`ModelMetadata` `session_info.max_seq`, against `model_info.max_seq`) and by
GLiREL's word ceiling (`schema.max_words`, 512). Because each relation pass
encodes one prompt row, `max_batch` takes `0` or `1` and refuses values over
`1` with `TURBO_E_UNSUPPORTED_OPTION`. `Capabilities` and `ModelMetadata`
report read-back placement: `encoder` on the chosen device, and
`recurrent` (word BiLSTM) and `heads` where the model reports them
(`recurrent_device()`, `heads_device()`), as described below.

Non-commercial and accept-first GLiREL checkpoints such as
`jackboyla/glirel-large-v0` (`CC-BY-NC-SA-4.0`, `CLASS_LOCAL_ONLY`) are gated
before weights load: `turbo-kserve` inspects `glirel.json`, `deberta.json`
under `encoder/`, and `manifest.json` under `encoder-bundle/`, and refuses any
accept-first licence with `TURBO_E_INVALID_STATE` (`FAILED_PRECONDITION`)
unless the user has accepted it in the catalog or zoo home, or accepts it
at startup (`--accept-terms`) or for this load (`accept_licences`).
The user is `LoadBundleRequest.user` on `LoadBundle` and the start user
for `--model` and `--config` entries (`--catalog-user USER` or
`TURBO_KSERVE_CATALOG_USER`, else `$USER` or `$USERNAME`).
Permissive GLiREL packages (`Apache-2.0`, `MIT`) load without a catalog or
user.

In the Rust library API,
`GlirelRelations::open_package_on(package, options)` (and `open_package`
for `EncoderOptions::default()`) opens the embedded `encoder-bundle/` on
the device `EncoderOptions` names (cpu, cuda, levelzero, metal), checking
`encoder-seal.json` and requiring tensor-for-tensor equality with
`encoder/`. A missing backend artifact returns `TURBO_E_UNSUPPORTED_OPTION`
naming the backend; any weight mismatch is refused as invalid.
`DebertaEncoder::open_bound` and `GlirelRelations::load_with` also remain
available when passing an external conformance core bundle (such as one
built from `bundle/recipes/glirel-large-v0-encoder.json`). Only the rows
the heads read come back from the device, as one-token ranges of the range
write: each word's first subword and the label markers. On CUDA and Level Zero, projection,
the word-level BiLSTM, prompt MLP, entity `SpanMarkerV1` and factored
pair-by-label scoring execute on that GPU (`turbo::device::glirel`,
`recurrent_device()`, `heads_device()`,
`docs/receipts/device-heads-2924/README.md`,
`docs/receipts/device-heads-2924/b70-levelzero.md`), cutting a 257-word,
32-entity (992-pair), 16-label extraction on an RTX 4080 SUPER from 61.5 ms to
20.1 ms at p50 (largest scaled logit difference 6.6e-6 against the CPU
encoder). On Metal the word BiLSTM runs on that GPU through
`turbo::device::lstm` while projections and pair scoring stay on the host.
`execution()` names where the encoder ran.

The bundle is made locally and is not shipped. `analysis/relation/tests/device_real.rs`
(ignored; `GLIREL_BUNDLE`, `GLIREL_PACKAGE`, `GLIREL_SPM`,
`TURBO_TEST_DEVICE`) holds the device to the CPU encoder of the package's
`encoder/` DeBERTa package, to which the bundle is bound, and times both.

## Parity

`analysis/relation/reference/glirel/build_fixture.py`, pinned in its
`requirements.txt`, writes both fixtures. Only fixture production uses
Python. It loads the checkpoint with `weights_only=True` and never
fetches the base model's weights.

- `analysis/relation/tests/glirel_reduced.rs`, run every time, uses a
  fixture of seeded random weights. It holds no GLiREL or DeBERTa value,
  so the repository holds none of the non-commercial weights. Against
  GLiREL's own `LstmSeq2SeqEncoder`, `RelRepLayer` and prompt MLP, the
  projected rows, LSTM rows, entities, label representations and pair
  logits agree within 2e-5.
- `analysis/relation/tests/glirel_real.rs` (`#[ignore]`, release) runs
  the full checkpoint, through the zoo once the licence is accepted, or
  from `TURBO_GLIREL_CHECKPOINT`, checked against the index's digest.
  Against GLiREL's `predict_relations` on three texts, the words and
  input ids are identical, every ordered pair's logit for every label
  agrees within 1e-4, and the relations above 0.5 are the same, with
  scores within 1e-4. The word splitter is also checked against
  Python's `re` on marks, joiners, numbers and joined words, and its
  word and whitespace classes against CPython 3.12's for every scalar.

## Speed

Single-threaded on the x86_64 timing machine (Zen 5, AVX-512), release,
one pinned core, on the three parity texts (5, 5 and 4 entities; 20, 20
and 12 ordered pairs). Best of 7 rounds of 5, three rounds alternating
between the reference and native. The reference is GLiREL's
`predict_relations` on torch 2.14.1 CPU with one thread, its encoder
timed with hooks around the module.

| per text | reference | native | ratio |
|---|---|---|---|
| end to end | 624.5 to 628.7 ms | 106.5 to 106.9 ms | 0.17x |
| of which the reference's encoder | 607.6 to 611.7 ms | | |

## Reusing head buffers

`heads::Heads` keeps its projections packed with `turbo::cpu::Matrix`.
Callers retaining head intermediates can keep a `turbo_relation::Scratch`
and output vectors, then use `project_into`, `lstm_into`, `entities_into`,
`types_into` and `logits_into`. These methods resize existing storage and
reuse its capacity. Scratch belongs to the caller, so concurrent requests
use separate scratch while sharing immutable heads. The allocating methods
remain available for callers that want an owned result immediately.

The ordinary relation pass reuses scratch across its head stages, and it and
the allocating methods leave it to the next call. A projection of at least
8 Mi multiply-adds is split over up to four threads, fewer when
`TURBO_CPU_THREADS` says so. The
`reused_head_buffers` test checks warmed LSTM, entity and pair-logit calls
with changing row counts, including empty inputs. This is an allocation
check on the stored reduced reference fixture, not a throughput claim for
a released checkpoint or an allocation-free encoder request.
