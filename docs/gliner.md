# Native GLiNER span extraction

`turbo-gliner` adds the entity-schema portion of
GLiNER extraction using the native DeBERTa-v3 and mDeBERTa-v3 encoder. It supports the
Apache-2.0 `urchade/gliner_small-v2.1` checkpoint at
`4e091416cf7c3481db542c2a3d26156916f3a47f` (`urchade-gliner-small-v2.1` with
`microsoft-deberta-v3-small-tokenizer` in the zoo), the medium and large English
v2.1 checkpoints with the same markerV0 profile, and the multilingual
Apache-2.0 `urchade/gliner_multi-v2.1` checkpoint at
`443d26d654e0324125a96bebd8e796c14ff2efe6` (`urchade-gliner-multi-v2.1` with
`microsoft-mdeberta-v3-base-tokenizer` in the zoo). The converter also accepts
the small, medium and large `gliner-community` v2.5 markerV0 checkpoints.
These checkpoints are local-only by their training data (text from The Pile):
the zoo fetches the
registered checkpoints from their publisher after the user accepts the dataset
page's terms, and never bundles them (decision 2026-10-28). See `docs/licences.md`.
No encoder attention or matrix-multiplication loop is changed here.

`turbo-kserve` loads GLiNER and GLiNER2 packages on CPU, CUDA, Level Zero,
Metal and Hailo from a single `bundle=` path using the package's embedded
`encoder-bundle/` subdirectory; see
[Device and precision in the server](#device-and-precision-in-the-server)
and [Progressive serving](#progressive-serving). Legacy packages without
`encoder-bundle/` continue to run on the CPU encoder only.

`Model::new` takes the CPU encoder. `package::Manifest::open_package_on`
(and `Model::open_on` when an explicit bundle directory is supplied) takes
the encoder as a sealed `FAMILY_DEBERTA_V2` core bundle instead, through
the backend table, on the device `EncoderOptions` names: cpu, cuda,
levelzero or metal. One run a window, and only the rows the heads read
come back: a one-token range at each `<<ENT>>` marker and each word's first
subword, through the range write, unnormalized, as SaT reads its tokens. On
CUDA and Level Zero the projection, prompt MLP, word-level BiLSTM, boundary
MLPs, factored span scoring and threshold candidate compaction run on that GPU
(`turbo::device::gliner`, `Model::heads_device`), leaving only packing and
greedy interval resolution on the host. On Metal the recurrent word-level
BiLSTM runs on that GPU (`turbo::device::lstm`, `Model::lstm_device`), while
linear projections, span scoring, packing and decoding stay on the host; the
longest sequence is the session's, and `Model::execution` names where the
encoder ran.
`analysis/gliner/tests/device.rs` holds a device to the CPU encoder on
`testdata/tiny-deberta-bundle` (every logit within 1e-4, and 1e-3 of its
input's largest, the packed ids and decoded entities the same): on the Arc
Pro B70, the RTX 4080 SUPER and the Apple M2 the largest difference is under
1e-10, at MODEL and EXACT (on the M2 8.7e-11, the encoder rows within 7.2e-7).
The same file runs windows of several lengths as the rows of one run
against the same windows one a run (`Model::score_batch`,
`Model::score_packed`), every logit within the same bounds. The heads
fixture's logits are under 0.02 and all over the threshold, so which of
two overlapping candidates the decode keeps can turn on a difference far
under the bound; the entities of a run are therefore held to a decode
the single windows' logits allow, each candidate left out having lost to
a kept one over it that scored no lower within twice the window's
largest difference, which is the same entities wherever no two
overlapping candidates are that close.

### Embedded sealed core encoder bundle

`turbo-bundle gliner-convert` writes the package's sealed
`FAMILY_DEBERTA_V2` core encoder bundle into the fixed `encoder-bundle/`
subdirectory beside `encoder/`, in pure Rust with no Python or container
step, along with `encoder-seal.json`:

- `encoder/`: the native DeBERTa-v3 package (`deberta.json`, `weights.safetensors`).
- `encoder-bundle/`: the sealed `FAMILY_DEBERTA_V2` core bundle carrying
  the exact same tensor weights (`model.safetensors` under `weights/`),
  tokenizer (`spm.model` under `tokenizer/`), `config.json`, `manifest.json`
  and pure-Rust reference output (`cases.json` and `output.f32` under
  `reference/`).
- `encoder-seal.json`: binds `deberta.json` and `weights.safetensors` in
  `encoder/` with `manifest.json` in `encoder-bundle/` by SHA-256 and
  records each sealed encoder artifact (`format`, `backends`, `target`,
  `fixed_seq`, `fixed_batch`, `sha256`), leaving structured room for
  device-specific encoder artifacts such as OpenVINO IR at fixed shapes
  or Hailo HEF per target alongside the portable safetensors artifact.

On filesystems that support hard links, the native and bundle weights can
share one file. In-place edits through either path affect both. Preserve hard
links when copying the package to retain the disk savings.

`package::Manifest::open_package_on` opens the embedded core bundle from
`encoder-bundle/` (and `package::Manifest::open_on` accepts an external
core bundle directory), checking `encoder-seal.json` and verifying that
every tensor in the core bundle matches `weights.safetensors` in `encoder/`
byte for byte. Any mismatch, even in a single tensor, is refused as invalid. A
package lacking an artifact for the requested backend is refused with
`TURBO_E_UNSUPPORTED_OPTION` naming that backend.

`turbo-bundle gliner-verify <directory>` validates both the package and its
embedded `encoder-bundle/` and `encoder-seal.json` against `encoder/`.
Reference recipes in `bundle/recipes/gliner-small-v2.1-encoder.json` still
build standalone conformance bundles against the pinned reference container
for core conformance testing.
`analysis/gliner/tests/real_device.rs` (ignored; `GLINER_PACKAGE`,
`GLINER_ENCODER_BUNDLE`, `TURBO_TEST_DEVICE`) holds the device to the
package on the CPU (packed ids identical, every logit and row within 1e-4, decoded
entities alike but for candidates within that of the threshold) and times
`score_packed` on both, interleaved. Its third test opens the package's own
`encoder-bundle/` on the device with eight rows a run and with one, and
holds nine inputs of several lengths scored eight a run to the same
inputs scored one a run: every logit within 1e-4 and the decoded
entities the same, with the same allowance at the threshold. Two more
take short documents of one window each: one holds `annotate_batch` at
eight rows a run across documents to `annotate` on each document at one
row a run, with the same bounds, and one times a batch of `GLINER_DOCS`
such documents (64 when unset) through `annotate_batch` at one row a run
and at eight, interleaved. On an NPU (`TURBO_TEST_DEVICE=npu`, no
`GLINER_ENCODER_BUNDLE`, a package `turbo-bundle npu-encoder` wrote) the
limits are those of F16: logits within 4e-2, rows within 0.025 with a
cosine of at least 0.99999, and texts longer than the frame are cut to
it. Its first test fails there on the row limit
([On an Intel NPU](#on-an-intel-npu)). `server/tests/gliner_npu_served.rs` (ignored) serves such packages on
the NPU, holds the entities and relations of its responses to the CPU's,
and times each device alone.

Receipts of 2026-10-26, at commit `beb41c4369022f7a05b59060095f904fde21210f`,
release builds, the converted package against the same package over the
sealed encoder bundle. Parity is five consecutive runs at each precision on
each device:

```
GLINER_PACKAGE=<package> GLINER_ENCODER_BUNDLE=<bundle> TURBO_TEST_DEVICE=levelzero TURBO_TEST_REQUIRE_LEVELZERO=1 \
    TURBO_TEST_PRECISION=model cargo test --release --locked -p turbo-gliner --features turbo/levelzero \
    --test real_device the_real -- --ignored --nocapture
```

(`cuda`, `TURBO_TEST_REQUIRE_CUDA=1` and `--features turbo/cuda` on the
RTX 4080 SUPER; `exact` likewise.) Every run passed, and the five gave the
same figures, so the minimum and the maximum are equal:

| Device | Precision | Runs | Marker and first-subword rows, largest difference | Lowest cosine | Logits, largest difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Arc Pro B70 | MODEL, EXACT | 5 each | 3.4e-5 | 1.000000000 | 5.1e-5 |
| RTX 4080 SUPER | MODEL, EXACT | 5 each | 4.8e-5 | 1.000000000 | 5.7e-5 |
| Apple M2 (metal) | MODEL, EXACT | 20 each | 3.4e-5 | 1.000000000 | 6.1e-5 |

The packed ids and the decoded entities were the same in every run.

Timing is `real_checkpoint_timing` (`GLINER_REPS=50`, the same features,
`real_checkpoint_timing` in place of `the_real`): `score_packed`, and the
encoder alone (`Model::states`, the rows the heads read), on the package's
CPU encoder and on the device, interleaved, 50 timed runs each after one
untimed; milliseconds, min / p50 / mean / p99. The difference between a
column's call and its encoder is the heads (projection, BiLSTM, span
scoring), which run on the host on both sides: on the device they are most
of a call past 64 words.

Arc Pro B70 (levelzero), host AMD Ryzen 9 9950X (16 cores, 32 threads). No
build or test process in the CI runner containers that mount the device,
before or after. Another client held the render engine about 55% busy and
none other the compute engines; GPU clock median 2800 MHz, at most 66 C.
The host's load average was 21 to 38, so the CPU columns, and every ratio
to them, ran under load.

| Words, labels (tokens) | CPU call | CPU encoder | levelzero call | levelzero encoder |
| --- | ---: | ---: | ---: | ---: |
| 64, 4 (75) | 31.7 / 37.7 / 38.1 / 47.4 | 15.1 / 17.8 / 18.1 / 25.8 | 30.3 / 35.7 / 35.7 / 44.2 | 30.1 / 35.6 / 35.3 / 45.0 |
| 64, 32 (131) | 39.5 / 53.3 / 54.0 / 74.6 | 19.0 / 27.8 / 29.5 / 45.7 | 26.1 / 32.8 / 34.5 / 51.3 | 13.6 / 36.5 / 34.7 / 48.6 |
| 128, 4 (139) | 66.2 / 89.3 / 89.7 / 146.9 | 18.0 / 27.9 / 28.0 / 51.5 | 47.6 / 83.9 / 81.4 / 133.5 | 3.2 / 6.0 / 8.0 / 20.8 |
| 128, 32 (195) | 66.5 / 89.3 / 93.5 / 172.5 | 22.4 / 35.7 / 35.6 / 64.0 | 55.4 / 82.3 / 83.9 / 147.1 | 4.3 / 10.8 / 10.4 / 23.2 |
| 384, 4 (395) | 243.2 / 329.0 / 328.8 / 412.2 | 72.5 / 113.7 / 119.0 / 192.4 | 188.5 / 220.6 / 232.1 / 350.8 | 9.1 / 27.3 / 30.0 / 70.4 |
| 384, 32 (451) | 211.0 / 275.3 / 296.9 / 426.2 | 56.4 / 95.4 / 110.3 / 202.0 | 172.9 / 229.7 / 230.6 / 320.3 | 21.6 / 55.1 / 51.6 / 77.9 |

At 64 words the device encoder is unexplained: its p50 is about the whole
call's (35.6 of 35.7 ms) or above it (36.5 of 32.8 ms), and slower than at
128 words. The first of these shapes was the first timed, under host load,
but that does not account for the second. These two rows are left out of
the conclusion below until they are retaken with a warm-up per shape.

RTX 4080 SUPER (cuda), host AMD Ryzen 9 9950X3D (16 cores, 32 threads). A
shared machine: a resident server process, kept running there on purpose
because it is under test, held 5.5 GB and kept the GPU about 24% busy; no
other test process and no CI build or test process ran. SM clock median
2610 MHz, at most 47 C. The host's load average was 22 to 40, so every
ratio from this table, the device over the CPU in particular, is from a
shared, loaded machine, not a quiet one.

| Words, labels (tokens) | CPU call | CPU encoder | cuda call | cuda encoder |
| --- | ---: | ---: | ---: | ---: |
| 64, 4 (75) | 33.0 / 35.2 / 37.1 / 54.7 | 13.1 / 14.7 / 15.2 / 19.9 | 21.5 / 22.4 / 23.3 / 31.7 | 1.6 / 1.7 / 1.7 / 1.9 |
| 64, 32 (131) | 38.4 / 46.5 / 49.2 / 107.5 | 18.1 / 23.0 / 23.6 / 59.8 | 22.4 / 27.2 / 27.9 / 39.2 | 2.3 / 2.6 / 2.7 / 3.4 |
| 128, 4 (139) | 59.8 / 65.2 / 66.7 / 80.8 | 17.5 / 22.4 / 22.5 / 35.0 | 42.7 / 46.1 / 46.7 / 53.5 | 2.4 / 2.7 / 2.7 / 3.4 |
| 128, 32 (195) | 67.9 / 72.8 / 73.3 / 87.5 | 24.9 / 28.5 / 29.2 / 36.7 | 43.9 / 45.7 / 46.8 / 54.8 | 2.8 / 2.8 / 3.0 / 4.0 |
| 384, 4 (395) | 171.4 / 245.8 / 287.8 / 793.3 | 49.0 / 86.1 / 108.0 / 356.6 | 127.2 / 176.9 / 200.2 / 819.2 | 4.6 / 5.0 / 5.2 / 6.7 |
| 384, 32 (451) | 197.8 / 229.4 / 240.0 / 340.9 | 61.0 / 80.2 / 83.4 / 123.8 | 130.7 / 160.2 / 158.8 / 209.1 | 4.9 / 5.2 / 5.4 / 6.5 |

From 128 words up, when the heads ran on the host, the encoder was a small
part of a call on both devices (on the B70, 6.0 to 55.1 ms of 82 to 230 ms
at p50, and on the 4080 1.7 to 5.2 ms of 22 to 177 ms). Moving GLiNER's
projections, BiLSTM, boundary MLPs and factored span scoring onto CUDA
(`turbo::device::gliner`, `docs/receipts/device-heads-2924/README.md`) brings
every shape on the RTX 4080 SUPER back to encoder-bounded execution (50
timed runs, min / p50 / mean / p99 ms):

| Words, labels (tokens) | cuda call (device heads) | cuda encoder |
| --- | ---: | ---: |
| 64, 4 (75) | 2.9 / 3.0 / 3.0 / 3.8 | 1.6 / 1.6 / 1.7 / 1.9 |
| 64, 32 (131) | 3.6 / 3.8 / 3.8 / 4.8 | 2.2 / 2.3 / 2.4 / 2.7 |
| 128, 4 (139) | 3.8 / 3.9 / 4.0 / 4.3 | 2.3 / 2.4 / 2.4 / 2.9 |
| 128, 32 (195) | 4.4 / 4.6 / 4.7 / 6.4 | 2.7 / 2.8 / 2.8 / 3.2 |
| 384, 4 (395) | 7.1 / 7.3 / 7.4 / 8.6 | 4.5 / 4.5 / 4.6 / 5.4 |
| 384, 32 (451) | 8.1 / 8.4 / 8.5 / 9.4 | 4.8 / 5.0 / 5.0 / 5.7 |

On `real_checkpoint_short_documents_timing` (64 short documents, 20 timed
batches, using device-side threshold compaction in `annotate_batch`), the
RTX 4080 SUPER reaches 519.9 docs/s at 1 row/run (p50 123.2 ms) and 955.8
docs/s at 8 rows/run (p50 66.9 ms), with largest logit difference 9.5e-5
against the CPU package at both `model` and `exact`. Corresponding Arc Pro B70
Level Zero device-head parity and timing figures are in
`docs/receipts/device-heads-2924/b70-levelzero.md`.

Served gRPC parity, 50-run interleaved library and `AnalyzeDocumentProgressive`
latency, `device=select` placement read-back, and config-reload warm passes at
the disclosed receipt base `7295557679` (2026-12-18, not current `main`) are
recorded in
`docs/receipts/gliner-served-4080-2918/README.md` (RTX 4080 SUPER, CUDA) and
`docs/receipts/gliner-served-b70-2920/README.md` (Arc Pro B70, Level Zero).
The GLiNER served-parity comparison in those historical runs excluded
near-threshold rows on each side, so they support no near-threshold claim
without a retake using the unfiltered comparison (see the receipts).
The B70 retake resolves the 64-word rows above: with per-shape warm-up, the
B70 encoder scales monotonically from 1.45 ms (64w/4l, 75 tokens) and 2.76 ms
(64w/32l, 131 tokens) to 3.15 ms (128w/4l, 139 tokens) and 11.93 ms (384w/4l,
395 tokens).

Apple M2 (metal), at the head of the Metal DeBERTa-v2 change, the same
command with `TURBO_TEST_DEVICE=metal`, `TURBO_TEST_REQUIRE_METAL=1` and
`--features turbo/metal`; the parity runs' log and this run's are in
`docs/receipts/gliner-metal-883/`. The M2 is a desktop in use: the host's
load average was 6.5 before and 9.3 after (1 minute; 15 to 12 over 15
minutes), the GPU 33% busy from the desktop's apps, so the CPU columns,
which share its cores, ran under that load as well.

| Words, labels (tokens) | CPU call | CPU encoder | metal call | metal encoder |
| --- | ---: | ---: | ---: | ---: |
| 64, 4 (75) | 132.0 / 157.5 / 162.2 / 216.6 | 36.2 / 42.5 / 44.6 / 91.0 | 128.1 / 145.5 / 148.4 / 203.4 | 22.7 / 28.2 / 28.3 / 43.8 |
| 64, 32 (131) | 193.9 / 231.7 / 234.5 / 307.2 | 77.9 / 87.6 / 93.4 / 168.7 | 160.1 / 192.2 / 193.8 / 261.2 | 33.9 / 43.0 / 44.1 / 62.9 |
| 128, 4 (139) | 361.5 / 377.1 / 385.9 / 461.2 | 85.1 / 90.0 / 92.3 / 115.7 | 323.3 / 331.9 / 341.6 / 404.7 | 43.2 / 50.1 / 50.4 / 69.6 |
| 128, 32 (195) | 424.3 / 452.2 / 462.4 / 568.2 | 131.0 / 140.9 / 145.8 / 225.1 | 368.8 / 387.0 / 396.8 / 460.4 | 70.6 / 80.1 / 80.5 / 88.5 |
| 384, 4 (395) | 1107.4 / 1214.8 / 1231.4 / 1782.4 | 267.3 / 331.3 / 337.6 / 608.1 | 1063.9 / 1116.5 / 1124.3 / 1423.1 | 190.1 / 199.6 / 199.9 / 225.5 |
| 384, 32 (451) | 1240.3 / 1346.6 / 1351.6 / 1525.1 | 389.8 / 437.1 / 442.2 / 578.6 | 1167.2 / 1224.8 / 1223.0 / 1333.3 | 282.0 / 287.7 / 289.4 / 305.0 |

On the M2 the Metal encoder is 1.5x to 2x the CPU encoder at p50, and
the heads on the host are most of every call on both sides, so a call
gains 8% to 17%. Metal's DeBERTa-v2 attention is the one general kernel
(docs/metal.md, DeBERTa-v2), a key a lane, with no tiled form as CUDA
and Level Zero have; at 395 tokens and more the encoder is 200 to 290
ms where CUDA's is about 5.

This is a Rust API. SaT ships as `turbo-sat`, and GLiNER2 document
classification, structured records and deterministic constraint layers
ship in `turbo-schema-extract` (`analysis/schema-extract`); this page
covers the entity-extraction API only. The entity schema is not a
substitute for GLiNER2's counting and structured-field heads.

## Raw input for the GLiNER whitespace splitter

For a checkpoint trained with the GLiNER whitespace splitter, supply
`turbo_tokenize::gliner::GlinerWordTokenizer` before `GlinerAnnotator` in Rust,
or select `turbo-tokenize:gliner-words` before `turbo:gliner` in a progressive
RPC. It splits the original source, retaining punctuation and UTF-8 byte
offsets. Each supplied sentence bounds the scan and keeps its token ownership.
Other steps that read the default tokens in that pipeline receive these same
rows. To score an existing token layer, omit the tokenizer step.

## One pass and exact checkpoint heads

`ExtractionSchema::new` accepts ordered entity labels, a finite threshold in
[0, 1], and `Decode::Flat` or `Decode::Nested`. `Model::pack` constructs
`[CLS] <<ENT>> label_0 <<ENT>> label_1 ... <<SEP>> words ... [SEP]`.
Each label and input word is encoded independently as the reference's
pretokenized input does. The pretrained SentencePiece vocabulary is used,
with the HF fast-tokenizer behavior of joining byte-fallback runs into an
unknown token. Reserved control-token strings in caller labels or words
are rejected. An isolated format character mapped to a space (for example
U+200B) receives the tokenizer's metaspace piece, matching the fast tokenizer.
A token deleted by the character map still receives one unknown piece to
preserve its source token index. Requests are not silently
truncated.

A single native encoder call produces all label and document hidden states.
The checkpoint's 768-to-512 projection is applied to first-subword and entity
marker rows. Document words pass through the trained one-layer bidirectional
LSTM. The markerV0 start/end and concatenated-span MLPs, and the prompt MLP,
use the checkpoint's ReLU and linear layers in evaluation mode. Dot products
produce logits and stable sigmoid scores. Only valid spans up to `max_width`
are scored. Every head layer is one packed product (`turbo::cpu::Matrix`) over
all of its rows: the projection over prompt and word rows together, the LSTM
input weights and the boundary MLPs over all words, and label scoring over
blocks of 128 spans, `[spans, hidden] x [hidden, labels]`. out_project's first
layer reads a span's start and end rows side by side, `[2*hidden]`. It runs as
two products over all words, one for a word as a start and one for it as an
end, and a span adds its two rows: with spans of up to 12 words that is a
twelfth of the product over every span. Where out_project is an MLP, its second
layer runs over the spans, in the blocks the scoring takes. The projection, the
MLPs and out_project split a product of at least 8 Mi multiply-adds over up to
four threads, fewer when `TURBO_CPU_THREADS` says so. Only the LSTM recurrent
step runs word by word, in one workspace per call. Flat decoding greedily
removes all overlap; nested decoding permits containment but rejects crossing
intervals and duplicate interval labels. Threshold comparison is strict
`score > threshold`, matching the reference. Equal-score ordering is stable in
start, width, then caller-label order.

Hard limits precede expensive operations: 32 nonempty unique labels, 128 UTF-8
bytes per label, 384 input tokens, 4096 bytes per token, encoder context length,
and checkpoint span width 1..=32. Each error names its limit. Tensor shapes and
finite weights are checked at load, and non-finite intermediate outputs fail
instead of becoming apparently confident predictions.

## Layers and evidence

`GlinerAnnotator` reads `View`, `Tokens`, and optional `Sentences`, and writes `Entities` and aligned
`Decisions`. Both outputs can be bound to named instances. It validates token
view identity, continuous token layout and UTF-8 slicing before inference.
Entity offsets use the first source token's start and last token's end; they
are not reconstructed from decoded subwords. Entity scores are sigmoid values;
`Decisions` stores raw logits and the threshold. Empty or token-free documents
produce empty outputs without inference; the direct packing API still requires
at least one token. Annotator version 3 records the windowing semantics below.

After the outputs are added, `GlinerAnnotator::evidence` builds
`Evidence<Entities>` for their keys. Its raw scores are logits, its producer
contains the checkpoint identity, and support references both the token range
and the aligned decision holding the threshold. Sigmoid values are not labeled
calibrated probabilities. Register `Decisions` with the graph codec registry
alongside `turbo_analysis_layers::export::codecs()` to export the entire graph.
The annotator hash includes the ordered labels, threshold, decoding mode,
checkpoint configuration and model identity.

### Hybrid precision

`HybridPrecision` is a separate annotator over the high-recall `Entities` and
`Decisions` outputs. It can trim leading articles and non-entity edge tokens,
reject non-alphanumeric candidates, apply label-specific PII negative rules,
and require a compatible entity-linker candidate. Trimming repeats until
neither rule applies, so punctuation an article stood before goes with it
(`the "Acme"` becomes `Acme`), and a candidate that is an article and nothing
else once trimmed is rejected as a non-entity. A PII layer must be valid,
over the same view as the other inputs, and have every mention inside the text
on character boundaries, since a negative rule compares byte offsets. A
required link is a candidate whose types are compatible with the label and
whose blended score reaches the threshold: no candidate, or only candidates of
an incompatible type, is no link at any threshold. A negative rule may name a
custom PII kind; the precision layer carries a copy of the PII layer's
custom-kind table, so the rejection keeps its kind's name through export and
import, and a custom kind outside that table is refused. `require_link` restricts that
last requirement to the named labels; labels outside the explicit set retain
their model candidates, so a gazetteer does not erase an unseen type. With no
explicit set, every label is subject to linking when a provider is present.

`PrecisionCandidates` retains every input row with its original and final byte
spans and token ranges, kind, raw logit, sigmoid score, and accepted, changed,
or rejected decision. `accepted_entities` projects only the surviving rows.
The original `Entities` and `Decisions` layers remain unchanged, preserving
their model provenance; the precision layer's provenance reads them.
`precision_evidence` adds raw logits, support links to all three input layers,
and an explicit abstention reason for every rejection. The graph codecs retain
these fields and the evidence after export and import. The stage has no model
of its own, so each evidence record names the model that produced the entities
it read. Empty or malformed token ranges return an error rather than indexing
outside the input layers.

A document accepts a `PrecisionCandidates` layer, on `add` and on import, only
when every original and final span is exactly the span of its non-empty token
range in the tokens the layer was made on, in the same view, and the final
span lies within the original. A span outside the text, inside a character, or
detached from its tokens is refused.

`PrecisionEvaluation` reports exact span-and-label precision, recall, F1,
candidate counts, and false-positive rows independently for model-only,
dictionary-only, and hybrid arms. The receipt at
`docs/receipts/gliner-precision-2052/receipt.json` is a deterministic synthetic
behavioral fixture, not a learned-quality result. Its gazetteer contains Tokyo,
Jobs, and Apple, but not the held-out `FAC` entry Museum. The hybrid preserves
Museum while removing punctuation, an email conflict, and a supplementary-plane
non-alphanumeric candidate, and trims `The 東京` to the exact gold span.

| Synthetic arm | Candidates | Accepted | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model-only | 7 | 7 | 3 | 4 | 1 | 0.4286 | 0.7500 | 0.5455 |
| Dictionary-only | 3 | 3 | 3 | 0 | 1 | 1.0000 | 0.7500 | 0.8571 |
| Hybrid | 7 | 4 | 4 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

The long-document case repeats the fixture 256 times: 14,592 UTF-8 bytes,
1,792 candidates, 1,024 accepted rows, and 768 explicit rejections. One release
run took 0.695 ms for the precision pass and preserved every accepted source
span and all evidence through a graph round-trip. The timing is a receipt for
that run, not a performance gate or a model-inference benchmark. Reproduce the
metrics and current timing with:

```
cargo +1.99 test --release --locked -p turbo-gliner --test precision_eval -- --nocapture
```

## Progressive serving

`LoadBundle` accepts the converted package directory directly and advertises
`TASK_OPEN_SPAN`. `AnalyzeDocumentProgressive` runs `turbo:gliner` when
`model` names that package and `open_span` supplies 1 to 32 labels, a threshold,
and flat or nested decoding. Optional parallel `prompts` carry aliases,
descriptions, or annotation guidelines without changing output labels; empty
prompts use the labels. Alternatively, `OpenSpanSchema.label_specs` supplies
structured `OpenSpanLabel` entries (`name`, optional `prompt`, optional RFC 3987
absolute concept `iri`, and optional concept `scheme`), allowing labels from
different ontology schemes to share a surface name while copying each label's
`iri` and `scheme` onto every produced `Entities` row, `Evidence<Entities>` row,
typed `EntityAnnotation` and `EntityVote`, and ensemble consensus winner. A
non-absolute `iri` or blank/control-character `scheme` is refused with
`TURBO_E_INVALID_ARGUMENT`. Schema digests cover labels, prompts, concept
bindings, threshold, and mode. The complete prompt prefix must fit the encoder
context; an oversized request is refused rather than truncated. The step writes
`Entities`, `Decisions`, and `Evidence<Entities>` in one step. `turbo:subwords` uses the same checkpoint's
SentencePiece tokenizer, including fused byte fallback and source-safe piece
offsets, so `turbo:chunker` needs no second embedding bundle. Case folding is
available as `turbo:normalize:case-fold` with source-projected layers.

`relation_model` can independently name a GLiNER2 or GLiREL package for
`turbo:zero-shot-relations`; see [relation.md](relation.md) and
[glirel-relations.md](glirel-relations.md). The demo exposes
both model selectors and their label controls. Direct gRPC and binary protobuf
Connect are tested against the same real two-model graph, including model
digests, evidence, source offsets, deterministic output, and graph re-import.
The small fixture suite also checks hot loading, Unicode, empty input,
long-document windows, and schema refusals without downloading a checkpoint.

### Device and precision in the server

`turbo-kserve` serves GLiNER (`gliner.json`), GLiNER2 (`added_tokens.json`
with `deberta.json` under `encoder/`) and GLiREL (`glirel.json`) packages from
a single `--model` `bundle=` path
across CPU, CUDA, Level Zero, Metal, Hailo and Intel NPU when the package
carries its sealed `encoder-bundle/` subdirectory
([glirel-relations.md](glirel-relations.md#on-a-device-and-in-the-server)).
A Hailo takes a package whose encoder was compiled to a HEF, which so far
is done for GLiNER packages only ([GLiNER encoders](hailo.md#gliner-encoders)).
An Intel NPU takes a GLiNER or GLiNER2 package with an encoder exported
for it ([On an Intel NPU](#on-an-intel-npu)).
For accept-first GLiREL packages (`CC-BY-NC-SA-4.0`), the server checks the
user's acceptance in the catalog or zoo home unless the operator accepts
at startup or the caller accepts for that load
([Licences at load](kserve.md#licences-at-load)). Name a
package with `--model`, for example
`--model bundle=/models/gliner,device=cuda:0,sessions=1`,
`--model bundle=/models/gliner,device=select,sessions=1`, or load it with
`LoadBundle`. `--bundle-dir` does not find these packages: it serves only
directories with a top-level `manifest.json`, which they do not have.

#### `--model` configuration keys

| Key | Behavior for GLiNER, GLiNER2 and GLiREL packages |
|---|---|
| `bundle` | Required. The converted package directory: a GLiNER (`gliner.json`), GLiNER2 or GLiREL (`glirel.json`) package. |
| `name` | Optional. The model name requests use; defaults to the last component of the `bundle` path. |
| `device` | Required target: `cpu`, `cuda[:N]`, `levelzero[:N]`, `metal[:N]`, `hailo[:N]`, `npu[:N]`, `select`, or a runtime device index. |
| `precision` | `PRECISION_MODEL` (default) or `PRECISION_EXACT` on CPU, CUDA, Level Zero and Metal; `PRECISION_FASTEST` (F16 linear projections with F32 sums) on CUDA and Level Zero for sealed packages carrying `encoder-bundle/`. Hailo takes `PRECISION_MODEL` (the HEF's I8) and refuses `PRECISION_EXACT` and `PRECISION_FASTEST`, and so does the NPU, whose `PRECISION_MODEL` is the export's F16. CPU, Metal, and unsealed packages refuse `PRECISION_FASTEST` with `TURBO_E_UNSUPPORTED_OPTION`. |
| `max_batch` | Rows one GLiNER run takes. `0` is one row, not the model's limit. GLiNER2 and GLiREL refuse a value over 1. `fixed_batch` is the frame the backend runs, not a second cap. |
| `max_seq` | Longest encoder sequence. `0` uses the sequence the model reports, which `fixed_seq` lowers when the artifact has one. A `max_seq` over it is refused (see [Sessions and limits in the server](#sessions-and-limits-in-the-server)). |
| `sessions` | Required, at least 1. How many encoder sessions the package keeps. |

When `encoder-bundle/` (or `encoder-seal.json`) is present:

- `device=cpu`, `device=cuda[:N]`, `device=levelzero[:N]`, `device=metal[:N]`
  and `device=select` open the embedded `encoder-bundle/` through the
  backend table at `PRECISION_MODEL` or `PRECISION_EXACT`; `device=cuda[:N]`
  and `device=levelzero[:N]` (and `device=select` when either accelerator
  loads the package) also serve `PRECISION_FASTEST` in F16. `device=hailo[:N]`
  opens it at `PRECISION_MODEL` (the HEF's I8), and `device=npu[:N]` at
  `PRECISION_MODEL` (the export's F16).
  `PRECISION_EXACT` on Hailo or NPU and `PRECISION_FASTEST` on CPU, Metal,
  Hailo or NPU are refused with `TURBO_E_UNSUPPORTED_OPTION`.
  Each of these checks the
  required `encoder-seal.json` and matches encoder configuration and weights
  against `encoder/`. A missing seal refuses the load.
- `device=select` ranks all non-CPU devices that advertise embedding support
  at the requested precision and picks the first whose backend has a matching
  sealed artifact, falling back to CPU only when no listed accelerator has both
  a device and an artifact (never on weight-tamper or seal integrity failures).
- Requesting a named device whose backend has no sealed artifact in the
  package refuses with `TURBO_E_UNSUPPORTED_OPTION` naming that backend.
- `device=npu[:N]` also refuses a package whose NPU encoder was exported
  for another NPU generation, and every GLiREL package
  ([GLiREL relations](glirel-relations.md#on-a-device-and-in-the-server)).

Legacy packages without `encoder-bundle/` or `encoder-seal.json` continue
to load on the CPU encoder at F32 (`device=cpu` or `device=select`), and
refuse any listed non-CPU device with `TURBO_E_UNSUPPORTED_OPTION`.

#### What runs where

| Backend | Encoder precision | DeBERTa-v3 encoder | GLiNER BiLSTM | Heads and decoding |
|---|---|---|---|---|
| `cpu` | F32 | Host CPU | Host CPU | Host CPU |
| `cuda` | F32 (`MODEL`/`EXACT`), F16 (`FASTEST`) | CUDA GPU | CUDA GPU (F32 or F16) | CUDA GPU (heads and threshold filter; interval decode on host) |
| `levelzero` | F32 (`MODEL`/`EXACT`), F16 (`FASTEST`) | Intel GPU (Level Zero) | Intel GPU (Level Zero) | Intel GPU (Level Zero) (heads and threshold filter; interval decode on host) |
| `metal` | F32 | Apple GPU (Metal) | Apple GPU (Metal) | Host CPU |
| `hailo` | I8 HEF | Hailo-8 or Hailo-10H (sealed HEF in `encoder-bundle/`) | Host CPU | Host CPU |
| `npu` | F16 OpenVINO IR, its residual stream in F32 | Intel NPU (sealed IR in `encoder-bundle/`; GLiNER and GLiNER2) | Host CPU | Host CPU |

The BiLSTM column is GLiNER's word-level layer. On `cuda` and `levelzero`,
GLiNER2's `count_lstm_v2` recurrent query generator and span heads also run on
that GPU (`execution.parts` reports `cuda:N` or `levelzero:N` for `encoder`,
`recurrent` and `heads`), while on `metal`, `hailo` and `npu` GLiNER2's count
layer and heads stay on the host; a GLiNER2 run is one row. GLiREL's word
BiLSTM and heads also run on `cuda` and `levelzero`
([GLiREL relations](glirel-relations.md)), and a GLiREL run is also one row.

#### On an Intel NPU

The NPU runs a GLiNER or GLiNER2 encoder that was exported for it at a
fixed number of tokens, its frame, and held to the limits of
[npu.md](npu.md#deberta-v2-encoder-preflight): every row within 0.025 of
the CPU's and a cosine of at least 0.99999. Export it from the package's
own `encoder-bundle/` with the steps there, then add it to a copy of the
package:

```sh
turbo-bundle npu-encoder /models/gliner ./s256-stream arl-npu /models/gliner-256
```

A run costs its whole frame whatever the text's length. So a package may
hold the encoder at several lengths, and each run takes the shortest
frame that its text and labels fit. Export 192, 128 and 64 tokens the
same way, and add them one after the other:

```sh
turbo-bundle npu-encoder /models/gliner-256 ./s192-stream arl-npu /models/gliner-192
turbo-bundle npu-encoder /models/gliner-192 ./s128-stream arl-npu /models/gliner-128
turbo-bundle npu-encoder /models/gliner-128 ./s64-stream arl-npu /models/gliner-npu
```

The longest frame sets how long a window may be. The order in which you
add them does not matter, and only the last package is needed.

The command checks the export's receipt, its digests and its measured
error, and runs the package's own CPU encoder over the export's cases, so
that an export of other weights is refused. The new directory is a
complete package: it still serves on every device the first one did. The
third argument names the NPU generation: `mtl-npu`, `arl-npu`, `lnl-npu` or
`ptl-npu` ([npu.md](npu.md)). Name the one the export was measured on.
Another generation refuses the package, because its rows have not been
checked there. Only `arl-npu` has been measured.

A package without such an encoder never runs on the NPU. One that has it
is served there with `device=npu`, and also with `device=select`, unless
an accelerator ranked before the NPU loads the package. To keep it on the
CPU, name `device=cpu`.

How accurate it is. Every export meets the limits on the reference cases
it is sealed with. They are not a bound for every text. On the four texts
of `analysis/gliner/tests/real_device.rs` a GLiNER small v2.1 package with
frames of 256, 192, 128 and 64 tokens only just keeps the row limit: a
sentence with 32 labels is 0.02497 from the CPU, where 0.025 is allowed.
With only the frame of 256 tokens that sentence is at 0.0269 and a text of
128 repeated words at 0.0251, and the test fails. The answers did not
change in either package. Over 227 entities of three texts and 14 GLiNER2
relations, the server returned the same ones as on the CPU, with
probabilities within 7.0e-4 and 1.5e-3 of the CPU's.

How fast it is, served from one machine (Arrow Lake Core Ultra 7 265T, 20
threads, Windows, release build, 2026-12-31): GLiNER small v2.1 with four
labels, a package with frames of 256, 192, 128 and 64 tokens, 50 calls
for the latency and 50 a client for the rate, each device alone.

| Text | Device | p50 ms | p99 ms | 1 call at a time | 2 at once | 4 at once |
|---|---|---|---|---|---|---|
| 8 words | CPU | 11.4 | 16.2 | 90.0/s | 112.1/s | 128.2/s |
| | NPU | 15.4 | 22.0 | 64.5/s | 106.0/s | 105.6/s |
| 74 words, one window | CPU | 32.6 | 36.5 | 30.6/s | 40.9/s | 48.1/s |
| | NPU | 31.2 | 42.3 | 32.3/s | 53.3/s | 54.7/s |
| 370 words, two windows | CPU | 137.7 | 142.7 | 7.3/s | 9.5/s | 8.3/s |
| | NPU | 90.0 | 128.3 | 11.1/s | 13.7/s | 13.8/s |

So a long document is answered 1.5 times as fast as on the CPU, a
paragraph in about the same time at a higher rate, and a sentence of a
few words sooner by the CPU. With only the frame of 256 tokens the 8
words take 47 ms and the 74 words 55 ms. The NPU also leaves most of the
CPU free, and with two calls at once it is full.

GLiNER2 relations over short texts, with the same four lengths, took 27.6
ms (p99 40.5) on the NPU and 29.6 ms (p99 43.9) on the CPU. With only the
frame of 256 tokens they took 90.5 ms.

What to expect:

- `Capabilities` reports the longest frame as `context_limit`. Longer
  documents are read in windows of whole sentences that fit it, as on
  every device. One sentence longer than the frame is refused with
  `TURBO_E_CAPACITY` unless the request sets `open_span.token_windows`.
- Each length is a whole encoder. For GLiNER small it takes about 560 MB
  of disk, and as an F16 graph about 285 MB on the device. Three more
  lengths raised the peak of the process's committed memory by 2.3 GB,
  about 770 MB each. A package with only the lengths your texts have saves
  the rest.
- About 2 GB of compiled graphs fit into one process on that NPU. The four
  lengths take 1.2 GB for GLiNER small and 1.6 GB for GLiNER2 base, so a
  server process holds either of them, and both only with fewer lengths. A
  load that does not fit fails with `TURBO_E_OUT_OF_MEMORY`, also with
  `device=select`, which does not go on to the CPU then. A second process
  has room of its own.
- Every run costs its whole frame. The CPU runs a text at its own length,
  so it stays the faster one for a sentence of a few words. The encoder's
  times for each frame are in [npu.md](npu.md#shorter-frames).
- The BiLSTM and the heads run on the host CPU. When a document has
  several windows, they read one while the NPU encodes the next.
- The first load in a process compiles each length by itself, 2 to 4
  seconds each. Later loads of the same package in that process take the
  compiled graphs from memory.
- The first run of each length takes 60 to 90 ms longer than the next
  ones. A config reload makes those runs before the new model serves. A
  model loaded at the start or with `LoadBundle` makes them in its first
  calls.

#### Serving examples

First convert and verify a package (see [Conversion and loading](#conversion-and-loading) below):

```sh
turbo-bundle gliner-convert config.json gliner_config.json pytorch_model.bin spm.model \
    urchade/gliner_small-v2.1 4e091416cf7c3481db542c2a3d26156916f3a47f Apache-2.0 /models/gliner
turbo-bundle gliner-verify /models/gliner
```

Start `turbo-kserve` with the feature flag and `--model` device for the target
backend (use `device=select` to pick the highest-ranked accelerator with a
matching artifact and fall back to CPU):

```sh
# CPU
cargo run --release -p turbo-kserve -- \
    --listen 127.0.0.1:8081 --model bundle=/models/gliner,device=cpu,sessions=1

# CUDA
cargo run --release -p turbo-kserve --features cuda -- \
    --listen 127.0.0.1:8081 --model bundle=/models/gliner,device=cuda:0,sessions=1

# Intel GPU (Level Zero)
cargo run --release -p turbo-kserve --features levelzero -- \
    --listen 127.0.0.1:8081 --model bundle=/models/gliner,device=levelzero:0,sessions=1

# Apple Metal
cargo run --release -p turbo-kserve --features metal -- \
    --listen 127.0.0.1:8081 --model bundle=/models/gliner,device=metal:0,sessions=1

# Hailo (requires a sealed HEF for the board's chip in encoder-bundle/)
cargo run --release -p turbo-kserve --features hailo -- \
    --listen 127.0.0.1:8081 --model bundle=/models/gliner,device=hailo:0,sessions=1

# Intel NPU (requires an encoder added with `turbo-bundle npu-encoder`)
cargo run --release -p turbo-kserve --features npu -- \
    --listen 127.0.0.1:8081 --model bundle=/models/gliner-npu,device=npu:0,sessions=1
```

Send one `AnalyzeDocumentProgressive` request with `turbo:gliner` and inspect
resolved placement from `Capabilities`:

```sh
grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto \
    -d '{"doc_id": "d1",
         "text": "Ada Lovelace worked on the Analytical Engine in London.",
         "model": "gliner",
         "steps": ["turbo-tokenize:gliner-words", "turbo:gliner"],
         "open_span": {"labels": ["person", "location"], "threshold": 0.5}}' \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive

grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto \
    -d '{}' \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/Capabilities
```

`Capabilities` reports the active backend, device name, precision and
`compute_dtype` under `bundles[].execution`, and the encoder, recurrent
layer and heads under `bundles[].execution.parts`, for the served `gliner`
model. `turbo:gliner` reads tokens, so the request names
`turbo-tokenize:gliner-words` ahead of it.

GLiNER head-only tuning keeps the encoder unchanged and copies an existing
embedded bundle and seal. The export checks the copied native weights and,
for a sealed package, the seal and every file listed in the embedded bundle
manifest. Missing or mismatched files fail the export and remove its partial
output.

LoRA tuning merges the adapters into the weights in `encoder/` and omits
`encoder-bundle/` and `encoder-seal.json`. The resulting package serves on CPU. To serve it on a named accelerator, rebuild
the embedded bundle from the merged encoder using
`turbo_bundle::deberta::write_core_bundle` (which also seals it via
`turbo::deberta::package::write_package_seal`, implemented in
`core/src/deberta/seal.rs`), or re-run `turbo_bundle::gliner::convert_files` /
`gliner-convert`.

On CPU, CUDA, Level Zero and Metal, `PRECISION_MODEL` and `PRECISION_EXACT`
both compute the DeBERTa encoder in F32. On CUDA and Level Zero, a sealed
package carrying `encoder-bundle/` also runs at `PRECISION_FASTEST` with F16
linear weights and F32 sums (`DTYPE_F16` in `Capabilities` and
`ModelMetadata`). Hailo `PRECISION_MODEL` computes in the HEF's I8 and the
NPU's in F16, and `PRECISION_EXACT` is refused on both with
`TURBO_E_UNSUPPORTED_OPTION`. `PRECISION_FASTEST` is refused with
`TURBO_E_UNSUPPORTED_OPTION` on CPU, Metal, Hailo, NPU, and on unsealed
packages without `encoder-bundle/`.

As for any other bundle, a precision name `--model` does not know stops
startup, a `LoadBundle` precision value outside the enum is
`TURBO_E_INVALID_ENUM`, and a device the runtime does not list, or an
index whose number has moved, is `TURBO_E_DEVICE_NOT_FOUND`
([grpc.md](grpc.md#device-names-and-indices)).

### Sessions and limits in the server

A package with `encoder-bundle/` is loaded once, and `sessions`, `max_batch`
and `max_seq` shape its core encoder sessions
([grpc.md](grpc.md), Flags). For this package, `max_batch` 0 is one row
a run, not the model's limit:

- `sessions` is how many encoder sessions the package has, all on the one
  loaded bundle. The open makes one session. `with_sessions` adds
  sessions until there are at least that many, and a count of 0, or any
  count no higher than the sessions already open, leaves those sessions
  open. `--model` refuses 0 before load. A `turbo:gliner` or
  `turbo:zero-shot-relations` step takes an idle session for its encoder
  run and gives it back, so that many steps encode at the same time when
  the backend runs those sessions together. A backend that locks the
  model for a run still runs one of them at a time. Each session
  holds its own device memory for `max_batch` rows of `max_seq` tokens.
- A step that finds every session taken waits for one in its call's
  priority lane (`x-turbo-priority`, `interactive` when the call names
  none), behind the asks already waiting there, as an embedding step
  waits for a session of its model ([grpc.md](grpc.md), Flags). The
  wait is inside the call: once the call's deadline (`grpc-timeout`)
  passes, the stream ends with `DEADLINE_EXCEEDED`, and once the client
  goes away the step stops waiting; neither takes a session, and a step
  with more encoder runs to make stops before the next one. The wait
  itself is bounded too: a step that asks while 128 asks already wait
  in the package's two lanes (`MAX_QUEUE_DEPTH`) is not queued. It
  fails at once with `TURBO_E_BUSY`, the code of a unary call refused
  by a full queue: its `AnalysisStepFailure` carries that code, the
  layers it could not write have the error kind
  `LAYER_ERROR_KIND_BUSY`, and the call goes on with the steps that do
  not need it. Nothing is wrong
  with the text or the package, so the same call may be made again.
  Each ask, how
  long it waited and how long the session was held are in the
  package's `turbo_kserve_model_*` series, and the asks waiting now in
  `turbo_kserve_model_queue_depth` ([metrics.md](metrics.md)). A
  library caller has no lanes: `Model::with_run_gate`,
  `Gliner2Relations::with_run_gate` and `GlirelRelations::with_run_gate`
  put a host's own gate in front of the sessions, and without one a
  call waits for a session as long as it takes.
- `max_batch` is the rows a GLiNER session takes in one run. The windows
  of a long document go through the encoder that many at a time, and the
  heads read each window's rows apart, so a window's entities do not
  depend on the windows it ran beside. 0 is one row a run, as before, and
  not the bundle's limit. A GLiNER2 or GLiREL relation call is one text and
  one row, so a relation package refuses a `max_batch` over 1 with
  `TURBO_E_UNSUPPORTED_OPTION`.
- Across documents, `max_batch` counts windows, not documents. When
  `GlinerAnnotator::annotate_batch` is handed several documents, it
  packs enough documents to fill a run of `max_batch` windows, scores
  that run, and decodes and drops each document's windows as soon as
  they are scored, so eight documents of one window each are one run of
  eight rows, as the eight windows of one long document are. A document
  that does not pack (tokens of another view, a sentence over a limit)
  keeps its own error and takes no rows. A run of several documents'
  windows that fails is recorded on `batch_run_telemetry` and run again
  a document at a time so a document-specific failure falls on the
  document that causes it. The retries stop, and every unfinished
  document takes the error, only when the session became poisoned
  during the call or the first two documents retried both fail with the
  run's own error; one bad document whose error repeats on its own
  retry leaves the others whole. The analyzer hands a step
  every document of `Analyzer::run` at once, so a library caller that
  analyzes a slice of documents gets these runs. The server's
  `turbo:gliner` step is reached only through the progressive call,
  which analyzes one document a call, so in the server `max_batch` fills
  a run from that document's windows alone.
- `max_seq` at or below the sequence the model reports is the sessions'
  longest sequence: the windows are packed to it, and it is the
  `context_limit` that `Capabilities` reports. 0 is that reported
  sequence. `fixed_seq`, when set, lowers the report to the smaller of
  the package limit and `fixed_seq`, so on a Hailo 0 packs the windows
  to the HEF's frame.

A `max_batch` over the model's `max_batch`, or a `max_seq` over the
sequence the model reports, refuses the load with
`TURBO_E_UNSUPPORTED_OPTION`, naming the limit and the model's value.
`Capabilities` reports the sessions' rows as `batch_limit`, and
`ModelMetadata` as `session_info.max_batch`. `fixed_batch` is the frame
the backend runs, not a second cap on `max_batch`. A session may ask for
more rows than one frame, and the backend runs as many frames as that
batch needs.

What the settings buy depends on where a call's time goes. In the session
records on an RTX 4080 SUPER under `benchmarks/records/sessions/`
(gliner_small-v2.1, documents of 6,000 bytes and several windows each,
three labels), 1, 2 and 4 concurrent streams completed 5.6, 10.0 and
17.2 documents a second with one session and 5.9, 10.5 and 18.0 with
four, a difference inside the spread between rounds: the encoder run is
a small part of a call and the heads on the host are the rest, so a step
seldom found the one session taken. `max_batch` 8 took the three stream
counts to 6.5, 12.5 and 20.9 documents a second on one session and 6.7,
12.6 and 20.8 on four, about a fifth more than one window a run. A
further session took about 26 MB of device memory at one row a run and
about 145 MB at eight, by the device's own reading of the memory in use.
The host was not idle: its load average on 32 logical CPUs went from 3.6
to 28.6 over the run at one row and stayed near 14 at eight, as the
records say, and the rounds of a cell at one row differed by up to a
fifth ([benchmarks.md](benchmarks.md), Session records).

The records on an Arc Pro B70 (Level Zero) read the same way on a GPU
that other services held 28 of 32.5 GB of throughout. One row a run: 4.7,
7.2 and 8.9 documents a second with one session and 5.2, 8.9 and 9.3
with four. `max_batch` 8: 5.4, 10.9 and 16.6 with one session and 4.5,
10.9 and 15.9 with four. The session count moves a cell either way by
less than the load does (the load average on 32 logical CPUs rose from
12.6 to 38.6 during the run at one row, and its rounds at four streams
fell from 12 documents a second to 9 as it did), while eight windows a
run nearly doubles four streams. Loading the package took about 0.6 GB
of device memory at one row a run and 0.8 GB at eight; three further
sessions took about 13 MB more at one row and about 0.3 GB at eight,
readings that count every process on the device.

A package without `encoder-bundle/` runs on the CPU encoder itself, which
holds no session: any number of steps run on it at once, one row a run,
and `sessions`, `max_batch` and `max_seq` change nothing for it.

In the library, `EncoderOptions::max_batch` and `max_seq` are the same two
limits, and `Model::with_sessions` (GLiNER) or
`Gliner2Relations::with_sessions` (GLiNER2) opens further sessions on the
core bundle. The open makes one session first. A count of 0, or any
count no higher than the sessions already open, leaves those sessions
open.

## Long documents

The annotator packs consecutive whole sentences into windows that fit both
384 tokens and the encoder context length, including the complete label prompt
and final separator. Empty sentences consume no window space. A supplied
sentence that cannot fit is refused as an over-limit error that names
`max_tokens` or `encoder max_sequence` with the limit and the count
measured, and no text, so a server passes it on as a capacity refusal; it
is never truncated. A label prompt that fills the encoder context on its
own, so that no text fits beside it, is refused the same way under the
name `label prompt max_sequence`: use fewer or shorter labels. Sentence spans must be
contiguous, in the input view, on UTF-8 boundaries, and cover every token.
When token sentence indices exist, they must agree with those spans.

Without a `Sentences` layer, windows end at token boundaries. A single token
that cannot fit is refused with its zero-based token index. The same metaspace and
unknown-piece rules apply in every window.
Each window is scored and decoded independently, also when several
windows share one encoder run (`max_batch`, above). No entity crosses a window
boundary, and entities near that boundary may differ from a hypothetical
unlimited-context prediction. A single fitting window retains the original
checkpoint behavior. The prompt is encoded once per document; tokenizer
scratch and unit buffers are reused. Packing and sentence ownership checks
are linear in the input size, apart from tokenizer work.

Decoded token indices are shifted to document-global indices; source byte
spans, logits, and evidence support remain aligned across all windows. Named
outputs and evidence graph export/import work as for a single window.
`analysis/gliner/src/window_tests.rs` verifies a 2,048-token document against
the union of independently scored windows in flat and nested modes, including
UTF-8, empty sentences, normalization-erased tokens, and boundary errors.

## End-to-end validation on multi-sentence documents

`bundle/reference/gliner/build_e2e_reference.py` builds six fixed documents
from fixed sentences: three short ones that fit one window, two longer ones of
442 and 1,107 words that the 384-word limit splits, and one of 756 words with
many pieces per word, which the 512-piece limit splits. It also builds three
timing documents of about 100, 400 and 1,600 words. The script windows each
document by the native rule (whole sentences, at most 384 words and 512 pieces
including the prompt and final separator), but with the HF tokenizer, and
scores every window with the upstream GLiNER 0.2.21 classes as
`build_reference.py` does. Labels are person, organization, location and date;
the threshold is 0.5. The output (about 2.4 MB) is not committed. Python versions are pinned in
`bundle/reference/gliner/requirements.txt`.

```
python build_e2e_reference.py <checkpoint-dir> e2e-reference.json [reps]
GLINER_PACKAGE=... GLINER_E2E_REFERENCE=e2e-reference.json cargo test --release --locked -p turbo-gliner --test e2e -- --ignored --nocapture
```

`analysis/gliner/tests/e2e.rs` checks the following. For every reference
window, the packed IDs must be equal and logits must be within 0.002. Decoded
flat and nested entities must be identical, with scores within 0.0001. The
`GlinerAnnotator` output for the whole document, with a `Sentences` layer,
must equal the union of the standalone windows. For single-window documents,
the annotator output must also equal `Model::predict` exactly.

Results for urchade/gliner_small-v2.1 (entity agreement is matched over the
union of (start, end, label); the counts are the same in both modes except
where noted):

| document | words | windows | max logit error | entities agreed (flat / nested) |
|---|---|---|---|---|
| short-3 | 34 | 1 | 4.2e-5 | 9/9 |
| short-utf8 | 42 | 1 | 5.7e-5 | 10/10 |
| short-2 | 26 | 1 | 4.2e-5 | 4/4 / 5/5 |
| long-2x | 442 | 2 | 8.4e-5 | 73/73 |
| long-6x | 1107 | 3 | 9.2e-5 | 180/180 |
| long-pieces | 756 | 3 | 7.3e-5 | 180/180 / 189/189 |

`multi_sentence_timing` times, for each timing document:
- the annotator with packed sentence windows;
- one window per sentence, which repeats the label prompt;
- encoder-only time for the packed windows as they are, and padded to 512
  with masked rows.

Pass `reps` to the script to time the Python reference end to end on one
thread. On a Ryzen 9 9950X3D, `taskset -c 6`, median of 5, runs ordered
native, Python, Python, native, with times in ms:

| words | windows | native packed | native per sentence | Python reference | encoder packed | encoder padded to 512 |
|---|---|---|---|---|---|---|
| 108 | 1 | 83.5 / 86.2 | 119.6 / 125.4 | 224.9 / 225.8 | 48.9 / 49.1 | 50.4 / 50.5 |
| 403 | 2 | 333.0 / 334.0 | 528.5 / 473.7 | 832.2 / 832.6 | 228.5 / 204.1 | 237.5 / 206.4 |
| 1606 | 5 | 1377.1 / 1350.1 | 1836.3 / 1998.4 | 3128.1 / 3078.0 | 827.2 / 793.7 | 813.5 / 806.8 |

The native encoder computes only the visible rows, so padding a window to 512
changes encoder time by under 4%; there is no separate padded execution path.
Packing sentences into shared windows is 1.3x to 1.6x faster than one window
per sentence. The native annotator is 2.3x to 2.7x faster than the Python
reference on one thread.

knowledgator/gliner-multitask-large-v0.5 uses `span_mode: token_level` on
DeBERTa-v3-large with max_width 100. Its token scorer produces start, end, and
inside logits for every token-label pair. A span logit is the minimum of its
boundary and inside logits. The native converter supports this profile,
including checkpoints without a prompt projection, with widths up to 100.

## Conversion and loading

The converter accepts either F32 safetensors (`model.safetensors`, as published
by `urchade/gliner_multi-v2.1`) or a `torch.save` zip archive
(`pytorch_model.bin`, as published by `urchade/gliner_small-v2.1`, read with
the code-free pickle reader in `bundle/src/torch/`). It requires DeBERTa-v3
small, base or large (128,003 or 128,004 vocabulary rows), or mDeBERTa-v3 base
(250,105 vocabulary rows), with the markerV0/first-pooling profile, RNN and
marker embeddings. The v2.5 profile reads its explicit entity token ID. When
its encoder and head widths match and it has no projection layer, conversion
writes the upstream identity operation exactly. The converter rejects
unsupported switches or mismatched `spm.model` vocabularies. Shapes and finite
values are checked for every required encoder, recurrent and head tensor. It
does not substitute random weights for missing tensors. Source revision and
licence must be supplied. The `marker` alias is accepted alongside `markerV0`.
Prompt and start/end projection factors may independently be 2 or 4, and
`out_project` may be a two-layer MLP or one linear layer. NuNER Zero-span uses
the latter combination and is converted and parity-checked locally before use.

```
turbo-bundle gliner-convert config.json gliner_config.json pytorch_model.bin spm.model urchade/gliner_small-v2.1 4e091416cf7c3481db542c2a3d26156916f3a47f Apache-2.0 new-gliner-small
turbo-bundle gliner-verify new-gliner-small
turbo-bundle gliner-convert config.json gliner_config.json model.safetensors spm.model urchade/gliner_multi-v2.1 443d26d654e0324125a96bebd8e796c14ff2efe6 Apache-2.0 new-gliner-multi
turbo-bundle gliner-verify new-gliner-multi
```

`gliner-community/gliner_small-v2.5` at
`f227d3cd637bd4e6757ae143935316d062393341` is in the zoo as
`gliner-community-gliner-small-v2.5` (local-only by its training data, as
v2.1): `pytorch_model.bin`, `gliner_config.json` and its `spm.model`. With
the `config.json` of `microsoft-deberta-v3-small-tokenizer`,
`turbo-bundle gliner-convert config.json gliner_config.json
pytorch_model.bin spm.model gliner-community/gliner_small-v2.5
f227d3cd637bd4e6757ae143935316d062393341 Apache-2.0 new-gliner-small-v2.5`
writes the package `analysis/pins/models.txt` pins as `e4ebd6b4`. Its
encoder, heads and tokenizer digests are those of the earlier conversion
`8a1d791d`, whose `gliner.json` predates the projection fields the
converter now records.

The new directory contains `encoder/`, `encoder-bundle/`,
`encoder-seal.json`, `heads.safetensors`, `spm.model` and `gliner.json`.
Existing directories are preserved. A failed write may leave an
incomplete directory, which fails loading. The package verifies SHA-256 for
heads, tokenizer and the encoder manifest; the encoder verifies its weights,
and `gliner-verify` validates `encoder-bundle/` and `encoder-seal.json`
against `encoder/`. `turbo_gliner::package::Manifest::load` returns the
immutable CPU model, and `Manifest::open_package_on` opens the embedded
`encoder-bundle/` on any supported device from the single package path. Its
ModelRef digest binds the whole package via the GLiNER manifest.

## Open-span recipe evaluation

`turbo-train-head eval-gliner` applies a converted checkpoint to the BIO
corpora and genuinely held-out type schemas used by `train-open-span`:

```
turbo-train-head eval-gliner --corpus wnut17 --dir corpora/wnut17 \
    --package new-gliner-small --hold-out location --out gliner-wnut-eval
```

Add `--encoder-bundle <sealed encoder>` and `--device cuda`, `levelzero` or
`metal` to run the encoder on that backend. The command evaluates every test
sentence with all types, seen types and held-out types. `--split dev` selects
the publisher dev split for threshold selection before a final test run. It
reports independent per-dataset metrics in mixed-corpus runs and writes
`predictions.bio` with its digest in the receipt. Schemas over 32 labels are
scored in label batches and decoded together rather than truncated. `--threads N`
evaluates contiguous partitions on independent model sessions and restores
their original order. Per-sentence prompt batches fit the encoder context and
decode together when guidelines are long. `train-gliner` uses the same batches
and remaps gold label indexes for each batch.
Before training, `train-gliner` removes from each corpus's train split the
sentences that match, ignoring case, spacing and punctuation (letters and
digits only, HTML character references and PTB bracket tokens dropped), a
dev or test sentence of any corpus in the mix, its own included, and records
the count in that corpus's `skipped` and `split`. Dev and test are left as
published. On `wnut17,multiconer2-en` it removes 450 MultiCoNER train
sentences: in the published train, 15 repeat a dev sentence and 449 a test
sentence (14 repeat both).
`eval-gliner --leave-out-train-matches --trained-on <ids> --trained-on-dir
<dirs>` instead leaves out of scoring the dev and test sentences that match
a train sentence, as published, of the corpora named there: the ones the
scored model was trained on, whichever corpora the evaluation reads. The
receipt's `split` names them. So a model trained before this removal can be
scored on the sentences it never saw (on `wnut17,multiconer2-en`, 11 dev and
1,751 test sentences are left out). Only equal keys are caught. A sentence
that differs by a typo (the MultiCoNER test adds keyboard noise), or that
another corpus splits at different sentence boundaries, still matches
nothing.
A type is held out from this recipe, not proven absent from the pretrained
checkpoint's own training data.
This is an evaluation path, not evidence that the checkpoint passes a corpus's
shipping gate.

## Mixed-corpus and held-out evaluation

All receipts below run on the combined WNUT-17 plus MultiCoNER v2 English
corpus (`wnut17,multiconer2-en`, 39 labels: 1,880 dev sentences / 29,056 words;
251,267 test sentences / 378,884 gold spans). Per-label thresholds (both
all-label and independent held-out decoding) are fitted on `dev` only with
`--calibrate` and frozen in `thresholds.json` before the frozen `test` runs
recorded against commit `e7b0ad4cf`. The GLiNER2 receipts
(`gliner2-base-v1-dev.json` and `gliner2-base-v1-test.json`) were made with
`eval-gliner2` as this change adds it, on the tree of `e7b0ad4cf`.

### Mixed-corpus evaluation

Held-out schema: `location,VisualWork,Scientist,Clothing` (schema digest
`ac5dd68f3f4a7d27` for GLiNER v2.5, `6e0319e50234c648` for GLiNER2). Receipts
live under `trainer/recipes/records/gliner-1947/`:

| Candidate | Split | Overall F1 (vs Maj / Dict) | 95% Bootstrap Delta | Seen F1 | Held-out F1 | WNUT F1 (Held) | MultiCoNER F1 (Held) | Prediction SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `small-v2.5` | dev | 0.2983 (0.1320 / 0.0000) | +0.1664 [+0.1372, +0.1926] | 0.2708 | 0.2296 | 0.3599 (0.3878) | 0.2572 (0.1321) | `50b8cbf8ce25` |
| `small-v2.5` | test | 0.2202 (0.1414 / 0.0001) | +0.0788 [+0.0768, +0.0809] | 0.2171 | 0.1085 | 0.2566 (0.4299) | 0.2201 (0.1075) | `75ced3b03b5a` |
| `medium-v2.5` | dev | 0.2659 (0.1320 / 0.0000) | +0.1340 [+0.1098, +0.1578] | 0.2456 | 0.1893 | 0.2479 (0.3107) | 0.2788 (0.1036) | `d58833edfc43` |
| `medium-v2.5` | test | 0.2447 (0.1414 / 0.0001) | +0.1033 [+0.1012, +0.1054] | 0.2482 | 0.1018 | 0.1515 (0.4124) | 0.2450 (0.1008) | `1b4973a88ed0` |
| `gliner2-base-v1` | dev | 0.1787 (0.1320 / 0.0000) | +0.0467 [+0.0246, +0.0675] | 0.1591 | 0.1429 | 0.1781 (0.1894) | 0.1792 (0.1012) | `1cd6b869a920` |
| `gliner2-base-v1` | test | 0.1482 (0.1414 / 0.0001) | +0.0068 [+0.0051, +0.0086] | 0.1476 | 0.0825 | 0.1377 (0.2910) | 0.1483 (0.0817) | `6bcf24f8d74f` |

Per-type held-out test F1:
- `small-v2.5`: `Clothing` 0.1405 (423/3778/2244), `Scientist` 0.1445 (2293/26820/4928), `VisualWork` 0.1912 (2620/7728/19678), `location` 0.0040 (69/34260/150; 0.4299 on WNUT-17 alone).
- `medium-v2.5`: `Clothing` 0.1248 (870/11702/2244), `Scientist` 0.1481 (2693/31443/4928), `VisualWork` 0.2415 (4092/14214/19678), `location` 0.0027 (93/67925/150; 0.4124 on WNUT-17 alone).
- `gliner2-base-v1`: `Clothing` 0.1431 (1177/14204/2244), `Scientist` 0.1324 (1797/22226/4928), `VisualWork` 0.2231 (5338/28178/19678), `location` 0.0018 (103/112497/150; 0.2910 on WNUT-17 alone).

Comparison:
- Earlier custom `HEAD_OPEN_SPAN` (`trainer/recipes/records/open-span-1735/`): WNUT-17 all-6 test F1 0.2708; WNUT-17 holdout-`location` test F1 0.2601 overall / 0.2829 seen / 0.0460 held-out `location`. All three GLiNER checkpoints beat `HEAD_OPEN_SPAN` on held-out `location` on WNUT-17 (0.4299, 0.4124, 0.2910 vs 0.0460).
- GLiNER2 vs GLiNER2.5: `medium-v2.5` (0.2447 overall) and `small-v2.5` (0.2202 overall) outperform `gliner2-base-v1` (0.1482 overall) on the 39-label mixed schema.

### Independent held-out schema groups

Three independent held-out groups (`location`, `VisualWork,Scientist`, `Clothing`)
were calibrated on `dev` (`trainer/recipes/records/open-span-2053/`):
- `NuNER_Zero-span` (raw calibrated dev): overall 0.3112, `location` 0.3851 (31/87/74), `Clothing` 0.3158 (3/9/10), `VisualWork,Scientist` 0.1156 (`VisualWork` 0.1262, `Scientist` 0.0000). Short aliases (`open-span-aliases-v1.json`) on Group 2 raised `Scientist` to 0.0851 but dropped `VisualWork` to 0.0495 (overall 0.2831).
- `medium-v2.5` (raw calibrated dev): overall 0.2659, `location` 0.3269, `VisualWork,Scientist` 0.1265, `Clothing` 0.0426.
- `small-v2.5` (raw calibrated dev): overall 0.2983, `location` 0.2879, `VisualWork,Scientist` 0.1290, `Clothing` 0.0325. On Group 2, `open-span-aliases-v1.json` reached 0.1515 held-out (0.2561 overall), and `open-span-held-guidelines-v1.json` scored 0.0919 held-out (0.2848 overall).
- `train-gliner` full-head smoke test (`--train-boundaries --train-prompt --train-recurrent --train-projection --balance --max-train 4000 --epochs 2 --lr 5e-6 --anchor 1e-4`): epoch 0 zero-shot 0.2644 was retained after epochs 1-2 regressed (0.1537, 0.2214) with frozen encoder features.

Frozen test receipts for `small-v2.5` across the three independent groups (`schema=ac5dd68f3f4a7d27`, `commit=e7b0ad4cf`):

| Group | Calibration SHA-256 (prefix) | Test Overall F1 (vs Maj / Dict) | Seen F1 | Held-out F1 (vs Maj / Dict) | Per-type Held-out Test F1 |
|---|---|---:|---:|---:|---|
| `location` | `67a1a750df8d` | 0.2202 (0.1416 / 0.0001) | 0.2088 | 0.0033 (0.0000 / 0.0000) | `location`: 0.0033 (73/44130/150; 0.5551 on WNUT-17) |
| `VisualWork,Scientist` | `88be16cd804e` | 0.2202 (0.1427 / 0.0001) | 0.2033 | 0.1746 (0.0000 / 0.0000) | `Scientist`: 0.1223 (2586/37350/4928), `VisualWork`: 0.2409 (4012/13627/19678) |
| `Clothing` | `226d7ad8a9a5` | 0.2202 (0.1403 / 0.0001) | 0.2015 | 0.0619 (0.0000 / 0.0017) | `Clothing`: 0.0619 (458/12548/2244) |

All three groups share the test all-label prediction SHA-256 `75ced3b03b5ad9e568b1d13b732b47c9304d2534199ed172d8592ce45743f01f` with the mixed-corpus `small-v2.5` test run above. `small-v2.5` therefore has four test receipts: one all-label decoding scored under four held-out schemas, each with the thresholds of its own `dev` run, fitted before the test run.

## Numerical and boundary proof

`bundle/reference/gliner/build_reference.py` executes the real encoder
(six-layer DeBERTa-v3-small or twelve-layer mDeBERTa-v3-base) and GLiNER
0.2.21's actual LSTM/markerV0 classes with strict state-dictionary loading. It
avoids importing the optional ONNX serving frontend. Reference package versions
are pinned in the adjacent requirements file.
`analysis/gliner/tests/fixtures/full-reference.json` records `urchade/gliner_small-v2.1`
on four English and Unicode fixtures, and
`analysis/gliner/tests/fixtures/multi-reference.json` records `urchade/gliner_multi-v2.1`
on five multilingual and Unicode fixtures (French, German, Japanese,
emoji/Gothic supplementary-plane characters, and nested English).
`small-v2.5-reference.json` records `gliner-community/gliner_small-v2.5` on the
English fixtures, including its absent-projection identity profile.

The independent Rust full-checkpoint tests (`full_checkpoint_matches_python`
and `multi_checkpoint_matches_python` in `analysis/gliner/tests/checkpoint.rs`)
fetch the checkpoints and tokenizers through `turbo-zoo` and package them via
`turbo-bundle` (or read `GLINER_PACKAGE` / `GLINER_MULTI_PACKAGE` when set).
`small_v2_5_checkpoint_matches_python` reads `GLINER_V2_5_PACKAGE`.
They compare token IDs and positions exactly, logits within 0.002 and selected
scores within 0.0001, and require identical decoded labels and spans. The
maximum logit error is 0.00003242 on `urchade/gliner_small-v2.1`, 0.00033951 on
`urchade/gliner_multi-v2.1`, and 0.00005913 on small v2.5. The medium and large
v2.5 conversions measured 0.00006676 and 0.00003624 on the same fixtures. An
additional native annotation test checks
nested source slices with multi-byte UTF-8, named instances, threshold/logit
evidence and graph export/import:

```
cargo test --release --locked -p turbo-gliner --test checkpoint -- --ignored --nocapture
```

The normal offline test suite uses small seeded random head weights in the
checkpoint's shapes (no checkpoint value; docs/licences.md), generated by
`bundle/reference/gliner/build_head_fixture.py`, plus limit and malformed-weight
checks. Full weights are not committed, so the full-width test is explicitly
ignored unless its artifacts are available. Neither fixture establishes broad
NER accuracy or throughput across devices. `analysis/gliner/tests/timing.rs`
(ignored, needs `GLINER_PACKAGE`) prints the median `score_packed` time at 64,
128 and 384 words with 4 and 32 labels; pin it to one core with `taskset`.
