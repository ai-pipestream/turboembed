# Neural annotators on the embedder's runtime

Two neural annotators run here: zero-shot named entities
with GLiNER, written to the `Entities` layer, and sentence boundaries with
SaT (Segment any Text, the `wtpsplit` package), written to the
`Sentences` layer. Both are encoders with a small head, and the
question is whether they can run on turboembed's own runtime, with no
ONNX Runtime and no new dependency, and whether they can share the
embedding pass.

The answer this page records:

- SaT's `-sm` checkpoints need nothing the runtime lacks. Their encoder
  is XLM-RoBERTa, which the core runs as `FAMILY_ROBERTA`; the head is
  one linear layer. The `turbo-sat` crate (`analysis/sat/`) is that
  annotator, on the CPU, compared with wtpsplit itself on a small model
  with random weights and on the released `sat-1l-sm` and `sat-3l`
  (below).
- GLiNER did not at the time this page was first written. It has
  since been built on exactly the pieces listed below as missing:
  the native DeBERTa-v3 encoder (`turbo::deberta`) and the GLiNER
  head in `turbo-gliner`, with GLiNER2 schema extraction in
  `turbo-schema-extract`. The sections below record what the
  runtime lacked and what had to be added.
- Neither can read the states of the embedding pass: each checkpoint
  fine-tuned its own encoder, so its head is only right on its own
  encoder's states.

## What the runtime gives an annotator

The core encodes rows of token ids and returns pooled vectors. An
annotator that needs a state per token asks for ranges of one token:
`turbo_embed_write_ranges` with `POOLING_MEAN` over `[t, t + 1)` is the
final state of token `t`. `turbo_analysis_embed::Encoder::run_ranges`
wraps that, and the head runs on the host over those states. Nothing in
the core's encoder changes for an annotator built this way, and every backend
that supports range writes can run it; the backends that do not refuse
the range write with an error that says so.

## Sharing the embedding pass

A head reads the final states of the encoder it was trained with. SaT
trains all of XLM-RoBERTa's layers it keeps (1, 3, 6, 9 or 12) together
with its classifier, and GLiNER trains its DeBERTa together with its
span head, so neither head means anything on the states of a separate
embedding model such as BGE-M3, even where the architecture and the
vocabulary are the same (BGE-M3 is XLM-RoBERTa large with XLM-R's
vocabulary). Sharing would need a head trained on the embedder's own
states, which no published checkpoint is.

What can be shared is less: the tokenization, when the two models have
the same tokenizer file (SaT and BGE-M3 do), and the document's views
and offset tables. The rows cannot be shared, as SaT reads windows of
up to 510 tokens every 64 tokens and the embedder reads its own rows.

## SaT

### Checkpoints the runtime can run

SaT's checkpoints come in two kinds (`segment-any-text` on the Hugging
Face hub):

- `sat-1l` to `sat-12l`: trained with limited lookahead, each layer's
  attention masked to a band of the tokens ahead. wtpsplit divides the
  config's `lookahead` among the layers (`sat-3l`: 48 over 3 layers, 16
  keys ahead a layer), and a bundle carries that per-layer value as
  `architecture.lookahead` (docs/bundle.md); `turbo-bundle` seal holds a
  recipe's value to the upstream `config.json`. The CPU, CUDA, Level Zero
  and Metal backends run the band; on the other backends the loader skips
  the artifact, so a load there is `TURBO_E_BUNDLE_NO_ARTIFACT`, naming
  the backend, before any weights are read, and
  `bundle/recipes/sat-3l.json` lists `cuda`, `metal`, `levelzero` and
  `cpu`.
  They are trained on mC4
  alone, so they are permissive; `sat-3l` at
  `a3b7ba6b61881d619989757aea971cde7d3d6a98` is in the zoo index
  (`segment-any-text-sat-3l`, its PyTorch checkpoint and `config.json`).
- `sat-1l-sm` to `sat-12l-sm`: the supervised mixture models, with no
  lookahead and one label. These need nothing the core lacks;
  `sat-1l-sm` matches wtpsplit (Against wtpsplit, below), and the others
  have not been run here. The 2026-10-24 source audit classifies `sat-1l-sm`
  and `sat-12l-sm` as refused: their published training recipe includes
  OPUS-100 with unconfirmed terms. UD non-commercial terms alone would
  permit local-only use, but accepting them cannot override that refusal.
  Neither checkpoint is added to the zoo (docs/licences.md,
  "SaT supervised-mixture source audit"). Existing local parity results
  are historical measurements, not distribution approval. `sat-3l`, trained
  on mC4 without this supervised mixture, remains the permissive option,
  run with limited lookahead.

### The step

`SatAnnotator` reads a view and writes `Sentences`:

1. The view is tokenized whole with the bundle's tokenizer
   (`encode_spans`, no special tokens), keeping each token's span.
2. The tokens are read in windows of `block_size` tokens (all a row has
   room for, 510 for a model of 512) every `stride` tokens (64, or the
   block size when that is smaller), the last window moved back to end
   at the last token, as wtpsplit's `extract` lays them out. Each
   window is one row with the template's `<s>` and `</s>` around it.
   The windows of all documents of a batch fill the session's rows
   together.
3. Each token's final state goes through the classifier, label 0 of
   the `CLASSIFIER_TOKEN` head the manifest declares (`classifier` and
   the `classifier_weight` and `classifier_bias` tensor roles), read
   from the bundle's raw weights after its hash is checked. A token in several
   windows gets the mean of its scores.
4. A token whose probability is over `threshold` ends a sentence at
   the end of its span; the cut moves past the whitespace after it.
   With `split_on_newlines` (wtpsplit's default), every line feed also
   ends a sentence. These are wtpsplit's `split`.
5. Unlike wtpsplit, each cut then moves forward to the end of the
   grapheme cluster it falls in (UAX #29), so no sentence ends between
   a letter and its combining mark or inside an emoji sequence, and
   each sentence is trimmed of whitespace clusters at both ends; empty
   ones are left out. Every offset is a UTF-8 byte offset into the view.

The threshold defaults to wtpsplit's for the model: 0.025 for a model
of limited lookahead (`architecture.lookahead`), 0.25 for the others,
as for the `-sm` models. wtpsplit takes 0.01 for the
`sat-Nl-no-limited-lookahead` checkpoints, which a bundle cannot tell
from the others; set it in `SatOptions.threshold` or the spec's
`threshold`.

### Against wtpsplit

The tests compare the step with wtpsplit 2.2.2 on a SaT model of two
layers of width 32 with random weights (`testdata/tiny-sat-bundle`),
made and run in the container of `analysis/sat/reference`, whose
packages are each named by digest (`analysis/sat/README.md`). On 90
texts (scripts, whitespace, line and paragraph separators, combining
marks, emoji, special-token strings) and three settings of threshold,
stride and block size (0.5, 16, 62; 0.25, 62, 62; 0.5, 7, 30):

- The ids and offsets are wtpsplit tokenizer's on every text.
- The largest difference of a character's probability, on every text
  but the one below, is 3.2e-4, 1.2e-4 and 2.5e-4 for the three
  settings. wtpsplit sums and averages the windows' scores in float16,
  which moves a probability by less than about 6.6e-4 at these settings
  (`analysis/sat/tests/parity.rs`); the test allows 1e-3.
- The same characters are over the threshold on every text but the one
  below, except one character at threshold 0.25 whose probability is
  3.8e-6 from it; where they are the same, the pieces are `split`'s.
- The layer is `split`'s pieces with each cut moved to the end of its
  cluster and trimmed, on 89 texts at each threshold of 0.5 and 88 at
  0.25; the one left out at 0.5 is below, and at 0.25 also the text
  with the character at the threshold.
- Limited lookahead: the same weights with wtpsplit's `lookahead` 8
  (4 a layer, `sat_reference.py tiny <tokenizer> <out> 8`) against the
  tiny bundle with `architecture.lookahead` 4, at threshold 0.5, stride
  16, block 62 and at 0.025, 7, 30 (`tests/data/la8-*.jsonl`): the same
  ids and offsets, the largest probability difference 2.8e-4 and 3.4e-4,
  no character near the threshold, and the same pieces. With a band the
  rows do not read past, the test fails.
- `TURBO_TEST_BUNDLE=testdata/tiny-sat-bundle cargo test -p turbo
  --test conformance` checks the encoder against the mean of wtpsplit's
  encoder states for the recipe's cases.

On a device, `analysis/sat/tests/parity.rs` runs the step where
`TURBO_TEST_DEVICE` names (a backend name, a device index or `select`), at the
precision `TURBO_TEST_PRECISION` names (`model` by default), and holds
it to the same fixtures and tolerance:

```
TURBO_TEST_DEVICE=cuda cargo test --release -p turbo-sat --features turbo/cuda --test parity -- --nocapture
```

The bound follows the dtype the encoder computes in, which the test
prints with the largest difference it found. At `model` and `exact`
every backend computes in f32 and is held to 1e-3, and all the tests
pass on each GPU backend with the largest probability differences
within 1e-6 of the CPU's (3.2e-4, 1.2e-4 and 2.5e-4). At `fastest` a
backend whose linear layers take F16 operands rounds more than the whole
f32 bound, so it is held to 5e-3 instead; one that still computes in
f32 there keeps 1e-3. The measured differences behind the f16 bound are
in `analysis/sat/README.md`.

At either bound the cuts are held to wtpsplit's: a character may be on
the other side of the threshold only where wtpsplit's probability is
within the bound of it, and every text with no such character has its
pieces compared. At f32 the count of such characters is fixed for each
fixture; at f16 it depends on the device's rounding and is printed.

`analysis/sat/tests/device.rs` holds the device to the CPU with the
same bundle rather than to wtpsplit: every token's probability within
1e-4 of the CPU's at f32 and 1e-2 at f16, runs packed to capacity
read as each document alone, and (ignored except with `--ignored` on
a Hailo host) a Hailo session refused with the range-pooling error.
`TURBO_TEST_REQUIRE_CUDA=1`, `TURBO_TEST_REQUIRE_LEVELZERO=1` or
`TURBO_TEST_REQUIRE_METAL=1` makes it fail when no device is named. It
passes at every tier on CUDA, Level Zero and Metal, each with `sat-1l-sm`
too; docs/receipts/sat-884.md has the figures and, for each of the
three, the speed against the CPU. No device loads a model of limited
lookahead, which the lookahead parity test checks there.

On a released checkpoint, `sat-1l-sm` at revision
`00a783439c201b20ee91ee1624dc817f1bf0e578` (one layer, width 768, the
whole XLM-R vocabulary), the same checks pass. The bundle is sealed from
`bundle/recipes/sat-1l-sm.json`, and the reference's `segment` makes
the fixtures from the same weights. The tokenizer is
`FacebookAI/xlm-roberta-base`'s own `tokenizer.json` at revision
`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` (MIT), the file wtpsplit
loads for this checkpoint, which the core reads
(`tokenizer.unigram.whitespace_split`). Both sides read that file, so
this is wtpsplit as it ships, read through `PreTrainedTokenizerFast`
(below, "Tokenizer pipeline").
`a_released_checkpoint_matches_wtpsplit` in
`analysis/sat/tests/parity.rs` runs the comparison when
`TURBO_TEST_SAT_BUNDLE` names the bundle and `TURBO_TEST_SAT_FIXTURES`
the fixtures, separated by commas. A fixture written `path=n` has `n`
characters on the other side of the threshold at f32; without it the
test expects none. On the 90 texts:

| Threshold, stride, block | Largest probability difference, CPU | On CUDA (`model`) | On Level Zero (`model`) | Characters near the threshold |
|---|---|---|---|---|
| 0.25, 64, 510 (wtpsplit's `split` defaults for a model of 512) | 1.6e-4 | 1.6e-4 | 1.6e-4 | 0 |
| 0.25, 16, 62 | 4.2e-4 | 4.2e-4 | 4.2e-4 | 0 |
| 0.5, 7, 30 | 3.7e-4 | 3.7e-4 | 3.7e-4 | 0 |

The fixtures' SHA-256s (kept outside the repository with the bundle):
`t0.25-s64-b510.jsonl` `00e3acafbda76810e2cf496457082202f2ceddf095d963c0daa5bef338246f99`,
`t0.25-s16-b62.jsonl` `74c86ec1886468734f5f41ea877fd5fa02af30327fc4186cc4dbc5ee334bc5e9`,
`t0.5-s7-b30.jsonl` `89c1fd02cb6a02401806b6fa4ffed7fce1702917e30e2e6fbabd578e29da6176`.

The ids and offsets are wtpsplit's on every text but for the six
cluster spans the tiny model shows too (below), and the pieces are
`split`'s on every text but the one with a pad token in it. The bundle's
encoder matches the mean of wtpsplit's encoder states for the recipe's
16 cases: one minus the lowest cosine is 8.9e-13, and the largest
absolute difference is 3.1e-6 (`TURBO_TEST_BUNDLE=<bundle> cargo test -p
turbo --test conformance -- --include-ignored`).

`sat-3l` at revision `a3b7ba6b61881d619989757aea971cde7d3d6a98` (three
layers, `lookahead` 48 in its config, so 16 keys ahead a layer) passes
the same test. Its recipe, `bundle/recipes/sat-3l.json`, writes the
weights from the checkpoint's `pytorch_model.bin` (it ships no
safetensors) with the same PyTorch step `bge-m3-8192` uses, with the
bge-m3 tokenizer (BAAI/bge-m3's `tokenizer.json` at revision
`5617a9f61b028005a4858fdac845db406aefb181`). The boundary score is
label 0 of the 111, wtpsplit's `Constants.NEWLINE_INDEX`, the index
`SaT._predict_proba` takes the sigmoid of. On the 90 texts, at wtpsplit's default threshold
for a limited-lookahead model:

| Threshold, stride, block | Largest probability difference, CPU | Characters near the threshold |
|---|---|---|
| 0.025, 16, 62 | 1.5e-4 | 0 |
| 0.025, 7, 30 | 1.6e-4 | 0 |
| 0.025, 64, 510 | 1.5e-4 | 1 |

The ids, offsets and pieces agree as for `sat-1l-sm` (six cluster spans
widened, one text with a pad token in it). At 64 and 510 one character
sits within the tolerance of the threshold in wtpsplit and lands on the
other side; the test counts it rather than calling it a mismatch, as
for the tiny model's 0.25, 62, 62 fixture. The encoder matches
wtpsplit's for the 16 cases: one minus the lowest cosine is 1.2e-12,
the largest absolute difference 5.0e-6.

What the step does differently, and why:

- **Tokenizer pipeline.** The reference runs wtpsplit with the model's
  `tokenizer.json` as the file says it (`PreTrainedTokenizerFast`),
  which is how transformers 4, which SaT was trained with, loads
  XLM-R's. transformers 5 builds `XLMRobertaTokenizer` from the
  vocabulary with a pipeline of its own: no collapse of space runs, a
  split at every Unicode whitespace character (so U+2028, U+2029 and
  U+0085 end words, which XLM-R's character map keeps), and no word
  start piece for whitespace at the end of a text. The core follows the
  file, so wtpsplit with transformers 5 gives other ids for such texts.
- **The released checkpoint's tokenizer.** wtpsplit as it ships loads
  `xlm-roberta-base`'s tokenizer, whose `tokenizer.json` (revision
  `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`) splits at every Unicode
  whitespace character before the word start piece (`WhitespaceSplit`,
  then `Metaspace`), where bge-m3's collapses runs of spaces
  (`Precompiled`, then a `Replace` of space runs) and splits only at
  spaces (`Metaspace`). The core reads both. With the first, the
  reference's `segment` on `sat-1l-sm` at threshold 0.25, stride 64 and
  block 510 gives other ids on 9 of the 90 texts: text that is only
  whitespace (3), whitespace at either end (2), U+2028, U+2029 and
  U+0085, the special-token strings, a source code text with line feeds
  and indentation, and a long run of one word ending in a space. On 6 of
  them a probability moves by more than 1e-3. On one, `Line one` U+2028
  `Line two` U+2029 `Para two` U+0085 `Next line.`, the last two pieces
  are one piece where the core gives two. On the other 84 texts the
  probabilities are the same within 1e-3 and the pieces are the same.
  Upstream's offsets there start before the space in front of a word
  where the core's start after it; wtpsplit reads a token's score at its
  end, so this does not move a probability. The core now reads
  `xlm-roberta-base`'s file too (`tokenizer.unigram.whitespace_split`),
  matching upstream `tokenizers`' ids on that form in
  `core/tests/tokenizer_xlmr.rs`, and the `sat-1l-sm` bundle is now
  sealed with it; the table above was measured with that bundle.
- **The prefix piece.** Before a text's first word, when no piece
  starts with that word's first characters, the tokenizer emits the
  bare word start `▁`. The core gives it an empty span, as it stands for
  no character; upstream gives it the text's first character, and
  wtpsplit puts its score there. The step gives it that character too
  (`cuts::place_prefix`).
- **Clusters the character map replaces.** Where the character map
  composes a cluster (`e` and U+0301 to `é`), upstream's offset can end
  inside it and the core's span covers it (core/tests/tokenizer.rs).
  The cut is the same once moved to the cluster's end.
- **A pad token in the text.** A text with `<pad>` written in it is
  tokenized to the pad id, as upstream does. HF's RoBERTa numbers
  positions only over tokens that are not the pad id, so the pad token
  gets the padding position and every token after it one position less
  than the core gives it. This changes the scores after it. It is a
  difference of the core's `FAMILY_ROBERTA` encoder, not of this step,
  and the embedder has it too; the test compares that text's tokens
  only.

### Speed on the CPU

`cargo test --release -p turbo-sat --test speed -- --ignored
--nocapture`, on a 4-core container, over 36 documents of 48828 bytes
(16464 tokens, about 460 a document), default options:

| Model | Shape | Time per pass | Tokens per second |
|---|---|---|---|
| `tiny-sat-bundle` | 2 layers, width 32 | 27.8 ms | 593,000 |
| `sat-1l-sm`'s shape, random weights | 1 layer, width 768, 12 heads, 3072 | 2,259 ms | 7,300 |

The second row's bundle was sealed the same way as the tiny one, over
the cut-down vocabulary, which changes the embedding table's size but
not the work per token. A document longer than one window is read
`block_size / stride` times over, about 8 times with the defaults, so
the stride is the main setting for throughput.

With the released `sat-1l-sm` weights and the whole XLM-R vocabulary
the same 36 documents are 11612 tokens; with the defaults (block 510,
stride 64) a pass takes 445 ms at `model`, 26,000 tokens a second.
That is the median of 7 passes of the interleaved speed test
(`TURBO_SAT_BUNDLE=<bundle> TURBO_TEST_DEVICE=cuda TURBO_SPEED_RUNS=7
cargo test --release -p turbo-sat --features turbo/cuda --test speed --
--ignored --nocapture`), on the host of the RTX 4080 SUPER run, a
different machine from the 4-core rows above.

### Not done

- Zoo downloads of `sat-1l-sm` and `sat-12l-sm` are refused following
  the complete source audit in docs/licences.md. The OPUS-100 terms
  must be established before this decision can change; local licence
  acceptance is insufficient. No entry or download receipt is created.
  `sat-12l-sm` and the other sizes have not been run here.
- A sealed `sat-3l` on Level Zero and Metal: the CPU, CUDA, Level Zero
  and Metal backends run the band (`turbo::model::runs_band`), and on
  Level Zero and Metal the tiny banded bundle matches wtpsplit at MODEL
  as the CPU does
  (`TURBO_TEST_DEVICE=levelzero cargo test -p turbo-sat --features
  turbo/levelzero --test parity`, and the same with `metal`); a sealed
  `sat-3l` has not been run on either.
- A bundle task for token classification. The bundle carries a SaT
  model as `TASK_EMBED`; its `classifier` block (`CLASSIFIER_TOKEN`,
  docs/bundle.md) says what the head is, and `turbo-sat` reads the
  head's weights from the raw weights by name.

## GLiNER

### What a GLiNER model is

GLiNER (`urchade/GLiNER`) prepends the entity labels to the text as
prompt tokens (`<<ENT>> label <<ENT>> label <<SEP>> text`), runs the
whole row through a DeBERTa-v3 encoder, and then:

1. takes each word's first subword state, and each label's prompt
   state;
2. runs the word states through a one-layer bidirectional LSTM;
3. builds a state for every span of up to 12 words from its first and
   last word (the `markerV0` span representation: two feed-forward
   projections, concatenated, projected again);
4. projects the label states with a feed-forward layer;
5. scores every span against every label with a dot product and a
   logistic, keeps those over the threshold (0.5), and decodes them
   greedily, flat or nested.

### What the runtime lacks

- **DeBERTa-v3 attention.** DeBERTa has no absolute position
  embeddings in its input; each layer adds content-to-position and
  position-to-content terms from a shared table of relative position
  embeddings, with positions put in log-spaced buckets
  (`position_buckets` 256, `max_relative_positions` 512), keys and
  queries of the positions sharing the content projections
  (`share_att_key`), and the scores scaled by the square root of three
  times the head width. The core's encoder has absolute positions only.
  This is a new `FAMILY_DEBERTA_V2` in the core's CPU encoder, and in
  each backend after it.
- **DeBERTa-v3's tokenizer.** A SentencePiece Unigram model with a
  128,000-piece vocabulary (`spm.model`); the core reads SentencePiece
  model files, so this is a check, not new code.
- **The head.** The BiLSTM, the span representation and the label
  projection, on the host, from the checkpoint's `pytorch_model.bin`.
  The core reads safetensors only, so the head would be converted once
  when the bundle is sealed.
- **Words.** GLiNER splits the text into words with its own regular
  expression and scores word spans; the step would map them to
  `Tokens` or keep its own word layer, with byte offsets.

No GLiNER checkpoint avoids DeBERTa (none is permissive since
2026-10-28, docs/licences.md): `gliner_small-v2.1`
uses `deberta-v3-small`, `gliner_multi-v2.1` `mdeberta-v3-base`,
`gliner_small-v2.5` `deberta-v3-small`, and NuNER Zero
`deberta-v3-large`. The bi-encoder `gliner-bi-small-v1.0` encodes the
labels with a BERT model, which the core runs, but the text still with
DeBERTa.

### The order of the work

1. DeBERTa-v3 on the CPU encoder, with a bundle from
   `microsoft/deberta-v3-small` (MIT) and conformance against
   transformers.
2. The GLiNER head and step on `gliner_small-v2.1` (Apache-2.0),
   compared with the `gliner` package in a container like SaT's, flat
   and nested (overlapping and nested spans).
3. `gliner_multi-v2.1` for languages other than English.

## BiLSTM-CRF part-of-speech tagger

`turbo-postag`'s BiLSTM-CRF tagger (`neural::BilstmPosTagger`, from
`Tokens` to `PosTags`) runs its LSTMs on the CPU backend's
packed f32 GEMM (`turbo::cpu::Matrix`) by default, with f64
numerics kept for the golden tests. Its goldens, accuracy and throughput
are in `analysis/postag/README.md`, "BiLSTM-CRF on the CPU backend". It
has only run on the CPU.

## Licences

Each checkpoint's licence, read from its model card's metadata at the
revision named on 2026-10-15, is in docs/licences.md, "Neural annotator
checkpoints". In short: the SaT checkpoints are MIT, the `-sm` ones
subject to their training data (above); GLiNER v2, v2.1 and v2.5 and
NuNER Zero are Apache-2.0 or MIT; `urchade/gliner_small` (v1) and the
other v0 and v1 GLiNER models are CC BY-NC 4.0 and are not used.

### Sentence head input coverage

A trained sentence head predicts a last token, so its decoded span ends
at that token's original source offset. Corpus-derived token spans can
include punctuation that default pipeline search tokens omit. Correct
decoding on the corpus-token stream and unchanged held-out scores do not
establish coverage on deployed tokens.

The tiny deterministic training fixture demonstrates the distinction. Its
four sentences repeat `¿Vamos al café.`, separated by spaces and a newline.
The learned head on corpus tokens emits source byte spans `[0,17)`,
`[18,35)`, `[36,53)`, and `[54,71)`. The default pipeline tokenizer
`turbo-tokenize:uax29-untyped` drops all eight punctuation tokens. The
same head read on those tokens emitted `[2,70)` in this experiment.
This was the result at the original diagnostic head, not a desired
prediction. The explicit alternative `turbo-tokenize:gliner-words`
restored all four spans for those particular forms, but would also
change contractions, CJK grouping and combining marks.

New `train-sentences` bundles use `HEAD_SOURCE_SENTENCE_BOUNDARY_V1`,
which identifies the source tokenizer as part of the trained head's
contract. The input is the intersection of Unicode 18 UAX #29 word
boundaries and extended grapheme boundaries. Only entirely whitespace
segments are omitted; punctuation, symbols, original text and byte
offsets are retained, with no normalization. The trainer projects the
original gold sentences onto these same source units and refuses a
span with a nonrepresentable edge instead of rounding the gold.
Record corpus counts still describe the original corpus; training
feature counts describe the source units.

For example, `end.Next` is a single V1 unit. A gold sentence ending
after the period cannot be represented. The same problem occurs in
`follows:Next` and `2019.2020`. A space in `end. Next` or an exclamation
mark in `end!Next` gives V1 an edge. The legacy head on default search
tokens also cannot split inside a token. The rule splitter works from
text and has no such token constraint, though its rules can still choose
a different boundary.

Use [`turbo-train-head check-sentences`](../trainer/recipes/README.md)
to list all unsupported edges before training. Both commands preserve
the original gold and refuse the whole corpus on any mismatch. A clean
projection establishes only that the head can express the gold spans.
It says nothing about prediction accuracy or encoder length limits.

The `SentenceTagger` and progressive `turbo-tagger:sentences` use these
private source units for the versioned head, not the search tokenizer's
public tokens or its subword cache. Other heads still receive their
original lexical/word sequences. The encoder may therefore read both
distinct token streams when other heads are selected. Old
`HEAD_SENTENCE_BOUNDARY` manifests keep their previous behavior; do not
rename old weights to the new kind. The generic shared-row `MultiTask`
refuses the new kind rather than silently scoring the wrong inputs.
The core analyzer also uses private V1 source units and retains its own
public rule tokenizer.

```sh
cargo test --locked -p turbo-trainer-recipes --test sentences
cargo test --locked -p turbo-kserve --features full --test suite progressive_heads_sentence_input::
```

The first test checks the source gold and fitted synthetic head. The
RPC test uses the deterministic synthetic witness with the actual
trained head, checks all four sentence spans together with unchanged
exported lexical tokens, and compares the direct and served paths on
independent historical English and Spanish prose. The prose fixtures
are coverage and offset checks, not learned accuracy claims or training
data; the independently selected offsets remain unchanged.
