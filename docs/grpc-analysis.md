# The analysis result layer over gRPC

Beside the Open Inference Protocol (docs/kserve.md), `turbo-kserve` serves
`turbo.result.v1.AnalysisService` on the same port: the Stage 5 analysis
result kinds on the wire, and a capability call that says what
every loaded bundle is, so a client rejects an incompatible request
before sending it. `server/proto/turbo_analysis.proto` is the crate's
own file; generate a client from it in any language with gRPC.

## The service

| RPC | Answer |
|---|---|
| `Capabilities` | One entry per loaded bundle, the result-message limits, and the devices found on the machine. |
| `LoadBundle` | Serves a bundle under a name; answers with its new entry. |
| `UnloadBundle` | Stops serving a name. |
| `LoadConceptScheme` | Loads an ontology or SKOS concept scheme (Turtle, RDF/XML, or Ossie YAML) for `turbo:concepts` linking; answers with `ConceptSchemeCapabilities`. |
| `UnloadConceptScheme` | Stops serving a registered concept scheme by name or scheme ID. |
| `ReloadConfig` | Reads the `--config` file again and serves what it lists; answers the models it added, replaced, removed and kept, and the configured profiles served. |
| `RoundTripSparseTerms` | The message, validated, unchanged. |
| `RoundTripTokenVectors` | The message, validated, unchanged. |
| `RoundTripRerankScores` | The message, validated, unchanged. |
| `RoundTripExtraction` | The message, validated, unchanged. |
| `RoundTripChunkLevels` | The message, validated, unchanged. |
| `RoundTripDocumentGraph` | The document, imported and re-exported, with its layers and views listed. |
| `AnalyzeStream` | Bulk document analysis over one bidirectional stream. |
| `InspectDocumentWindow` | Viewport segments, chips, heatmaps and optional normalization differences. |
| `ProjectChunks` | Vector projection, term stacks and optional drift/strategy comparisons, pairwise cosines for one level (`pairwise`) and a query text placed among the points (`query`). |
| `ListOutputFormats` | The standard document formatter descriptors. |
| `FormatDocument` | A binary document graph exported in a requested format. |
| `AnalyzeDocumentProgressive` | Progressive server-streaming document analysis by step list or named profile. |
| `InspectDocumentGraph` | Projects a binary document graph into `TypedDocumentResult` for a requested view and offset mode. |
| `RoundTripTypedDocument` | The typed document message, validated, unchanged. |
| `RoundTripMultiResVectors` | Multi-resolution dense, Matryoshka, `TurboQuant`, and sentence vectors, validated, unchanged. |
| `ProjectSearchDocument` | Projects a binary document graph into `SearchDocumentProjection` in the requested view and offset mode. |
| `RoundTripSearchProjection` | The `SearchDocumentProjection` message, validated, unchanged. |
| `AnalyzeQuery` | One-pass per-field BM25 terms, multi-word query synonyms, structured NLP filters, and dense/SPLADE query encoding. |
| `RoundTripAnalyzeQuery` | The `AnalyzeQueryResponse` message, validated, unchanged. |
| `RerankAndHighlight` | Calibrated cross-encoder reranking with source-projected semantic highlight spans. |
| `RoundTripRerankAndHighlight` | The `RerankAndHighlightResponse` message, validated, unchanged. |

See [inspection, projection and export RPCs](grpc-inspect.md) for their
request fields, limits and output semantics.

## Progressive document analysis and named profiles

`AnalyzeDocumentProgressive` executes a document analysis pipeline stage by
stage and streams `AnalyzeProgressiveEvent` messages. Each holds one of:

| Event | Message | When |
|---|---|---|
| `AnalyzeProgressiveEvent.started` | `AnalysisStarted` | First, once the pipeline is built: its `step_ids` and the document's views. |
| `AnalyzeProgressiveEvent.layers_ready` | `AnalysisLayerBatch` | A step stored its layers: `completed_step`, its `stage` and its `duration_us`. |
| `AnalyzeProgressiveEvent.step_failed` | `AnalysisStepFailure` | A step failed: its `failure`, and in `skipped_dependents` the steps skipped because of it. |
| `AnalyzeProgressiveEvent.complete` | `DocumentGraphResponse` | The run is through: the final graph. |
| `AnalyzeProgressiveEvent.receipt` | `ProcessingReceipt` | Follows `complete` on success. A cancellation receipt precedes `DEADLINE_EXCEEDED` if the worker detects expiry after the analyzer returns. |

The final `DocumentGraphResponse.graph` is DocumentGraph bytes, which
only a DocumentGraph reader or a second `InspectDocumentGraph` call can
read. A request that sets `typed_result` (`TypedResultOptions`: `view`
and `offsets`) gets the typed projection of that final
graph in `DocumentGraphResponse.typed` on the same event: the
`TypedDocumentResult` `InspectDocumentGraph` answers for the same graph,
view and offsets, under the request's `pii_output`, with its
`binding`, and with its `operation_key` on the receipt. It is made from
the final graph's exported bytes, as `InspectDocumentGraph` makes it, so
its layers, provenance and receipt come in the graph's order, not the
order the steps wrote them. A `view` past `u16::MAX` is
`TURBO_E_INVALID_ARGUMENT` naming field 18 before anything runs, and a
view the graph does not hold fails the stream `TURBO_E_INVALID_ARGUMENT`
when the projection is made, after every step ran, with no `complete`
event. Unset, `typed` is absent.

`TypedResultOptions.chunk_text` (field 3) fills `ChunkAnnotation.text`
(field 12) on every chunk of that projection: `raw_text` from the
chunk's first span's start to its last span's end, so a client reads
each chunk's text without slicing `raw_text` in UTF-16 or code point
units itself. It is off by default, and the chunks then carry no text,
as before. The text is never more than `raw_text`: a projection whose
`raw_text` is withheld for PII (`withheld_text_len` set) lists its chunk
layers with no annotations, so it answers no chunk text either.
`RoundTripTypedDocument` refuses a chunk whose `text` is set and is not
the text at its spans. `POST /v1/chunks` of [http-json.md](http-json.md)
asks for it with `return_text`.

A request may set `chunk_budget` (`ChunkBudget`, field 19) to size the
chunks `turbo:chunker` cuts, under listed steps or a profile:
`max_tokens` is the most tokens of the model's one chunk may hold (0 is
the model's window), `target_tokens` is the size the chunker aims for
(0 is half of `max_tokens`), and `ChunkBudget.size_weight` (field 3) is
what a chunk pays for being a whole target off, in boundary cost units
(0 is 1,000, the cost of one sentence boundary, at every target;
[chunker-size-weight.md](chunker-size-weight.md) has the measurement
behind that default). Unset, the chunker's budget is the model's
own, as before. A `max_tokens` over the model's window, one no larger
than the special and prompt tokens every row carries, and a
`target_tokens` over `max_tokens` are `TURBO_E_INVALID_ARGUMENT` naming
field 19 before anything runs, and so is a budget on a pipeline whose
steps do not include `turbo:chunker`. `POST /v1/chunks` of
[http-json.md](http-json.md) is this call with a fixed step list.

`turbo:chunker` does not cut inside a sentence by itself: a sentence
longer than `max_tokens` is one chunk with `over_budget` set, which the
embedding model's window does not hold. Listing the step
`turbo:clause-boundaries` beside `turbo:chunker` changes that. It reads
the sentences and tokens and writes the cut points inside each sentence
(`turbo:clause-cuts`), and the chunker then splits a sentence over the
budget at its clause punctuation first and between tokens where a
clause is still too long. The pieces are ordinary chunks with
`cut_reason` `clause`, none over the budget, and a cut does not fall
inside a token. A table row is not a sentence and is not cut: a row
over the budget is still one chunk with `over_budget` set
([tables.md](tables.md)). No profile runs the step, so the chunks of a
profile are what they were; a request names it in `steps`.

A request may specify either an explicit `steps` list or a named, versioned
`profile` (`AnalyzePipelineRequest.profile`). `Capabilities` lists
every served profile under `CapabilitiesResponse.profiles` (`ProfileCapabilities`:
`name`, `version`, `steps`, `layers`, and `required_bundles`):

| Profile | Version | Steps | Produced Layers | Required Bundles |
|---|---|---|---|---|
| `default-v1` | `"1"` | `turbo-structure:blocks`, `turbo-sentdetect:rules`, `turbo-tokenize:uax29-untyped`, `turbo:structure-boundaries`, `turbo-geo:names`, `turbo:subwords`, `turbo:chunker`, `turbo:level-builder`, `turbo:chunk-vectors` | `turbo:structure`, `Sentences`, `Tokens`, `turbo:boundaries`, `Entities`, `Subwords`, `turbo:chunks`, `turbo:levels`, `Embeddings<turbo:chunks>` | `TASK_EMBED` |
| `retrieval-v1` | `"1"` | `default-v1` steps + `turbo:sparse` | `default-v1` layers + `turbo:sparse-terms<turbo:view>` | `TASK_EMBED`, `embed.sparse` |
| `minimal-v1` | `"1"` | `turbo-structure:blocks`, `turbo-sentdetect:rules`, `turbo-tokenize:uax29-untyped` | `turbo:structure`, `Sentences`, `Tokens` | *(none)* |
| `annotate-v1` | `"1"` | `turbo-structure:blocks`, `turbo-sentdetect:rules`, `turbo-tokenize:uax29-untyped`, `turbo-tagger:heads` | `turbo:structure`, `Sentences`, `Tokens`, then the layers of every head step the bundle lists | `TASK_EMBED`, `head.any` |

`annotate-v1` is capability driven: it runs every head
step the selected bundle lists in
`head_steps`, so a partial bundle (a span-classifier-only entity bundle,
say) runs what it carries, and `head.any` is met by any bundle with a
head. When the bundle has a learned sentence head, `turbo-tagger:sentences`
replaces `turbo-sentdetect:rules` in the run. Its `layers` entry lists
what every run writes; the rest follow the bundle's `head_steps`.

`turbo-sentdetect:rules` applies the English rules to every request: the
UAX #29 sentence breaks with the English tailoring, the English
abbreviation list and the English list of sentence starters. No request
field names a language for the step, so text in another language is
split by the same rules and both lists.

A profile's output set never changes within a version. When a profile or
explicit step requires a bundle capability (`TASK_EMBED`, `TASK_RERANK`,
`TASK_EXTRACTIVE_QA`, `embed.sparse` or a `head.*` entry) that is not
loaded on the server (or does not match the model the request names for
it), the call refuses before streaming with
`TURBO_E_BUNDLE_NOT_FOUND` (`NOT_FOUND`) naming the missing bundle
requirement.

### Configured profiles

An operator defines more profiles in the `profiles` array of the
`--config` file (docs/grpc.md); a request names one in `profile` as it
names a built-in one, and `Capabilities` lists each after the built-in
ones. A profile is a `name`, a `version`, its ordered `steps` and the
`required_bundles` it needs loaded (`TASK_EMBED`, `embed.sparse`,
`head.any`, a `head.*` requirement, or a query step's task,
`TASK_RERANK` or `TASK_EXTRACTIVE_QA`). The model a query step runs on
meets its task; with no such step in the profile, any served model of
the task does. A step is its id, as an explicit
`steps` entry names it, or an object with that id under `step` and the
settings the operator fixes for it:

| Key | Fixes | A request that names another |
|---|---|---|
| `model` | The served model the step runs on: `relation_model` for `turbo:zero-shot-relations`, `query.rerank_model` for `turbo:rerank`, `query.qa_model` for `turbo:extractive-qa`, `model` for every other step, so the steps that read one field name one model. | `TURBO_E_INVALID_ARGUMENT` naming `model` (field 7), `relation_model` (field 16) or `query` (field 20); the same name or an empty field is the profile's. |
| `policy` | The `--pii-policy` id `turbo-pii:redact` redacts with. Required on that step and refused on any other. | Any `pii_redaction` is `TURBO_E_INVALID_ARGUMENT` naming field 12. |

```json
{
  "models": [{"bundle": "/bundles/e5-small", "name": "e5", "device": "cpu", "sessions": 2}],
  "profiles": [{
    "name": "support-tickets-v1",
    "version": "1",
    "steps": [
      "turbo:normalize", "turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped",
      "turbo-pii:pii", {"step": "turbo-pii:redact", "policy": "tickets"},
      "turbo:structure-boundaries", "turbo:subwords", "turbo:chunker",
      {"step": "turbo:chunk-vectors", "model": "e5"}
    ],
    "required_bundles": ["TASK_EMBED"]
  }]
}
```

What a request gives on its own (`open_span` labels, `relations` labels,
`vocabulary`) it still gives with a configured profile. The file
reader refuses an unknown key, a name of a built-in profile or legacy
alias (`default`, `standard`, `minimal`, `chunking`), a name given
twice, an empty step list, a `policy` missing from the redact step or
given to another, two models for one request field and an unknown
capability, each naming the entry and field (`profiles[1].steps[2].policy`).

When the server loads its models it builds each profile's pipeline as a
request for it would be built, with stand-in labels for `turbo:gliner`
and `turbo:zero-shot-relations`, and refuses to start on the first
profile that fails: an unknown step, two steps writing one output, a
step reading what no step writes, a model that is not served or lacks a
required capability, or a `policy` that is no `--pii-policy` id. The
refusal names the profile (``profiles[0] `support-tickets-v1`: ...``).
`turbo:gliner` must fix its `model`, since no model is selected for it.
Until the check, a request for a configured profile is
`TURBO_E_INVALID_STATE` and `Capabilities` lists only the built-in ones.
The layers `ProfileCapabilities.layers` lists are those the checked
pipeline writes.

`Server::reload_profiles` serves a new list in place of the old when
every profile in it passes the same checks; a definition that changes
and keeps its `version` is refused, since a profile's output set never
changes within a version. A refused reload names the profile and keeps
every profile served before it. A config reload (SIGHUP or
`ReloadConfig`, docs/grpc.md, Reloading the config file) serves the
file's `profiles` the same way, checked against the models the reload
would serve, so a profile that needs a model the file drops refuses the
whole reload. A `Server::reload_profiles` that lands while the start
still checks its profiles is kept: the start's check serves its list only
if no reload replaced it meanwhile.

### Query steps

Three steps read the request's `query` (`PipelineQuery`, field 20): the
query `text`, and the served models in `rerank_model` and `qa_model`.
An empty model field takes the first served model of the step's task.

| Step | Request fields | Layers written |
|---|---|---|
| `turbo:question` | `query.text` | `turbo:question` |
| `turbo:rerank` | `query.text`, `query.rerank_model` (a `TASK_RERANK` model) | `turbo:reranked<turbo:chunks>` |
| `turbo:extractive-qa` | `query.text`, `query.qa_model` (a `TASK_EXTRACTIVE_QA` model) | `turbo:answers` |

`turbo:question` writes `query.text` as the `turbo:question` layer and
runs first; a step list with `turbo:rerank` or `turbo:extractive-qa`
that leaves it out gets it added. `turbo:rerank` reads the level 0
chunks of `turbo:chunks`, so its steps include `turbo:chunker` and what
it reads, and scores each chunk's text against the query as
`RerankAndHighlight` scores a candidate at its default `query_tokens`,
`max_tokens` and `stride`: the layer holds the chunks highest score
first (ties in text order) with the raw scores `RerankAndHighlight`
reports as `raw_logit`, with no calibration and no highlights; a score
of `-0.0` reads `0.0`, so it ties a `0.0`. Chunk
spans stay on the source view after a normalizer, so the passage is
the source slice. A span converts to the normalized child view and
back, and among UTF-8 bytes, UTF-16 code units and code points, through
that view's alignment and the source view's offset table.
`turbo:extractive-qa` answers the query over the source view's text with
the model's default decoding (`max_answer_tokens` 30, `top_k` 5,
`null_threshold` 0, non-overlapping spans), as a `ModelInfer` without
parameters answers: the spans in source bytes, their scores and
probabilities, and the null score and probability. An empty layer is an
abstention. Each model step waits for a session of its model in the
call's priority lane; a cancelled or expired call stops that wait and
the run between steps, not a model run already started.

A request is refused with `TURBO_E_INVALID_ARGUMENT` naming field 20
when it sets `query` and lists no query step, gives a query step no
`query.text`, or names `rerank_model` or `qa_model` without the step
that reads it. A model field naming a model of another task, or a step
whose task no served model has, is `TURBO_E_BUNDLE_NOT_FOUND` naming the
task (`TASK_RERANK`, `TASK_EXTRACTIVE_QA`). Each step is counted under
its own id in `turbo_kserve_steps_total`.

### Bundle head steps

A `TASK_EMBED` bundle may carry learned heads over its encoder
(docs/bundle.md, Heads). Each head the bundle provides is a step, named
for the layer it writes, and `Capabilities` lists a bundle's steps under
`BundleCapabilities.head_steps`:

| Step | Head | Layer written | Requirement |
|---|---|---|---|
| `turbo-tagger:pos` | `HEAD_TOKEN_TAGGER`, `SCHEME_TAGS`, layer `pos` | `PosTags` | `head.pos` |
| `turbo-tagger:morphology` | `HEAD_TOKEN_TAGGER`, `SCHEME_TAGS`, layer `feats` | `MorphFeatures<Tokens>` (`turbo:feats`) | `head.morphology` |
| `turbo-tagger:entities` | `HEAD_TOKEN_TAGGER`, `SCHEME_BIO` or `SCHEME_BILOU`, layer `entities` | `Entities` | `head.entities` |
| `turbo-tagger:dependencies` | `HEAD_BIAFFINE_PARSER`, layer `dependencies` | `Dependencies<Tokens>` | `head.dependencies` |
| `turbo-tagger:lemmas` | `HEAD_EDIT_TREE_LEMMATIZER`, layer `lemmas` | `Lemmas` | `head.lemmas` |
| `turbo-tagger:spans` | `HEAD_SPAN_CLASSIFIER`, layer `entities` | `Entities` | `head.spans` |
| `turbo-tagger:relations` | `HEAD_RELATION_CLASSIFIER`, layer `relations` | `Relations` and `Edges<Entities, Entities>` | `head.relations` |
| `turbo-tagger:sentences` | `HEAD_SENTENCE_BOUNDARY` or `HEAD_SOURCE_SENTENCE_BOUNDARY_V1`, layer `sentences` | `Sentences` | `head.sentences` |
| `turbo-tagger:words` | `HEAD_TOKEN_SPLIT`, layer `words` | `Words` (`turbo:words`) | `head.words` |
| `turbo-tagger:coref` | `HEAD_COREF_RANKER`, layer `coref` | `Groups<Entities>` and `Edges<Entities, Entities>` instance `coref` | `head.coref` |
| `turbo-tagger:xpos` | `HEAD_TOKEN_TAGGER`, `SCHEME_TAGS`, layer `xpos` | `PosTags` instance `xpos` | `head.xpos` |

Each layer is the one the `turbo-tagger` crate's annotator writes
(`MultiTask`, `SentenceTagger`, `WordTagger`, `SpanTagger`,
`RelationTagger`, `CorefTagger`) from the same features; only the step id
differs. Offsets are the tokens' own, so every head layer converts among
UTF-8 bytes, UTF-16 code units and code points through the view's
offset table; a split word is a byte subspan of its token when the
pieces tile it, or an explicit form over the token otherwise.

The source-boundary V1 sentence head privately reads punctuation-preserving
source units with its own encoder rows when they differ from the lexical
tokens; it does not write or alter the public token layer. Legacy sentence
heads still use the caller's tokens. See
[Sentence head input coverage](neural-annotators.md#sentence-head-input-coverage).

#### What a Universal Dependencies head reads

A head trained on a Universal Dependencies treebank learned from the
treebank's words: `did` and `n't` are two words there, and so are `de`
and `el`, and so is the full stop that ends the sentence. The search
tokens (`turbo-tokenize:uax29-untyped`) keep `didn't` and `del` whole
and have no token for a punctuation mark. Which of the two a tagging
head reads follows from the request, by one rule:

- **The request runs `turbo-tagger:words`** (always the case under
  `turbo-tagger:heads` and `annotate-v1` on a bundle with a
  `HEAD_TOKEN_SPLIT` head). The part of speech, morphology, lemma and
  dependency steps read the `turbo:words` layer the split head wrote.
  Each word is given to the encoder by its own form, which is the read
  the trainer makes of a treebank's words, and each step writes the
  word-anchored layer in place of the token-anchored one:

  | Step | Layer written over the words |
  |---|---|
  | `turbo-tagger:pos` | `WordPosTags` (`turbo:pos<turbo:words>`) |
  | `turbo-tagger:morphology` | `MorphFeatures<Words>` (`turbo:feats<turbo:words>`) |
  | `turbo-tagger:lemmas` | `WordLemmas` (`turbo:lemmas<turbo:words>`) |
  | `turbo-tagger:dependencies` | `WordDependencies` (`turbo:dependencies<turbo:words>`) |
  | `turbo-tagger:xpos` | `WordPosTags` instance `xpos` (`turbo:pos<turbo:words>`, Language-specific tags) |

  A row is one word, and a dependency head is a word index. A word's
  offsets are its subspan of the token when its form tiles the token's
  bytes, or the whole token's span otherwise. The token-anchored layer of
  the same step is not written, so a caller never holds two readings of
  one sentence.

  The words include the punctuation the search tokens leave out. The
  split step writes a **mark** for each punctuation mark and symbol
  outside the tokens: a word in no token, in text order among the other
  words, so `She didn't answer the second question.` is read as the
  eight words `She did n't answer the second question .` and the full
  stop gets a tag, a lemma and a `punct` arc as in the treebank. A mark's
  `WordAnnotation` has an empty token range (`token_start == token_end`,
  the index of the token it comes before, or the token count after the
  last token), its own bytes as its span and `subspan`, and those bytes
  as its form; its offsets convert among UTF-8, UTF-16 and code points
  as any span's do. A mark is placed by its token range and read by its
  bytes, so the two must name the same gap: a graph or a typed document
  whose mark has its bytes in a token or in another gap is refused. What counts as a mark, and which sentence a mark
  between two sentences belongs to, is below.
- **The request does not run `turbo-tagger:words`** (the bundle has no
  split head, or the steps are named one by one without it). The same
  steps write `PosTags` (and its `xpos` instance),
  `MorphFeatures<Tokens>`, `Lemmas` and `Dependencies<Tokens>`, a row a
  search token. They read the punctuation too: each token is one word to
  them, and each mark between the tokens (the rules below) another, so
  `The detective followed Fogg, watched him and sent a telegram.` is
  read with its comma and its full stop, as the heads were trained. No
  `turbo:words` layer is written. The marks' own tags and lemmas are left
  out, and the tree on the tokens is the parsed one without the marks, by
  the rule for dependencies below. This read does not depend on the other
  steps of the request, so a tag is the same with the dependency step and
  without it.

  Over the 21,865 words of the test part of UD English EWT r2.18 that are
  no punctuation, read by the tokens alone and with the marks:

  | Head | Bundle | Tokens alone | With the marks |
  |---|---|---|---|
  | Heads of the tree (UAS) | `turbo-en-ewt-deps-modernbert-base-lora16-1` | 0.9195 | 0.9399 |
  | Heads and relations (LAS) | the same | 0.8882 | 0.9132 |
  | Universal tags | `turbo-en-ewt-syntax-modernbert-base-1` | 0.9020 | 0.9219 |
  | Language-specific tags | the same | 0.8944 | 0.9128 |
  | Morphology, every feature right | the same | 0.9073 | 0.9243 |
  | Lemmas | the same | 0.9459 | 0.9501 |

The entity, span, relation, coreference and sentence steps read the
tokens in both cases, and so does the split head itself. A sentence
whose words are its tokens (no split word and no mark) gives the same
rows either way, value for value, and costs no second encoder read; a
sentence with a split word or a mark is read again by its words, which
for running text is nearly every sentence. A request that runs the
tagging steps beside the split step therefore reads such a sentence
twice, once by its tokens and once by its words. So does a request
without the split step that runs a part-of-speech, morphology, lemma or
dependency step beside an entity, span, relation, coreference or sentence
step. Where only the first four kinds run, each sentence is read once for
all of them.

The marks follow three rules:

- **What a mark is.** In each gap between two tokens (and before the
  first and after the last), every grapheme cluster that begins with a
  punctuation or symbol character (Unicode general category `P*` or
  `S*`) is a mark, and a run of one repeated cluster is one mark: `...`,
  `--` and `!!` are a word each, and `."` is two. White space, controls,
  format characters and a combining mark on its own are no word. A gap
  gives eight marks at most, its first four and its last four: a longer
  row is the dot leaders of a table of contents, a ruled line or a row of
  symbols, and no sentence's punctuation. A text
  with no token has no word. Search is unchanged: `turbo:tokens` holds
  the same tokens as before, and a reader of a token's words never meets
  a mark.
- **Whose a mark is.** A mark between the tokens of one sentence is that
  sentence's. A mark between two sentences is the earlier one's, with
  two exceptions that open the later one: a mark after a line break,
  and the marks that touch the later sentence's first word when
  something parts them from the earlier sentence (the quotation mark of
  `He left. "Why?"`). The marks before the first sentence and after the
  last are theirs. The heads and `FormatDocument` place a mark by this
  one rule, from the text and the tokens alone.
- **What the split head reads.** The split head reads the search tokens,
  so a mark is never split and the head sees no mark among its input. A
  token the search tokenizer cuts where a treebank does not (`U.S` and
  a full stop, where the treebank has `U.S.`) stays cut, and its
  trailing mark is a word of its own.

A sentence may have any length, and a text with no sentence break in it,
such as a page of JSON, is one sentence. The dependency step parses a
sentence of up to 640 words, marks counted, in one go. A longer one is
parsed in pieces of at most 640 words, so time and memory grow with the
words and no faster. A piece ends after the last mark that ends a sentence
(`.`, `!`, `?`) in its second half, else after the last comma, semicolon,
colon, dash or closing bracket there, else at the limit; the last piece has
at least 160 words. The root of the first piece is the root of the
sentence, and the roots of the others hang from it as `parataxis` (as the
best other relation on a head without that one), so every token still has
its row and the sentence one root. An arc never crosses from one piece to
another except those. The longest sentence in the 28 Universal
Dependencies treebanks the heads are trained and measured on has 618
words, so no figure in this document is of a sentence in pieces.

Readers that index or display search tokens project the word-anchored
layers onto `Tokens` when no token-anchored layer of the same kind is
present:

- **Lemmas (`SearchDocumentProjection` and `turbo-stem:terms`)**: a
  mark is no token's word, so no token takes a mark's lemma or tag. A
  search token covered by one word takes that word's `WordLemmas` lemma;
  a split token covered by two or more words joins its words' non-empty
  lemmas in word order with a single ASCII space (`didn't` becomes
  `do not`, `del` becomes `de el`). When `turbo-stem:terms` feeds a
  part-of-speech tag from `WordPosTags` to an analyzer lemmatizer, a
  one-word token takes its word's tag and a split token takes its first
  word's tag.
- **Dependencies (`SearchDocumentProjection`)**: `WordDependencies` arcs
  map from words to their owning search tokens, dropping arcs whose
  dependent and head lie inside the same token. When multiple words of a
  split token have arcs leaving the token, the word nearest the
  word-tree root (ties broken by the first word of the token) supplies
  the token's external or root governor, keeping the projected graph an
  acyclic forest for modality and negation scoping. A mark is no token
  and has no arc in the projection; a word whose head is a mark takes
  the token of the nearest word above the mark that lies in one. Where
  there is none, the first token under the root mark is the root and the
  others under it hang from that token, so a sentence keeps one root.
- **Document window (`InspectDocumentWindow`)**: a one-word
  `turbo:tokens` item takes its word's `WordPosTags` tag and probability,
  a split token lists its words in order (`form/tag` joined by spaces, or
  forms joined by spaces without tags), and `turbo:words` items mark each
  syntactic word over its byte subspan or token span, a mark over its
  own bytes.

`server/tests/progressive_heads_words.rs` holds the word-anchored layers
to the trainer's read of the same word forms, field for field,
`server/tests/progressive_heads_conllu.rs` holds the CoNLL-U export of
`She didn't answer the second question.` to one row a word, and
`server/tests/progressive_heads_word_readers.rs` holds the served search
projection, document window and `turbo-stem:terms` output over a split
head.

#### Language-specific tags

`turbo-tagger:pos` writes the universal tags (UPOS) of the head on layer
`turboembed:pos`. A bundle may carry a second tag head for the language's
own tag set on layer `turboembed:xpos`, as the English syntax bundle
carries the Penn Treebank tags (`VBD` against `VBN`, `NNS` against
`NNPS`). `turbo-tagger:xpos` runs that head and writes its tags as the
`xpos` instance of `PosTags`: a layer of its own in the answer
(`TypedLayer.id` `turbo:pos`, `instance` `xpos`), each
`PosTagAnnotation.tagset` naming the head. The default instance stays
the universal head's, bit for bit what it is without the step, and
every step that reads part-of-speech tags reads the default instance.
Under the split head (above) the step reads the words and writes the
`xpos` instance of `WordPosTags`, so the Penn tags describe the same
rows as the universal ones. `FormatDocument` `conllu` writes the
instance to column 5 (`XPOS`),
beside the universal tags in column 4, and leaves the column `_`
without it. The step decodes from the request's one encoder read, so
it adds no forward (`server/tests/progressive_heads_xpos.rs`).

#### Selection

A step resolves to one head of the bundle by kind, label scheme and
layer: tags for part of speech, language-specific tags and morphology,
BIO or BILOU for entities. `step@head` (`turbo-tagger:pos@upos`) selects
a head by name.
`head_steps` lists a step when the bundle has at least one head it takes.
The refusals are named in the message:

| Refusal | When | Code |
|---|---|---|
| `requires bundle 'head.*'` | the bundle has no head the step takes | `TURBO_E_BUNDLE_NOT_FOUND` |
| `missing head` | the selected name is no head of the bundle | `TURBO_E_BUNDLE_NOT_FOUND` |
| `ambiguous head` | several heads fit and none is selected (also under `turbo-tagger:heads` and `annotate-v1`) | `TURBO_E_INVALID_ARGUMENT` |
| `unsupported head` | the selected head is of another kind, layer or scheme | `TURBO_E_UNSUPPORTED_TASK` |
| `ambiguous output` | two steps write one output: a step named twice, `turbo-tagger:sentences` beside `turbo-sentdetect:rules`, or `turbo-tagger:entities` beside `turbo-geo:names` without `turbo-namefind:rule-entities` | `TURBO_E_INVALID_ARGUMENT` |

No head is skipped and no output overwritten. Where two head steps write
one layer type without `turbo-namefind:rule-entities`, the output keys are fixed: `turbo-tagger:entities` (or
`turbo-geo:names`) writes the default `Entities`, and `turbo-tagger:spans`
then writes instance `spans`, otherwise the default; relations and
coreference read the default `Entities`. Coreference links are instance
`coref`, so they sit beside the relation step's edges. When
`turbo-namefind:rule-entities` runs in the same request, every entity
recognizer writes its own named `Entities` instance and
`turbo-namefind:consensus` merges them into the default `Entities` and
`Evidence<Entities>` layers before relations or coreference run.

#### One encoder read

Every head step of a request decodes from one read of the document by
the bundle's encoder (`HeadGroup`), pooling the states each head asks for
and the most layer taps any head reads. The windows follow one plan:

- With no whole-view head among the steps, the source view's `Tokens` are
  read a sentence at a time (the `Sentences` layer, or the tokens'
  sentence column), each sentence in windows of whole words when it is
  longer than a row. This is the `annotate-v1` read on a bundle of
  word-level heads.
- With `turbo-tagger:sentences` or `turbo-tagger:coref`, the view's
  tokens are read once as one sequence, in windows of whole words. Those
  heads decode from it, and every sentence-scoped head decodes from its
  slice for each sentence, as `MultiTask` slices it under a sentence head.
  The tokenizer then reads no sentences, so the learned sentences, which
  read the tokens, run after it; normalization steps are refused beside
  a learned sentence step.

When the request runs `turbo-tagger:words`, the steps that read the words
(above) take the token read for every sentence whose words are its
tokens, and one more read for the rest: the sentences holding a split
word, each by its word forms, or under a whole-view head the view's
words as one sequence. The second read is cached for the request like
the first, so the word-anchored steps share it. Without
`turbo-tagger:words` the same steps share the read of the sentences that
hold a punctuation mark. It is a second read only when another head step
of the request reads the tokens.

The span, relation and coreference steps decode through the tagger
crate's decoders (`SpanHead`, `RelationHead`, `CorefHead`) and open no
encoder of their own, so adding a compatible head adds no encoder
forward beyond those two reads:
`server/tests/progressive_heads_rows.rs` counts every row the
process's encoders forward over a whole request
(`turbo_analysis_embed::forwarded_rows`) and finds one head and every
head equal, the dependency step's own read counted apart. Steps run
after the tokens they read; the relation and
coreference steps after the entities.

`turbo-tagger:heads` in an explicit step list stands for every head step
the chosen bundle provides, and is refused when the bundle carries no
head. A head step over a bundle lacking the head, or `req.model` naming
such a bundle, refuses with `TURBO_E_BUNDLE_NOT_FOUND` naming the
`head.*` requirement; with no `req.model`, the head steps run on the
first loaded embed bundle providing every head the call needs.

#### The default embedding model

A call that names a `req.model` runs every model step on that bundle. A
call that names none runs each kind of step on a bundle of its own:

| Steps | Bundle |
|---|---|
| Vectors, and the subwords and chunks beside them | The default embedding model: the first loaded `TASK_EMBED` bundle without task heads, a classifier, learned sparse terms or a token projection |
| `turbo-tagger:` steps | The first loaded bundle with every head the call needs |
| `turbo:sparse` | The first loaded bundle with `embed.sparse` |
| `turbo:sat` | The first loaded bundle with a token classifier |

A call with no vector step takes its subwords and its chunk budget from
the bundle of its heads, its sparse terms or `turbo:sat`, in that order,
else from the default embedding model.

`CapabilitiesResponse.default_embed_model` is the served name of the
default embedding model. Where no loaded bundle is one, it is empty, and a
call that needs it is refused with `TURBO_E_BUNDLE_NOT_FOUND` on `model`,
naming the `TASK_EMBED` bundles it could name instead.

Subwords are one model's pieces, and each step reads those of the bundle it
runs on. The default `turbo:subwords` are the ones of the call's subword step,
or of the `initial_graph` it starts from. Where they are another bundle's, the
call also writes the bundle's own, which the graph then holds beside them:

| Steps | Instance of `turbo:subwords` |
|---|---|
| `turbo:sparse` | `sparse` |
| Vectors and `turbo:chunker` | `vectors`, or `sparse` when the sparse terms are of the same bundle |

A later call reads the instance the graph has. A graph whose instance is a
third bundle's is refused with `TURBO_E_INVALID_ARGUMENT` on `initial_graph`.
The `turbo-tagger:` steps and `turbo:sat` write no instance: they split the
text with their own tokenizer. `ProjectChunks` counts tokens in the subwords
the graph's chunks were cut in.

Converted GLiNER, GLiNER2 and GLiREL packages add two request-driven steps outside the
bundle-head table. [Load these packages](#load-gliner-packages)
before requesting either step.

| Step | Request fields | Layers written |
|---|---|---|
| `turbo:gliner` | `model`, `open_span` (optional `OpenSpanSchema.ensemble`) | `Entities`, `Decisions`, `Evidence<Entities>` (with `ensemble`: `ner-voter-1` to `ner-voter-8` per voter, plus consensus `Entities` and `Evidence<Entities>`) |
| `turbo:zero-shot-relations` | `relation_model`, `relations` | `Relations`, `Edges<Entities, Entities>`, `Evidence<Relations>` |

In typed inspection, a GLiNER vote backed by `Decisions` leaves
`EntityVote.probability` unset. Its raw evidence is a logit, even when the
value lies between zero and one. Read the entity score from
`TypedAnnotation.probability` and any separately calibrated value from
`EntityVote.calibrated_probability`. The binary graph keeps the raw logit.

`open_span` carries caller labels (`OpenSpanSchema.labels` with optional
parallel aliases or guideline prompts in `OpenSpanSchema.prompts`, or structured
`OpenSpanLabel` entries in `OpenSpanSchema.label_specs`), threshold, and flat or
nested decoding. Setting `OpenSpanSchema.label_specs` alongside
`OpenSpanSchema.labels` or `OpenSpanSchema.prompts` is refused with
`TURBO_E_INVALID_ARGUMENT`. Each `OpenSpanLabel` carries `OpenSpanLabel.name`,
optional `OpenSpanLabel.prompt`, and optional `OpenSpanLabel.iri` and
`OpenSpanLabel.scheme` so two ontology schemes that share a label name stay
distinct without a text join. A non-absolute `OpenSpanLabel.iri` (RFC 3987) or a
blank or control-character `OpenSpanLabel.scheme` is refused with
`TURBO_E_INVALID_ARGUMENT` naming `open_span`. Present `iri` and `scheme` values
are copied onto every produced `Entities` and `Evidence<Entities>` row (and in
typed inspection onto `EntityAnnotation.iri`, `EntityAnnotation.scheme`,
`EntityVote.iri`, and `EntityVote.scheme`).
Its optional `OpenSpanSchema.ensemble` (`EntityEnsemble`) names one to seven
more loaded GLiNER packages in `additional_models` and a quorum in
`min_votes`, with `model` casting the first vote. Each voter writes
`Entities`, `Decisions` and `Evidence<Entities>` under its own instance,
`ner-voter-1` to `ner-voter-8` in that order, and `turbo-namefind:consensus`
writes the default `Entities` and `Evidence<Entities>`. The highest-scoring
unassigned mention groups with unassigned mentions of the same label and concept
identity whose token ranges directly overlap its own, propagating `iri` and
`scheme` onto the consensus `Entities` and `Evidence<Entities>` rows. Each voter
counts once per group.
A group needs `min_votes` voters to keep its representative. The merger
then filters overlapping representatives by score.

The request is refused with
`TURBO_E_INVALID_ARGUMENT` if `ensemble` is set without `turbo:gliner`,
outside two to eight voters, for `min_votes` of 0 or above the voter count,
for a blank voter name, for a voter without verified checkpoint weights
(`checkpoint_sha256`), or for two voters with the same `checkpoint_sha256`
(see [Capabilities](#capabilities)), so an alias or another runtime build of
one checkpoint counts once. An unloaded, unknown, or non-GLiNER voter name
is refused with `TURBO_E_BUNDLE_NOT_FOUND`.
`relations` carries `OpenRelationLabel` entries with optional thresholds,
symmetry, `OpenRelationLabel.domain` and `OpenRelationLabel.range` entity kinds
(matching either entity kind names or entity concept IRIs), sentence scoping,
and optional `OpenRelationLabel.iri` and `OpenRelationLabel.scheme`. A
non-absolute `OpenRelationLabel.iri` (RFC 3987) or a blank or control-character
`OpenRelationLabel.scheme` is refused with `TURBO_E_INVALID_ARGUMENT` naming
`relations`. Present `iri` and `scheme` values are copied onto every produced
`Relations` and `Evidence<Relations>` row (and onto `RelationAnnotation.iri`
and `RelationAnnotation.scheme`). In gRPC, `relations.within_sentence`
defaults to false, allowing pairs across sentences. Separate model fields
let one request run GLiNER entities and GLiNER2 or GLiREL relations.
`turbo:zero-shot-relations` scores the document's default `Entities` layer
with whichever `TASK_RELATION` package `relation_model` names, writing the
same `Relations`, `Edges<Entities, Entities>` and `Evidence<Relations>`
layers for both scorers. `turbo:subwords`
uses the GLiNER package's own tokenizer when present, including normalized-view
projection, so smart chunking works without another embedding bundle.

`turbo-tokenize:gliner-words` takes the place of `turbo-tokenize:uax29-untyped`
for a checkpoint trained with the GLiNER whitespace splitter
([gliner.md](gliner.md#raw-input-for-the-gliner-whitespace-splitter)). It
writes the default `Tokens` from the source view, also after a normalizer step,
and needs no loaded package.

### Ontology concept tagging (`turbo:concepts`)

`LoadConceptScheme` (`LoadConceptSchemeRequest` -> `LoadConceptSchemeResponse`)
registers an ontology or SKOS concept scheme from `LoadConceptSchemeRequest.path`
or inline UTF-8 `LoadConceptSchemeRequest.content` in Turtle (`"turtle"`),
RDF/XML (`"rdfxml"`), or Ossie YAML (`"ossie"`), and `UnloadConceptScheme`
(`UnloadConceptSchemeRequest` -> `UnloadConceptSchemeResponse`) removes it. Both
RPCs require `--admin` (and an admin bearer token when bearer auth is enabled).
`Capabilities` advertises every loaded scheme in
`CapabilitiesResponse.concept_schemes` (`ConceptSchemeCapabilities`: `name`,
`scheme_id`, `provider_id`, `concept_count`, `min_dense_similarity`).

In `AnalyzeDocumentProgressive`, the `turbo:concepts` step (also accepted as
`turbo-entity-linker:concepts`) links caller-selected document occurrences to
concepts in one or more loaded schemes configured by
`AnalyzePipelineRequest.concepts` (`ConceptLinkingOptions`, field 22):

- `ConceptLinkingOptions.scheme_ids`: one or more loaded concept scheme names
  or `scheme_id` values. An unknown scheme refuses the call before streaming
  with `TURBO_E_BUNDLE_NOT_FOUND` (`NOT_FOUND`) naming field 22 and the missing
  scheme.
- `ConceptLinkingOptions.entities`, `ConceptLinkingOptions.keywords`, and
  `ConceptLinkingOptions.noun_chunks`: select which document occurrence
  families to link (`turbo:entities`, `turbo:keywords`, and `NP` spans from
  `turbo:phrase-chunks` or derived from `PosTags` / `Dependencies<Tokens>`). At least
  one input family must be selected, and its upstream producer must be present
  on `initial_graph` or in `steps` (including `turbo:phrase-chunks` /
  `turbo-phrase-chunker:pattern` / `turbo-phrase-chunker:dependencies` for
  explicit shallow phrase chunking).
- `ConceptLinkingOptions.min_score`, `ConceptLinkingOptions.fuzzy_threshold`,
  and `ConceptLinkingOptions.languages`: optional disambiguation threshold,
  fuzzy lexical threshold, and BCP 47 preferred-label language priority order.

When a `TASK_EMBED` bundle is selected (`AnalyzePipelineRequest.model`, or the
[default embedding model](#the-default-embedding-model) when `model` is
omitted), `turbo:concepts` embeds each scheme's concepts once per bundle on
the bundle's CPU or GPU session pool, caches the resulting vector index on the scheme registration, and runs hybrid
lexical-alias plus dense vector retrieval and document-coherence scoring. When
there is no default embedding model and `model` is empty, `turbo:concepts`
runs in alias-only mode.

Each linked occurrence is written to `turbo:concepts` and projected in
`TypedDocumentResult` (`InspectDocumentGraph`, `RoundTripTypedDocument`, and
streamed `AnalyzePipelineRequest.typed_result`) as `TypedAnnotation.concept_tag`
(`ConceptTagAnnotation`): `ConceptTagAnnotation.scheme_id`,
`ConceptTagAnnotation.concept_iri`, `ConceptTagAnnotation.pref_label`,
`ConceptTagAnnotation.score`, `ConceptTagAnnotation.provider_id`,
`ConceptTagAnnotation.candidate_path` (`"alias"`, `"dense"`, or `"both"`), and
`ConceptTagAnnotation.input_source` (`"entity"`, `"keyword"`, or
`"noun_chunk"`).

### Deterministic rule entities and multi-producer consensus merging

`turbo-namefind:rule-entities` extracts deterministic `date`, `time`,
`money`, and `percent` spans into `Entities` (`turbo:entities`) aligned to
`Tokens` (`turbo:tokens`) without requiring a statistical model bundle
([numbers.md](numbers.md), [money.md](money.md), [temporal.md](temporal.md)):

| Step | Upstream layers read | Layers written |
|---|---|---|
| `turbo-numeric:money` | cased `turbo:view` | `Money` (`turbo:money`) |
| `turbo-numeric:quantities` | cased `turbo:view` | `turbo:quantities` |
| `turbo-numeric:temporal` | cased `turbo:view` | `turbo:temporal` |
| `turbo-grammar:times` | cased `turbo:view`, optional `turbo:document-date` | `turbo:times` |
| `turbo-namefind:rule-entities` | `Tokens`, plus `turbo:money`, `turbo:quantities`, `turbo:temporal`, `turbo:times` (added automatically when absent) | `Entities` (and `Evidence<Entities>` plus named input `Entities` instances when merged with other entity steps) |

`turbo-namefind:rule-entities` requires `turbo:tokens` from a tokenizer step
(`turbo-tokenize:uax29-untyped`, `turbo:tokens`, or
`turbo-tokenize:gliner-words`) or from `initial_graph`, and refuses with
`TURBO_E_INVALID_ARGUMENT` before streaming when no tokens are provided.
When `turbo:money`, `turbo:quantities`, `turbo:temporal`, or `turbo:times` is
not already listed in `steps` or present on `initial_graph`,
`turbo-namefind:rule-entities` schedules the missing deterministic extractor
automatically; listing any of those steps explicitly in the same request
reuses the single producer without duplicate-writer collisions. Composite
date-and-clock mentions in `turbo:times` (such as
`March 15, 2026 at 3:30 PM`, `2026-03-15T15:30:00Z`, and
`tomorrow at 3:30 PM`) are split around overlapping `turbo:temporal` date
spans or into separate `date` and `time` spans when unpaired, and grammar
dates without a `turbo:temporal` twin (such as `tomorrow` and
`next Friday`) are kept as `date`, while non-percentage unit quantities
(`80 kg`) and durations (`2 hours`) are excluded.

- **Standalone**: when no other entity recognizer runs in the request,
  `turbo-namefind:rule-entities` writes the default `Entities` layer directly
  with provenance annotator `turbo-namefind:rule-entities`.
- **Multi-producer consensus (`turbo-namefind:consensus`)**: when
  `turbo-namefind:rule-entities` runs alongside one or more other entity steps
  (`turbo:gliner`, `turbo-tagger:entities`, `turbo-tagger:spans`, or
  `turbo-geo:names`), each source writes its own named `Entities` instance
  (`rule-money`, `rule-percent`, `rule-temporal`, `rule-times`, `gliner`,
  `tagger`, `spans`, `places`) while preserving upstream provenance
  (`turbo-numeric:money`, `turbo-numeric:quantities`,
  `turbo-numeric:temporal`, `turbo-grammar:times`), and
  `turbo-namefind:consensus` merges them in priority fallback order into the
  default `Entities` and `Evidence<Entities>` layers. Deterministic rule
  entities keep their exact byte and token boundaries and rule producer in
  `Evidence<Entities>` (and in `InspectDocumentGraph` `EntityAnnotation.votes`),
  overlapping same-type learned predictions (such as a learned `date` span)
  are absorbed as corroborating votes that supply model confidence and raw
  score, conflicting cross-type predictions overlapping a rule span are
  suppressed, and disjoint learned or gazetteer entities (`person`,
  `organization`, `location`) pass through into the default `Entities`
  layer. A name of `turbo-geo:names` with a score below 0.80 is in `places`
  and not in the merged layer. `RoundTripDocumentGraph`, `InspectDocumentGraph`,
  `RoundTripTypedDocument`, `FormatDocument`, and `ProjectSearchDocument`
  round-trip and project all named `Entities` instances and
  `Evidence<Entities>` across `OFFSET_MODE_UTF8`, `OFFSET_MODE_UTF16`, and
  `OFFSET_MODE_CODE_POINT`.

Remaining limits: a step runs over the source view only; under
`annotate-v1` a bundle with two heads for one step is refused as
ambiguous rather than run twice; and a learned sentence step cannot follow a
normalizer. The rule sentence step after `turbo:normalize:case-fold` reads
the source, or the last view written before the fold, so its boundaries
match the same request without the fold. When the fold comes first, that
is the unnormalized request; after another normalizer, such as
`turbo:normalize` then the fold, it is the request with that normalizer
and no fold.

`server/tests/full_text_graph.rs` is the in-process acceptance of the
model-free stages: `compile_analyzer` with normalization, structure,
sentences, tokens, abbreviations, terms, stems, stopwords, keywords, the
place-name gazetteer (`turbo-geo:names`), PII, numbers, money, dates and
both boundary layers, over UTF-8 text with a heading, two paragraphs, a
ligature NFKC unfolds, two characters outside the Basic Multilingual
Plane, a combining mark, sharp s and dotted capital I. It checks each
layer's source slices, UTF-16 and code point offsets against counts
made from the text itself (one more UTF-16 unit per surrogate pair) and
their round trips, projection into the normalized and the case-folded
view and back, a byte-identical export, import and re-export,
deterministic runs, empty input and a 600-sentence document. A stage the request cannot run is
refused by name: `turbo:chunker` without a bundle (it reads
`turbo:subwords`), `turbo:gliner` without `open_span`,
`turbo:zero-shot-relations` without relation labels, and an unknown step.
A document over `turbo:zero-shot-relations`' mention or pair caps fails
that step with `TURBO_E_CAPACITY`, and the failure message names the
limit and both counts, never the text. With no candidate pairs, the step
skips scoring. The relation encoder's `max_sequence` counts subwords in the
full prompt, including the text, labels, and special tokens; GLiREL also
enforces its word limit (`glirel max_len`, reported in `schema.max_words`). When
`within_sentence` is true and `Sentences` is present, the step retries an
overflowing prompt only for sentences with candidate pairs. If a sentence
prompt still exceeds the limit, the step recursively halves its label list.
If a one-label sentence prompt still exceeds the limit, or sentence retries
are unavailable, the step reports `TURBO_E_CAPACITY` with the limit and
both counts, for example `step 'turbo:zero-shot-relations' failed: over its
encoder max_sequence 512, got 528`. A split-label prompt can score a pair
differently from one pass with all labels.
`turbo:gliner` packs whole sentences and never splits one, so a sentence
over its limits fails that step the same way: `max_tokens` (384 tokens in
one sentence) and `encoder max_sequence` (the schema prompt, the
sentence's word pieces and the end token against the encoder's
positions). A long document of ordinary sentences is not over either: it
is read in windows. Labels whose prompt alone leaves no room for a piece
of text fail the step as `label prompt max_sequence`: there the fix is
fewer or shorter labels, and no shorter text helps. The other steps that run an encoder (the sentence,
subword, sparse, vector and head steps, and `turbo:gliner` on a
`HEAD_OPEN_SPAN` bundle) window their input and have no length limit of
their own.

`server/tests/full_text_graph_served.rs` runs the same text through a
real server with the release packages: GLiNER small v2.5 for
`turbo:gliner` and GLiNER2 base v1 for `turbo:zero-shot-relations`, both
loaded with `LoadBundle` and named by `turbo_pins::require` (set
`GLINER_PACKAGE` and `GLINER2_PACKAGE`, run with `--ignored`). Its steps
are the model-free stages above, then `turbo:subwords`, both model stages
and `turbo:chunker`. In a request with `turbo:gliner`, GLiNER writes the
default `Entities` and the place-name gazetteer (`turbo-geo:names`)
writes the `places` instance beside it (`turbo_kserve::progressive::PLACES`),
the doubtful names with their low scores too;
without GLiNER the gazetteer writes the default. Relations and the other
readers of the default `Entities` read GLiNER's. The served graph is byte-identical to the graph
`compile_analyzer_with_models` writes in process from the same packages,
for that text, for empty text, and for a sentence whose word pieces are
over the relation encoder's 512, where the relation step fails with
`TURBO_E_CAPACITY` in both and every other layer is the same. The test
also checks entity and PII source slices, UTF-16 offsets past the
astral characters, relation mentions that link entities in the graph,
deduplicated edges, verified evidence, model provenance equal to the
digests `Capabilities` reports, a byte-identical second run and a
byte-identical `RoundTripDocumentGraph`. It reads the graph back through
the inspection calls too: `InspectDocumentGraph` in UTF-16 units gives
every entity at the offsets the graph maps it to and every relation over
the graph's entity rows, each layer naming the package the server
reports as its model, and `InspectDocumentWindow`, 64 bytes a page, pages
through the whole source with every entity on a page. The run with the
release packages is recorded in
`analysis/eval/records/full-text-graph-1948/README.md`.
The step's layer error, in the step failure, the complete graph and
the receipt, has kind `LAYER_ERROR_KIND_LIMIT` and the same code.

A model step whose ask for a session finds the model's queue full
([grpc.md](grpc.md), Flags) fails with `TURBO_E_BUSY`, and its layer
error has kind `LAYER_ERROR_KIND_BUSY`: the vector steps
(`turbo:sentence-vectors`, `turbo:chunk-vectors` and the others that
write vectors), `turbo:sparse`, `turbo:sat`, the `turbo-tagger:` head
steps of a bundle, `turbo:rerank`, `turbo:extractive-qa`, `turbo:gliner`
and `turbo:zero-shot-relations`. The input and the model are sound, and
the same call may be made again.

When normalization view steps (`turbo:normalize`, `turbo:normalize:unicode-form`,
`turbo:normalize:case-fold`, `turbo:normalize:whitespace`, `turbo:normalize:clean-text`, and
`turbo-structure:project`) precede tokenization, subword segmentation, chunking,
and embedding steps (`turbo:subwords`, `turbo:chunker`, `turbo:level-builder`,
`turbo:sentence-vectors`, `turbo:chunk-vectors`, `turbo:sparse`), downstream
annotators run on the normalized child view while projecting all span-anchored
layers bi-directionally back to `ViewId::SOURCE` at their default keys so
1-to-1 `Ix<L>` alignment with `Vectors<Sentences>`, `Vectors<Chunks>`, and
`SparseTerms<View>` is preserved across UTF-8, UTF-16, and Unicode code-point
offset modes.

The place-name step (`turbo-geo:names`, `turbo:entities`) finds the names
of the bundled gazetteer, cities and towns, with no model. The names are
also words, first names and single letters, so it writes only those that
the text writes as names (`turbo_geo::NamePolicy::Prose`), each with a
score, the entity's `probability` in a typed result: how often a name that
a text uses like it is a place by the labels of three sets of English
texts (LitBank, MASC and WNUT 2017).

| what the text makes of the name | example | a place in | score |
|---|---|---|---|
| shown as a place | `in Paris`, `Reading, MA` | 503 of 534 | 0.94 |
| more words than one | `New York` | 439 of 487 | 0.90 |
| one word with a capital | *Oslo* | 631 of 792 | 0.80 |
| also a word or a family name, with no evidence | `Reading is fun` | 109 of 492 | 0.22 |
| the start of an organisation's name | `Boston Globe` | 23 of 124 | 0.19 |
| also a first name, with no evidence | `Alice left` | 73 of 478 | 0.15 |
| a person's name | `Lady Warwick` | 1 of 175 | 0.01 |

Where a place's name is a part of an organisation's or a person's, the step
writes both, the longer name as an entity of its own and the location inside
it, under the names that the recognizers here use for them:

| entity | example | the same words as a label | shares words with one | score |
|---|---|---|---|---|
| `organization` | `Glasgow School of Art` with *Glasgow* (0.19), `University of Leeds` with *Leeds* (0.80) | 109 of 142 | 136 of 142 | 0.77 |
| `person` | `Lord Halifax` with *Halifax* (0.01), `Jack Lawton` with *Lawton* (0.01) | 99 of 175 | 174 of 175 | 0.57 |

The score is the share with the same words. That of a person is low because
the labels of MASC leave the title out (*Halifax* in `Lord Halifax`).
Where a longer name starts and ends is a guess: `London School of
Economics and Political Science` is cut short before *and*, `London School
of Hygiene & Tropical Medicine` before the mark, and `President George
Washington Bridge` gives the person `President George Washington`. Quotation
marks and apostrophes at its end are no part of it.
An entity's tokens are those that its name is in. In *London's bridges* the
span is that of *London*, and its token is *London's*, which is one word to
the tokenizer.
**The step is no name finder**: it reports an organisation or a person only
where the name of a gazetteer place stands inside theirs, so most of those in
a text are missing. `turbo:gliner` or `turbo-tagger:entities` finds names of
all kinds.

A location of 0.80 or more (`turbo_geo::PLACE_SCORE`) is a place. The names
below it, which are the doubtful places and every organisation and person,
are for a caller that decides for itself, and the server's own readers that
take an entity for sure leave them out: the entities that
`turbo-namefind:rule-entities` merges, `turbo:concepts`,
`turbo:zero-shot-relations`, `turbo-tagger:relations`, `turbo-tagger:coref`
(where such a name is a chain by itself), the search projection, the
entity lane of the heatmap, the TSV and CSV formats, which have no column
for a score, and the ontology trainer. Do the same before you give the
locations of a result to `turbo_geo::GeocodeAnnotator` and
`turbo_geo::DocumentRegionAnnotator`: the two take every location at face value and do not look at its score, so the
family name in `Kevin Windsor` would vote for Canada. The crate's
`turbo_geo::NameAnnotator` writes only the names of 0.80 or more unless
`with_both_readings` is called, as this step does. The rustdoc of that
method lists the other readers in the crates that take every entity for
certain, such as the entity linker.

The scores say how sure the reading is and not which of the world's places
of that name is meant. They come from English texts that the rules were
written with, so on other texts the shares can be lower, and in other
languages they are a guide only. In the short messages of WNUT 2017 the
least sure of the places, one word with a capital, is one in 62 of 120
(0.52), against 0.84 in LitBank and 0.85 in MASC.

The counts in the two tables above can be repeated:
`analysis/query/examples/place_name_scores.rs` reads the folders of the
three sets and prints them.

| texts | revision | place | person | organisation |
|---|---|---|---|---|
| LitBank, 100 texts | commit `3e50db0f` | *GPE*, *LOC*, *FAC* | *PER* | *ORG* |
| MASC, 390 documents, without Twitter | 3.0.0 | `location` | `person` | `org` |
| WNUT 2017, 5,690 messages | commit `e52a2d2a` | `location` | `person` | `group`, `corporation` |

A place counts as one when a label of a place has all of its words inside.
An organisation or a person has the same words as a label when the two spans
are equal, and shares words when they have a character in common.

A name is read as a place by these rules:

- a name starts with a capital, and a name of one word has three letters
  or more: `a nice day for reading` and `20 C` hold no place;
- a name of one word that is also a common word or a common first or
  family name (*Reading*, *Nice*, *Austin*, *Florence*) needs evidence:
  - before it, a word such as `in`, `near` or `from`, `moved to`,
    `welcome to`, `landed at` and the like, or `the city of`, `the port
    of`, `the mayor of`;
  - after it, a country or a US state (`Reading, MA`, `Denver
    (Colorado)`), a word such as `police`, `airport` or `suburbs` (`the
    Phoenix police`), or what a city is said to be (`Sofia is the capital
    of Bulgaria`, `Alice is a city in Texas`);
  - a place next to it in a list (`Boston, Austin and Phoenix`) or a route
    (`the train from Rome to Florence was late`). After `and` a first name
    counts where the list ends with it, and not where the sentence goes on:
    `Boston and Alice went home` and `offices in Denver and Austin are open`
    look the same, so *Austin* has a low score there;
  - for a name that is a word and no first or family name, `went to`,
    `visited` or `at` before it (`He went to Shanghai`, and not `She went
    to Alice` or `He visited Castro`), when the name does not go on (`at
    Mobile World Congress`) and nobody is looked, shouted or aimed at
    (`They fired at Reading`, `good at Reading`);
  - for eight large cities that are seldom a person's name (Houston,
    Dallas, Denver, Sydney and the like), such evidence anywhere in the
    text, unless it also gives the name to a person (`Whitney Houston`);
- any other name of one word needs the same evidence at the start of a
  sentence or after a mark when the text also writes the word in lower
  case, in any language (`Tak for det. Mange tak!`);
- a name that starts the name of an organisation is no place by itself
  (score 0.19):
  words with a capital follow it, one of them a word for a newspaper (one
  of the first two), or for a school, a company or a public body (one of
  the first three): `the New York Times`, `Columbia University`, `Dover
  High School`, `the Boston Symphony Orchestra`. `New York City` and
  `Marion County` keep theirs. Right after a word such as `in` only the
  next word counts, so `In Detroit Ford Motor Company announced` has
  Detroit and `in London University` has no place. A tab or more than one
  space ends the name, and so does the name of the next field (`City:
  London Company: Acme`). Over a line break the name goes on inside a
  sentence, and not after a place by itself on its line or in its field,
  or where the next line starts a sentence (`He lives in London`, then
  `University fees rose`);
- a name of one word right after a title or a first name on its line is a
  person's and has the score 0.01 (`Lady Warwick`, `Mr. Ogden`, `Jack Lawton`), and wherever else
  the text has it, it needs the evidence above, unless the text also shows
  it as a place (`in Warwick`). It stays a place
  - before a state or a country (`1 Science Dr Boston, MA`), but not before
    a degree, which needs a ZIP Code to be a state (`Jack Ogden, MD`);
  - when the title or first name ends a longer name or stands for an
    office (`450 Harbor Dr. Chicago`, `Burger King London`, `Department of
    Justice Boston`). *Mr.*, *Lady*, *Sir* and ten more titles end no such
    name and count after any word (`In 2019 Mr. Ogden left`). The others,
    and first names, count after a word in lower case, a mark, one of the
    words that a sentence starts with, a date, a rank (`Prime Minister
    Ogden`) or a job (`Coach Jack Lawton`), which
    `analysis/geo/src/names/prose/person.rs` lists;
  - after a first name that is also a word, in English or another language
    (`Park Lane London`, `Von Hamburg bis Bremen`, and so `Ben Lawton`,
    listed in `analysis/geo/src/names/prose/not_first_names.txt`), or a
    place of the gazetteer (`the Sydney Melbourne route`);
  - elsewhere in the text, when it is a city of 500,000 people or more
    after a title or a first name alone (`Miss London smiled. London is
    big.`, `The Hilton Berlin opened. Berlin grows.`). After both it is a
    person's in all the text, at one mention (`Mr. Jack Oslo came. Oslo
    left.`) or at two (`Jack Oslo came. Mr. Oslo left.`), and so the
    second *Amsterdam* of `The Sir Albert Amsterdam opened. Amsterdam
    grows.` is lost at 0.80. After *Queen*, *King*, *Lord*, *Prince* or
    *Princess* and a first name such a city is a place there too, since
    ships and inns have those names (`Queen Mary London`).

  Hotels, shops and firms have first names, so after `Jack London wrote
  it.` and no title a later *London* by itself is a place with 0.80,
  though it may be the writer;
- in a line with no capital at all, a name of one word needs the evidence
  above, or `to` before it (`i moved to austin, texas`, `from london to
  paris`). So does a name made of ordinary words (`i live in little rock`,
  not `by the little rock`), since most lines of a paragraph with hard
  line breaks have no capital either, and so does one that is also a
  phrase of another language or a person's name (`terre haute`, `prince
  george`). A name that starts with an article of Spanish or French, or is
  a word of another language, needs it from English words: `i live in la
  paz` has the city, and `vive en la paz` and `en paro` have none. Five
  that Italian, German or Dutch write after their own `in` need a state or
  a country (`nome, alaska`, not `i live in nome`; Alta, Potenza, Salto and
  Tete are the others). Any
  other name of more words is found as it is (`my sister lives in new
  york`), but not after `a` (`a new york minute`). A common word needs more
  than `in` or `from`, so `in nice weather` and `skills in reading` hold no
  place, and `reading, pennsylvania` does. `the boston globe` is a
  newspaper here as well;
- a name also ends before a possessive `'s` (`Oslo's harbour`).

A name that needs evidence and has none is doubtful, large city or not
(`Sydney hosted the games`, `Mecca and Medina`), with the score 0.22, or
0.15 when it is a first name. The step still takes a rare family name for
the place where the text has no title or first name with it, and the place
that starts the name of a team (`the Chicago Bulls`), which no common word
gives away. A learned entity step tells those apart. A rule that lowers a score is kept narrow, since a person
with the score of a place costs less than a city without it. More cases
that the words do not settle:

- a place after a first name has the score of a person where the place is
  meant, as in the names of companies, ships and hospitals (`Elizabeth
  Arden Warwick`, `Queen Mary Dover`) and in `I told Jack Warwick was cold`, and so is the
  same name in the rest of a text that shows it as a place nowhere. In
  such a text `through` is no evidence, so `we drove through Warwick` is
  read as the person too;
- a title makes a person of any place of one word (`Miss London Crowned`);
- a headline that writes every word with a capital can look like the name
  of an organisation (`Flights To London Post Record Delays`), and a place
  before the word for a school or a company has the low score where the
  school is just one in that place (`London School Closed By Snow`, `She is from
  Boston School district`);
- a line without capitals has the place in names that are most often one
  (`rio grande`, `belo horizonte`, `st paul wrote letters`), and in `the
  new london` and the like.

Several steps match text as written and so read the cased view: the
rule sentence step (`turbo-sentdetect:rules`), the place-name step
(`turbo-geo:names`, `turbo:entities`), and the deterministic numeric,
temporal, time-grammar, and rule-entity steps (`turbo-numeric:money`,
`turbo-numeric:quantities`, `turbo-numeric:temporal`, `turbo-grammar:times`,
`turbo-namefind:rule-entities`). In a chain with
`turbo:normalize:case-fold` they read the chain with the fold steps left
out (or the source when the fold is the only normalizer), so every
non-fold normalizer in the chain still reaches them wherever the fold
sits, and their spans are in source offsets as always. No extra view is
built when the chain has no fold, has the fold last, or the request has
no step that reads cased text. A full fold also
rewrites spellings (`ﬁ` to `fi`, `ſ` to `s`), as NFKC (`turbo:normalize`,
`turbo:normalize:nfkc`) does, which would otherwise turn words the text
does not write into place names. Tokens, subwords and the steps that read
them keep reading the last view, folded. Structure blocks read it too and
do not depend on case. Every other step reads the source.
`server/tests/case_fold_sentences.rs` and
`server/tests/progressive_case_fold_names.rs` hold the two steps to the
results of the same request without the fold.

Span offsets cross in the unit a message names (`OffsetMode` on
`ChunkLevelsResult`, `SparseTermsResult`, `TokenVectorsResult`, and
`ExtractionResult`): UTF-8 bytes (the internal offsets), UTF-16 code
units (Java string indices), or Unicode code points, converted through
the view text's checkpoint table (`server/src/offsets.rs`) using
linear-scan column helpers (`OffsetTable::column_to_utf16` and
`OffsetTable::column_to_code_point`). When `text` is omitted on
`SparseTermsResult`, `TokenVectorsResult`, or `ExtractionResult` in
`OFFSET_MODE_UTF8`, spans cross as raw UTF-8 byte offsets; when `text`
is supplied (or when `offsets` is `OFFSET_MODE_UTF16` or
`OFFSET_MODE_CODE_POINT`), every span, occurrence, window, and fragment
is converted and validated against `text`. An offset
that is out of bounds, inverted, or inside a code point or a UTF-16
surrogate pair refuses with `TURBO_E_INVALID_ARGUMENT`; nothing is
snapped to a boundary. `ChunkLevelsResult` carries `turbo:chunks`,
`turbo:levels`, and `Embeddings` over the chunks in one round
trip, fragments included. `RoundTripDocumentGraph` takes binary
`DocumentGraph` bytes and answers with the same document imported and
re-exported through a `OnceLock<Codecs>` registry
(`server/src/results/document.rs`) initialized with all first-party
workspace `LayerCodec` registrations (`turbo-analysis-layers`,
`turbo-abbrev`, `turbo-chunker`, `turbo-coref`,
`turbo-encoding-layers`, `turbo-entity-linker`, `turbo-geo`,
`turbo-gliner`, `turbo-glossary-layers`, `turbo-group`,
`turbo-keywords`, `turbo-normalize-layers`, `turbo-relation`,
`turbo-schema-extract`, `turbo-stopword-layers`, and
`turbo-tokenize-layers`), listing every layer's standard id,
instance, provenance (annotator, version, model, config
hash), item count, and status (`OK`, `SKIPPED`, or `FAILED` with its
detail), and every view likewise. Layers whose codecs the server does
not register are refused by name, never dropped.

The listener serves with TCP_NODELAY set, so a unary call is not held
by Nagle and delayed-ACK interaction.

Every message is the data columns of one in-process result layer in the
layer's own layout, plus the model identity that produced it. Decoding
rebuilds the layer and re-proves its own `check`, so a malformed message
is refused the way the layer refuses a malformed column: a gRPC status
whose turbo-code is `TURBO_E_INVALID_ARGUMENT` (256, `INVALID_ARGUMENT`)
naming the column, never a panic. The RoundTrip rpcs exist so clients and
servers pin the wire format: the answer is the request, validated. They
are the shared layer's round-trip proof, and later stages build their own
rpcs from the same messages.

- `SparseTermsResult`: the `SparseTerms` layer: sparse rows
  by column, one entry per (unit, term), ascending term ids, finite
  weights over 0, a source span per input term (expanded terms carry
  none), occurrence spans where the producer recorded them, and optional
  calibrated `u8` / `u16` integer impacts (`impact`, `impact_bits`,
  `impact_scale`, `impact_w_max`, `impact_l1_rounding_bound`,
  `impact_dot_error_bound`, and `term_key`).
- `TokenVectorsResult`: the `Vectors<Subwords>` and `TokenVectorWindows`
  layers: one contextual vector per model token
  (little-endian f32, row-major, the way `raw_output_contents` carries
  vectors), the zero rows a producer could make no vector for, and the
  encoder windows on their text view, in text order, non-overlapping,
  that tie each row to its source span.
- `RerankScoresResult`: the `Reranked` layer: the source
  layer's items in relevance order, one finite descending score per item,
  the source key's instance name (two instances of one layer index
  different items under one type), and the scoring model's identity, not
  a bare float. `query` (`InputTokens`) says how much of the
  shared rerank query the model read: `kept`, `seen` when known, and
  `truncated`. It is absent on a legacy result or one where no rerank run
  was made.
- `ExtractionResult`: the `Answers` layer of extractive QA:
  ranked answer spans over a text view with scores, normalized
  probabilities, and the abstention score and its probability; an empty
  result is a calibrated abstention. Answers made of separated pieces
  carry their fragments beside the bounding envelope, so the gap inside
  a discontinuous answer never decodes as answer text.
- `RecordsResult`: the schema-extract `turbo:records` layer: the
  structured records of a schema extraction over one view's text, with
  every span offset in the message's `OffsetMode` (UTF-8 bytes, UTF-16
  units or code points, as `ChunkLevelsResult`). It carries the record
  types, every `record.field` path and every closed choice as named label
  lists; per record its type and instance; per span value its fragments,
  record, path, probability and logit, and the deterministic rows that
  corroborate it (0 glossary, 1 PII, 2 numbers, 3 locations); and per
  closed-choice value its record, path, choice, probability and logit.
  Decoding re-proves the layer's check: a value's path must be a field of
  its record's type, every record has a value, scores lie in [0, 1],
  logits are finite, and no label is listed twice. Support rows index
  layers of the producing document, which the message does not carry, so
  they are checked for order and source only. `RoundTripRecords` answers
  with the message it was given.

### The country of a document and its money

Five steps find the countries a text names, decide the currency of its
amounts and convert them. They run without a model. [money.md](money.md) has
the rules and the measurements.

| Step | Reads | Writes |
|---|---|---|
| `turbo-geo:countries` | `turbo:tokens`, the names of `turbo-geo:names` | `turbo:entities`: those names, with the names of countries and regions as `location` and the words of a people (`"Australian"`) as `nationality` |
| `turbo-geo:geocode` (`turbo:locations`) | those entities | `turbo:locations`, the coordinates of the places |
| `turbo-geo:document-country` (`turbo:regions`, `turbo:country-evidence`) | the entities and the coordinates | `turbo:regions`, the share of each country in the vote, and `turbo:country-evidence`, how many names spoke for each, how many are sure, in how many sentences, and how many doubtful, the country of the dateline, whether it is one for readers abroad, and whether the text has the credit of an international agency |
| `turbo-numeric:document-money` (`turbo:money-sources`) | the text, and `turbo:country-evidence` when there is one | `turbo:money`, and `turbo:money-sources`, what decided the currency of each amount or why nothing does |
| `turbo-numeric:converted-money` (`turbo:money-rates`) | `turbo:money`, `turbo:money-sources`, `turbo:document-date` | instance `converted` of `turbo:money`, and `turbo:money-rates`, the date and the rates |

A request names the last step it wants. The server adds those it reads from
that are missing, a tokenizer too, and leaves out what the request's document
graph has. The money step brings the steps that find the countries, since the
other amounts of a document decide a currency only where the countries it names
agree.
In a list with none of the five steps the server adds none.

As with every step the server adds, the answer has the layers of these too:
`turbo:tokens`, `turbo:entities`, `turbo:locations`, `turbo:regions` and
`turbo:country-evidence` beside the amounts. Their time is in the answer as
well: for 300 kB of news text `turbo-numeric:document-money` takes 17 ms with
them, and `turbo-numeric:money` 0.5 ms; for 2 MB it is 109 ms and 3 ms (AMD
Ryzen 9 9950X3D). A `home_country` avoids both the layers and the time (1 ms
and 8 ms): the server then adds these steps only when `least_source` asks for a
guess.

`turbo-numeric:money` reads every `$` as a US dollar, and says of no amount
what decided its currency. In a list with `turbo-numeric:converted-money` the
server runs `turbo-numeric:document-money` in its place, which writes the same
`turbo:money`. The answer is that of a request without the plain step, and the
events of the progressive call name `turbo-numeric:document-money`, also where
the request lists `turbo-numeric:money`. The two money steps without a
conversion are refused, since both write that layer.

A stored graph (`initial_graph`) that has amounts takes no money step, with a
conversion or without: the request is refused, and the message names the step it
lists. The conversion alone reads the amounts of the graph. Behind the plain step
it takes those that say their currency (`A$50`) and leaves the others out, unless
its `least_source` is `CURRENCY_SOURCE_DEFAULT`. A `home_country` cannot be
applied to such a graph, since its amounts have their currencies, and is refused
too. Send the text again to read the amounts by a home country.

A graph whose amounts are converted already takes no second conversion, into the
same currency or another, or at another date: the request is refused. Send the
text again, or the graph of `turbo-numeric:document-money`, and ask that one for
each currency.

The coordinates and the vote take a place only with a score of 0.80 or more,
and a nationality word counts for less than a country. With
`turbo-namefind:rule-entities` or a model's entities in the request the
country step writes the instance `countries`. The merged layer takes its
places, and leaves out the nationality words and the names below 0.80. After
`turbo:normalize:case-fold` the steps read the text before the fold.

**What decides a currency.** `$50` is a US dollar amount in one text and an
Australian one in another. `AnalyzePipelineRequest.money_currency` has what
the money step may use:

- `home_country`, the country the document is from, such as `AU`. It goes
  before the other amounts of the document. It is an assigned ISO 3166-1 code
  in capital letters. `au`, `ZZ` and `UK` are errors, and the message for `UK`
  names `GB`;
- `least_source`, the weakest evidence that decides. The order is
  `CURRENCY_SOURCE_WRITTEN`, `_GIVEN`, `_DOCUMENT`, `_DATELINE`, `_VOTE` and
  `_DEFAULT`. Unset it is `_DOCUMENT`: the amount itself, the home country,
  and a currency written elsewhere in the document. The last decides only when
  the text names the country of that currency in at least two sentences, more
  often than any other, and shows no sign of another country with the same sign
  ([money.md](money.md) lists what counts). It never decides for US dollars. It
  decides no `$` of a text with the credit of an international news agency: in
  the dateline (`PERTH, March 4 (Reuters) -`), in a byline, on a line of its own,
  in a line of copyright or in a sign-off with both of its parts (`(Reporting by
  Jane Doe; Editing by John Roe)`). Nor does it in one whose dateline gives the
  country, as for readers abroad (`PERTH, Australia -`). Send the home country
  `US` for copy of such an agency. The step finds the sentences itself:
  `turbo:sentences` in the request changes no currency.

An amount with the source `_DEFAULT` is undecided. Its `currency` is `USD` for a
`$`, which is not what the text says, and a view must not show it as US dollars.
`currency_confidence` puts the sources in order. It is no measured chance.

`_DATELINE` and `_VOTE` are guesses. A dateline is where a story was filed,
and not whose money it counts in. A text names countries it is not from, so
the vote decides only when `least_source` is `CURRENCY_SOURCE_VOTE`, and then
only when it is strong. `_DOCUMENT` can be wrong too, for a foreign price in a
text that names one country in two sentences and shows no other: `Canadian
retailer Orex rose to C$142.10. The firm is based in Ottawa. Delve added $3.20.`
gives two Canadian amounts.

**Conversion.** `money_conversion` goes with
`turbo-numeric:converted-money`, and either without the other is an error:

- `target_currency`, an ISO 4217 code in capital letters;
- `publication_date`, the day the document was published, as `2011-01-27`. It
  goes before every other date;
- `date_for_undated`, the date for a document without a `publication_date` and
  without a date in its text. With no date no amount is converted, since the
  rate of today is wrong for an old document;
- `round_to_minor_unit`, to round to cents and the like;
- `least_source`, the weakest evidence an amount is converted with, by default
  that of `money_currency`. An amount left out is counted. `£50` in a text
  that shows no currency has the source `_DEFAULT`, and so is left out too.

Without a `publication_date` the date of a document is the first full date in
its text (`turbo-numeric:document-date`). That is the day of publication for
an article that starts with it. A text that opens with another day, such as
`The law of 12 March 1998 is under review`, is converted at the rate of that
day. So send `publication_date` when it is known, and read
`MoneyRatesAnnotation.date_source` first: it says which date was used, and with
`none` no amount is converted.

The rates are those of a file in the form in which the European Central Bank
publishes the history of its reference rates. The operator gives it with
`--exchange-rates PATH` (`TURBO_KSERVE_EXCHANGE_RATES`), and the server reads
it once at start. A server without the file runs the other steps, and the
conversion fails with `TURBO_E_INVALID_STATE`, a message that names the flag,
and the layer error `LAYER_ERROR_KIND_UNCONFIGURED`.

**What the typed result has:**

| Message | Fields |
|---|---|
| `EntityAnnotation` | `country_code`, for a country, a region or a nationality word of the country step |
| `RegionVote` | `winner`, `mentions`, `words`: whether the country leads the vote by 0.25, how many names spoke for it, and how many of these are different. A winner is what the text is about, and a guess of where it is from |
| `CountryEvidenceAnnotation` | `dateline_country`, `international_agency` (whether the text has the credit of one), `foreign_dateline` (whether the dateline gives the country, as for readers abroad), and `names`: for each country with a vote or a sign how many names are `sure`, in how many `sentences` these are, how many are `doubtful`, and how many are `left_out` because they mean something else here |
| `MoneyAnnotation` | `currency_source` and `currency_confidence`, and `currency_mentions` for a vote; for an undecided amount (`CURRENCY_SOURCE_DEFAULT`) also `undecided`, the reason, and for `CURRENCY_UNDECIDED_OTHER_COUNTRY` the code in `undecided_country`; for a converted amount the same, with `source_currency`, `rate` and `rate_date` |
| `MoneyRatesAnnotation` | `target_currency`, `date`, `date_source` (`publication`, `document`, `request` or `none`), and how many amounts were `converted`, had no rate (`without_rate`), too weak evidence (`left_out`) or no date to convert at (`without_date`). The four add up to the amounts of the document. `least_source` and `least_deciding_source` repeat the weakest evidence that `money_conversion` takes and that `money_currency` lets decide |

```sh
turbo-kserve --listen 127.0.0.1:50051 --model bundle=testdata/tiny-bert-bundle,device=cpu,sessions=1 \
  --exchange-rates eurofxref-hist.csv

jq -Rs '{text: ., steps: ["turbo-geo:document-country", "turbo-numeric:converted-money"],
         money_currency: {home_country: "AU"},
         money_conversion: {target_currency: "USD"}, typed_result: {}}' article.txt |
  grpcurl -plaintext -d @ 127.0.0.1:50051 turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive
```

What a reader of entities does with those of the country step:

| Reader | What it takes |
|---|---|
| relations, coreference, concept tagging, the TSV and CSV exports, the ontology trainer | the places of 0.80 or more, and the nationality words |
| the search projection, the merge with a model or with the rule entities | the places of 0.80 or more, and no nationality word |
| the brat, JSON-LD and Markdown exports, the inspection calls | every name, each with its type and its score |

`InspectDocumentWindow` has a country chip when the vote has a winner.
`server/tests/document_region.rs` runs each case above on a served request.

## Rerank and highlight

`RerankAndHighlight` scores each of a request's `candidates` against its
`query` with the `TASK_RERANK` model `rerank_model` and answers them
best first: by `calibrated_probability`, then `raw_logit`, then input
order; a score of `-0.0` is answered as `0.0`, so it ties a `0.0`.
`RoundTripRerankAndHighlight` refuses results out of that order. The
probability is the model's score through the request's `calibration`,
else through the bundle's `calibration.tcal`, else
through the plain logistic function. For the best `highlight_top_k`
results (10 when 0) it answers up to `max_snippets_per_candidate`
(2 when 0) `highlights`: spans of the candidate's text in the request's
`offsets`, each with a `score` on the scale of the `highlight_mode`
that made it.

- `top_n` (field 17) is the most results answered, best first. 0
  answers every candidate. Highlights are attributed among the results
  answered, so `highlight_top_k` over `top_n` adds none.
- `highlight_min_score` (field 18) leaves out every highlight scoring
  under it. Unset, every highlight is answered. A value that is not
  finite is `TURBO_E_INVALID_ARGUMENT`.

The response's `rerank_input_tokens` (field 6) is the tokens the
candidates gave the rerank model, in the terms of `ModelInfer`'s
`input_tokens` ([kserve.md](kserve.md)): the positions the encoder ran.
A candidate is scored in windows of up to `max_tokens` (the session's
window when 0), each holding the pair template's special tokens, the
query as kept under `query_tokens`, and a slice of the candidate, so a
candidate longer than one window counts every window, the query and the
special tokens once in each, and with a `stride` under the window the
overlapping tokens count in each window too. It is summed over every
candidate scored, also those `top_n` leaves out, and comes from the
pair encoding the call makes (`turbo_session_pair_tokens`), not from a
second tokenizer pass. Highlights are not counted: neither the passes
of `embed_model` or `qa_model` nor the subword pass
`RERANK_HIGHLIGHT_MODE_SUBWORD_MAXSIM` makes without an `embed_model`.
It is 0 for a request with no candidates.

`POST /v1/rerank` of [http-json.md](http-json.md) is this call in the
Cohere and Jina spelling.

## Seeding structure from a parser

A client that already has a document's headings, lists and tables
(from docling, gRParse, a Markdown or HTML parser, a PDF layout tool) sends them
so the chunker cuts along them. `AnalyzePipelineRequest` takes them three
ways:

- `initial_graph`: DocumentGraph bytes holding a `turbo:structure`
  layer, which needs the Rust DocumentGraph writer.
- `structure_seed`: a `StructureSeed` message, the text plus one
  `StructureBlock` per block, which any language with protobuf builds.
- `pipestream_document`: binary `ai.pipestream.document.v1.Document`
  protobuf bytes from gRParse or a compatible parser, decoded directly on
  the server into `turbo:structure`, `turbo:tables`, `turbo:layout-boxes`,
  `turbo:source-items`, `turbo:key-value-pairs`, and `turbo:boilerplate`.

A block names its `kind` (`StructureBlockKind`), its `start` and `end`
in the request's `offsets` unit (UTF-8 bytes, UTF-16 units as Java
strings index, or code points as Python strings index), its `level`
(a heading's or section's level, a list's, list item's or quote's
nesting, 0 otherwise) and its `parent`, the index of the enclosing
block, unset at the top. The server builds the default
`turbo:structure` layer from the blocks, with provenance
`turbo:structure-seed`, the layer an `initial_graph` written with that
provenance holds; the steps then run as they do over that graph. The
seed carries the text, so `text`, `source_bytes` and `initial_graph`
stay empty beside it.

Blocks are a tree in text order: each starts at or after the block
before it, lies inside its parent, which comes before it, and starts
after its previous sibling ends. A block with an unspecified or unknown
kind, a level over 255, a span outside the text or inside a code point
(or a UTF-16 surrogate pair), a parent at or after it, or a span that
overlaps a sibling or leaves its parent refuses the call before it
streams, `INVALID_ARGUMENT` with `TURBO_E_INVALID_ARGUMENT` and a
message naming the block (`structure_seed block 3 overlaps the block
before it`).

For the text

```
# Café menu

- crème brûlée
- 😀 soup

| a | b |
| ü | é |
```

a heading, a list and a table, in UTF-16 units:

| Block | kind | start | end | level | parent |
|---|---|---|---|---|---|
| 0 | `STRUCTURE_BLOCK_KIND_HEADING` | 0 | 11 | 1 | |
| 1 | `STRUCTURE_BLOCK_KIND_LIST` | 13 | 37 | 1 | |
| 2 | `STRUCTURE_BLOCK_KIND_LIST_ITEM` | 13 | 27 | 1 | 1 |
| 3 | `STRUCTURE_BLOCK_KIND_LIST_ITEM` | 28 | 37 | 1 | 1 |
| 4 | `STRUCTURE_BLOCK_KIND_TABLE` | 39 | 58 | 0 | |
| 5 | `STRUCTURE_BLOCK_KIND_TABLE_ROW` | 39 | 48 | 0 | 4 |
| 6 | `STRUCTURE_BLOCK_KIND_TABLE_CELL` | 41 | 42 | 0 | 5 |
| 7 | `STRUCTURE_BLOCK_KIND_TABLE_ROW` | 49 | 58 | 0 | 4 |
| 8 | `STRUCTURE_BLOCK_KIND_TABLE_CELL` | 51 | 52 | 0 | 7 |

The emoji is two UTF-16 units, so item 3 ends at 37 in UTF-16 units, 36
in code points and 43 in UTF-8 bytes. From Java:

```java
String text = "# Café menu\n\n- crème brûlée\n- 😀 soup\n\n| a | b |\n| ü | é |\n";
int at = text.indexOf("# Café menu");
StructureSeed seed = StructureSeed.newBuilder()
        .setText(text)
        .addBlocks(StructureBlock.newBuilder()
                .setKind(StructureBlockKind.STRUCTURE_BLOCK_KIND_HEADING)
                .setStart(at).setEnd(at + "# Café menu".length()).setLevel(1))
        // ... the list, its items, the table, its rows and cells ...
        .build();
AnalyzePipelineRequest req = AnalyzePipelineRequest.newBuilder()
        .setOffsets(OffsetMode.OFFSET_MODE_UTF16)
        .setProfile("default-v1")
        .setStructureSeed(seed)
        .build();
```

`server/tests/progressive_seed.rs` holds the server to this: the seed
above in each offset unit gives the same graph, byte for byte, as the
same structure sent as `initial_graph`, and every refusal above names
its block. The Java and Python stub clients (`clients/java`,
`clients/python/smoke_test.py`) send a heading and a list as a seed
against the release binary and check an overlapping block is refused.

### Seeding from an `ai.pipestream.document.v1.Document`

`AnalyzePipelineRequest.pipestream_document` (field 21) accepts raw binary
`ai.pipestream.document.v1.Document` protobuf bytes. It is mutually
exclusive with `AnalyzePipelineRequest.text`,
`AnalyzePipelineRequest.source_bytes`,
`AnalyzePipelineRequest.initial_graph`, and
`AnalyzePipelineRequest.structure_seed`; setting any of those alongside
`pipestream_document` fails before streaming with `INVALID_ARGUMENT`
(`TURBO_E_INVALID_ARGUMENT`, field 21) naming the conflicting fields.

Two limits bound a Document. Its bytes are bounded by the request limit,
`--max-message-bytes` ([grpc.md](grpc.md#message-and-stream-limits)), and
by no other: page and picture images are most of a large Document, and
seeding steps over them. The text laid out from it is bounded by
`max_graph_bytes` like every other input, and a Document with more text
fails before streaming with `OUT_OF_RANGE` (`TURBO_E_CAPACITY`) naming
`pipestream_document text`. A server that is sent Documents with their
images sets the request limit to fit them, for example
`--max-message-bytes 1073741824`; with the default of 64 MiB a larger
request is `RESOURCE_EXHAUSTED` before it is read.

The server walks `#/body` and `#/furniture` in reading order, validates
every `$ref` pointer, hierarchy edge, table grid, bounding box, page
number, and media timestamp, and seeds five layers on the source view
under annotator `turbo:pipestream-seed`:

- `turbo:structure`: titles, nested section headers and sections,
  paragraphs, lists and list items, code blocks, formulas, quotes and
  admonitions, captions, footnotes, page headers, and page footers.
- `turbo:tables`: full cell grids (`row_span`, `col_span`, column headers,
  alignment, and row bounds) from table items and derendered chart
  metadata so `turbo:chunker`, `turbo:table-boundaries`, and
  `turbo:table-headers` (`turbo:chunk-table-headers`) preserve atomic rows
  and governing headers, with any `unplaced_cells` emitted in reading order
  immediately after the grid.
- `turbo:layout-boxes`: 1-indexed page numbers and top-left normalized 2D
  bounding boxes (converting bottom-left coordinates against the declared
  positive page height, unioning same-page multi-entry boxes, and projecting
  disjoint `charspan` sub-ranges) in non-overlapping text order. A
  `charspan` counts code points in the item's `text`. Only when `orig` is
  `text` with a prefix in front (a list marker) does it count in `orig`,
  and it is moved onto `text`. When the producer changed the text inside
  the item (a word hyphenated across a line or page break joined in `text`
  and kept as read in `orig`), the `charspan` is taken as counting in
  `text`, and one that reaches past the end of `text` is refused.
- `turbo:source-items`: one item per source item with text, in
  non-overlapping text order: its span, the `self_ref` the document gave
  it, the `container_ref` of the enclosing item when the reference names a
  finer child (a table cell with content of its own, a key or a value), its
  label (`title`, `section_header`, `table`) and whether it is furniture. A
  `SourceItemAnnotation` in the typed result, in the result's view and
  offsets, so the items a chunk covers are the ones whose spans overlap the
  chunk's. A reference can recur: each cell of a table without cell
  references has the table's.
- `turbo:key-value-pairs`: key/value spans extracted from key-value and
  form graphs, form fields, and paired field headings and values.
- `turbo:boilerplate`: header, footer, navigation, and template flags
  aligned to `turbo:structure` for items from `#/furniture` or furniture
  content layers.

When `steps` is empty (under the default step list or a built-in or
configured profile such as `default-v1`, `retrieval-v1`, `minimal-v1`, or
`annotate-v1`) on a seeded document, structure-block detection
(`turbo-structure:blocks`) is omitted automatically so the upstream
`turbo:structure` layer is preserved.
When a normalizer runs before `turbo-sentdetect:rules` over a document
that arrives with table rows (a seeded or initial `turbo:tables` layer),
rule sentences also end at every table start, row
start and table end, so no sentence crosses a row; prose outside tables
keeps its sentences, including lines that wrap.
When the upstream payload carries a non-empty
`ai.pipestream.document.v1.ParseIdentity` and
`AnalyzePipelineRequest.binding` is unset, the server derives
`InputBinding` deterministically (`InputBinding.parse_artifact_id` naming
the producer and build, and `InputBinding.parse_artifact_digest` holding
the 64-character lowercase hex SHA-256 over canonical
`ai.pipestream.document.v1.ParseIdentity` fields); an explicit
`AnalyzePipelineRequest.binding` supplied by the caller always takes
precedence. Structural defects (reference cycles, duplicate DAG visits,
unreferenced arena items, broken `parent`/`children` links, unresolved or
unsupported `$ref` targets, out-of-bounds, overflowing, or overlapping table cells,
non-finite or inverted bounding boxes, bottom-left boxes without a positive
declared page height, `page_no` below 1, invalid `charspan` bounds,
one item's boxes mixing entries with and without `charspan`, boxed
`charspan` ranges on one item that overlap, multi-page boxed `charspan`
entries whose `orig` remapping clears a range, whose leaf-local ranges a
non-leaf table or graph cell subtree would strip, or that cover no
non-whitespace item text, a table cell
bbox with no page declared on its table, row or referenced item, a table
cell bbox whose row, table and referenced item declare different pages
(the row's page, else the referenced item's first page, else the table's
first page, must be one every declaring level names), a grid
repeat that differs from its spanning cell, unsupported provenance locators (`byte_range`, `grid`, `line_range`),
inverted media time ranges, or corrupt protobuf wire bytes) refuse the call before
streaming with `TURBO_E_INVALID_ARGUMENT` naming field 21 and the offending
`self_ref`.

## Capabilities

`Capabilities` answers with what a client needs to refuse its own
request, per loaded bundle:

| Field | Meaning |
|---|---|
| `name` | The name requests use. |
| `model.id` | The model identifier from the bundle manifest. Requests use the served `name`, which can be an alias. |
| `model.revision` | The bundle revision (`manifest.model.revision`). Repackaging the same upstream commit can change this value. |
| `model.sha256` | SHA-256 of the loaded bundle manifest, or the package identity digest for GLiNER and relation packages. |
| `source.repository` | The upstream repository URL or identifier recorded in `manifest.model.source.repository`. |
| `source.commit` | The upstream checkpoint revision recorded in `manifest.model.source.commit`. |
| `task` | The task it serves, the header constant's name (`TASK_EMBED`, `TASK_RERANK`, or `TASK_EXTRACTIVE_QA`). |
| `roles` | The prompt roles it takes: `PROMPT_QUERY` for a non-empty `prefix_query`, `PROMPT_DOCUMENT` for a non-empty `prefix_document`, `PROMPT_NONE` when it carries neither. |
| `widths` | `dim` first, then the `output_dims` a request may name by `output_dim`, ascending. |
| `context_limit` | The session's row ceiling, specials included: the longest token row a run accepts, and the largest `max_tokens` a text request may name. A longer row is `TURBO_E_CAPACITY` naming `max_seq`. The default embedding text-row budget can exceed this ceiling. |
| `batch_limit` | Rows per run; a larger batch is `TURBO_E_CAPACITY` naming `max_batch`. |
| `schema` | The limits an extraction schema may carry, the schema-extract crate's `Limits` (`max_entity_types`, `max_classification_tasks`, `max_labels_per_task`, `max_structures`, `max_fields_per_structure`, `max_text_bytes`, `max_prompt_subwords`, `max_words`); unset until the server loads a bundle whose task reads a schema. |
| `head_steps` | The `AnalyzeDocumentProgressive` head steps the bundle's heads serve (`turbo-tagger:pos`, `turbo-tagger:morphology`, `turbo-tagger:entities`, `turbo-tagger:dependencies`, `turbo-tagger:lemmas`, `turbo-tagger:spans`, `turbo-tagger:relations`, `turbo-tagger:sentences`, `turbo-tagger:words`, `turbo-tagger:coref`, `turbo-tagger:xpos`), in that order; empty for a bundle without heads. |
| `vocabulary` | Optional stored `stopwords` and `glossary` `VocabularyArtifactRef` bindings bound to the bundle at `LoadBundle`. |
| `execution` | Typed `BundleExecution` (`backend`, `kind`, `device_name`, `ordinal`, `compute_dtype`, `precision`, and `parts` as `ExecutionParts`). Session-backed bundles report runtime and session values. GLiNER, GLiNER2 and GLiREL packages read placement back from the opened encoder session (or CPU fallback when no core bundle is present) and fill `parts` with `encoder`, `recurrent`, and `heads` (`DeviceName`). |
| `truncate_limit` | `TASK_EMBED` only: the default token budget of one embedding text row (vectors and vector codes), specials and any prompt prefix included, used when the request names no `max_tokens`. It is the bundle's own length, not the session's: `static_embedding.max_length` for a static model (512 for the potion models, whose `context_limit` is 8192), else `embed.max_seq`. A longer text is cut to it under `TRUNCATE_MODEL`, `TRUNCATE_RIGHT` or `TRUNCATE_LEFT`, and is `TURBO_E_CAPACITY` naming `max_tokens` under `TRUNCATE_NONE`. A request's own `max_tokens` replaces the budget, up to `context_limit`. A row of this budget still over `context_limit`, on a fixed-shape artifact or a server started with a smaller `max_seq`, is `TURBO_E_CAPACITY`, not cut again. Sparse terms, token vectors, and multires vectors use `context_limit` as the default window budget. A value of 0 for `truncate_limit` means the embedding text-row budget does not apply to that task. |
| `checkpoint_sha256` | `TASK_OPEN_SPAN` only: the SHA-256 of the GLiNER package's encoder `weights_sha256` and `heads_sha256`, joined by `:`, the source weights the load checked. A sealed copy, an alias and another runtime build of one checkpoint share it; a separately tuned head or encoder does not. `open_span.ensemble` counts voters by it. Empty for other tasks. |
| `sparse_embeddings` | `TASK_EMBED` only: whether the loaded model has the masked-language head that learned sparse terms need. Unset for other tasks. |

`LoadBundle` and `Capabilities` report the same source until the model is
unloaded. GLiNER and GLiNER2 packages use the encoder package's
`source_repository` and `source_revision` for both `source` and `ModelRef` id
and revision, while GLiREL takes both `source` and `ModelRef` from
`glirel.json`'s `repository`, `revision` and `sha256`. For a standard bundle, use
`source.commit` to identify the upstream checkpoint and `ModelRef.revision` to
identify the bundle revision.

For `TASK_RELATION`, GLiREL advertises its word ceiling in `schema.max_words`
(512 for `jackboyla/glirel-large-v0`); zero in `schema.max_text_bytes` or in
GLiNER2's `schema.max_words` means that no separate limit is advertised for
that field. Relation labels, prompt markers, and input text share the
encoder's subword budget.

The limits are the session's: what a request is actually held to, where a
server started below the model's limits. `truncate_limit` alone is the
bundle's, so a client sizing chunks for an embedding text with no
`max_tokens` reads the smaller of the two. The response's `limits` field
names what one result message may carry (`max_sparse_entries`,
`max_sparse_occurrences`, `max_token_vector_bytes`, `max_rerank_items`,
`max_answers`, `max_record_values`, `max_mapping_edits` and the rest); a larger message is `TURBO_E_CAPACITY` (771,
`OUT_OF_RANGE`, docs/kserve.md, Errors) naming that limit, and nothing is
truncated.

The listing follows the bundles: `LoadBundle` serves one more and answers
with its entry, `UnloadBundle` stops serving a name (requests holding its
sessions finish; the name is then refused as never served), `ReloadConfig`
swaps in what the `--config` file lists now (docs/grpc.md, Reloading the
config file), and the next `Capabilities` shows the change.

`ReloadConfig` is all or nothing: a file that does not read, a load or
warming pass that fails, or a configured profile that does not pass
against the models the file would serve answers with its `turbo-code`
(`TURBO_E_BUNDLE_NOT_FOUND`, `TURBO_E_INVALID_ARGUMENT` and the rest,
docs/kserve.md, Errors) and changes nothing. A server started without
`--config` answers `TURBO_E_INVALID_STATE` (`FAILED_PRECONDITION`), as
does a reload asked for while the start still loads its models, one that
finds the served list moved by another `LoadBundle` or `UnloadBundle`
while it loaded, and one the server's stop overtook. A file over
`max_loaded_models` is `TURBO_E_CAPACITY`, refused before anything loads. The
light build ([kserve-lite.md](kserve-lite.md)) serves `ReloadConfig` under
`--admin` and reloads on SIGHUP as the full build does.

Load, unload and reload are admin calls, and the server does not serve them by
default: start it with `--admin` (docs/grpc.md, Flags) to answer them
(which also allows starting with zero pre-loaded models),
and until then they refuse with `TURBO_E_UNSUPPORTED` (`UNIMPLEMENTED`).
`LoadBundleRequest` accepts a `device_name` (backend and ordinal), a
`device` index, or `select_device = true` to let the server choose. For
session-backed bundles, the server chooses via `turbo_runtime_select`.
The request can also carry `vocabulary`
(`VocabularyBinding`, field 13; see
[docs/grpc-vocabulary.md](grpc-vocabulary.md)) to bind stored
`stopwords` and `glossary` artifacts (`VocabularyArtifactRef`:
`artifact_id` plus `sha256`) as the bundle's default vocabulary,
advertised on `BundleCapabilities.vocabulary` (field 10). Any load,
vocabulary resolution, or session creation
failure returns its mapped gRPC status code with `turbo-code` and
`turbo-field` trailing metadata (docs/kserve.md, Errors).
Every load checks the licences the bundle or package names before
anything is loaded, with or without a catalog (docs/kserve.md, Licences
at load): the model's `model.license`, the data each head was trained
on (`head_provenance[].spdx`), and a package's `glirel.json`,
`deberta.json` under `encoder/` and `manifest.json` under
`encoder-bundle/`. A permissive licence needs nothing. An accept-first
licence (docs/zoo.md, licence classes) needs the acceptance of `user`
(field 12) in the acceptance file, the catalog's or else the zoo
home's; a `LicenseRef-RestrictedPublic` bundle names no host, so any of
the user's acceptances under that licence counts. A restricted licence
(the zoo's refused class) or one the zoo does not know has nothing the
file can hold. Either kind also loads when the request names it in
`accept_licences` (field 15): the person loading has read the terms and
accepts them for this load, and nothing is recorded. Otherwise the load
refuses with `TURBO_E_INVALID_STATE` (`FAILED_PRECONDITION`) naming
every licence still to accept, the text to read and how to accept it,
with one `turbo-licence` metadata value per licence (percent-encoded),
which is what `accept_licences` names; `turbo-field` is 12 when the
server has an acceptance file and `user` is empty.
A head whose `license_class` needs acceptance while `head_provenance`
names no licence for it that needs a yes is refused by name
(`TURBO_E_INVALID_STATE`) before anything is asked, since there are no
terms a person could have accepted.
Even with the flag they take a plaintext, unauthenticated gRPC port into
trust, the same trust every request already carries; put the port behind
what a deployment uses for that (docs/grpc.md, Starting it).

A request is bounded before anything is allocated. `sessions` over
`max_sessions_per_model`, or a registration past `max_loaded_models`,
refuses with `TURBO_E_CAPACITY` naming the limit; both caps are listed
in `CapabilitiesResponse.server`, and a client reads them there before
asking. One request's load, answer, and rollback carry the exact
registration it made: a same-named replacement is a different
registration and is never touched.

`CapabilitiesResponse.runtime_warnings` (field 5) lists
what the runtime logged at warning or error level since the server
created it, oldest first, each a `RuntimeLogEntry` of a
`RuntimeLogLevel` and the library's message: a backend whose probe
failed, a device whose description could not be read, a kernel path or
a tuning cache the library gave up on. At most 64 are kept, and
`runtime_warnings_dropped` (field 6) counts the ones after them. The
server also prints every runtime message of info level and above on
stderr as `turbo-kserve: runtime: <level>: <message>`, among them one
line for each linked backend that answered a device count, with the
number it lists. The runtime is created by the first load or the first
`Capabilities` call, whichever comes first, so the answer carries what
its probes logged. `Capabilities` is not an admin call, and a message can
name a file on the server (a kernel or tuning cache path), so any caller
that may list capabilities reads those paths.

`CapabilitiesResponse.methods` (field 7) lists the full gRPC path of
every method this server answers, sorted, such as
`/turbo.result.v1.AnalysisService/ProjectChunks`: the methods of each
service it mounts, with the sink receiver's only when one is mounted. A
method that is not listed answers `UNIMPLEMENTED` whatever the request; a
listed one can still refuse a call by how the server was started, as an
admin call does without `--admin`. The full build lists
every method of this page; the light build
([kserve-lite.md](kserve-lite.md)) lists `Capabilities`, `LoadBundle`,
`ProjectChunks`, `ReloadConfig` and `UnloadBundle` of this service beside
the KServe v2, health, catalog and reflection methods, and a client reads
the list to tell which build it reached.

### Devices found

`CapabilitiesResponse.devices` (field 8) lists every device the runtime
found on the machine, whether or not a bundle is loaded on it, so a
client can offer a device before it loads anything there. The CPU is
always listed, last.

| Field | What it holds |
|---|---|
| `backend`, `ordinal` | The device's name: with these two, the `DeviceName` that `LoadBundle` takes, and the `cuda:0` of `--model device=` (docs/grpc.md, Device names and indices). |
| `kind` | `DEVICE_KIND_CPU`, `_GPU`, `_IGPU` or `_NPU`. |
| `device_name` | What the driver calls it. |
| `arch` | The label benchmarks are filed under, such as `rtx4080`, `b70` or `m2`; for a CPU its instruction set. |
| `vendor` | Who makes it; empty if unknown. |
| `memory_total` | Its memory in bytes, host memory for a CPU or a device that shares it; 0 if unknown. |

A device whose description could not be read is still listed by
`backend` and `ordinal`, with `DEVICE_KIND_UNSPECIFIED` and empty
texts; `runtime_warnings` says why. A device of a backend this version
of the API has no value for (a newer runtime library) is listed with
`DEVICE_BACKEND_UNSPECIFIED`, and that backend has no `backends` entry.

`CapabilitiesResponse.backends` (field 9) has one `BackendStatus` for
every backend the runtime knows (`cpu`, `cuda`, `levelzero`, `metal`,
`hailo`, `npu`): the ones linked into this binary first, in device
order, then the others. It answers the question the device list cannot:
why a device is missing.

| `linked` | `devices` | `probe_failure` | What it means |
|---|---|---|---|
| false | 0 | empty | This build does not include the backend. Another build of the same version can use such a device. |
| true | 0 | empty | The backend is in the build and the machine has no such device. |
| true | 0 | a reason | The backend is in the build and its probe failed: no driver, a driver older than the runtime, a device that is busy. |
| true | 1 or more | empty | That many of its devices are in `devices`. |
| true | 1 or more | a reason | That many are in `devices`, and at least one more failed its probe: the reason names it. |

The listing is read once, on the first `Capabilities` call or the first
load, and kept (calls that arrive together wait for that one read): a device plugged in later is not seen until the server
restarts. A device being listed says the runtime can open it, not that
a given bundle runs there: a bundle loads on the backends its artifacts
name (docs/bundle.md), and `LoadBundle` refuses the others. Both builds
answer these two fields.

### Load GLiNER packages

Start `turbo-kserve` with `--admin`. Point `bundle` to the converted
GLiNER, GLiNER2 or GLiREL package directory on the server. For example, with
grpcurl and a local plaintext gRPC listener:

```sh
grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto \
    -d '{"name":"gliner","bundle":"/models/gliner","sessions":1,
         "deviceName":{"backend":"DEVICE_BACKEND_CPU","ordinal":0},"precision":0}' \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/LoadBundle
```

Use the returned served name as `model` for GLiNER or `relation_model`
for GLiNER2 and GLiREL
([glirel-relations.md](glirel-relations.md#on-a-device-and-in-the-server)). For
an accept-first GLiREL package (`CC-BY-NC-SA-4.0`), pass `user` (field 12)
naming a user who accepted that licence, or name it in `accept_licences`.

With `device_name` set, leave `device` at zero and `select_device` false.
To select automatically, set only `select_device = true` among the device
fields. For a sealed package, the server tries eligible accelerators in
rank order. It skips an accelerator only if it does not support the request
or lacks a matching encoder artifact. If it exhausts the candidates, it
tries CPU. Any other error, including out of memory, an unavailable device,
a runtime error, or a seal or integrity failure, stops the load immediately
without trying another device. Legacy packages without an embedded bundle
or seal run only on CPU, and automatic selection chooses CPU for them.
With neither selector set, `device` is a runtime position and defaults to
zero, which can identify an accelerator.

An explicit device request must load on that device. With a valid selector
and supported precision, an absent named device or an out-of-range or
detectably shifted runtime position returns `TURBO_E_DEVICE_NOT_FOUND`
(`FAILED_PRECONDITION`). If the backend cannot count its devices or the
requested ordinal fails its probe, the load returns
`TURBO_E_DEVICE_UNAVAILABLE` (`UNAVAILABLE`) with the backend diagnostic.
A named CPU selector requires ordinal 0.
A listed backend without a compatible encoder artifact returns
`TURBO_E_UNSUPPORTED_OPTION` (`UNIMPLEMENTED`).

Send `TURBO_PRECISION_MODEL` (0, the default), `TURBO_PRECISION_FASTEST` (1,
for sealed packages on `cuda` and `levelzero`), or `TURBO_PRECISION_EXACT` (2)
as the numeric `precision`. The legacy CPU encoder computes in F32 and refuses
`TURBO_PRECISION_FASTEST` with `TURBO_E_UNSUPPORTED_OPTION` (`UNIMPLEMENTED`).
For a sealed package, the compute dtype depends on the selected encoder session
(`DTYPE_F16` at `TURBO_PRECISION_FASTEST` on CUDA and Level Zero); requesting
`TURBO_PRECISION_FASTEST` on CPU, Metal, or Hailo returns
`TURBO_E_UNSUPPORTED_OPTION` (`UNIMPLEMENTED`). Unknown values return
`TURBO_E_INVALID_ENUM`. See
[Device and precision in the server](gliner.md#device-and-precision-in-the-server).

`sessions`, `max_batch` and `max_seq` of the request are the package's
encoder sessions, the rows a session takes in one run, and its longest
sequence, as for the `--model` settings of the same names. See
[Sessions and limits in the server](gliner.md#sessions-and-limits-in-the-server).

## A client call

With [grpcurl](https://github.com/fullstorydev/grpcurl), against a server
started as in docs/grpc.md:

```
grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto \
    localhost:8081 turbo.result.v1.AnalysisService/Capabilities

grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto \
    -d '{"name": "more", "bundle": "testdata/tiny-bert-bundle",
         "device": 0, "sessions": 1}' \
    localhost:8081 turbo.result.v1.AnalysisService/LoadBundle

grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto \
    -d '{"model": {"id": "org/m", "revision": "r1", "sha256": "abc"},
         "row": [0, 2], "term": [3, 9], "weight": [0.5, 1.25]}' \
    localhost:8081 turbo.result.v1.AnalysisService/RoundTripSparseTerms
```

From Rust, the crate's generated client does the same, and
`turbo_kserve::results` converts between the messages and the in-process
layers: `Wire::to_msg` builds a message from a result, `Wire::from_msg`
reads one back with the message's own validation.

## Typed document inspection

`InspectDocumentGraph` projects a binary graph into `TypedDocumentResult`
for a requested view and offset mode. `RoundTripTypedDocument` validates
and echoes the typed message; it does not reconstruct a native `Document`.

A layer over another view is projected through the lowest common
ancestor of its view and the requested one, as `Document::map_span`
maps spans, so a span outside the edits between the two keeps its exact
bytes; a detour through the source would widen it to the whole of every
lossy edit above that ancestor. Every projected `SpanFragment`
says what the projection did to it (below). In debug builds, and so in
tests, the projection runs the `RoundTripTypedDocument` validation on its
own message and refuses, with `TURBO_E_INVALID_ARGUMENT`, a document it
cannot project to a message that validation accepts. Release builds skip
that check, which costs half to three quarters as much as the projection
itself.

A `turbo:pii` payload sits only on a `turbo:pii` layer, has at least one
span, and needs a `PiiKindRef`: a built-in `PiiKindId` (1 to 30) or an
index into the layer's `custom_pii_kinds`, and a `PiiConfidenceTier`
(format 1, checksum 2, labelled checksum 3, labelled 4).
`UNSPECIFIED` (0) and unknown numbers are refused. `custom_pii_kinds` is
empty on every other layer; on `turbo:pii` it holds at most 256 distinct
names of 1 to 64 bytes, none a built-in kind name. A refusal
names the layer, the row and its wire spans, never the mention's text, a
custom kind name or the refused number. A mention whose
text the requested view deletes keeps an empty span where it was.

A `turbo:pii-edits` layer projects one `PiiEditAnnotation` (oneof arm 98)
an edit: the annotation's spans are the replacement on the requested view;
`source` is the replaced bytes on the parent of the layer's native view in
canonical UTF-8 bytes, whatever the `OffsetMode`; `members` are rows of
the covered `turbo:pii` layer, ascending; `rule` is `default_rule` or a
`PiiKindRef` into the layer's `custom_pii_kinds`, which repeats the
covered pii layer's table; `strategy` is a `PiiStrategy`; and
`policy_revision` is the caller's number. No value is carried. Validation
refuses an edit with no source span, no members, members out of order or
past the covered layer, a missing rule, or an unknown strategy.
The edits' view is the layer's `native_view` in the mapping, whatever
other views the message has: projected onto that view, the unchanged
stretches between edits are as long in the parent as in the view;
projected onto the source when the source is the parent, every edit's
span is its source span and its members are exactly the mentions under
it; onto any other view only the layer-wide checks apply.

Evidence producers record only annotator and optional model identity.
Their model-table entries use version `"0"`, config hash `0`, and absent
execution metadata for the unrecorded fields. They do not borrow those
fields from another layer with the same annotator/model. Complete layer
provenance remains separately available through the layer and annotation
model references. Identical producer identities share one entry; distinct
model revisions or digests remain distinct.
Optional model and execution record presence is part of that identity:
an absent record is distinct from a present record with empty strings.

`turbo:quotations` uses the additive `quotation` payload (oneof tag 94).
Content is carried by the annotation's spans; optional speaker and cue
spans use the same requested view and offset mode. Kind and native f32
confidence have explicit presence, preserving direct-kind zero and every
confidence bit, including negative zero. The confidence stays in its own
field; no calibrated annotation probability is synthesized.

Content can be discontinuous. Normalization can remove fragments, merge
overlapping projections or collapse a whole item to one empty span.
Present speaker/cue spans can also collapse without becoming absent.
Native record order is retained, including when deletion of an early
fragment moves its visible start beyond a later record. Projected content
does not require exactly one fragment or a new cross-record sort.

`speaker_chain` preserves the native raw contextual row, including zero
and `u32::MAX`. It is not an `indexes_layer` reference, and the typed API
does not invent chain resolution or require a chain layer. Confidence,
kind, payload/scope and projected offsets are validated; invalid nested
offsets are refused with `TURBO_E_INVALID_ARGUMENT`, never snapped.

Projected event arguments and asset payloads also retain their span
presence when text deletion collapses them to an empty span. Their native
source layers still require nonempty spans. Typed validation requires
event argument spans and checks their offsets and anchor references;
asset payload spans and outer spans are required, and the payload must
remain inside its projected outer span, including at an empty boundary.

## PII output

Detection identifies PII; what a response carries beyond the findings is
an output option. A document holding PII findings is one with a
`turbo:pii` layer instance. Its answers from `InspectDocumentGraph`,
`RoundTripDocumentGraph` and `AnalyzeDocumentProgressive`, and the sink
items about it, carry by default only the findings: each mention's kind,
confidence tier and spans, with layer and view provenance. Every
`PiiMention.value` is `PiiValue.withheld`; a caller that holds the text
slices it with the spans. There is no value and no token.

Graph bytes and source text hold every detected value in clear (the
layer codec writes the normalized column, and the text holds the values
themselves), so a default answer about such a document has no graph
bytes, no `source_text` and an empty `raw_text`. `DocumentGraphResponse`
then carries `findings`, the typed projection onto the source view in
UTF-8 offsets, in place of the graph; progressive step snapshots carry no
graph once the PII step has run. Layer and view errors are the typed
`LayerError` of every answer, which never carries free text. Other layers
carry the view's words (sentence text, token surfaces, lemmas), so while
the text is withheld they are listed with their status and no
annotations. A typed result is refused on validation when a mention's
value is missing or has no form, is an empty clear value, a token that is
not 32 bytes or names no key id and version, or a ciphertext that is
empty, names no key id and version, or names a scheme other than
`turbo-pii-aes-256-gcm-v1`.
The result envelope is kept with its lengths, versions and the
edit chain's offsets, never a text, and without any digest of what the
answer withholds. None of the envelope's digests is keyed, so
each names its input to anyone who can guess it: the SHA-256 of a short
source (an address, a phone number, an id) gives the value back by
hashing candidates, and so does every digest that chains it. A digest
therefore leaves only with the text it is a digest of. Without
`full_text`, on a document holding PII:

- `input.raw_bytes_digest` and `input.source_text_digest` are empty;
  the two lengths and the caller's binding stay.
- `result.result_id` and `result.content_digest` are empty and
  `result.graph_bytes_len` is 0, because the graph bytes hold the source
  text; the two versions stay.
- every `provenance` entry is listed with its layer, instance, model
  reference, codec schema and reads, and without `provenance_digest`,
  `content_digest` and `input_snapshot_digest`: each chains the source
  text digest. The receipt's layers carry no `provenance_digest` either;
  its `config_digest`, which is over no text, stays.
- a view in the mapping keeps its `text_digest` only when its text may
  leave: the PII rewrite view under `rewritten_text`. The source view's
  is always empty.

So two documents that differ only in a masked value give byte-identical
answers apart from the attempt id. A masked answer gives no `ScopedRef`,
which names its result by the graph digest, and
`RoundTripTypedDocument` refuses a result that withholds its text and
carries these digests, one that shows its text without them, and one
that carries only some of them. The progressive stream's terminal
receipt follows the same rule, from the first event on for a pipeline
that plans PII findings. A caller that needs the digests asks for
`full_text`. `server/tests/pii_disclosure_graph_identity.rs` and
`pii_disclosure_stream_identity.rs` hold a guess against every answer.

One module, `server/src/results/withheld_identity.rs`, writes and checks
these input and result identities for this envelope, for
`ProjectSearchDocument` and for every receipt, so the rule is the same
on each. The surfaces differ in one named parameter,
`WithheldLengths`: this envelope and its receipts keep the source
lengths, because finding spans, the edit chain's offsets and the
assessed ranges are counted in that text; `ProjectSearchDocument`, which
carries no source span, zeroes them (below).
`server/tests/pii_disclosure_identity_surfaces.rs` holds the two
projections to that one difference, and
`pii_disclosure_identity_rule.rs` covers the module.

`FormatDocument` of such a document needs `full_text`, since every
format carries the document text; no format (JSON-LD, markdown or any
other) writes a mention's value. `PiiMention.normalized` (3) is kept for
wire compatibility, deprecated and never populated.

`InspectDocumentWindow` (window text, x-ray `parent_text` and
`child_text`, summary details, heatmaps) and `ProjectChunks` (previews,
term stacks) carry view text too, so for such a document they are
refused with `TURBO_E_INVALID_STATE` (`FAILED_PRECONDITION`) naming the
option unless `pii_output` (`DocumentWindowRequest` 9,
`ProjectChunksRequest` 8) discloses the text of every view the answer
shows: `full_text`, or `rewritten_text` for a PII rewrite view. An x-ray
target view follows the same rule as the main view. Without `full_text`,
`ProjectChunks` term stacks read the vocabulary and term statistics only
when every input the vocabulary's provenance names is of the projected
view: views and tokens directly, any other input (such as linguistic
terms) through its own inputs in turn. A vocabulary with an input of
another view, an input that names none, or no input at all is left out,
and the stacks are built from the projected view's tokens.

`ProjectSearchDocument` follows the same view rule, and without
`full_text` its replay provenance carries no digest or length of what it
withholds: `input.raw_bytes_digest`, `input.source_text_digest`,
`result.result_id` and `result.content_digest` are empty,
`input.raw_bytes_len`, `input.source_text_len` and
`result.graph_bytes_len` are 0, and a view whose text may not leave is
listed with no `text_sha256` and `utf8_bytes` 0. An unkeyed SHA-256 of a
short source gives the source back by hashing guesses, the graph bytes
hold the source text, and a length tells two values apart when the
rewrite does not keep it. Versions, the binding and the digest and
length of the rewrite view the answer is on are kept.

The projection lists `provenance.views` by view ID. It assigns model
references (`m0`, `m1`, ...) in order of full layer name and instance
name, reusing the same reference for a repeated annotator, version,
configuration and model. The result ID and digest identify the exported
graph and are independent of this numbering.

Its quality figures are labelled by the text they were measured on.
`quality.views` lists one `SearchViewQuality` per view, by
ascending `view_id`: the source view, labelled `ORIGINAL`, and the
answer's target view always, then every other view a `turbo:noise`,
`turbo:artifacts`, `turbo:text_quality` or `turbo:span_quality`
instance sits on, each labelled `REWRITTEN`. The measured view is the
one the layer instance sits on, never the target view, so the same
document answers with the same `quality.views` on any target. For
`SPAN_QUALITY`, `SearchQualityMeasurement.spans` carries non-overlapping
`SearchSpanQualityRow` regions in text order, each `[span_start, span_end)`
counted in `SearchDocumentProjection.offset_mode` on the measured view
(`SearchViewQuality.view_id`, bounded by `SearchViewQuality.text_len`),
never mapped onto `target_view`. Each entry of `measurements` is one
layer instance, in one of four states:

| `state` | Meaning | What it carries |
| --- | --- | --- |
| `UNASSESSED` | No instance of that kind was written for the view. | Nothing: no layer name, no figure, no spans. |
| `WITHHELD` | An instance exists and the PII disclosure holds it back. | Its layer and instance name only. |
| `FAILED` | The instance was skipped or failed. | `provenance`, `lineage_views`, the sanitized `error`. |
| `ASSESSED` | Measured. | `provenance`, `lineage_views` and the figures or `spans` of its `kind`; a zero is a measured zero. |

Original figures leave only with the source text: on a document holding
PII that is `pii_output.full_text`, which the server's policy must
allow. Asking for a rewrite view never grants them. Under
`rewritten_text` alone every measurement whose `lineage_views` would
name a view with withheld text is `WITHHELD`, whether it was measured
clean, measured dirty or failed. That covers the original's own
measurements, a copy of one projected onto the rewrite view, and a
rewrite-view measurement made with a source layer. A measurement made
from the rewrite view alone is given, without the three digests of its
`provenance`, since each chains the source text digest; the entry's
`text_sha256` is the listed view's own and empty (with `text_len` 0)
when that text is withheld. `lineage_views` holds exactly the entry's
`view_id` for a measurement of that view's text alone. Any longer list
marks a figure that came from another view, and is not a fresh
measurement of this one. When a view has no instance of a kind the
answer says `UNASSESSED`. It never fills the gap from the other view.

`quality` fields 1 to 9 are the earlier single summary and keep their
meaning: the default instances' figures, whichever view each was
measured on, with no label, and `UNASSESSED` with zero figures for a
withheld one. A consumer that must know which text a figure describes
reads `quality.views` and ignores them. These are heuristic signals
about the measured text, not a calibrated accuracy measure, and the
figures of two views are two measurements: a rewrite changes ratios,
readability, lexical diversity and the noise and artifact counts.
`validate_search_projection` (`RoundTripSearchProjection`, the sink)
holds a message to all of this.

By default the projection reads the instances a document holds and
measures nothing: a view no step measured is `UNASSESSED`. With
`ProjectSearchDocumentRequest.measure_quality` it measures the source
view and the target view first, each kind where the document holds no
instance measured on that view from that view alone:

- The measurements are `turbo:noise`, `turbo:artifacts`,
  `turbo:text_quality` and `turbo:span_quality` instances named
  `search:original` on the source view and `search:rewritten` on a
  target view that is not the source, written by the same annotators a
  pipeline step runs. Each is bound to the view it measures, so its
  `provenance.reads` names that view, its `lineage_views` is that view
  alone, and `model_ref` names the annotator, version and
  configuration.
- Text and span quality read sentences and tokens. A view's own are
  used when it has them: complete, on the view, and made from it alone.
  Otherwise the view is split by the rule sentence detector and the
  UAX #29 word tokenizer, as the `turbo:sentences` and `turbo:tokens`
  steps do, into instances of the same name. Sentences or tokens carried
  over from another view are never read: a figure made with them would
  be a figure of that other text. The fallback rule sentence detector
  chooses its language in priority order: a complete, determined
  (non-empty, non-`und`) `turbo:language` layer on the measured view or
  on an ancestor view up to the source whose text and layer lineage may
  leave under the disclosure (refusing malformed tags on consulted
  layers with `TURBO_E_INVALID_ARGUMENT`), then
  `ProjectSearchDocumentRequest.quality_language` (refusing malformed or
  control-character tags with `TURBO_E_INVALID_ARGUMENT`), then `"en"`. A
  valid language code with no rule set falls back to the root rules
  (`und`). A TEXT_QUALITY or SPAN_QUALITY measurement's
  `sentences_model_ref` names the `models` entry of the split it read,
  whose `config_hash` records which rules ran.
- An instance already measured on the view from the view alone is
  reused in whatever state it is in, and its kind is not measured
  again: a failed pipeline step stays the view's `FAILED` answer. A copy
  projected onto the view from another view is not a measurement of the
  view, so the kind is measured beside it and both are listed.
- A view whose text may not leave is not measured. Under
  `rewritten_text` alone that is the source: an original the document
  already holds is `WITHHELD`, one it does not hold stays `UNASSESSED`,
  and the rewrite is measured from its own text. `measure_quality`
  grants nothing, and what it measured passes the same gate as any
  other instance, so two sources a rewrite makes alike still answer
  with the same bytes.
- A step that fails leaves its measurement `FAILED` with its sanitized
  error. Nothing is filled in from the other view.

The cost is one pass over the view's text for each step that runs, on
the thread that serves the call: at most a noise scan, an artifact
scan, a sentence split, a tokenization and a quality scan for each of
the two views. A document its pipeline measured on both views pays
none of it, and neither does a call that does not ask. The instances
exist for the one answer. They are not written to the caller's graph,
`provenance.result` still names the graph that was sent, and the
sentence, token and chunk rows of the answer are unchanged. Fields 1 to
9 of `quality` are unchanged too: they read the default instances. The
two instance names are reserved: a document that already holds an
instance of any layer under either is projected unmeasured.

`PiiOutputOptions` on the request (`pii_output`) turns on more:

- `rewritten_text`: the text of the requested view when that view is a
  PII rewrite view, one a `turbo-pii:` annotator wrote, such as the masked
  view. The text of any other view needs `full_text`. A rewrite view
  counts only when it rewrote every finding: a `turbo:pii` instance it
  did not read that holds a mention (a second detector run after the
  rewrite) may sit in clear in its text, so that view also needs
  `full_text`. Findings a parent rewrite view covered, or that a
  rewrite read as a projected copy, count as covered. A layer is judged
  by its lineage (its own view and every layer it read or was made on,
  back to a view): one made from another view's text (the source's
  lemmas, keyword phrases, a `ProjectView` copy of them on the rewrite
  view, linked names joined into entities) is listed bare, and one made
  from the rewrite view alone, such as lemmas aligned to its tokens, is
  kept.
- `full_text`: source and view texts and graph bytes, as for a document
  without PII.
- `detail`: candidates and evidence detail.
- `values`: `UNSPECIFIED` or `WITHHELD` withholds them. `TOKEN`,
  `CIPHERTEXT` and `CLEAR` are released by `InspectDocumentGraph` only,
  as the next section says. A value form on any other call or on a
  server without PII release, and `CIPHERTEXT` on a server that releases
  no ciphertext, are refused with `TURBO_E_UNSUPPORTED_OPTION`
  (`UNIMPLEMENTED`).
  A token or ciphertext names its key in `key_id` and `key_version`, the
  identity (id, version) of a `PiiPolicyKeyRef`.

A client can check `CapabilitiesResponse.pii_rewritten_text_allowed`
before offering a mask. False rules out a request for rewritten text.
An absent field leaves the policy unknown. The server checks every call.

The server caps the options with `--pii-output-allow`
(`TURBO_KSERVE_PII_OUTPUT_ALLOW`): `none`, or a comma-separated list of
`rewritten-text`, `full-text`, `detail`, and the value forms `token`,
`ciphertext` and `clear`. Unset, the three text options are allowed, since a caller of
these calls sent the text it asks back, and no value form is. A request for an
option the server does not allow is refused with `TURBO_E_INVALID_STATE`
(`FAILED_PRECONDITION`) naming it; nothing is dropped silently. Sink items
follow `--sink-pii-output` (docs/grpc-sink.md), which must be within the
cap.

In-process callers of the C ABI, JNI and Panama bindings hand the library
their own text. The controls there govern what the library copies out by
default, not protection from a caller who already holds the input. A PII
row withholds the mention's normalized value unless the analyzer was
created with `turbo_analyzer_desc.flags` bit `TURBO_ANALYZER_PII_VALUES`
(Java `TurboAnalyzer.Config.withPiiValues(true)`): without it
`TURBO_SPAN_VALUE` is clear and no byte of the value is in the string
pool. The result's graph is the document as analyzed, the caller's own
text included. Native
`PiiMention` and the `turbo:pii` value column (`Sensitive`) print
`<withheld>` in place of a value in `Debug`, and Java `TurboSpanData`'s
`toString` does the same.

## PII value release

A calling service is identified by the client certificate its mTLS
connection verified against `--tls-client-ca`, and by nothing else:
request metadata, headers and fields confer nothing. TurboEmbed keeps no
user model; which end user may see what stays with the calling platform,
which decides what to ask for. The identity is the SHA-256 of the leaf
certificate's DER bytes (its fingerprint), so no certificate parser is
needed.

`--pii-grant FINGERPRINT:FORMS:KINDS` (repeated, or
`TURBO_KSERVE_PII_GRANTS` as a `;`-separated list) grants the service
with that fingerprint the forms in `FORMS` (`token`, `ciphertext` and
`clear`, joined by `+`) for the built-in kinds in `KINDS`
(comma-separated names, or `*` for every kind, caller-defined kinds
included). Grants of one fingerprint add up. A grant needs `--tls-cert`,
`--tls-key` and `--tls-client-ca`, and `--pii-audit-endpoint`. A grant
with `ciphertext` also needs a server built with the `pii-reversible`
feature and an encryption key, as below.

For each mention the forms in effect are the request's form ∩ the forms
`--pii-output-allow` lists ∩ the release ceiling of the request's
redaction policy for the mention's kind ∩ the forms the service is
granted for the mention's kind: a set intersection, never a ranking, in
the one function `release::caps::effective`. A request for a form the
policy does not list is refused with `TURBO_E_INVALID_STATE`
(`FAILED_PRECONDITION`).

Per-kind release ceiling. `PiiKindRule.release_ceiling` is a
`PiiReleaseCeiling`, a set of `PiiValueForm` values (token, ciphertext,
clear), in a message so that unset and empty differ: unset sets no limit
beyond the grant, and an empty set releases no form for the kind. A
values request names the policy in `InspectDocumentGraphRequest.pii_policy`
(`PiiReleasePolicy`, field 8), as the redact step takes it: `inline`, the
binary `RedactionPolicy` (carried as bytes because
`turbo_pii_policy.proto` imports `turbo_typed_annotations.proto`), or
`name`, a policy loaded with `--pii-policy`. Unset, no ceiling applies and
the release is as before. A selection that does not resolve (no arm, an
unknown name, bytes that are not a `RedactionPolicy`, a policy that does
not convert) is refused with `TURBO_E_INVALID_ARGUMENT` naming field 8
before the graph is read. The policy's digest must then equal the
`policy_digest` of every `turbo:pii-edits` layer of the graph that
records one, and at least one must; otherwise the call is refused with
`TURBO_E_INVALID_ARGUMENT` naming field 8, and the error names no kind
and no value. A custom kind's ceiling is found by the kind's name in the
policy's `custom_kinds`. The caller supplies the graph, so the ceiling
holds a caller to its own policy; it is not a control against a caller
that strips the edits or names no policy, which the grant is.

`--pii-require-recorded-policy` (`TURBO_KSERVE_PII_REQUIRE_RECORDED_POLICY`,
`1`, `true` or `yes`; off by default; needs `--pii-grant`) makes a
recorded ceiling apply to every values request. With it on, a
values request that names no `pii_policy` is refused with
`TURBO_E_INVALID_ARGUMENT` naming field 8 when any `turbo:pii-edits`
layer of the graph records a policy digest; the error names no kind and
no value, as the digest mismatch does. A graph whose edits record no
digest, or that has none, is released as without the setting. It still
does not hold a caller that strips the edits from the graph: the grant
does.

Why a values request released nothing. Causes that do not depend
on the document are refused before the graph is read, so they tell the
caller nothing about it:

- No `operation_key`: `TURBO_E_INVALID_ARGUMENT`, naming
  `operation_key` (field 6).
- A service granted the requested form for no kind at all, or a
  connection whose certificate has no grant: `TURBO_E_INVALID_STATE`
  (`FAILED_PRECONDITION`), naming the form and never a kind.

Outcomes that depend on the document are on the answer, per mention.
`PiiValueWithheld.reason` (field 1) says why a value is withheld:
`NOT_REQUESTED` when the request asked for no value, `NOT_GRANTED` when
the service is not granted the form for the mention's kind, and
`NOT_ALLOWED_BY_POLICY` when it is but the release ceiling of the
request's policy for the kind excludes the form. The server-wide
`--pii-output-allow` never gives a per-mention reason: it refuses the
whole request instead, as above.
`UNSPECIFIED` is never produced and the validator refuses it. A released
mention carries its token or clear arm, and a document with no mentions
has an empty list. A reason names nothing beyond the mention's own kind,
which its findings already show.

Tokens are HMAC-SHA-256 under a registered key, `--pii-token-key
ID:VERSION:PATH` (repeated, or `TURBO_KSERVE_PII_TOKEN_KEYS`), whose 32
to 1024 bytes are read from `PATH` at start. With several keys,
`--pii-token-key-active ID:VERSION` names the one tokens are issued
under. `PiiValueToken` carries the 32-byte token and the key's id and
version; key bytes never appear in a message, an error or a `Debug`
string. The MAC is over the domain `turbo-pii-token-v1`, then the
mention's kind code (`builtin:ID`, or `custom:NAME`) and the value, each
prefixed with its length as 4 big-endian bytes. Equal values of
one kind under one key give equal tokens; one value under two kinds
gives two, so tokens never show that two kinds share a value. `clear`
carries the normalized value.

Ciphertexts are AES-256-GCM under a registered encryption key,
`--pii-encryption-key ID:VERSION:PATH` (the keys a redaction policy's
encryption strategies name, each exactly 32 bytes). With several keys,
`--pii-encryption-key-active ID:VERSION`
(`TURBO_KSERVE_PII_ENCRYPTION_KEY_ACTIVE`) names the one ciphertexts are
made under; it is refused without a grant that includes ciphertext.
`PiiValueCiphertext` carries the scheme `turbo-pii-aes-256-gcm-v1`, the
key's id and version, and as `ciphertext` the UTF-8 text of a
`turbo-pii` AES-256-GCM token: the kind code as it is, its case kept
(`builtin:3`, `custom:Badge`), `:`, and the unpadded base64url of a
12-byte nonce, the encrypted normalized value and the 16-byte tag. The
associated data binds the exact kind code and the context
`turbo-kserve.pii-release.v1`, so a holder of the key decrypts it with
`AesGcmEncryptor` under that context, and a ciphertext moved to another
kind fails authentication. Custom kind names are case-sensitive, so that
holds for `custom:Badge` and `custom:badge` too. Each release
draws a fresh nonce, so, unlike tokens, equal values give different
ciphertexts. A grant with no ciphertext kind gives the policy digest it
gave before ciphertext release.

Before any value leaves, the server records one `PiiAccessEvent` with
`turbo.audit.v1.TurboAuditService.RecordPiiAccess`
(`server/proto/turbo_audit.proto`) at `--pii-audit-endpoint`
(`TURBO_KSERVE_PII_AUDIT_ENDPOINT`) and waits for the acknowledgement,
at most `--pii-audit-timeout-ms` (`TURBO_KSERVE_PII_AUDIT_TIMEOUT_MS`,
5000 by default). A call that fails, times out or acknowledges another
event id fails the request with `TURBO_E_BUSY` (`UNAVAILABLE`) and no
value. A release needs the request's `operation_key`, as above.
The
event carries the operation key and the attempt id the answer's receipt
names, the input
digest (the source text's SHA-256, taken from the graph: the answer names its source by digest only with `full_text`), the service fingerprint, the forms in effect per kind, the released mentions by layer
instance and index with their kind and form, the policy id and the
SHA-256 of its rules (the server output ceiling and the grant that
allowed the release, and the digest of the redaction policy the request
named for its release ceilings, when it named one), the time and the document id; never a value, token
or text. Each released mention also names the redaction policy that
covers it: `rule_id`, `policy_revision` and
`redaction_policy_digest` copied from the `turbo:pii-edits` edit of a
named `RedactionPolicy` in the same graph whose members include it, and
empty when no such edit covers it. Its id is the SHA-256 of what a retry
keeps: the service fingerprint, the operation key, the input digest, the
mention set (each mention's redaction policy fields included, or an
explicit absent marker), the forms in effect and the policy digest, so
two releases that differ only in redaction policy have different ids. The attempt is not part of it, so every attempt at one
release has the same id and the audit service keeps one record. The sink drops items when its queue is full, so it
never carries these events. A request that releases nothing records
nothing.

## The result envelope

Every `TypedDocumentResult` carries, beside the projected layers, what
it was computed from, what it is, how each layer was made, and the view
edit chain, so a consumer can bind the result to its exact input, read
an old result against its original parse, and map any span between any
two views without the server. Every digest is the raw 32 bytes of a
SHA-256 and the proto comment on each field says what it is over; a
digest that is not available is absent, never zero-filled or invented.
An answer that withholds the source of a document holding PII carries
no digest of it: see PII output above. What follows describes
an answer that may carry the source.

- `input` (`InputIdentity`): the SHA-256 and length of the document's
  original bytes (the decoded file bytes, else the UTF-8 of the source
  view) and of the source view's text, plus the caller's `InputBinding`
  (source repository revision, parse artifact id and digest) copied from
  `InspectDocumentGraphRequest.binding` exactly as given. The server
  never invents repository provenance: no binding sent, none returned.
  `AnalyzePipelineRequest.binding` (field 13) is copied the
  same way into the progressive call's receipt and onto its sink item;
  `AnalyzeDocument.binding` on `AnalyzeStream` is below. On every path a
  `parse_artifact_digest` without a `parse_artifact_id` is refused.
- `result` (`ResultIdentity`): the SHA-256 of the exact TGRF bytes
  `DocumentGraph::to_bytes` writes for the document, so `sha256sum` of
  the graph bytes reproduces it, with the graph format version, the
  envelope schema version (1) and `result_id`, the digest in lowercase
  hexadecimal. Protobuf bytes are never digested: they are not canonical
  across languages. The same bytes give the same identity whatever view
  or offsets are asked for. On the `InspectDocumentGraph` path the
  digest is of the server's canonical re-export of the imported graph,
  not of the request bytes as sent: a graph serialised in another order
  or with slack gets the identity of its canonical form, so one
  document has one `result_id` whichever path produced it, and a
  consumer that keeps non-canonical bytes of its own sees a
  `verify_result` mismatch against them. The extra export costs less
  than the import it follows: 6.5 ms for a 4.2 MB graph of 100,000
  tokens (8.3 ms to import), 62 µs for 36 KB, release build, one core.
- `provenance` (`LayerProvenance`, one per view and layer instance in
  document order): the chained provenance digest
  (`turbo:provenance-digest:v2`), the content digest
  (`turbo:layer-content:v2`) where the layer type has one, the snapshot
  of the read layers' content digests (`turbo:upstream-content:v2`), the
  codec schema the layer's graph bytes are in, the layers read and the
  anchor and index instances it is on, and the `model_ref` into
  `models` for the annotator, version, bundle and execution. The FNV
  `config_hash` on that entry stays a local cache key, never an
  identity.
- `mapping` (`MappingPayload`): the inline view tree, `ViewChain` per
  view in id order with its instance, parent, text digest, text length
  and its native alignment to its parent as `EditRun`s. A run is
  `count` consecutive edits of one parent width and one child width,
  each starting where the one before it ends on both sides, so a
  masked view's one edit per character costs one run per stretch of
  equal-width characters; decoding a run gives the native `Edit` list
  byte for byte. Edit coordinates are UTF-8 bytes whatever the result's
  `OffsetMode` is, which applies to annotation spans only. Mapping is
  the stepwise walk from one view up to the lowest common ancestor and
  down to the other, one alignment at a time, with the native
  `Side::Start` and `Side::End` widening; a composed net alignment is
  never substituted, because its empty-span behaviour differs.
  `turbo_kserve::results::typed::chain::WireChain` is the consumer side
  in Rust: it rebuilds the tree from the message and its `map_span`
  reproduces `Document::map_span` exactly for every span it accepts.
  It checks bounds only: the chain carries byte lengths, not every
  view's text, so a span that splits a UTF-8 scalar, which
  `Document::map_span` refuses, is mapped by the wire consumer, and a
  port of it need not promise that refusal. The mapping is inline only
  and bounded by `max_mapping_edits` (4,194,304 native edits over every
  view); a document over it is refused with `TURBO_E_CAPACITY`, never
  truncated. Oneof arm 2, `artifact`, is reserved for an immutable
  artifact reference and is not served: the server keeps no artifacts.
- `TypedLayer.native_view`: the view a layer's spans are natively in,
  before projection into `TypedDocumentResult.view`.
- `ScopedRef`: a reference to one annotation that means the same thing
  outside its message: result id, layer, instance, item index, and the
  native view by instance and text digest. `view`, `native_view`,
  annotation indexes and `model_ref` values are message-local.
  `turbo_kserve::results::typed::scoped` builds and resolves them, and
  refuses a reference into another result or a view whose text changed.
  A result that withholds its source names no graph, so it gives no
  reference and none resolves into it.

`RoundTripTypedDocument` validates the envelope with the rest: both
identities present and whole, `result_id` the hexadecimal of the
content digest, one provenance entry per view and layer whose model
reference resolves, the `views` list and the mapping naming the same
instances with the same parents both ways, the mapping a view tree in
id order whose runs
decode to a valid alignment that turns the parent's length into the
child's, and `raw_text` the text of the mapping's target view by length
and digest. `turbo_kserve::results::typed::identity::verify_input` and
`verify_result` are the consumer checks: a result is refused against a
document or graph bytes that are not the ones it names, so changed input
never inherits old detections.

### Fragment outcomes

Every `SpanFragment` carries a `SpanOutcome`, straight from the native
projection (`Document::map_span_outcome`, `Document::project_fragments`)
and never recomputed on the wire:

- `SPAN_OUTCOME_EXACT`: mapped back along the chain, the fragment is the
  native span, so it covers exactly the bytes the annotation stood for.
  A fragment on the layer's own view (`TypedLayer.native_view` equal to
  the result's `view`) is always exact, and so is a span the message
  does not project, such as a pii edit's `source`.
- `SPAN_OUTCOME_WIDENED`: a lossy edit on the chain widened it to the
  edit's bounds, so it covers more than the native span stood for.
- `SPAN_OUTCOME_DELETED`: a non-empty native span landed on text the
  result's view deleted; the fragment is empty and anchors where the
  text was. A deleted fragment is kept, not dropped: a standalone one
  stays as an empty anchor of its own, so an item with two fragments on
  deleted text has two empty anchors, and one that lands inside or
  touching another projected fragment coalesces into it as a member
  with outcome deleted.

Coalescing is a separate fact. Onto another view, projected fragments
that overlap, or an empty one inside or touching another, coalesce into
one fragment whose `members` list the native fragments by ascending
index in the annotation's native fragment list (for a span gathered from
several items, such as a coreference chain or an entity's evidence, the
items' fragments in order), each with its own outcome; the fragment's
outcome is widened when any member is, else exact when any member is,
else deleted. A fragment that is not coalesced carries no members.

A consumer holding the mapping reproduces every outcome with `WireChain`
alone: map the native span to the result's view and back, stepwise along
the chain; it is exact when the round trip gives the native span back,
deleted when a non-empty span lands empty, widened otherwise. The
validator cannot tell exact from widened without the native span, so it
checks what the message shows: an outcome on every fragment, deleted
only on an empty fragment, every fragment exact on the layer's own
view, members absent or at least two and ascending with the fragment's
outcome merged from theirs, no native fragment a member of two
fragments, and an empty fragment in a multi-fragment span only as a
deletion anchor. Cost, release build, one core, 20 KB text, 7 layers,
6,270 annotations, offsets in UTF-16: the outcome is one extra map back
per projected span, 122 ns against 63 ns for the map alone, and 2 bytes
per fragment on the wire (12.5 KB on 201 KB); projection onto the source
1.34 ms, onto a lossy view 2.89 ms.

## The processing receipt

A `ProcessingReceipt` says what one attempt at one operation did. It is
kept apart from the result: `TypedDocumentResult.receipt` and the
progressive stream's terminal `receipt` event reference the result by
its `ResultIdentity`, and the result identity is the digest of the graph
bytes, so a new attempt or receipt never changes it.

| Field | What it holds |
|---|---|
| `operation_key` | The caller's key from `InspectDocumentGraphRequest.operation_key` or `AnalyzePipelineRequest.operation_key`, as given: at most 128 printable ASCII bytes, empty when the caller has none. Anything else is `TURBO_E_INVALID_ARGUMENT`, and the refusal does not quote it. |
| `attempt_id` | 32 lowercase hexadecimal digits from the server, new on every attempt. |
| `input` | The `InputIdentity` of the exact input. |
| `result` | The `ResultIdentity` produced; absent when the attempt handed over none. |
| `status` | `ProcessingStatus`: UNSPECIFIED (0, never written), COMPLETE, PARTIAL, NOT_ASSESSED, FAILED, CANCELLED. |
| `layers` | One `LayerReceipt` per view and layer: status, item count, assessed source view byte ranges, requested and executed detectors (annotator and version), truncation reasons, sanitized error and the layer's provenance digest, its configuration identity. |
| `config_digest` | SHA-256 of the processing configuration, rule `turbo.processing-config.v1` (`Document::processing_config_digest`): every view and layer entry sorted by (layer id, instance) with its annotator, version, config hash, model identity and read keys, and no text, view, source or content digest. The same configuration over other input has the same digest, so one operation key reused under another configuration is detectable; `input` carries the input digests. Per-layer provenance digests chain the text digests and stay in the envelope. |
| `requested_steps`, `executed_steps` | The pipeline steps asked for and the ones that ran; empty for `InspectDocumentGraph`. |

The document status is CANCELLED when a deadline cancelled the run,
FAILED when any layer failed, NOT_ASSESSED when nothing past the source
view was assessed, PARTIAL when a layer is partial or not assessed or a
requested step did not run, and COMPLETE otherwise. A layer whose
annotator declined the document (error kind DECLINED, such as a
predicate that does not apply) makes the document PARTIAL by design, so
a conditional pipeline often reads PARTIAL: the per-layer kind tells
DECLINED from UPSTREAM and from damage. COMPLETE with an item count of 0
is an explicit "assessed, nothing found". A complete layer assessed its
whole source text unless its producer reports less
(`receipt::Coverage`), which makes it PARTIAL with the truncation
reasons.

Retries keep the operation key and get a new attempt id. The server
binds and echoes the key and keeps no state for it: rejecting a reused
key with different input belongs to the caller, and nothing promises
exactly-once execution.

The progressive stream sends its terminal receipt after `complete`.
Expiry at the worker's initial check, before the initial graph export,
returns DEADLINE_EXCEEDED without a receipt. If the worker detects
expiry after the analyzer returns, it sends a CANCELLED receipt before
DEADLINE_EXCEEDED. The receipt can list zero executed steps if the
deadline expires before any step runs. Other stream errors, such as a
graph export failure or a `typed_result` view the graph does not hold,
carry no receipt. A stream without a terminal receipt is incomplete
regardless of what it delivered. A run
that panics ends it with INTERNAL, never OK;
`turbo_kserve::results::receipt::stream::terminal_receipt` is the
consumer check: the receipt must be whole and self-consistent, and
bound to the caller's operation key, the source text it sent and the
delivered graph; after no graph it must name no result and be CANCELLED
or FAILED. A stream that withheld its graph for PII ends with a receipt
that names the input by length and the result by version, with no
digest: it is complete when no graph bytes arrived, and such a
receipt beside delivered bytes is refused. So is one that leaves the
digests out and still names the graph by `result_id`, which is the
digest in hexadecimal, or by `graph_bytes_len`.
`RoundTripTypedDocument` applies the same receipt checks and
binds the receipt to its envelope: the same input and result, and one
entry per view and layer with the envelope's provenance digest.

`LayerWireStatus` starts at UNSPECIFIED = 0, so an absent status is never
read as OK. `ViewInfo`, `TypedLayer` and `LayerInfo` say why they are not
OK with a `LayerError` (kind, turbo code, the layer it names, the
annotator's name) in place of the old free-text `status_detail`;
`AnalysisStepFailure` carries one too, and its `failure.message` names
the step and the kind only. No receipt or error carries document text,
values, detail strings or debug renderings.

## Redaction policy

`server/proto/turbo_pii_policy.proto` defines `RedactionPolicy`, the typed
policy the `turbo-pii:redact` step runs under (see "The redact step"
below); `turbo_kserve::pii_policy::RedactionPolicy::from_proto`
converts it into the native rewrite strategies (`turbo_pii::rewrite`)
and detector lists, with a typed `PolicyError` naming the field.

- **Kind rules** (`PiiKindRule`): a `rule_id` (unique across the policy's
  rules, deny lists and custom identifiers), a `PiiKindRef` (a built-in
  `PiiKindId`, or an index into the policy's own `custom_kinds`), a
  `PiiRuleState`, an ordered list of `PiiStrategyEntry`, a per-kind allow
  list and an optional label override. At most one rule per kind.
- **Strategy entries** are tried in order; the first whose conditions all
  hold rewrites the mention. Conditions read evidence facts, never
  the confidence tier: a passed checksum (optionally of named
  algorithms), a label fact, the detector id and version, a score of a
  kind at or above a threshold (optionally calibrated only).
- **Strategies** (`PiiRewriteStrategy`) are a oneof of typed messages: mask,
  format template, map (inline entries or a registered dictionary, with a
  fallback that is never a map), truncate, last-N, abbreviate, keyed
  token (HMAC under a registered key), SHA-256 (unkeyed, reversible by
  guessing for low-entropy values, never a default), static text,
  pseudonym (per-document numbers, never a default), ZIP Safe Harbor
  (first three digits kept, `000` for a restricted area, the rest masked;
  the bundled HHS 2000 Census table or the caller's own prefixes), age
  Safe Harbor (an age of 89 or under kept, every older age written as
  `90+`) and date (`year`: the year alone; `shift`: moved by fixed
  years, months and days plus an optional offset a registered key
  chooses from a context string, in the form it was written in;
  `relative`: relative to a `yyyy-MM-dd` reference date; each mode
  records its own `PiiStrategy`). A rule for `date` or `currency` turns
  on the opt-in `Dates` or `Money` pack of the `turbo-pii:pii` step.
  Two reversible arms need a server built with the `pii-reversible`
  cargo feature: `aes_256_gcm` (an authenticated AES-256-GCM token of the
  mention as written, bound to the kind and a `context` string; a fresh
  nonce each time, so tokens are not linkable) and `ff1` (FF1
  format-preserving encryption of the mention's digits or letters under
  an alphabet and a `tweak`, every other character kept in place). Each
  names a key registered with `--pii-encryption-key`. An `ff1` alphabet
  that cannot hold a character every value of the rule's kind has is
  refused when the policy loads: the digit alphabet on `email`, `url`,
  `iban`, `bic`, `eth-address`, `aws-access-key`, `es-dni`, `es-nie`,
  `it-codice-fiscale` or `github-token`, and the upper case alphabet on `github-token`. Any other
  mention FF1 cannot take fails the rewrite. A server without the feature
  does not know either arm, so the
  policy is refused, or the entry masked and flagged under
  `redact_and_flag_unknown`. No rpc decrypts.
- **Default**: a kind with no rule, or no entry that applies, gets
  `default_strategy`, which is a mask or a keyed token only; unset, a
  whole-value `*` mask. The native `RewriteStrategy::default()` is the
  same mask.
- **Lists**: a global allow list (terms, shape or glob patterns), deny
  lists and shape-pattern custom identifiers, each for a custom kind.
  Terms come inline or from a registered dictionary.
- **No paths, no key bytes.** Keys are `PiiPolicyKeyRef` (id and version)
  and dictionaries `PiiDictionaryRef` (vocabulary store artifact id and
  the SHA-256 of its stored bytes), resolved by the server's registries
  through `PolicyResolver`. A reference id is 1 to 128 ASCII letters,
  digits, `.`, `_`, `-` or `:`; one with a path separator, `..` or a
  leading `.` is refused, and a key id of 32 or more hexadecimal digits
  is refused as key material.
- **Refusals**: every enum's UNSPECIFIED (0) and unknown numbers, an
  unknown built-in kind id, and a strategy or condition arm the server
  does not know (or none set). With `redact_and_flag_unknown`, an unknown
  kind's rule is dropped and an entry with an unknown strategy or
  condition becomes an unconditional whole-value mask, each recorded as a
  `PolicyFlag`; nothing is ever passed through.

### Policy digest

A policy's identity is its `id`, `revision` and `PolicyDigest`: the
SHA-256 of its canonical encoding (`turbo_kserve::pii_policy::canonical`).
Protobuf bytes are not canonical, so they are never digested. The
encoding is:

1. The domain tag `turbo.pii-policy.v1` as a string.
2. The policy message. A message is its present fields in ascending
   field-number order, each as the field number (`u32`) then the value.
   A field is present when it is a scalar other than 0, `false` or the
   empty string, a set message field (even an empty message), a non-empty
   repeated or map field, or the set arm of a oneof whatever its value.
   Unknown fields are not encoded.
3. Values, all integers little-endian: `uint32` and enums (their `i32`
   bits) as `u32`; `uint64` as `u64`; `bool` as the byte `1`; `float` as
   the `u32` of its IEEE 754 bits with `-0.0` taken as `0.0`; a string as
   its byte length (`u64`) and bytes; a nested message as its encoding's
   byte length (`u64`) and that encoding.
4. A repeated field is its count (`u64`) and each element in order; order
   is part of the policy. A map field is its count (`u64`) and each
   entry's key and value, sorted by the key's bytes.

So wire field order and map order do not change the digest, a field
added to the schema later leaves every older policy's digest as it was,
and the revision does change it. A kind rule's `release_ceiling` (field
7) is encoded like any message field: unset is absent, and an empty
ceiling is present with no forms, so the two digest differently.
`server/tests/pii_policy/golden.hex` pins the encoding of one policy,
`server/tests/pii_policy/golden_ceiling.hex` that policy with release
ceilings, and `server/tests/pii_policy_digest.rs` their digests,
computed outside the crate with `sha256sum`. The FNV
`config_hash` of a step stays a local cache hash; the policy digest is in
the redact step's cache key and on every edit and decision.

### The risk step

`turbo-pii:risk` (aliases `turbo:pii-risk`, `pii-risk`) runs beside
`turbo-pii:pii` and writes `turbo:pii-risk`: a per-document score, a
`PiiRiskLevel` from `NONE` to `CRITICAL`, and per-kind counts, severities
and suggested rewrites (`TypedAnnotation.pii_risk`, `PiiRiskAnnotation`).
It carries no value, so a findings-only answer keeps it.
`pii_policy::suggested_policy` builds a `RedactionPolicy` from it for the
redact step. docs/pii.md, "Per-document risk", has the tables and cut
points.

### The redact step

`turbo-pii:redact` (aliases `turbo:pii-redact`, `pii-redact`) runs on
`AnalyzeDocumentProgressive` beside `turbo-pii:pii`. Its policy is
`AnalyzePipelineRequest.pii_redaction` (`PiiRedactionSelection`): either
`inline`, a `RedactionPolicy` converted for this request, or `name`, the
id of a policy the server loaded at start. The step refuses to build
without one, and a selection on a pipeline without the step is refused.
An unknown name is refused without echoing it.

- **Named policies**: `--pii-policy PATH` (repeatable) names a file
  holding one binary `RedactionPolicy` message; every file is read and
  converted at start, served by its `id`, and a file that does not decode
  or convert, or repeats an id, fails start-up. Errors name the flag's
  position, never the path, a term or a key.
- **References**: a keyed-token key (`PiiPolicyKeyRef`) resolves through
  the token keys registered with `--pii-token-key` (PII value release);
  an unregistered key refuses the policy. The keys of the `aes_256_gcm`
  and `ff1` arms resolve through `--pii-encryption-key ID:VERSION:PATH`
  (repeated, or `TURBO_KSERVE_PII_ENCRYPTION_KEYS`), whose file must hold
  exactly 32 bytes. That flag needs a server built with `pii-reversible`;
  without the feature it fails start-up. It does not need `--pii-grant`
  or mTLS, unlike the token keys: encrypting during redaction releases
  no value, it only writes ciphertext into the redacted view, so a server
  with no grant still loads its encryption keys for these arms.
  `--pii-encryption-key-active` still needs a grant with ciphertext, since
  it only picks the key releases are made under.
  Without a grant no caller need be authenticated, so those keys serve
  the named `--pii-policy` policies only: an inline `pii_redaction`
  policy naming one is refused (`INVALID_ARGUMENT`, "serves named
  --pii-policy policies only"). Otherwise a caller could send its own
  `ff1` arm with a tweak of its choosing and use the server as a
  deterministic encryption oracle under the operator's key, matching
  guesses over a small domain such as SSNs against stored ciphertext.
  That narrows the oracle but does not close it: a named policy with a
  deterministic arm (`ff1`) still encrypts whatever text a caller sends,
  under the operator's key and tweak, and the caller reads the result
  back. So a server with such a policy and no client authentication must
  sit behind an ingress that authenticates callers (a sidecar, a service
  mesh or a private network), or run with mTLS (`--tls-client-ca`); see
  docs/grpc.md, Starting it, on putting the listener behind what a
  deployment uses for authentication. With a grant (and so mTLS) inline
  policies may name them as before. The two registries are separate: a token key never answers
  for an encryption reference, or the reverse, and an encryption key
  file holding a token key's bytes fails start-up. A dictionary reference
  (`PiiDictionaryRef`) resolves through the vocabulary store
  (`--vocabulary-dir`, docs/grpc-vocabulary.md), pinned by content: the
  stored dictionary must have exactly the reference's SHA-256 and the
  format its use takes, `plain-word-list` for term sources and
  `headword-definition-tsv` (a key, a tab and the replacement) for map
  tables. A digest mismatch, an unknown artifact, another format or a
  server without a store refuses the policy with an error that names the
  reference and never the content. Entries go through the same
  normalization as inline ones (trimmed, and folded unless
  `case_sensitive`), so a dictionary and the same entries inline redact
  alike; in either, two keys that are equal once normalized refuse the
  policy, since which replacement applies would depend on order. Named policies resolve their dictionaries at start
  (a bad reference fails start-up); inline policies resolve per request,
  and resolved dictionaries are cached by artifact id and digest.
  Uploads stay the vocabulary service's admin calls.
- **Detection**: with a policy, `turbo-pii:pii` drops disabled kinds,
  applies the global and per-kind allow lists and label overrides, and
  adds the deny lists and a custom identifier scanner
  (`turbo-pii:policy-identifiers`, versioned by the policy digest) that
  tests each whitespace-separated word, trimmed of surrounding
  punctuation, against the identifier shapes.
- **Output**: the `redacted` view and its `turbo:pii-edits` layer, as
  `RedactedView` writes them. Each strategy is chosen per mention
  by the policy's rules; overlapping mentions form one edit written by
  the cluster winner's choice. Every `PiiEditAnnotation` carries the
  choosing rule's `rule_id` (empty for the default), the
  `policy_revision` and the 32-byte `policy_digest`. The step's
  `ModelRef` is the policy id, revision and digest, so the digest enters
  every provenance digest it writes and a new digest misses the cache.
- **Disclosure**: the redacted view is a `turbo-pii:` rewrite view, so
  its text leaves only with `PiiOutputOptions.rewritten_text` allowed by
  the server (PII output); the findings-only default shows none. Mention
  values stay withheld unless released through PII value release.
- **Dry run** (`dry_run`): the same rewrite is run and checked, but the
  step writes a `turbo:pii-plan` layer in place of the view and edits:
  one item per mention with the rule, rule id and strategy its edit would
  record. On the wire each kept candidate of `turbo:pii-candidates`
  carries `PiiPlannedRewrite` (rule, rule id, strategy, revision, digest);
  the candidates layer is detail, so a dry run's answer asks for
  `PiiOutputOptions.detail`.
- **Unknown kinds and strategies** are refused when the policy is
  converted; with `redact_and_flag_unknown` they become whole-value masks
  (a `PolicyFlag` each), never a pass-through.

## Streaming bulk document analysis

`AnalyzeStream` is one bidirectional stream for many documents. The
first message must be an `AnalyzeStreamHeader` naming the ordering,
`ANALYZE_ORDER_INPUT` for the documents' own order or
`ANALYZE_ORDER_COMPLETION` for the order they finish in, plus two flow
control knobs: `max_inflight` (how many documents may be executing or
awaiting their answer at once) and `batch_linger_ms` (how long documents
wait on one model so they can run as one batch). Every knob is capped by
what `Capabilities` advertises under `server.stream`; a larger one is
`TURBO_E_INVALID_ARGUMENT` naming the limit, and a header that is not
first, or an unknown order value, refuses the same way.

After the header the client sends `AnalyzeDocument` messages: a client
correlation `id` (non-empty, carried back on the answer), the served
model's `name`, the `text`, `AnalyzeOptions` (the fields of
`turbo_embed_options`, each 0 for the model's default, `quantization`
and `int8_ranges` among them, plus `sparse_top_k`, `sparse_floor`, and
`token_stride`), `output`
(`ANALYZE_OUTPUT_VECTORS` by default, `ANALYZE_OUTPUT_SPARSE_TERMS` for
learned sparse lexical expansion, `ANALYZE_OUTPUT_TOKEN_VECTORS` for
per-token contextual vectors and encoder window spans,
`ANALYZE_OUTPUT_VECTOR_CODES` for the pooled vector's quantized codes, or
`ANALYZE_OUTPUT_DOCUMENT_GRAPH` for the progressive document graph
pipeline), and `offsets`
(`OFFSET_MODE_UTF8`, `OFFSET_MODE_UTF16`, or `OFFSET_MODE_CODE_POINT` for
span offsets on `SparseTermsResult` and `TokenVectorsResult`),
optionally `binding` (field 7), the caller's `InputBinding`
of the text: its source revision and parse artifact id and digest, and
optionally `vocabulary` (field 8), a `VocabularyBinding`
(`stopwords` and `glossary` `VocabularyArtifactRef` pairs of
`artifact_id` and `sha256` resolved against the vocabulary store and
cached by digest; see [docs/grpc-vocabulary.md](grpc-vocabulary.md))
overriding any bundle-level binding for this document. The
server echoes `binding` as given on the document's answer
(`AnalyzeStreamResponse.binding`, field 7), failures included, and on
the answer's sink item, so a downstream store joins the result to the
parse artifact; a document that sends none gets none back, and a
`parse_artifact_digest` without a `parse_artifact_id` fails that
document with `TURBO_E_INVALID_ARGUMENT`. Both `binding` and
`vocabulary` count toward the
document's queued bytes; a refusal over the stream's byte cap echoes it
only when its id and binding fit that cap. Every
document answers exactly once as an `AnalyzeStreamResponse` tagged with
its id:
- `AnalyzeVectors`, whose `data` is byte for byte the row the
  single-document call's `raw_output_contents` carries for the same text
  and options, and whose `quantization` says how: f32, int8 codes or
  packed sign bits (docs/kserve.md, Output). `int8_ranges` is
  `[2, width]` row-major, width the document's `output_dim` or the
  model's `dim`; another length is the document's
  `TURBO_E_INVALID_ARGUMENT` naming field 8, and documents batch together
  only under the same table. `tokens` (`InputTokens`)
  says how much of the text the vector read: `kept` tokens went into
  the model, `seen` is how many the whole text has (absent when the
  text was cut by characters before tokenizing, so its full count is
  unknown), and `truncated` is set when `kept` is less than the text.
  A vector of a cut text never passes for the whole text's. `kept` 0
  is a text that gave no tokens, which a static model answers with the
  zero vector. A float row holding a NaN or an infinity
  is never sent, under any output: the core refuses an embed run whose
  vectors are not finite (`turbo_session_run`, which also refuses INT8 or
  UBINARY codes of such vectors, made on the host or, on CUDA and Level
  Zero, on the device, and `turbo_result_read`),
  so that document answers `AnalyzeFailure` with `TURBO_E_INTERNAL` for
  pooled, token, and multi-resolution vectors alike, and the others in
  its batch are unaffected. `AnalyzeQuery` fails the call with
  `TURBO_E_INTERNAL`, and `AnalyzeDocumentProgressive` reports the
  vector step's `AnalysisStepFailure` with `TURBO_E_INTERNAL`. A `quantization` other than 0 or
  `TURBO_QUANTIZE_NONE` with a sparse-terms, token-vectors, or
  document-graph `output`
  is `TURBO_E_UNSUPPORTED_OPTION` naming field 7, as is a codes output
  whose `quantization` names f32;
- `SparseTermsResult` (`ANALYZE_OUTPUT_SPARSE_TERMS`),
  computed on the model's pooled sessions with its MLM head (`SPLADE`
  max-log pooling) and matching `SparseAnnotator`;
- `TokenVectorsResult` (`ANALYZE_OUTPUT_TOKEN_VECTORS`),
  computed on the model's pooled sessions (with optional linear
  `ProjectionHead` for `ColBERT` / late-interaction bundles) and matching
  `VectorAnnotator` (`SubwordVectors` and `TokenVectorWindows`);
- `VectorCodesResult` (`ANALYZE_OUTPUT_VECTOR_CODES`), the
  pooled vector's codes as their own outcome: the same bytes
  `AnalyzeVectors` carries under `TURBO_QUANTIZE_INT8` (with the
  document's `int8_ranges` table) or `TURBO_QUANTIZE_UBINARY`, so a
  client asks for codes without asking for vectors, with the same
  `tokens` as `AnalyzeVectors`;
- `DocumentGraphResponse` (`ANALYZE_OUTPUT_DOCUMENT_GRAPH`, field 8),
  the exported document graph with its `layers` (carrying
  `ModelRef { id: artifact_id, revision: format_id, sha256 }` on any
  bound `turbo:stopwords`, `turbo:keywords`, or `turbo:glossary-terms`
  layer) and `findings` (`TypedDocumentResult`); or
- `AnalyzeFailure` with the turbo status code, field and refusal the
  single-document call would carry (including `TURBO_E_INVALID_ARGUMENT`
  when a `vocabulary` reference fails digest or format validation).
A failed document never ends the stream; unknown model, unknown option
value, missing MLM head, and an over-limit document all answer this way,
and a batch whose write fails is retried one document at a time so the
failure lands on its document alone.

Failure of a batch task, the scheduler, or the input reader ends the
stream with INTERNAL, naming the worker without exposing panic text.
If the reader stops without an end marker and the RPC deadline has
expired by the time the scheduler has room to send the terminal status,
the stream ends with DEADLINE_EXCEEDED. A terminal RPC error can leave
submitted document IDs without responses. A stream that ends OK has answered every
document it was sent before the half-close. Input that fails ends the
stream with the input's own status: a message over
`max_message_bytes` or the stream's byte ceiling is RESOURCE_EXHAUSTED
naming that limit, with no `turbo-code`, as docs/grpc.md says, a
message that does not decode is reported as such, and only the client's
own cancel answers CANCELLED.
Either way the documents still queued for the stream are dropped, not
run: a cancel is never taken for the half-close, which would dispatch
them. A stream that ends with documents no session was
given counts once in `turbo_kserve_cancelled_before_exec_total`,
whatever ended it: its deadline, the client's cancel, input that fails,
the client gone, or the server's own failure, a batch task that failed
or a reader that was lost.

Documents waiting on the same load with the same output kind, offset
mode, and options gather into one batch up to the bundle's `batch_limit`,
running on one held session; batching never changes a document's answer,
and the batching key is the load's identity, so an unload and a reload
under one name never mix loads in one batch. Every admitted document,
including a refusal, holds queue room until the server sends its answer
or drops the work. A document waiting for dispatch uses queue room only.
At dispatch, each document also acquires an execution-window permit
that it holds until the server sends its answer or drops the work.
Refusals produced during admission use queue room only. Queued work is
bounded per stream and server-wide by `ServerLimits.stream` (`max_queued_items_per_stream`,
`max_queued_bytes_per_stream`, and the server-wide pair, the byte caps
reserving each document's own bytes), and a document over a byte cap
refuses at once, naming the limit. A send past the caps is held by
backpressure until the queue drains, never a mid-stream error, so a
fast client that does not read cannot grow the server's memory without
limit. Cancelling the stream (or dropping it) drops the work already
queued for it; a batch already running on a session finishes, but its
answer goes nowhere, and waiting for a session never blocks the
scheduler's cancellation or other models' work.

`Server::stream_stats` reads the model-execution count and the queued
gauges, what the cancellation and backpressure proofs in
`server/tests/stream.rs` count. The speed bar sits in
`server/tests/stream_speed.rs`, release only: the same documents
through one stream must answer at least as fast as the same documents as
concurrent single-document calls on the same server, CPU and thread
count, in alternating rounds (docs/receipts/server-722/README.md).

## Tests

`cargo test -p turbo-kserve` runs everything against the server
in-process on the CPU with `testdata/tiny-bert-bundle`, called over gRPC
with a real client (`server/tests/results.rs`); nothing is mocked. Each result
kind crosses the wire and back unchanged from its in-process layer; the
capability listing matches the manifest and follows load and unload; an
over-limit request is refused with the named limit, for every limit the
listing names. `server/tests/stream.rs` proves the streaming call:
byte-for-byte parity with the single-document call across the harness
texts in both ordering modes, one model execution for eight same-key
documents with unchanged results, the advertised queue caps holding
under a non-reading client, cancellation dropping queued work by the
model-execution count, and per-document failures answered in order.
`server/tests/stream_bounds.rs` proves the reviewers' probes: byte
pressure blocks admission while item permits remain and an oversized
document refuses at once naming the limit; with a window of one, five
hundred validation failures waiting on an in-flight document fill the
queue to its advertised cap and no further; cancelling while another
caller holds the model's only session drains the queue at once; and an
unload plus reload under one name answers the old document from the old
load and refuses the over-length new one, never batched together.
`server/tests/stream_sparse_tokens.rs` proves `ANALYZE_OUTPUT_SPARSE_TERMS`
and `ANALYZE_OUTPUT_TOKEN_VECTORS` over `AnalyzeStream` against in-process
`SparseAnnotator` and `VectorAnnotator` across `SPLADE`, unprojected, and
`ColBERT` projection bundles in all three `OffsetMode`s.
`server/tests/progressive_heads.rs`, `progressive_heads_all.rs` and
`progressive_heads_rows.rs` prove the head steps on sealed tiny bundles:
`annotate-v1` layers field for field against the
tagger crate's annotators (partial bundles, morphology, BIO and span
entities, relations, learned sentences, word splits, coreference) on
Unicode text read in several windows, every head layer's offsets in all
three `OffsetMode`s, the named selection refusals, and encoder forwards
over whole requests. `progressive_heads_conllu.rs` formats what
`annotate-v1` writes from a bundle with a token split head beside its
tagging heads as CoNLL-U and finds every column filled.
`server/tests/input_binding.rs` proves the caller's `InputBinding` on
`AnalyzeStream` answers, progressive receipts and sink items:
copied as given, absent when not sent, the projection and its receipt
agreeing, and the refusals of an orphan digest and a disagreeing item.
`cargo test --release -p turbo-kserve --test speed --
--ignored` measures the encoding and decoding speed bar against the
current vector and span messages (docs/receipts/server-723/README.md).
