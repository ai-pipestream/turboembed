# Document inspection, projection and export over gRPC

`turbo.result.v1.AnalysisService` exposes four unary RPCs for an existing
document graph. Generate clients from
[`turbo_analysis.proto`](../server/proto/turbo_analysis.proto); the service
runs on the [analysis service](grpc-analysis.md) port. These calls inspect
or format supplied results; they do not load a model or run inference.
Graph decoding, inspection, PCA and formatting run on blocking workers.
Format discovery reads the cached formatter registry.

The `graph` field contains the binary `DocumentGraph` encoding, not JSON
or source text. It must be nonempty and no larger than 64 MiB. The server
imports it through its first-party codec registry and validates the
layers and their bindings. Unknown codecs and malformed graphs are
refused. The request's `offsets` selects UTF-8 bytes (default), UTF-16
code units or Unicode code points. Response spans are half-open and
relative to their complete view, not the displayed page.

## InspectDocumentWindow

`DocumentWindowRequest` selects `view` (0 is the source), zero-based
`page`, and `page_size` in UTF-8 bytes. A zero size means 16,000 bytes;
the maximum is 65,536. Nominal page boundaries are snapped down to UTF-8
character boundaries. Very small page sizes can therefore produce an
empty page. `window.byte_start` and `byte_end` remain byte offsets;
`start` and `end` use the requested offset mode. `clamped` means the
nominal page end passed the text end, not that a character boundary was
adjusted. An empty view has one page. An out-of-range page or view is an
error, not a request for the nearest page.

The response contains:

- `summary`: selected-view byte/unit lengths plus graph layer/view metadata.
- `window`: page text and boundaries.
- `segments`: elementary intervals inside the page with overlapping
  annotations, retaining layer, instance and item identity.
- `document_chips`: supported document-level labels/scores.
- `heatmap_lanes`: supported layers over the entire selected view.
- `xray`: present only when `xray_target_view` is set; reports normalization
  edit runs between the requested views, with offsets relative to each
  respective view, plus transformation provenance.

`filter_layers` matches standard layer IDs, not instance names. An empty
list includes all supported positional layers. It filters `segments`
only: chips, heatmaps and summary metadata are not filtered or paginated.

`filter_layer_instances` selects exact `LayerInstanceFilter` pairs of
`layer` and `instance`. An empty instance selects the default instance;
an empty selector list adds no restriction. Multiple selectors are a union.
When both filter fields are supplied, a layer must match both constraints.
Unknown pairs produce no annotations. Text, offsets, summary metadata,
document chips and heatmaps retain the same behavior as `filter_layers`.

`turbo:tokens` annotations take their label and score from a bound
`PosTags` layer, or from bound `Words` and `WordPosTags` layers when
`PosTags` is absent: a one-word token carries its word's tag and
probability (or `token` when untagged), and a split token lists its words
in order (`form/tag` joined by spaces with the minimum word probability
when tagged, or forms joined by spaces otherwise). `turbo:words`
annotations cover each syntactic word's byte subspan when present or its
surface token span otherwise, carrying the word's `WordPosTags` tag when
its form equals the span slice (`form/tag` when an expanded form differs
from the slice, such as `de/ADP` and `el/DET` over `del`) and `word` (or
the expanded form) when untagged. A mark, a word outside every token
(the full stop a split head's layer holds, docs/grpc-analysis.md), is
an annotation over its own bytes and adds nothing to a token's label.

### Heatmaps

Heatmaps come from `turbo_analysis_layers::DocumentHeatmap::build_instances`.
Each lane retains its source instance in its ID, for example `tokens@gold`.
Sources on other views are omitted; category instances follow their recorded
anchor. Incivility and emotion retain targets on the selected view and keep
original source item indices. Failed/skipped sources remain summary metadata.

`heatmap_buckets = 0` tiles the view with exact elementary intervals,
including uncovered gaps and zero-width point segments. A positive value
emits that many raw byte bins with edges `floor(i * byte_length / N)`,
including empty bins and bins on an empty view when a source lane exists.
The maximum is 4,096. Before shared construction, each lane's candidate input
fragments and the aggregate prospective output are checked against
`max_fragments`. The output bound is N per selected lane for minimaps and at
most twice the candidate fragments plus one interval per lane for exact mode.
Other-view sources do not consume this budget. Inputs and outputs are never
truncated to fit.

`byte_start`/`byte_end` preserve the shared bin's exact coverage coordinates,
independent of the request's offset mode. Raw bins can split UTF-8 scalars,
including empty bins inside a scalar, and are not guaranteed text slices.
`start`/`end` are display coordinates: raw boundaries are snapped down to
character boundaries, then converted to the requested offset mode. Display
ranges can coincide or collapse even when the raw bin has coverage. Scores,
counts and primary items belong to the raw bin; display projection does not
resample or reaggregate them.

`count` counts distinct overlapping source items. Multiple fragments of one
item contribute once. The entity lane leaves out the names that the
place-name step (`turbo-geo:names`) doubts, those with a score below 0.80:
they add to no count and are no `primary_item`, which is still an index in
the whole layer. Token, entity and PII density all use that count as the
score and the lowest item index as `primary_item`. Scored lanes choose the
score with greatest absolute magnitude, preserving its sign; ties choose the
lowest original item index. Uncovered raw bins have score/count 0 and no
primary item. Scores are neither length-weighted nor averaged. Lane min/max
come directly from shared segment scores.

| Kind | Shared item/coverage semantics |
|---|---|
| `TokenDensity` | Number of covering tokens. |
| `EntityDensity` | Number of covering entities, without the names that the place-name step doubts. |
| `PiiDensity` | Number of covering PII mentions. |
| `SentimentPolarity` | Positive minus negative when both labels exist; otherwise a signed best score for exact positive/pos or negative/neg labels. Other labels contribute no sentiment item. |
| `IncivilityScore` | Maximum of the six abuse scores for sentence, chunk or structure-block targets. |
| `EmotionIntensity` | Maximum emotion score for sentence/chunk targets. |
| `ChunkScore` | Best non-abstained `Categories<Chunks>` score, not token count. |

## ProjectChunks

`ProjectChunksRequest` uses default layer instances. The active view is
chosen from chunks, otherwise sentences, otherwise tokens, otherwise the
source. Present default sentences, tokens and subwords must share that
view. Aligned inputs bound to a different instance are refused where
joined; named layers are not silently substituted for default layers.

`pca_dims` accepts 2 or 3; 0 defaults to 2. The projection prefers chunk
vectors and otherwise sentence vectors. Without either, it returns an
empty projection. Present vectors must be finite. The projection is
`turbo_chunker::VectorProjection`, the library's PCA: it centers nonempty
rows, canonicalizes axis signs, and reports explained-variance fractions;
empty rows retain `empty = true` and zero coordinates. In 2D, `z` is zero.
An adjacent cosine exists only when the current and immediately following
rows are nonempty with nonzero norms. PCA refuses more than 512 rows or
2,048 dimensions and refuses coordinates that overflow finite `float`.

Term stacks are built from available sparse terms, otherwise vocabulary
and term statistics, otherwise token counts. `max_stack_segments` is
the retained top-K per stack, default 10 when zero. Omitted terms remain
in the stack totals and `other_*` fields. No supporting layers means no
corresponding stacks. Sparse terms whose spans are in another view than
the projection's, or do not lie on its text, are refused with
`INVALID_ARGUMENT`.

`include_drift_curve` requests sentence-gap cosine/depth/cost information.
Without sentences the field is absent. Without sentence vectors it uses
available boundary costs/reasons, or defaults, with absent cosine values.
`include_strategy_matrix` requests comparisons and requires default
sentences, subwords and boundaries; otherwise the field is absent.

At most 16 `strategy_budgets` are accepted. With a nonempty list, each
entry runs semantic DP chunking with the supplied budget: `max_tokens`
must be positive and a zero `target_tokens` means `max_tokens`. With an
empty list the server compares greedy sentences, structure-only and
semantic DP at max 256, target 192, size weight 1,000 and overhead 2.
The baseline is the document's existing chunks or, without those, the
last computed strategy. Budget entries do not request a matrix when
`include_strategy_matrix` is false.

An entry (`StrategyComparisonEntryProto`) lists every row of its plan in
`cut_starts` and counts them in `chunk_count`: with document structure,
each top-level section's parent row comes before the chunks cut from it,
so a section's start is listed twice.

`StrategyComparisonEntryProto.decisions` says how close each of the
optimizer's choices was, one `CutDecisionProto` per chunk it cut.
`CutDecisionProto.chunk` is the row in `cut_starts`.
`CutDecisionProto.best_cost` is the cost of the cheapest plan from that
chunk's start to the end of its section, `CutDecisionProto.second_best_cost`
the cost of the cheapest one that ends the chunk anywhere else, and
`CutDecisionProto.margin` the second less the first: never negative, and 0
for a tie, which the earlier end wins. The library's
`DecisionMargin::margin` has the other sign: the first less the second,
never positive. The last two fields are absent where the budget allows the
chunk only one end. Parent rows and the pieces of a sentence split at
clause cuts have no decision. Neither has the `greedy_sentences` row, and a
graph the decision trace refuses, such as one with an empty sentence, gets
its plans without decisions. Costs are in boundary cost units and saturate
at the `int64` range.

The comparison with the baseline is by offset alone: a row matches where a
baseline row starts at the same place on the same level under the same
parent. A budget under one sentence is answered like any other. When the
graph has clause cuts, such a sentence is split inside, its pieces are rows
that start inside the sentence, and they are compared like the rest.

`BudgetSpec.fill_and_cut` asks for a second plan at that entry's budget,
in `StrategyComparisonEntryProto.fill_and_cut`: sentences are taken until
the next would pass `max_tokens`, then the chunk is cut, with no look at
what a cut costs. Everything else is the optimizer's: the token counts,
the boundary costs and size penalty in each chunk's cost, no chunk across
a top-level section, the blocks kept whole, and the split of a sentence
that is over the maximum. Only the choice of cuts differs, so its
`ChunkPlanProto.total_cost` is never under the entry's `total_cost`. A
`ChunkPlanProto` lists chunks only, without parent rows:
`ChunkPlanProto.cut_starts`, `ChunkPlanProto.chunk_tokens` and
`ChunkPlanProto.chunk_costs` have one value per chunk. The fixed
`greedy_sentences` row is a different packer: it packs across sections
and reports no costs.

`pairwise` (`PairwiseCosinesSpec`) asks for the cosine between every pair
of one level's items, for a similarity matrix. `level` names a
`ProjectedPointProto.level`: 0 is the finest (the chunks, or the sentences
when the graph carries sentence vectors only). The answer's `items` are
that level's `item` values that can be compared, ascending: an empty row
or a vector of zero length is left out. `cosines` is the strict upper
triangle over `items`, row-major: (0,1), (0,2), ..., (0,n-1), (1,2), ...,
so n(n-1)/2 values for n items, computed from the stored vectors and not
from the projected coordinates. `max_items` is the most items the caller
will take: 0 defaults to 256 and the ceiling is 512. A level with more
comparable items than that is refused with `TURBO_E_CAPACITY`
(`OUT_OF_RANGE`) naming the cap, and nothing is cut down to fit. A level
nothing sits at answers with no items; a graph without chunk or sentence
vectors is refused with `INVALID_ARGUMENT`.

`query` is a text to place in the projection. The server embeds it with
the loaded `TASK_EMBED` model whose identity (id, revision and manifest
digest) equals the vectors' `ModelRef` and which serves the vectors'
dimension, in the query prompt role (the bundle's query prefix when it
lists one), L2-normalized when every stored vector is of unit length
within 0.001 and unnormalized otherwise (stored vectors that were
quantized or cut to a shorter width without being normalized again fall
outside that, so the query is left unnormalized: the cosines hold either
way, while the placed point is then scaled as the model gave it). The
text is not truncated: one longer than the model's token limit is the
model's own refusal. The projection's basis is built only when a query is
asked for. The answer's `query`
(`QueryPointProto`) carries the query vector's coordinates, centred on the
same mean and laid on the same principal components as the points, the
served model name that embedded it, and one cosine per `projection.points`
entry in that order (0 for an empty row or a vector of zero length). With
fewer than two rows that carry a vector there is no direction of variance,
so the coordinates are zero while the cosines still stand; likewise an
axis the rows do not vary along (the second axis of two rows, say) holds
the query at 0. The text must
hold something besides white space (`INVALID_ARGUMENT`) and at most 8,192
bytes (`TURBO_E_CAPACITY`). A graph with no chunk or sentence vectors, or
with every row empty, is refused with `INVALID_ARGUMENT`; vectors of a
model that is not loaded at that dimension are refused with
`TURBO_E_BUNDLE_NOT_FOUND` (`NOT_FOUND`) naming the model; requests wait on
the model's session pool up to `grpc-timeout` (`DEADLINE_EXCEEDED`), and a
model whose session priority queue is full answers `TURBO_E_BUSY`. The query
text is the caller's own and is not returned.

## ListOutputFormats and FormatDocument

`ListOutputFormats({})` returns descriptors sorted by `format_id` for
`brat`, `concepts-csv`, `concepts-jsonl`, `conllu`, `csv`, `jsonld`,
`markdown`, `tsv` and `warc`.
Use each descriptor's media type, extension, required layers, `binary`
and `lossless` fields instead of guessing from the ID.

`jsonld` includes `"turbo:concepts"` under `"layers"` whenever the graph
carries `turbo:concepts`, setting `"@id"` on each `turbo:ConceptTag` entry to
the canonical concept IRI alongside projected `start`, `end`, `fragments`,
`text`, `schemeId`, `prefLabel`, `score`, `providerId`, `candidatePath`, and
`inputSource` in the requested `offsets` mode. `concepts-jsonl` and
`concepts-csv` require `turbo:concepts` on the graph and export one LF-delimited
JSON object or one RFC 4180 CRLF CSV row per linked concept occurrence.

`FormatDocument` takes the graph, `format_id`, `offsets`, and an optional
`doc_id`. IDs are trimmed; an empty document ID becomes `doc`. Empty or
unknown format IDs are refused. The response returns the selected
format/media type/extension and raw `content` bytes. Decode text only
for a textual format. Missing required layers and formatter errors are
reported, not converted to another output format.

`conllu` writes a row for each unit its columns describe. Without a
`turbo:words` layer the rows are the tokens. With one they are its words,
with a range line over a token that holds several, and LEMMA, UPOS, FEATS,
HEAD and DEPREL come from the layers anchored to the words
(`turbo:pos<turbo:words>` and so on). Where every word is its token (word
`i` is token `i` alone), a token-anchored layer fills the word rows as
well, and the words keep their own forms. Where the words are not the
tokens, two cases remain. When only token-anchored layers fill those
columns, nothing describes the words, so the rows are the tokens the
columns describe. When some columns are anchored to the words and another
only to the tokens, the call is refused with `TURBO_E_INVALID_ARGUMENT`
naming the layer and the first word that is not its token: one of the
words of a split token, a word over several tokens, or the word of
another token. A column is never `_` because its layer sits on the other
units.

A mark, a word outside every token, is a row of its own among its
sentence's words: its form and the range in its last column are those
of its own bytes, the word before it carries `SpaceAfter=No` when
nothing parts the two, and it is never under a range line. So a
graph from a bundle with a split head and a parser gives
`She didn't answer the second question.` eight rows, the last the full
stop with its `punct` arc.

A pipeline that anchors one column to the words and another to the tokens
therefore formats every document until the first one with a split token,
such as an English contraction, and is refused there. Anchor every column
to the same units: the server's own head steps do, since they all read
the words when the request runs the split head and all read the tokens
otherwise (docs/grpc-analysis.md, What a Universal Dependencies head
reads).

`conllu` writes the universal part-of-speech tags to column 4 and, when
the graph holds the `xpos` instance of the part-of-speech layer (the
`turbo-tagger:xpos` step, docs/grpc-analysis.md), the language's own tags
to column 5; without the instance column 5 is `_`. The instance is a
column like the others in the rule above: on the words or on the tokens,
it decides the rows and the refusal with them.

## Limits and errors

Shared limits are advertised in `CapabilitiesResponse.limits`. Graph
bytes are capped at 64 MiB;
document pages and stack segments at 1,048,576; fragment-based inspection
collections at 4,194,304. Inspection also bounds cumulative combined
segment annotation memberships, not just the segment count. The
RPC-specific page, bucket, PCA and strategy limits are listed above.
Transport decoding limits also apply.

Invalid options, bindings, views and input data report
`TURBO_E_INVALID_ARGUMENT`. A collection over its named limit reports
`TURBO_E_CAPACITY`. Limits are refusals, not truncated successful answers.
Optional fields being absent because their prerequisite layers are absent
is separate from an invalid input or capacity error.
