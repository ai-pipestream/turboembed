# Hybrid search and index lifecycle over gRPC

`turbo.search.v1.TurboSearchService` (`server/proto/turbo_search.proto`)
is served by `turbo-kserve` on the same port as the inference and
analysis services (docs/grpc.md). It manages in-memory hybrid search
indexes (`server/src/search/`), streams documents and `DocumentGraph`s
into them, executes lexical, dense, quantized, sparse, and
late-interaction queries with score or reciprocal-rank fusion, persists
and reloads binary index snapshots, and tracks corpus collection
vocabulary drift over server-streaming watchers.

## The service

| RPC | Mode | Admin | Answer |
|---|---|---|---|
| `ListSearchProviders` | unary | no | The six retrieval backends and query analyzers compiled into the server. |
| `ListIndexes` | unary | no | Every active index's `IndexSummary`, in ascending `index_name` order. |
| `CreateIndex` | unary | `load_from_path` only | Creates an empty index from `spec`, or loads a persisted snapshot from `load_from_path`. |
| `DeleteIndex` | unary | no | Removes an index and any aliases pointing to it. |
| `IndexDocuments` | client stream | no | Ingests up to 4,096 documents into a target index or alias and returns counts and a `VocabularyDriftReport`. |
| `Search` | unary | no | Runs a natural-language and/or `QueryNode` AST query with optional parent expansion and cross-encoder reranking. |
| `PersistIndex` | unary | yes | Atomically writes an index snapshot into the server's snapshot directory. |
| `SealIndex` | unary | no | Marks an index sealed so subsequent `IndexDocuments` calls are refused. |
| `Reindex` | unary | no | Re-indexes retained documents from a source index into a new target index and optionally swaps an alias. |
| `SetAlias` | unary | no | Atomically binds or updates an alias name to an existing concrete index. |
| `DeleteAlias` | unary | no | Removes an alias name. |
| `ListAliases` | unary | no | Every alias and its target `index_name`, in ascending `alias` order. |
| `SetCollection` | unary | no | Creates or updates a corpus collection's baseline terms and `oov_alert_threshold`. |
| `GetCollection` | unary | no | One collection's `CollectionInfo` statistics and top document-frequency terms. |
| `ListCollections` | unary | no | Every collection's `CollectionInfo`, in ascending `collection_name` order. |
| `DeleteCollection` | unary | no | Removes a named collection's state. |
| `WatchCollection` | server stream | no | Streams `CollectionEvent`s when indexing into the collection meets `min_oov_ratio` and the collection's alert threshold. |

## Admin gate

Two operations touch the server's snapshot directory on disk and require
the server to be started with `--admin` (`TURBO_KSERVE_ADMIN=1`):

- `PersistIndex`
- `CreateIndex` when `load_from_path` is non-empty

Without `--admin`, both calls are refused immediately with
`UNIMPLEMENTED` (`TURBO_E_UNSUPPORTED`, `turbo-code` `512`) and touch no
file. Creating an in-memory index (`CreateIndex` with an empty
`load_from_path`) and all other fifteen RPCs are served without
`--admin`.

## Providers

`ListSearchProviders` takes an empty `ListSearchProvidersRequest` and
returns the six compiled providers in fixed order:

| `id` | `kind` | What it does |
|---|---|---|
| `turbo-chunker:bm25-posting` | `lexical` | BM25 inverted posting index with MaxScore pruning and positional phrase slop. |
| `turbo-vector-index:flat-f32` | `dense` | Exact deterministic SIMD `f32` dot and cosine vector index with `Space` verification. |
| `turbo-vector-index:turboquant` | `quantized_dense` | TurboQuant 2-to-4-bit quantized vector index with optional calibration (docs/turboquant.md). |
| `turbo-analysis-layers:sparse-terms` | `sparse` | Learned SPLADE sparse term inverted weight scorer. |
| `turbo-vector-index:token-maxsim` | `late_interaction` | ColBERT-style late-interaction MaxSim scorer with winning subword token attribution. |
| `turbo-query:profile` | `query_analyzer` | Short-query BM25 analyzer and structured temporal, money, quantity, place, glossary, and entity extractor. |

## Indexes and snapshots

### Creating and listing indexes

Both forms of `CreateIndex` honor `grpc-timeout` and client cancellation
while waiting to register the index. If the server observes expiry or
cancellation before publication, the request leaves the index unregistered.
A snapshot read already underway can finish before the worker checks for
cancellation. A deadline response can race with a completed registration,
so use `ListIndexes` to check for the intended index name before retrying.

`CreateIndex` with an empty `load_from_path` builds a new unsealed
`HybridIndex` from `CreateIndexRequest.spec` (`IndexSpec`):

- `index_name` must be non-empty and must not already exist in the
  registry.
- `space` (`SpaceSpec`) is required: `dim` must be greater than 0,
  `model.id` and `model.revision` must be non-empty, `model.sha256` must
  be 64 lowercase ASCII hex digits, and `normalization` must be
  `NORMALIZATION_MODE_NONE` (0) or `NORMALIZATION_MODE_UNIT` (1).
- `metric` must be `DISTANCE_METRIC_COSINE` (0) or `DISTANCE_METRIC_DOT`
  (1).
- `storage` must be `VECTOR_STORAGE_KIND_FLAT_F32` (0) or
  `VECTOR_STORAGE_KIND_TURBO_QUANT` (1). When `TURBO_QUANT` is selected,
  `quant_bits` must be 2, 3, or 4 (0 defaults to 4), and `space.dim`
  must be a multiple of 8.
- When `embed_bundle` is non-empty, it must name a loaded bundle with
  task `TURBO_TASK_EMBED` whose `model_info` (`model_id`, `revision`,
  `manifest_sha256`) matches `space.model` and whose primary `dim` or
  declared `output_dims` includes `space.dim`.

`ListIndexes` returns an `IndexSummary` for every active index in
ascending `index_name` byte order. On a server with no indexes it
returns an empty `indexes` list. Each summary reports `index_name`,
`space`, `metric`, `storage`, `quant_bits` (0 for `FLAT_F32`), `sealed`,
`document_count`, `chunk_count`, `dense_row_count`, `sparse_row_count`,
`token_candidate_count`, and `collection_name`.

`DeleteIndex` removes `index_name` from the registry and prunes any
alias in the alias table whose target was `index_name`. Passing an alias
name to `DeleteIndex` does not resolve the alias; `index_name` must name
a concrete index.

`SealIndex` resolves `index_name` (concrete index or alias), sets
`sealed = true`, and returns the updated `IndexSummary`. Sealing is
idempotent; once sealed, `IndexDocuments` refuses writes to that index
with `FAILED_PRECONDITION` (`TURBO_E_INVALID_STATE`).

### Persisting and reloading snapshots

`PersistIndex` (admin-only) resolves `index_name` (concrete index or
alias) and writes an atomic binary snapshot (`TSRCHIX\x02` header,
encoded `IndexSpec`, seal state, retained documents (with the
`chunks`, `attributes` and `layout_boxes` each was sent with), chunks, BM25
postings, compiled dense or quantized index, and token index) into the
server's snapshot directory (`Server::set_search_snapshot_dir`,
defaulting to a process-scoped temporary directory). Each write makes
its own staging directory in the snapshot directory (named `~t`, six
characters of `0-9a-z`, then `.tmp`), writes the complete snapshot to a
file in it, then renames it into place. The server
attempts to remove its staging directory on either outcome. Concurrent
successful writes to the same name leave the last published complete
snapshot. No snapshot name is
reserved: a name already taken by a file is never used for staging, and
a snapshot with such a name is saved and loaded like any other. Only
while a write is running, its staging directory's own name is refused:
`PersistIndex` to it fails with `INTERNAL` and `CreateIndex` from it
with `INVALID_ARGUMENT`, and the staged data is not touched. A server
that is killed during a write can leave its staging directory behind;
nothing removes it later, and it is safe to delete once no server is
writing to the directory. A snapshot over 128 MiB (`MAX_SNAPSHOT_BYTES`)
is refused with `OUT_OF_RANGE` before anything is written. The same
limit applies when `CreateIndex` loads a snapshot.

A snapshot contains the index state captured during encoding. Index writes
can commit while the server stages and publishes those bytes, so an
acknowledged write can be newer than a snapshot acknowledged afterward.
The response reports the byte count of that capture. Saves of the same
live index on one server publish in capture order, including saves made
through an alias.

On Unix, `PersistIndex` requires the service to have read, write, and search
permissions on the snapshot directory: the server opens the directory
and stages, renames and removes through that handle. Each write uses the
directory it opens at the start of publication, even if the configured
path is redirected during that write. Mode `0700` is sufficient for a
private directory owned by the service.

By default `PersistIndex` syncs neither the file nor the directory:
other processes still see either the old snapshot or the complete new
one, but after a crash or power loss the destination can come back
empty, truncated or as the old snapshot, although the call returned
`bytes_written`.

To have a reported snapshot survive a crash, start `turbo-kserve` with
`--search-snapshot-sync true` or set `TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC=true`.
An explicit flag overrides the environment. Rust callers can use
`Server::set_search_snapshot_sync(true)`. The syncs cost milliseconds
per call. With sync on, the server syncs the staged file before the
rename, and a failure of that sync returns `INTERNAL` before this call
replaces the destination. On Unix the server also syncs the snapshot
directory after the rename. If that sync fails, the RPC returns
`INTERNAL` with a message saying the snapshot was published and its
crash durability is uncertain. A later writer can still replace the
published snapshot.

With sync on, a successful response on Unix confirms that the file
contents and the destination name were synced. Recovery after power
loss relies on the
filesystem and storage honoring those syncs and on the directory path
itself being durable. The server can create a missing directory tree but
does not sync its ancestors. For crash recovery, provision the snapshot
directory durably on persistent storage before use. On Windows the server
syncs the file before replacement. The directory entry has no power-loss
guarantee there.

The snapshot version is the last header byte. Version 2 added each
retained document's `layout_boxes`; a server reads only its own version
and refuses any other with `DATA_LOSS`, naming the version it found and
the one it reads. A snapshot is refused with `DATA_LOSS` when it holds
a non-finite float anywhere ingest would refuse one: a dense vector
value, token vector value or sparse term weight in a stored chunk; any
of those or a page box coordinate in the chunks a retained document was
sent with or the chunks prepared from them; or a coordinate of a
retained document's layout box.
So is a snapshot whose dense, quantized or token index names a chunk row
past its chunk table, or whose BM25 index does not hold exactly one row
per chunk.

A snapshot whose sparse term or token vector entry span fails the ingest
check below (step 3) is refused with `DATA_LOSS`.

`CreateIndex` with a non-empty `load_from_path` (admin-only) reads a
snapshot file from the server's snapshot directory, validates that it is
a regular file (symlinks are refused) of at most 128 MiB
(`MAX_SNAPSHOT_BYTES`), decodes the snapshot, optionally overrides the
index name when `spec.index_name` is non-empty, and registers the index
if no index with that name exists.

A retained document graph must be readable, fit within 64 MiB, and have
decoded source text that matches the retained text byte for byte. A
snapshot that fails any of these checks returns `DATA_LOSS`. This graph
check is on by default; `Server::set_search_snapshot_graph_check(false)`
turns it off for snapshots whose source is trusted. A restore then
checks only the 64 MiB cap and keeps each stored graph as it is, without
parsing it; every other snapshot check above still applies. With the
check off, `CreateIndex` can register an index whose retained graph is
unreadable or does not match its retained text. A later `Reindex` of
that index sends each retained document through the ingest checks: it
returns `INVALID_ARGUMENT` for an unreadable graph or for non-empty
retained text that differs from the graph's source text, and, as ingest
does, indexes a document with empty retained text under the graph's own
source text.

Both calls confine `path` / `load_from_path` to a single normal file
name: empty names, path separators (`/` or `\`), colons (`:`), NUL
bytes, `.`, and `..` are refused with `INVALID_ARGUMENT`.

### Reindexing

`Reindex` reads the retained documents from `source_index` (concrete
index or alias), creates a new index from `target_spec`, and re-stages
every retained document into the destination index:

- If `target_spec.space` differs from the source index's `SpaceSpec`,
  stored dense and token vectors are stripped and re-computed through
  `target_spec.embed_bundle`. If the source index held dense or token
  vectors and `target_spec.embed_bundle` is empty, `Reindex` refuses the
  call with `INVALID_ARGUMENT` before creating the target index.
- If `target_spec.chunk_budget_tokens` differs from the source index's
  budget and a document was originally ingested without explicit
  `chunks`, the document is re-segmented under the new budget.
- Each document keeps the `chunks` and `layout_boxes` it was sent with,
  so page citations are derived again for re-segmented chunks, and the
  target answers a retry of the original `IndexDocuments` call as the
  source would.
- When `swap_alias` is non-empty, `swap_alias` is atomically bound to
  `target_spec.index_name` after the destination index commits.
- If `target_spec.index_name` already names an index that a `Reindex`
  with the same `source_index` (as written in the request, so an alias
  the first call moved onto the target still matches), an identical
  `target_spec` and the same `swap_alias` built, and nothing changed
  since (`source_index` still resolves to the index that call read,
  unless it is the `swap_alias` that call moved onto the target; that
  index is still registered and took no write; the target took no
  write and is not sealed; and `swap_alias`, when set, still names the
  target), the call is a retry: it answers that index's current
  `IndexSummary` and builds nothing; past its deadline it fails
  `DEADLINE_EXCEEDED`. Until it starts building, a `Reindex` that finds
  the registry, the source or the target being written waits for that
  write and checks again, until its deadline or the client cancels. A
  published target and its `swap_alias` become visible together. A source deleted and
  created again under the same name is another source. Any other
  existing index of that name is refused with
  `ALREADY_EXISTS`. An index loaded from a snapshot does not record the
  `Reindex` that built it.
- A source written before `doc_id` was unique within an index can hold a
  `doc_id` twice: identical copies are carried into the target once, and
  copies with different content refuse the call with
  `FAILED_PRECONDITION`, naming the source.

## Document ingestion

`IndexDocuments` is client-streaming. A stream must carry between 1 and
4,096 (`MAX_STREAM_DOCUMENTS`) `IndexDocumentRequest` messages, and
every message in the stream must name the same non-empty `index_name`
(concrete index or alias). All documents are staged and validated before
any change is committed to the target index:

1. `doc_id` must be non-empty, and either `text` or `graph` (serialized
   `DocumentGraph` bytes, at most `max_graph_bytes` = 64 MiB) must be
   non-empty. When both are sent, `text` must be the graph's source text
   byte for byte, since the graph's spans are offsets into it; otherwise
   the request is `INVALID_ARGUMENT`. The error names the document's
   one-based position in the stream and shows its ID, truncated if long.
   A `doc_id` is unique within an index: a document whose
   `doc_id` the index (or an earlier message of the same stream) already
   holds with the same `text`, `graph`, `chunks`, `attributes` and
   `layout_boxes` is
   skipped and not counted, so a retried call writes nothing twice. The
   same `doc_id` with different content refuses the whole stream, with
   `ALREADY_EXISTS` against the index and `INVALID_ARGUMENT` within one
   stream.
2. When `chunks` is empty, chunks are extracted from `graph` (preferring
   `Levels`, then `Chunks` with `Vectors<Chunks>`,
   `SparseTerms<Chunks>`, and `ChunkCitations`, then `Sentences`, and
   attaching token vectors and layout boxes when present) or segmented from
   `text` with `RuleSentenceDetector("en")` using `IndexSpec.chunk_budget_tokens` (0 defaults to 64 words). A
   chunk feature layer selects the `Chunks` instance it names. Chunk features
   that name different instances cause `INVALID_ARGUMENT`. Token vectors use
   the `Subwords` instance they name. Layout boxes are selected using the
   row in its own view. The alignment of a derived view, such as trimmed or
   normalized text, maps its graph layer to the source text. Every chunk,
   parent, sparse-term and token span is a span of the source text. An
   entry span that maps wider than its chunk (a view that folds several
   characters into one) is cut to the chunk. A span with no
   source span, or a non-empty chunk or level row with no text in the
   source (text a normalizer inserted), refuses the request with
   `INVALID_ARGUMENT`.
3. Every chunk `span_start..span_end`, optional
   `parent_start..parent_end`, and `layout_boxes` span must lie within
   the document text on UTF-8 character boundaries. For explicit
   `sparse_terms` and `token_vectors` entries with `has_span` set, use
   half-open UTF-8 byte ranges relative to the document text. Both
   endpoints must lie on character boundaries inside the containing
   chunk. Empty ranges are valid. An invalid range causes
   `INVALID_ARGUMENT`. Page citations
   (`has_page_span`, `page_start..=page_end`, and `page_boxes`) must use
   1-based pages, finite coordinates with `x0 <= x1` and `y0 <= y1`, and
   strictly ascending page numbers matching `page_start` and `page_end`.
4. If the index has an `embed_bundle`, any chunk with an empty
   `dense_vector` is embedded on the bundle's session pool with
   `TURBO_PROMPT_DOCUMENT` and the index space's normalization and width.
5. Every non-empty `dense_vector` and `token_vectors` entry must have
   length `space.dim` and contain only finite `f32` values. Every
   `sparse_terms` weight must be finite.
6. Each chunk's text is tokenized with `WordTokenizer`, lowercased, and
   stemmed with the English Snowball stemmer for BM25 indexing. After
   all documents in the stream stage cleanly, the BM25, dense, and token
   indexes are rebuilt. If any builder rejects the batch, the documents,
   chunks, compiled indexes, and statistics stay unchanged. On success,
   the server updates collection statistics under `IndexSpec.collection_name`
   when non-empty, or the resolved `index_name` otherwise.
   `IndexDocumentsResponse` returns the
   resolved `index_name`, `indexed_documents`, `indexed_chunks`, and the
   batch's `VocabularyDriftReport`. A stream whose documents were all
   skipped writes nothing, leaves the collection statistics unchanged,
   and returns no `VocabularyDriftReport`.

## Hybrid search

`Search` resolves `index_name` (concrete index or alias) and evaluates up
to `top_k` hits (default 10 when 0, at most `MAX_TOP_K` = 10,000):

- `natural_query`: analyzed by `turbo-query` (`QueryAnalysisProfile`)
  into BM25 query terms (evaluated as a `TERM_MATCH_MODE_ANY` clause)
  and structured narrowing filters (`temporal`, `money`, `quantity`,
  `place`, `glossary`, `entity`), which are returned in
  `extracted_filters` and intersect the candidate set.
- `query_vector` and `query_space`: evaluated as a top-level dense or
  TurboQuant semantic clause against the index's `SpaceSpec`.
- `query_ast` (`QueryNode`):
  - `SemanticClause`: takes `query_vector` with `query_space`, or
    `query_text` when the index configures `embed_bundle` (embedded with
    `TURBO_PROMPT_QUERY`).
  - `TermClause`: BM25 term search with `TERM_MATCH_MODE_ANY` (0) or
    `TERM_MATCH_MODE_ALL` (1).
  - `PhraseClause`: positional BM25 phrase match with `slop` and at most
    64 terms (`MAX_PHRASE_TERMS`). Each phrase term binds to a distinct
    token position with relative-offset span `max_i(p_i - i) - min_i(p_i - i) <= slop`
    (capped at 64). A hit's `phrase` span covers the first match in the
    chunk, from its first token to its last.
  - `SparseClause`: dot-product scoring over matching `term_id` (when
    non-zero) or `term_text` entries.
  - `LateInteractionClause`: ColBERT MaxSim scoring over flattened
    `query_token_vectors` (`n_tokens * dim`) verified against
    `query_space`, emitting per-query-token `maxsim` attributions. If a
    winning graph token consists entirely of text inserted by a view edit,
    it keeps its score and its attribution cites the containing chunk.
  - `FilterClause`: matches `doc_id`, `level_kind`, all `attributes`
    key-value pairs, and case-insensitive `contains_text`. When `query_ast`
    is a top-level `FilterClause` alongside `natural_query` or
    `query_vector`, it acts as a narrowing filter. `contains_text`, like
    the filters extracted from `natural_query`, compares the full Unicode
    case folding of both sides (`münchen` matches `MÜNCHEN`, `strasse`
    matches `Straße`). Each filter reports its first match as a half-open
    UTF-8 byte range in the original document, widened to whole characters.
  - `BoostClause`: multiplies a child `QueryNode`'s scores and span
    attributions by a finite `boost >= 0.0`.
  - `JoinClause`: combines child `QueryNode`s with `JOIN_OPERATOR_OR` (0)
    or `JOIN_OPERATOR_AND` (1) using `FUSION_STRATEGY_SCORE` (0, sum of
    scores) or `FUSION_STRATEGY_RECIPROCAL_RANK` (1,
    `sum(1 / (rrf_k + rank))`, where `rrf_k <= 0` or non-finite defaults
    to `60.0`).
- When more than one top-level scoring input (`natural_query` terms,
  `query_vector`, `query_ast`) is present, they are combined with
  reciprocal-rank fusion (`k = 60.0`) before narrowing filters are
  applied.
- `rerank_bundle`: when non-empty, cross-encodes the top candidates
  against `natural_query` (or the first non-empty `SemanticClause.query_text`
  in `query_ast`) using the named `TURBO_TASK_RERANK` bundle across
  `max_batch`-sized batches, replaces candidate scores with the reranker
  logits, and appends a `"rerank"` `MatchedSpan`.
- `parent_expansion`: when `enabled` is true, populates `SearchHit.parent_text`
  for chunks with a parent span whose whitespace word count is within
  `max_parent_tokens` (0 allows any length).
- `document_heat`: groups returned hits by `doc_id`, sorted by
  descending `max_score` then ascending `doc_id`, with each document's
  `HeatSegment`s sorted by ascending span start.

### Reading the score of a join

For a query consisting only of a `JoinClause` at the root of `query_ast`,
without reranking, `SearchHit.attribution.join_contributions` records
what each matching child added, keyed by its position starting at zero.
A nested join or a boosted child gets one entry. Score fusion adds the
child's score and reciprocal-rank fusion adds `1 / (k + rank)`, counting
from rank one. Add in child order and round to float32 to compare with
the hit score. An unmatched child has no entry. An empty map means
the breakdown is unavailable, including on older servers.

`signal_scores` sums the scores of matched spans by source. A term
clause can give its whole score to each matching span. Those totals
can exceed the hit score even before fusion.

## Aliases

Aliases map logical names to concrete index names in the registry.
Index names and alias names share one namespace. `SetAlias` and
`Reindex` return `ALREADY_EXISTS` if the requested alias names an
existing index. `Reindex` also returns `ALREADY_EXISTS` if `swap_alias`
equals the target index name. `CreateIndex` (including snapshot loads) and
`Reindex` return `ALREADY_EXISTS` if the requested index name is already an alias.

- `SetAlias` requires both `alias` and `index_name` to be non-empty and
  `index_name` to exist in `registry.indexes` (an alias cannot target
  another alias). If `alias` already exists, it is atomically repointed
  to `index_name`.
- `DeleteAlias` removes `alias` from the alias table, or refuses with
  `NOT_FOUND` when `alias` does not exist.
- `ListAliases` returns all `AliasEntry { alias, index_name }` pairs in
  ascending `alias` byte order. On a server with no aliases it returns
  an empty `aliases` list. Deleting an index via `DeleteIndex` removes
  any aliases pointing to that index.

## Collections and drift watchers

Collections track corpus-wide unit counts, mean chunk length in tokens,
known vocabulary size, document frequencies, and out-of-vocabulary (OOV)
drift across one or more indexes:

- `SetCollection` creates or updates `collection_name` (must be
  non-empty) with `oov_alert_threshold` in `[0.0, 1.0]`. When
  `baseline_terms` is non-empty, each baseline string is analyzed with
  the same tokenizer and English Snowball stemmer as indexed chunks
  (falling back to ASCII lowercase when a non-empty string has no
  alphanumeric tokens), added to `known_terms`, and stored as the
  collection's `baseline_terms`.
- `GetCollection` returns `CollectionInfo` (`collection_name`,
  `total_units`, `mean_length`, `vocabulary_size`,
  `oov_alert_threshold`, and up to 16 `top_terms` ordered by descending
  `document_frequency` then ascending `term`) or refuses with
  `NOT_FOUND`.
- `ListCollections` returns `CollectionInfo` for every collection in
  ascending `collection_name` byte order, including collections created
  explicitly with `SetCollection` and collections created automatically
  when `IndexDocuments` commits into an index (using
  `IndexSpec.collection_name` if set, or the resolved `index_name`
  otherwise). On an empty server it returns an empty `collections` list.
- `DeleteCollection` removes `collection_name` from the collection map,
  or refuses with `NOT_FOUND` when `collection_name` does not exist.
- `WatchCollection` requires a non-empty `collection_name` and opens a
  server-streaming subscription on the registry's broadcast channel for
  events matching `collection_name` whose report has
  `oov_ratio >= max(min_oov_ratio, 0.0)`. An event is broadcast by
  `IndexDocuments` whenever the batch's `oov_ratio` is at least the
  collection's `oov_alert_threshold`.
  - A watcher may subscribe before `collection_name` is created.
  - Calling `DeleteCollection` removes the collection's stored state
    without closing existing `WatchCollection` streams: active watchers
    remain open and receive no events while the collection is absent,
    and if subsequent `IndexDocuments` calls target an index associated
    with `collection_name`, a fresh `CollectionState` (with
    `total_units` reset and `oov_alert_threshold = 0.0`) is created and
    existing watchers receive the new `CollectionEvent`s.
  - When the server stops, every open watch ends with `UNAVAILABLE` and
    the message `the server is stopping`. A watch whose caller has gone
    is dropped at once, not at the next event.

## Errors and status codes

Every error returned by `TurboSearchService` carries the library's
status name in the message and sets `turbo-code` and `turbo-field` in
the gRPC trailing metadata (docs/kserve.md, Errors).

| RPC | Condition | gRPC status | `turbo-code` |
|---|---|---|---|
| `ListSearchProviders` | (none) | `OK` | |
| `ListIndexes` | (none) | `OK` | |
| `CreateIndex` | `load_from_path` is non-empty and `--admin` is not set | `UNIMPLEMENTED` | `512` (`TURBO_E_UNSUPPORTED`) |
| `CreateIndex` | `spec` is missing (when `load_from_path` is empty), `spec.index_name` is empty, `SpaceSpec` is missing or invalid (`dim == 0`, empty model `id`/`revision`, `sha256` not 64 lowercase hex digits, unknown `normalization`), unknown `metric` or `storage`, invalid `TurboQuant` bits or `dim % 8 != 0`, `embed_bundle` is not `TASK_EMBED` or disagrees with `SpaceSpec`, or `load_from_path` has path separators/traversal, is not a regular file, or exceeds 128 MiB | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `CreateIndex` | `spec.embed_bundle` is not loaded, or `load_from_path` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `CreateIndex` | An index with `index_name` (from `spec` or the loaded snapshot) already exists | `ALREADY_EXISTS` | `261` (`TURBO_E_INVALID_STATE`, `turbo-field` `0`) |
| `CreateIndex` | Snapshot file magic, header, counts, spans, UTF-8, floats, or trailing bytes are invalid, or a retained document graph exceeds 64 MiB, or (with the snapshot graph check on, the default) is invalid or has decoded source text that differs from the retained text | `DATA_LOSS` | `1282` (`TURBO_E_BUNDLE_INTEGRITY`) |
| `CreateIndex` | Filesystem I/O failure reading snapshot file | `INTERNAL` | `1536` (`TURBO_E_INTERNAL`) |
| `CreateIndex` | The deadline expired or the client cancelled. If the server detects it before publication, no index is registered. A transport timeout can race a completed registration, so check `ListIndexes` for the intended name before retrying | `DEADLINE_EXCEEDED` | (none) |
| `DeleteIndex` | `index_name` is empty | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `DeleteIndex` | No concrete index named `index_name` exists | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `IndexDocuments` | Empty stream, more than 4,096 documents, stream frames with differing `index_name`, empty `index_name` or `doc_id`, a `doc_id` sent twice in the stream with different content, neither `text` nor `graph` set, invalid `DocumentGraph`, out-of-bounds or mid-codepoint spans, invalid `layout_boxes` or `page_boxes`/`page_span`, vector dimension mismatch, non-finite vector values, or a non-finite `sparse_terms` weight | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `IndexDocuments` | Target index/alias does not exist, or the index's `embed_bundle` is not loaded | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `IndexDocuments` | Target index is sealed (`SealIndex`) | `FAILED_PRECONDITION` | `261` (`TURBO_E_INVALID_STATE`) |
| `IndexDocuments` | A `doc_id` the index already holds with different content | `ALREADY_EXISTS` | `261` (`TURBO_E_INVALID_STATE`) |
| `IndexDocuments` | `graph` exceeds `max_graph_bytes` (64 MiB), or a chunk exceeds the `embed_bundle` session's `max_seq` | `OUT_OF_RANGE` | `771` (`TURBO_E_CAPACITY`) |
| `IndexDocuments` | Session priority queue of `embed_bundle` reached `MAX_QUEUE_DEPTH` | `UNAVAILABLE` | `769` (`TURBO_E_BUSY`) |
| `IndexDocuments` | The deadline expired. If the server detects it before commit starts (for example, while waiting for the index), no documents are written. A transport timeout after commit starts can leave the outcome unknown; sending the same documents again is safe, since documents already written are skipped | `DEADLINE_EXCEEDED` | (none) |
| `IndexDocuments` | Frame or stream exceeds `--max-message-bytes` or `--max-stream-bytes` | `RESOURCE_EXHAUSTED` | (none) |
| `Search` | Empty `index_name`, `top_k > 10_000`, `PhraseClause` over 64 terms, missing `QueryNode.clause`, unknown enum value, negative/non-finite `boost`, missing `BoostClause.child`, `query_vector` without `query_space` or with mismatched `SpaceSpec`/dimension/non-finite values, invalid `SemanticClause` or `LateInteractionClause`, or `rerank_bundle` without query text or naming a non-`TASK_RERANK` bundle | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `Search` | Target index/alias, `embed_bundle`, or `rerank_bundle` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `Search` | Session priority queue of `embed_bundle` or `rerank_bundle` reached `MAX_QUEUE_DEPTH` | `UNAVAILABLE` | `769` (`TURBO_E_BUSY`) |
| `Search` | `grpc-timeout` expired before or while acquiring or executing `embed_bundle` or `rerank_bundle` | `DEADLINE_EXCEEDED` | (none) |
| `PersistIndex` | Server was started without `--admin` | `UNIMPLEMENTED` | `512` (`TURBO_E_UNSUPPORTED`) |
| `PersistIndex` | `index_name` is empty, or `path` is empty or contains path separators/traversal | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `PersistIndex` | Target index/alias does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `PersistIndex` | The snapshot is over 128 MiB (`MAX_SNAPSHOT_BYTES`), the most `CreateIndex` loads | `OUT_OF_RANGE` | `771` (`TURBO_E_CAPACITY`) |
| `PersistIndex` | Filesystem I/O failure staging, writing, syncing or renaming the snapshot file, removing staging or syncing the snapshot directory | `INTERNAL` | `1536` (`TURBO_E_INTERNAL`) |
| `SealIndex` | `index_name` is empty | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `SealIndex` | Target index/alias does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `Reindex` | `source_index` is empty, `target_spec` is missing or invalid, `target_spec.space` changes on a vector-bearing index without `target_spec.embed_bundle`, or a retained document graph of the source index (restored with the snapshot graph check off) is invalid or has a source text that differs from non-empty retained text | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `Reindex` | `source_index` or `target_spec.embed_bundle` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `Reindex` | `target_spec.index_name` already exists and the call is not a retry of the `Reindex` that built it (see Reindexing) | `ALREADY_EXISTS` | `261` (`TURBO_E_INVALID_STATE`, `turbo-field` `0`) |
| `Reindex` | The source holds one `doc_id` twice with different content | `FAILED_PRECONDITION` | `261` (`TURBO_E_INVALID_STATE`) |
| `Reindex` | Session priority queue of `target_spec.embed_bundle` reached `MAX_QUEUE_DEPTH` | `UNAVAILABLE` | `769` (`TURBO_E_BUSY`) |
| `Reindex` | The deadline expired. If the server detects it before publication starts, no target index is created and no alias is changed. A transport timeout after publication starts can leave the outcome unknown; repeating the same call is safe, since it answers the target it already built | `DEADLINE_EXCEEDED` | (none) |
| `SetAlias` | `alias` or `index_name` is empty | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `SetAlias` | Concrete target `index_name` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `DeleteAlias` | `alias` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `ListAliases` | (none) | `OK` | |
| `SetCollection` | `collection_name` is empty, or `oov_alert_threshold` is non-finite or outside `[0.0, 1.0]` | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
| `GetCollection` | `collection_name` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `ListCollections` | (none) | `OK` | |
| `DeleteCollection` | `collection_name` does not exist | `NOT_FOUND` | `1280` (`TURBO_E_BUNDLE_NOT_FOUND`) |
| `WatchCollection` | `collection_name` is empty | `INVALID_ARGUMENT` | `256` (`TURBO_E_INVALID_ARGUMENT`) |
