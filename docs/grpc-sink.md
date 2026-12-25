# The document sink over gRPC

`turbo.sink.v1.TurboSinkService` (`server/proto/turbo_sink.proto`) carries
analyzed documents from one `turbo-kserve` to the next stage of an
ingestion pipeline: another server, or a sink that writes them to an
index. A server forwards to a sink when started with `--sink-endpoint`,
and a program embedding the server can also serve the sink itself.

## The contract

`StreamDocuments` is client-streaming: the sender streams
`DocumentSinkItem`s, and the sink answers once the sender closes the
stream with a `DocumentSinkSummary` of what it received, accepted and
rejected.

An item carries a document graph (binary `DocumentGraph` bytes, as
`RoundTripDocumentGraph` takes them, with its layers and views listed),
an `AnalyzeStream` answer, or both. Its `sequence` is the sender's, and
strictly increases within a stream. An item carrying a graph can also
carry `typed` (field 9), the graph's `TypedDocumentResult` exactly as
`InspectDocumentGraph` answers it for the item's `doc_id` and the view
and offset mode the sender is configured with, so a sink in any language
reads the annotations without decoding the graph or calling back. Fields
6 and 7 are both reserved: 6 was set aside for the typed projection
before the projection existed, and a reserved number is never reused, so
the projection is field 9; 7 is reserved for the document's analysis
time.

`binding` (field 10) is the caller's `InputBinding` of the
input the item was computed from, as given: the `AnalyzeStream`
document's `binding` for an answer, the `AnalyzePipelineRequest.binding`
for a progressive call's graph, and the one handed to
`Server::forward_bound_document`. It is absent when the caller sent
none, and the server never invents one. The item's typed projection
carries the same binding in its `input` identity and its receipt's, and
an answer carries it on `AnalyzeStreamResponse.binding`. The sink
rejects an item whose binding has a `parse_artifact_digest` and no
`parse_artifact_id`, or whose projection or answer carries another
binding than the item.

`search_projection` (field 11) optionally carries the graph's
one-pass `SearchDocumentProjection` (`--sink-search-projection` /
`Serve::sink_search_projection`), giving downstream search indexers chunks,
sentences, lexical lattices, numeric/temporal/geospatial columns, sentiment,
quality summaries, affirmed vs negated entities, and near-duplicate sketches
in original source coordinates without decoding the binary graph. With
`--sink-search-quality` (`TURBO_KSERVE_SINK_SEARCH_QUALITY`,
`SinkSearch::measure_quality`) the projection is the one
`ProjectSearchDocument` gives with `measure_quality`: the source view
and the projection's view are measured for `quality.views` where the
document holds no measurement of them, under the sink's
`--sink-pii-output` like everything else on the item
(docs/grpc-analysis.md), with `--sink-search-quality-language TAG`
(`TURBO_KSERVE_SINK_SEARCH_QUALITY_LANGUAGE`,
`SinkSearch::quality_language`) setting `quality_language` for the
fallback rule sentence split when the document carries no
disclosed, determined `turbo:language` layer. `--sink-search-quality` needs
`--sink-search-projection`, `--sink-search-quality-language` needs
`--sink-search-quality`, and measuring costs the forwarding thread the
passes that document describes.

## Forwarding

With `--sink-endpoint URI`, every answer an `AnalyzeStream` call
completes is offered to the forwarder as the client is handed it, as an
item carrying that answer. Answers a client never takes, because it went
away first, are not offered. A failed document is not a completed one and
is not offered. The offer never waits: the queue holds at most
`--sink-queue-items` items (default 1024) and `--sink-queue-bytes`
encoded bytes (default 64 MiB), and an answer that does not fit is
dropped and counted. A slow or absent sink therefore never holds back
the stream that produced the answer.

One task drains the queue into a long-lived `StreamDocuments` call. The
call takes each item from the queue as it sends it, so items waiting on
a slow sink stay in the queue and in its counts, and each is numbered
then: sequences follow the order items are sent in, whatever stream
completed them. A call that fails is counted as it fails, also while no
item is waiting, and a new one opens half a second later; the items it
had taken are not sent again. Every call that ends is settled against
the sink's summary: what it had taken and the summary does not count
received, all of it when the call failed, moves from forwarded to
unconfirmed, and so does a call still open when a close stops the
drain at its deadline. `Server::sink_stats` gives the counts:
offered, forwarded (taken by a call that is open or acknowledged them),
accepted and rejected (summed from the sinks' summaries), dropped
(refused by a full queue), refused (document graphs refused before the
queue), unconfirmed (sent on a call that ended without acknowledging
them), abandoned (left in the queue when a close stopped the drain),
queued items and bytes, failed calls with the last
error, and the last summary a sink answered with. The same counts are
the `turbo_kserve_sink_*` series of every `/metrics` scrape
([grpc.md](grpc.md)), and the binary prints them on one line as it
stops, with a second line when any document is not known to have
reached the sink. When the server
stops, it closes the queue and waits up to 10 seconds for what the queue
holds to be sent and the sink's summary to arrive, then stops the drain
and counts what the queue still holds as abandoned, so a sink that is down is not retried after the server stops; `Server::close_sink`
does that on its own and answers with the final counts, and
`Server::stop_reporting` answers with them after a stop.

## Forwarding document graphs

With `--sink-documents` as well (`SinkConfig::documents`), every
`AnalyzeDocumentProgressive` call forwards the document's whole graph
once the server has handed the client its `complete` event and the reply
has ended. The item's `doc_id` is the
request's `doc_id`, as the call's own events carry it, empty when the
request gives none, as an `AnalyzeStream` answer carries the id its
document gave. A call that ends in an error, runs out of time, or whose
client went away before the `complete` event is not forwarded; that
includes a call whose `typed_result` asks for a view the final graph does
not hold, which fails after every step ran, so the sink is offered
nothing for it. The item never carries that typed projection: it is
built from the unprojected export. Forwarding
never fails or delays the call: a full queue drops and counts the item as
it does an `AnalyzeStream` answer. Without the flag, progressive calls
forward nothing.

A program embedding the server forwards a document graph itself with
`Server::forward_document(doc_id, graph)`, which answers whether the queue
took it, and refuses, with nothing offered, a graph for a server without
a sink. `Server::forward_bound_document(doc_id, graph, binding)` does the
same with the caller's `InputBinding` on the item and its projection.

Either way, the graph is imported and re-exported, and the item carries
the re-exported bytes with their layers and views listed, as
`RoundTripDocumentGraph` answers them. It goes through the same queue,
counts and numbering as an `AnalyzeStream` answer. A graph that does not
import, or one the typed projection cannot be built for, is refused
before the queue and counted `refused` in `Server::sink_stats`, with the
reason as the last error.

## The typed projection

`--sink-typed-offsets utf8|utf16|code-point` asks for the typed
projection on every item carrying a graph, with `--sink-typed-view N`
(default 0, the source view) choosing the view; both need
`--sink-endpoint`, and the view needs the offsets. In the library it is
`SinkConfig::typed`, `Some(SinkTyped { view, offsets })`, where `view`
(`u32`) and `offsets` (`OffsetMode`) mean what they mean on
`InspectDocumentGraphRequest`. The projection is built from the item's
own graph bytes by the projection `InspectDocumentGraph` uses, so it
equals what that call answers for the same graph and options. A view
over 65535 refuses the start; a view a document does not have refuses
that document, which is counted `refused`. Without it, the default, items
carry no projection and are what they were before it existed. Items
carrying an `AnalyzeStream` answer never carry one: they have no graph.

## PII output

An item about a document holding PII findings (a `turbo:pii` layer)
follows `--sink-pii-output LIST` (`TURBO_KSERVE_SINK_PII_OUTPUT`):
`none`, or a comma-separated list of `rewritten-text`, `full-text` and
`detail`, within `--pii-output-allow` (docs/grpc-analysis.md, PII
output). The value forms are refused here, since values leave only
through `InspectDocumentGraph` to granted services. Unset, it is findings only: the item carries no graph bytes,
its layers and views listed with their typed errors, and
the typed findings projection in the configured view, or on the source
view in UTF-8 offsets when no projection is configured. Every value is
withheld. `full-text` forwards the graph as for any other document.

## Serving the sink

`turbo-kserve --ontology-trainer-sink` serves `TurboSinkService` on its port
and captures vocabulary evidence from the accepted items (docs/entity-graph.md,
Vocabulary capture and ontology training). A program that embeds the server
serves it for its own use:

`Serve { sink_receiver: Some(SinkReceiver::new(on_item)), .. }` serves
`TurboSinkService` on the server's port. Each item is checked and, when
accepted, handed to `on_item` in the order its stream sent it. An item is
rejected when:

- its sequence is not over the last accepted item's in the stream;
- it carries neither a graph nor an answer, and is not an item whose
  graph was withheld for PII (no graph, a typed projection, and a
  `turbo:pii` layer in its listing);
- its graph is over `max_graph_bytes` (64 MiB), or does not decode and
  import with the server's codec registry;
- it carries a typed projection without a graph (other than such a PII
  item), or one that
  `RoundTripTypedDocument` refuses (span bounds, UTF-16 surrogate halves,
  unknown offset modes, model references, index bounds).

The summary lists the first 100 reasons, each naming the item's
sequence. A server started without a receiver answers `StreamDocuments`
with `UNIMPLEMENTED`.
