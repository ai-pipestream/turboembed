# Spring AI starter (`turboembed-spring-ai`)

This module provides a Spring AI `EmbeddingModel`, a cross-encoder reranker
(`TurboEmbedReranker`), a document chunker (`TurboEmbedDocumentChunker`), and
Spring Boot `@AutoConfiguration` under `spring.ai.turboembed.*` for both
in-process `libturbo` and remote `turbo-kserve` gRPC servers.

## Properties

| Property | Meaning |
|---|---|
| `spring.ai.turboembed.enabled` | Enables auto-configuration (default `true`). |
| `spring.ai.turboembed.bundle-path` | Local embedding bundle directory for in-process `libturbo`. |
| `spring.ai.turboembed.rerank-bundle-path` | Optional local rerank bundle directory for in-process `libturbo`. |
| `spring.ai.turboembed.endpoint` | Remote `turbo-kserve` target (`host:port`). |
| `spring.ai.turboembed.model-name` | Remote embedding/chunker model name. |
| `spring.ai.turboembed.rerank-model-name` | Optional remote rerank model name. |
| `spring.ai.turboembed.bearer-token-file` | Optional file holding a bearer token sent in gRPC `authorization` metadata. |
| `spring.ai.turboembed.plaintext` | Use plaintext gRPC (default `true`; set `false` for TLS). |
| `spring.ai.turboembed.max-chunk-chars` | Maximum chunk width for in-process sentence chunking (default `1000`). |
| `spring.ai.turboembed.overlap-sentences` | Overlapping sentences between adjacent in-process chunks (default `0`). |
| `spring.ai.turboembed.max-batch` | Optional most inputs per embedding run. In-process, the session opens with this many rows (at most the bundle's `max_batch`); remote, each `ModelInfer` carries at most this many and `ModelMetadata` is not asked. |
| `spring.ai.turboembed.rerank-max-batch` | The same for the reranker's passages. |

An embedding model is either in-process (`bundle-path`) or remote
(`endpoint` and `model-name`); setting both is refused at startup, and so
is setting both `rerank-bundle-path` and `rerank-model-name`. In-process
beans also need a runtime bridge on the classpath, `turboembed-jni` or
(Java 25 and newer) `turboembed-panama`, and `libturbo` where that bridge
loads it.

## Batching

The engine refuses a run of more rows than the session's `max_batch`
(`TURBO_E_CAPACITY`), in process and through `turbo-kserve` alike. The
embedding model and the reranker cut a longer input list into runs the
model takes and put the results back together in input order, so
`VectorStore.add` of more documents than `max_batch` works with Spring
AI's default `TokenCountBatchingStrategy`, which batches by tokens and
not by rows. Each embedding keeps its input index, and a remote call's
token usage is the sum of its runs' `input_tokens`.

The limit is, in order: `max-batch` (or `rerank-max-batch`) when set;
in process, the session's own `sessionMaxBatch()`; remote, the server's
`session_info.max_batch` (else `model_info.max_batch`) from
`ModelMetadata`, read on the first call of more than one input and kept.
That first call therefore makes a `ModelMetadata` RPC before its
`ModelInfer`, and a metadata failure (an unavailable server, a gateway
that routes only `ModelInfer`) fails it; set `max-batch` (or
`rerank-max-batch`) to skip the RPC. A single input never costs a
`ModelMetadata` RPC.

If the server states no limit, because `ModelMetadata` is
`UNIMPLEMENTED` or because neither property is present, the client
refuses the multi-input call locally with an `IllegalStateException`
and sends no `ModelInfer`. `UNIMPLEMENTED` fails like any other missing
limit. Nothing is cached, so a later call can succeed once the server
states a limit. If a run meets a capacity refusal (`OUT_OF_RANGE`
carrying `TURBO_E_CAPACITY`) and the limit came from the server, the
client forgets the cached limit, reads `ModelMetadata` once more, and
retries that run cut to the new limit, so a model reloaded narrower
under the same name keeps working without a restart. A second capacity
refusal after that re-read reaches the caller. A configured `max-batch`
is never re-read and never retried, so a configured limit over the
server's still fails. The LangChain4j module batches the same way.

A session you open yourself with `TurboSessionOptions.withShape` takes
its `maxBatch` through the `inProcess(..., maxBatch)` factories, since
`TurboSession.modelInfo()` reports the model's limit: the factory refuses
a non-positive value and one over the session's `sessionMaxBatch()` (or
the model's) at construction.

## Testing

Build `libturbo` first, then run the Gradle tests from `clients/`:

```sh
cargo build -p turbo --locked
cd clients
./gradlew :turboembed-spring-ai:test
```
