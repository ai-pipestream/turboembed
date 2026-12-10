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

An embedding model is either in-process (`bundle-path`) or remote
(`endpoint` and `model-name`); setting both is refused at startup, and so
is setting both `rerank-bundle-path` and `rerank-model-name`. In-process
beans also need a runtime bridge on the classpath, `turboembed-jni` or
(Java 25 and newer) `turboembed-panama`, and `libturbo` where that bridge
loads it.

## Testing

Build `libturbo` first, then run the Gradle tests from `clients/`:

```sh
cargo build -p turbo --locked
cd clients
./gradlew :turboembed-spring-ai:test
```
