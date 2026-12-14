package ai.pipestream.turboembed.springai;

import static ai.pipestream.turboembed.springai.SessionBackedInference.EMBED_MODEL;
import static ai.pipestream.turboembed.springai.SessionBackedInference.RERANK_MODEL;
import static ai.pipestream.turboembed.springai.SpringAiTestSupport.createRerankBundle;
import static ai.pipestream.turboembed.springai.SpringAiTestSupport.tinyBundle;
import static ai.pipestream.turboembed.springai.TurboEmbedSpringAiBatchingTest.assertRerankRunsAndAlone;
import static ai.pipestream.turboembed.springai.TurboEmbedSpringAiBatchingTest.assertRunsAndAlone;
import static ai.pipestream.turboembed.springai.TurboEmbedSpringAiBatchingTest.numbered;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.TurboSessionOptions;
import ai.pipestream.turboembed.springai.SpringAiTestSupport.LoopbackGrpc;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import io.grpc.stub.StreamObserver;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

/** Where the batch limit comes from: a configured limit, the session it was opened with, or the server. */
class TurboEmbedSpringAiBatchLimitTest {
    private final ApplicationContextRunner contextRunner =
            new ApplicationContextRunner().withConfiguration(AutoConfigurations.of(TurboEmbedAutoConfiguration.class));

    @Test
    void aConfiguredRemoteLimitCapsEveryCallAndSkipsMetadata(@TempDir Path tempDir) throws Exception {
        try (TurboSession embed = TurboSession.open(tinyBundle());
                TurboSession rerank = TurboSession.open(createRerankBundle(tempDir.resolve("rerank"), 4))) {
            SessionBackedInference server = new SessionBackedInference(embed, rerank);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server)) {
                var stub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
                List<String> inputs = numbered("Configured input ", 65);
                try (TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(stub, null, EMBED_MODEL, 0, 16)) {
                    EmbeddingResponse resp = model.call(new EmbeddingRequest(inputs, null));
                    assertEquals(List.of(16, 16, 16, 16, 1), server.embedBatches());
                    assertRunsAndAlone(embed, inputs, 16, resp.getResults());
                    // (4 runs of 16 * 3 + 1) + (1 * 3 + 1).
                    assertEquals(4 * 49 + 4, resp.getMetadata().getUsage().getPromptTokens());
                }
                try (TurboEmbedReranker reranker = TurboEmbedReranker.remote(stub, RERANK_MODEL, 3)) {
                    List<String> passages = numbered("Configured passage ", 7);
                    float[] scores = reranker.rerank("What is France?", passages);
                    assertEquals(List.of(3, 3, 1), server.rerankBatches());
                    assertRerankRunsAndAlone(rerank, passages, 3, scores);
                }
                assertEquals(0, server.metadataCalls());

                // A configured limit over the server's is the caller's to fix: the refusal reaches it unchanged.
                try (TurboEmbedEmbeddingModel tooWide = TurboEmbedEmbeddingModel.remote(stub, null, EMBED_MODEL, 0, 100)) {
                    StatusRuntimeException e = assertThrows(
                            StatusRuntimeException.class, () -> tooWide.call(new EmbeddingRequest(inputs, null)));
                    assertEquals(Status.Code.OUT_OF_RANGE, e.getStatus().getCode());
                    assertTrue(e.getStatus().getDescription().contains("TURBO_E_CAPACITY"), e.getMessage());
                }
                // No metadata re-read and no retry for a configured limit.
                assertEquals(0, server.metadataCalls());
                assertEquals(List.of(16, 16, 16, 16, 1, 65), server.embedBatches());
            }
            ManagedChannel unused = ManagedChannelBuilder.forTarget("127.0.0.1:1").usePlaintext().build();
            try {
                var stub = GRPCInferenceServiceGrpc.newBlockingStub(unused);
                for (Integer bad : new Integer[] {0, -1}) {
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> TurboEmbedEmbeddingModel.remote(stub, null, EMBED_MODEL, 0, bad));
                    assertThrows(
                            IllegalArgumentException.class, () -> TurboEmbedReranker.remote(stub, RERANK_MODEL, bad));
                }
            } finally {
                unused.shutdownNow();
            }
        }
    }

    @Test
    void aSessionOpenedNarrowerIsCutAtItsOwnMaxBatch(@TempDir Path tempDir) throws Exception {
        // modelInfo() reports the model's max_batch (64), not the 8 this session was opened with.
        try (TurboSession narrow = TurboSession.open(tinyBundle(), TurboSessionOptions.DEFAULT.withShape(8, 0));
                TurboEmbedEmbeddingModel model =
                        TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, 8)) {
            assertEquals(64, narrow.modelInfo().maxBatch());
            assertEquals(8, model.batchLimit(20));
            List<String> inputs = numbered("Narrow input ", 20);
            assertRunsAndAlone(narrow, inputs, 8, model.call(new EmbeddingRequest(inputs, null)).getResults());

            for (Integer bad : new Integer[] {0, -3, 65}) {
                assertThrows(
                        IllegalArgumentException.class,
                        () -> TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, bad),
                        "maxBatch " + bad);
            }
        }
        Path bundle = createRerankBundle(tempDir.resolve("rerank"), 4);
        try (TurboSession narrow = TurboSession.open(bundle, TurboSessionOptions.DEFAULT.withShape(2, 0));
                TurboEmbedReranker reranker =
                        TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 2)) {
            List<String> passages = numbered("Narrow passage ", 5);
            assertRerankRunsAndAlone(narrow, passages, 2, reranker.rerank("What is France?", passages));
            assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 5));
        }
    }

    @Test
    void explicitMaxBatchOverTheSessionShapeIsRefusedAtTheFactory(@TempDir Path tempDir) throws Exception {
        // Embedding: the tiny model takes 64 rows, but this session was opened with withShape(8, 0).
        try (TurboSession narrow = TurboSession.open(tinyBundle(), TurboSessionOptions.DEFAULT.withShape(8, 0))) {
            assertEquals(64, narrow.modelInfo().maxBatch());
            assertEquals(8, narrow.sessionMaxBatch());

            // Explicit 64 is exactly the model's limit but over the session's own 8: the factory
            // refuses it rather than accepting it and failing the first wide call with TURBO_E_CAPACITY.
            IllegalArgumentException wide = assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, 64));
            assertTrue(wide.getMessage().contains("maxBatch 64"), wide.getMessage());
            assertTrue(wide.getMessage().contains("over the session's max_batch 8"), wide.getMessage());
            // One over the shape refuses the same way, naming both numbers.
            IllegalArgumentException oneOver = assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, 9));
            assertTrue(oneOver.getMessage().contains("maxBatch 9"), oneOver.getMessage());
            assertTrue(oneOver.getMessage().contains("over the session's max_batch 8"), oneOver.getMessage());
            // Over the model's 64 still refuses against the model, naming both numbers.
            IllegalArgumentException overModel = assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, 65));
            assertTrue(overModel.getMessage().contains("maxBatch 65"), overModel.getMessage());
            assertTrue(overModel.getMessage().contains("model's max_batch 64"), overModel.getMessage());
            for (Integer bad : new Integer[] {0, -2}) {
                IllegalArgumentException nonPositive = assertThrows(
                        IllegalArgumentException.class,
                        () -> TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, bad),
                        "maxBatch " + bad);
                assertTrue(nonPositive.getMessage().contains("must be positive"), nonPositive.getMessage());
            }

            // Within the session's shape: explicit 8 and 4 cut runs, and null takes the session's 8.
            try (TurboEmbedEmbeddingModel exact =
                            TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, 8);
                    TurboEmbedEmbeddingModel smaller =
                            TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false, 4);
                    TurboEmbedEmbeddingModel bySession =
                            TurboEmbedEmbeddingModel.inProcess(narrow, TurboEmbedOptions.DEFAULT, false)) {
                assertEquals(8, exact.batchLimit(20));
                assertEquals(4, smaller.batchLimit(20));
                assertEquals(8, bySession.batchLimit(20));
                List<String> inputs = numbered("Shaped input ", 20);
                assertRunsAndAlone(narrow, inputs, 8, exact.call(new EmbeddingRequest(inputs, null)).getResults());
                assertRunsAndAlone(narrow, inputs, 4, smaller.call(new EmbeddingRequest(inputs, null)).getResults());
                assertRunsAndAlone(narrow, inputs, 8, bySession.call(new EmbeddingRequest(inputs, null)).getResults());
            }
        }

        // Reranker: a 64-row rerank model opened with withShape(8, 0), the same probe as the embedder.
        Path bundle = createRerankBundle(tempDir.resolve("rerank"), 64);
        try (TurboSession narrow = TurboSession.open(bundle, TurboSessionOptions.DEFAULT.withShape(8, 0))) {
            assertEquals(64, narrow.modelInfo().maxBatch());
            assertEquals(8, narrow.sessionMaxBatch());

            IllegalArgumentException wide = assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 64));
            assertTrue(wide.getMessage().contains("maxBatch 64"), wide.getMessage());
            assertTrue(wide.getMessage().contains("over the session's max_batch 8"), wide.getMessage());
            IllegalArgumentException oneOver = assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 9));
            assertTrue(oneOver.getMessage().contains("maxBatch 9"), oneOver.getMessage());
            assertTrue(oneOver.getMessage().contains("over the session's max_batch 8"), oneOver.getMessage());
            IllegalArgumentException overModel = assertThrows(
                    IllegalArgumentException.class,
                    () -> TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 65));
            assertTrue(overModel.getMessage().contains("maxBatch 65"), overModel.getMessage());
            assertTrue(overModel.getMessage().contains("model's max_batch 64"), overModel.getMessage());
            for (Integer bad : new Integer[] {0, -2}) {
                assertThrows(
                        IllegalArgumentException.class,
                        () -> TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, bad),
                        "maxBatch " + bad);
            }

            try (TurboEmbedReranker exact = TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 8);
                    TurboEmbedReranker smaller = TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false, 4);
                    TurboEmbedReranker bySession = TurboEmbedReranker.inProcess(narrow, TurboRerankOptions.DEFAULT, false)) {
                assertEquals(8, exact.batchLimit(9));
                assertEquals(4, smaller.batchLimit(9));
                assertEquals(8, bySession.batchLimit(9));
                List<String> passages = numbered("Shaped passage ", 9);
                assertRerankRunsAndAlone(narrow, passages, 8, exact.rerank("What is France?", passages));
                assertRerankRunsAndAlone(narrow, passages, 4, smaller.rerank("What is France?", passages));
                assertRerankRunsAndAlone(narrow, passages, 8, bySession.rerank("What is France?", passages));
            }
        }
    }

    @Test
    void serverMetadataPrefersTheSessionLimitAndRefusesBadValues() throws Exception {
        try (TurboSession session = TurboSession.open(tinyBundle())) {
            // The session's limit is what the server enforces; the model's is only a fallback.
            assertBatches(session, Map.of("session_info.max_batch", "2", "model_info.max_batch", "64"), 5, List.of(2, 2, 1));
            assertBatches(session, Map.of("model_info.max_batch", "2"), 5, List.of(2, 2, 1));
            assertBatches(session, Map.of("session_info.max_batch", "2"), 2, List.of(2));
            SessionBackedInference noLimit = new SessionBackedInference(session, null).withMetadataProperties(Map.of());
            try (LoopbackGrpc grpc = LoopbackGrpc.start(noLimit);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                IllegalStateException e = assertThrows(
                        IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("n", 3), null)));
                assertTrue(e.getMessage().contains("max_batch is unknown"), e.getMessage());
                assertEquals(List.of(), noLimit.embedBatches());
            }

            SessionBackedInference unimplemented =
                    new SessionBackedInference(session, null).withMetadataFailure(Status.UNIMPLEMENTED);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(unimplemented);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                assertThrows(
                        IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("u", 3), null)));
                assertThrows(
                        IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("u", 3), null)));
                assertEquals(List.of(), unimplemented.embedBatches());
                assertEquals(2, unimplemented.metadataCalls());
                // Nothing was cached, so the same model works once a limit is stated.
                unimplemented.withMetadataFailure(null);
                assertEquals(3, model.call(new EmbeddingRequest(numbered("u", 3), null)).getResults().size());
                assertEquals(List.of(3), unimplemented.embedBatches());
            }

            SessionBackedInference missing =
                    new SessionBackedInference(session, null).withMetadataFailure(Status.NOT_FOUND);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(missing);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                StatusRuntimeException e = assertThrows(
                        StatusRuntimeException.class, () -> model.call(new EmbeddingRequest(numbered("m", 2), null)));
                assertEquals(Status.Code.NOT_FOUND, e.getStatus().getCode());
            }

            SessionBackedInference bad = new SessionBackedInference(session, null)
                    .withMetadataProperties(Map.of("session_info.max_batch", "0"));
            try (LoopbackGrpc grpc = LoopbackGrpc.start(bad);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                assertThrows(IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("b", 2), null)));
                bad.withMetadataProperties(Map.of("session_info.max_batch", "lots"));
                assertThrows(IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("b", 2), null)));
                assertEquals(List.of(), bad.embedBatches());
            }

            // A single input never needs the limit, so it does not cost a metadata call.
            SessionBackedInference lazy = new SessionBackedInference(session, null);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(lazy);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                model.embed("only one");
                assertEquals(0, lazy.metadataCalls());
                model.call(new EmbeddingRequest(numbered("l", 3), null));
                assertEquals(1, lazy.metadataCalls());
            }
        }
    }

    @Test
    void narrowedRemoteEmbedLimitIsRereadOnceAndTheRunIsRetried() throws Exception {
        try (TurboSession session = TurboSession.open(tinyBundle(), TurboSessionOptions.DEFAULT.withShape(16, 0))) {
            SessionBackedInference server = new SessionBackedInference(session, null)
                    .withMetadataProperties(Map.of("session_info.max_batch", "64", "model_info.max_batch", "64"));
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                model.call(new EmbeddingRequest(numbered("Prime input ", 2), null));
                assertEquals(1, server.metadataCalls());
                assertEquals(List.of(2), server.embedBatches());

                // The server reloads the model under the same name with a smaller limit.
                server.withMetadataProperties(Map.of("session_info.max_batch", "16", "model_info.max_batch", "16"));
                List<String> inputs = numbered("Narrowed input ", 65);
                EmbeddingResponse resp = model.call(new EmbeddingRequest(inputs, null));

                assertEquals(2, server.metadataCalls());
                assertEquals(List.of(2, 64, 16, 16, 16, 16, 1), server.embedBatches());
                assertRunsAndAlone(session, inputs, 16, resp.getResults());
            }
        }
    }

    @Test
    void narrowedRemoteRerankLimitIsRereadOnceAndTheRunIsRetried(@TempDir Path tempDir) throws Exception {
        Path bundle = createRerankBundle(tempDir.resolve("rerank"), 64);
        try (TurboSession session = TurboSession.open(bundle, TurboSessionOptions.DEFAULT.withShape(4, 0))) {
            SessionBackedInference server = new SessionBackedInference(null, session)
                    .withMetadataProperties(Map.of("session_info.max_batch", "8", "model_info.max_batch", "8"));
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedReranker reranker = TurboEmbedReranker.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), RERANK_MODEL)) {
                reranker.rerank("What is France?", numbered("Prime passage ", 2));
                assertEquals(1, server.metadataCalls());
                assertEquals(List.of(2), server.rerankBatches());

                server.withMetadataProperties(Map.of("session_info.max_batch", "4", "model_info.max_batch", "4"));
                List<String> passages = numbered("Narrowed passage ", 9);
                float[] scores = reranker.rerank("What is France?", passages);

                assertEquals(2, server.metadataCalls());
                assertEquals(List.of(2, 8, 4, 4, 1), server.rerankBatches());
                assertRerankRunsAndAlone(session, passages, 4, scores);
            }
        }
    }

    @Test
    void secondCapacityRefusalAfterTheRereadReachesTheCaller() throws Exception {
        try (TurboSession session = TurboSession.open(tinyBundle(), TurboSessionOptions.DEFAULT.withShape(16, 0))) {
            SessionBackedInference server = new SessionBackedInference(session, null)
                    .withMetadataProperties(Map.of("session_info.max_batch", "64", "model_info.max_batch", "64"));
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                model.call(new EmbeddingRequest(numbered("Prime input ", 2), null));
                assertEquals(1, server.metadataCalls());

                // The re-read states 32, but the reloaded session takes only 16.
                server.withMetadataProperties(Map.of("session_info.max_batch", "32", "model_info.max_batch", "32"));
                StatusRuntimeException e = assertThrows(
                        StatusRuntimeException.class,
                        () -> model.call(new EmbeddingRequest(numbered("Narrowed input ", 65), null)));
                assertEquals(Status.Code.OUT_OF_RANGE, e.getStatus().getCode());
                assertTrue(e.getStatus().getDescription().contains("TURBO_E_CAPACITY"), e.getMessage());
                assertEquals(2, server.metadataCalls());
                assertEquals(List.of(2, 64, 32), server.embedBatches());
            }
        }
    }

    @Test
    void outOfRangeWithoutCapacityIsNotRetriedAndDoesNotRereadTheLimit() throws Exception {
        try (TurboSession session = TurboSession.open(tinyBundle())) {
            SessionBackedInference server = new SessionBackedInference(session, null);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedEmbeddingModel model = remote(grpc)) {
                model.call(new EmbeddingRequest(numbered("Prime input ", 2), null));
                assertEquals(1, server.metadataCalls());
                assertEquals(List.of(2), server.embedBatches());

                server.withInferFailure(Status.OUT_OF_RANGE.withDescription("rows out of range"));
                StatusRuntimeException e = assertThrows(
                        StatusRuntimeException.class,
                        () -> model.call(new EmbeddingRequest(numbered("Refused input ", 3), null)));
                assertEquals(Status.Code.OUT_OF_RANGE, e.getStatus().getCode());
                assertEquals(1, server.metadataCalls());
                assertEquals(List.of(2, 3), server.embedBatches());
            }
        }
    }

    @Test
    void remoteRunsMustAgreeOnWidthAndKeepTokensInRange() throws Exception {
        try (TurboSession session = TurboSession.open(tinyBundle())) {
            SessionBackedInference overflowing = new SessionBackedInference(session, null)
                    .withTokensForRows(rows -> Integer.MAX_VALUE);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(overflowing);
                    TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0, 2)) {
                IllegalStateException e = assertThrows(
                        IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("o", 3), null)));
                assertTrue(e.getMessage().contains("input_tokens"), e.getMessage());
            }
            SessionBackedInference silent = new SessionBackedInference(session, null).withTokensForRows(rows -> -1);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(silent);
                    TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0, 2)) {
                EmbeddingResponse resp = model.call(new EmbeddingRequest(numbered("s", 3), null));
                assertEquals(3, resp.getResults().size());
                assertEquals(0, resp.getMetadata().getUsage().getTotalTokens());
            }
        }

        AtomicInteger calls = new AtomicInteger();
        GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase drifting =
                new GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase() {
                    @Override
                    public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> observer) {
                        int run = calls.incrementAndGet();
                        int rows = request.getInputs(0).getContents().getBytesContentsCount();
                        int dim = run == 1 ? 2 : 3;
                        observer.onNext(vectors(rows, dim, 4));
                        observer.onCompleted();
                    }
                };
        try (LoopbackGrpc grpc = LoopbackGrpc.start(drifting);
                TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0, 2)) {
            IllegalStateException e = assertThrows(
                    IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("d", 3), null)));
            assertTrue(e.getMessage().contains("dimension 3 after runs of dimension 2"), e.getMessage());
        }

        calls.set(0);
        GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase negative =
                new GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase() {
                    @Override
                    public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> observer) {
                        calls.incrementAndGet();
                        observer.onNext(vectors(request.getInputs(0).getContents().getBytesContentsCount(), 2, -4));
                        observer.onCompleted();
                    }
                };
        try (LoopbackGrpc grpc = LoopbackGrpc.start(negative);
                TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0, 2)) {
            IllegalStateException e = assertThrows(
                    IllegalStateException.class, () -> model.call(new EmbeddingRequest(numbered("n", 1), null)));
            assertTrue(e.getMessage().contains("input_tokens"), e.getMessage());
        }
    }

    @Test
    void maxBatchPropertiesReachInProcessAndRemoteBeans(@TempDir Path tempDir) throws Exception {
        contextRunner
                .withPropertyValues("spring.ai.turboembed.bundle-path=" + tinyBundle(), "spring.ai.turboembed.max-batch=8")
                .run(context -> {
                    assertNull(context.getStartupFailure());
                    TurboEmbedEmbeddingModel model = context.getBean(TurboEmbedEmbeddingModel.class);
                    assertEquals(8, model.batchLimit(65));
                    List<String> inputs = numbered("Property input ", 65);
                    EmbeddingResponse resp = model.call(new EmbeddingRequest(inputs, null));
                    try (TurboSession direct = TurboSession.open(tinyBundle())) {
                        for (int i = 0; i < inputs.size(); i++) {
                            assertEquals(i, resp.getResults().get(i).getIndex());
                            assertArrayEquals(
                                    direct.embed(List.of(inputs.get(i)))[0],
                                    resp.getResults().get(i).getOutput(),
                                    1e-5f);
                        }
                    }
                });
        assertStartupFails(
                "over the model's 64",
                "spring.ai.turboembed.bundle-path=" + tinyBundle(),
                "spring.ai.turboembed.max-batch=100");
        assertStartupFails(
                "spring.ai.turboembed.max-batch must be positive",
                "spring.ai.turboembed.bundle-path=" + tinyBundle(),
                "spring.ai.turboembed.max-batch=0");

        Path rerankBundle = createRerankBundle(tempDir.resolve("rerank"), 4);
        contextRunner
                .withPropertyValues(
                        "spring.ai.turboembed.rerank-bundle-path=" + rerankBundle,
                        "spring.ai.turboembed.rerank-max-batch=2")
                .run(context -> {
                    assertNull(context.getStartupFailure());
                    TurboEmbedReranker reranker = context.getBean(TurboEmbedReranker.class);
                    assertEquals(2, reranker.batchLimit(5));
                    assertEquals(5, reranker.rerank("What is France?", numbered("p", 5)).length);
                });
        assertStartupFails(
                "spring.ai.turboembed.rerank-max-batch must be positive",
                "spring.ai.turboembed.rerank-bundle-path=" + rerankBundle,
                "spring.ai.turboembed.rerank-max-batch=-2");

        try (TurboSession embed = TurboSession.open(tinyBundle());
                TurboSession rerank = TurboSession.open(rerankBundle)) {
            SessionBackedInference server = new SessionBackedInference(embed, rerank);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server)) {
                contextRunner
                        .withPropertyValues(
                                "spring.ai.turboembed.endpoint=" + grpc.target(),
                                "spring.ai.turboembed.model-name=" + EMBED_MODEL,
                                "spring.ai.turboembed.max-batch=16",
                                "spring.ai.turboembed.rerank-model-name=" + RERANK_MODEL)
                        .run(context -> {
                            assertNull(context.getStartupFailure());
                            List<String> inputs = numbered("Remote property input ", 65);
                            EmbeddingResponse resp = context.getBean(TurboEmbedEmbeddingModel.class)
                                    .call(new EmbeddingRequest(inputs, null));
                            assertEquals(65, resp.getResults().size());
                            assertEquals(List.of(16, 16, 16, 16, 1), server.embedBatches());
                            assertEquals(0, server.metadataCalls());

                            // No rerank-max-batch: the reranker reads the server's limit.
                            float[] scores = context.getBean(TurboEmbedReranker.class)
                                    .rerank("What is France?", numbered("Remote passage ", 9));
                            assertEquals(9, scores.length);
                            assertEquals(List.of(4, 4, 1), server.rerankBatches());
                            assertEquals(1, server.metadataCalls());
                        });
            }
        }
    }

    private static TurboEmbedEmbeddingModel remote(LoopbackGrpc grpc) {
        return TurboEmbedEmbeddingModel.remote(GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0);
    }

    @Test
    void explicitSmallerMaxBatchCutsTheRunsTheSessionReceives() {
        List<String> inputs = numbered("item-", 9);

        RecordingSession embedExact = new RecordingSession(8);
        try (TurboEmbedEmbeddingModel model =
                TurboEmbedEmbeddingModel.inProcess(embedExact, TurboEmbedOptions.DEFAULT, true, 8)) {
            assertEquals(9, model.call(new EmbeddingRequest(inputs, null)).getResults().size());
            assertEquals(List.of(8, 1), embedExact.embedBatches());
        }
        RecordingSession embedSmaller = new RecordingSession(8);
        try (TurboEmbedEmbeddingModel model =
                TurboEmbedEmbeddingModel.inProcess(embedSmaller, TurboEmbedOptions.DEFAULT, true, 4)) {
            assertEquals(9, model.call(new EmbeddingRequest(inputs, null)).getResults().size());
            assertEquals(List.of(4, 4, 1), embedSmaller.embedBatches());
        }
        RecordingSession embedBySession = new RecordingSession(8);
        try (TurboEmbedEmbeddingModel model =
                TurboEmbedEmbeddingModel.inProcess(embedBySession, TurboEmbedOptions.DEFAULT, true)) {
            assertEquals(9, model.call(new EmbeddingRequest(inputs, null)).getResults().size());
            assertEquals(List.of(8, 1), embedBySession.embedBatches());
        }

        RecordingSession rerankExact = new RecordingSession(8);
        try (TurboEmbedReranker reranker =
                TurboEmbedReranker.inProcess(rerankExact, TurboRerankOptions.DEFAULT, true, 8)) {
            assertEquals(9, reranker.rerank("query", inputs).length);
            assertEquals(List.of(8, 1), rerankExact.rerankBatches());
        }
        RecordingSession rerankSmaller = new RecordingSession(8);
        try (TurboEmbedReranker reranker =
                TurboEmbedReranker.inProcess(rerankSmaller, TurboRerankOptions.DEFAULT, true, 4)) {
            assertEquals(9, reranker.rerank("query", inputs).length);
            assertEquals(List.of(4, 4, 1), rerankSmaller.rerankBatches());
        }
        RecordingSession rerankBySession = new RecordingSession(8);
        try (TurboEmbedReranker reranker =
                TurboEmbedReranker.inProcess(rerankBySession, TurboRerankOptions.DEFAULT, true)) {
            assertEquals(9, reranker.rerank("query", inputs).length);
            assertEquals(List.of(8, 1), rerankBySession.rerankBatches());
        }

        // A non-positive session read refuses both factories at construction, whatever is stated.
        for (int bad : new int[] {0, -1}) {
            assertThrows(
                    IllegalStateException.class,
                    () -> TurboEmbedEmbeddingModel.inProcess(
                            new RecordingSession(bad), TurboEmbedOptions.DEFAULT, false, 4),
                    "sessionMaxBatch " + bad);
            assertThrows(
                    IllegalStateException.class,
                    () -> TurboEmbedReranker.inProcess(
                            new RecordingSession(bad), TurboRerankOptions.DEFAULT, false, 4),
                    "sessionMaxBatch " + bad);
        }
    }

    /** A 64-row model session opened at the given shape, recording the runs it receives. */
    private static final class RecordingSession implements TurboSession {
        private final int shape;
        private final java.util.ArrayList<Integer> embedBatches = new java.util.ArrayList<>();
        private final java.util.ArrayList<Integer> rerankBatches = new java.util.ArrayList<>();

        RecordingSession(int shape) {
            this.shape = shape;
        }

        List<Integer> embedBatches() {
            return List.copyOf(embedBatches);
        }

        List<Integer> rerankBatches() {
            return List.copyOf(rerankBatches);
        }

        @Override
        public float[][] embed(List<String> texts, TurboEmbedOptions options) {
            if (texts.size() > shape) {
                throw new IllegalStateException(
                        "TURBO_E_CAPACITY: " + texts.size() + " texts is over the session's max_batch " + shape);
            }
            embedBatches.add(texts.size());
            float[][] rows = new float[texts.size()][];
            for (int i = 0; i < rows.length; i++) {
                rows[i] = new float[] {indexOf(texts.get(i))};
            }
            return rows;
        }

        @Override
        public byte[][] embedCodes(List<String> texts, TurboEmbedOptions options) {
            throw new UnsupportedOperationException();
        }

        @Override
        public float[] rerank(String query, List<String> passages, TurboRerankOptions options) {
            if (passages.size() > shape) {
                throw new IllegalStateException(
                        "TURBO_E_CAPACITY: pair count " + passages.size() + " exceeds max_batch " + shape);
            }
            rerankBatches.add(passages.size());
            float[] scores = new float[passages.size()];
            for (int i = 0; i < scores.length; i++) {
                scores[i] = indexOf(passages.get(i));
            }
            return scores;
        }

        private static int indexOf(String text) {
            // numbered() appends a full stop: "item-3."
            return Integer.parseInt(text.substring("item-".length(), text.length() - 1));
        }

        @Override
        public ai.pipestream.turboembed.TurboModelInfo modelInfo() {
            return new ai.pipestream.turboembed.TurboModelInfo(
                    0,
                    TurboSessionOptions.Task.EMBED,
                    1,
                    TurboEmbedOptions.Pooling.MODEL,
                    TurboEmbedOptions.Normalize.MODEL,
                    64,
                    64,
                    0,
                    "stub",
                    "1",
                    "",
                    "",
                    "",
                    "",
                    "",
                    List.of(),
                    0,
                    0);
        }

        @Override
        public int sessionMaxBatch() {
            return shape;
        }

        @Override
        public boolean isClosed() {
            return false;
        }

        @Override
        public void close() {}
    }

    private static void assertBatches(TurboSession session, Map<String, String> properties, int rows, List<Integer> want)
            throws Exception {
        SessionBackedInference server = new SessionBackedInference(session, null).withMetadataProperties(properties);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                TurboEmbedEmbeddingModel model = remote(grpc)) {
            List<String> inputs = numbered("Metadata input ", rows);
            assertRunsAndAlone(session, inputs, want.get(0), model.call(new EmbeddingRequest(inputs, null)).getResults());
            assertEquals(want, server.embedBatches(), "properties " + properties);
        }
    }

    private void assertStartupFails(String message, String... properties) {
        contextRunner.withPropertyValues(properties).run(context -> {
            Throwable failure = context.getStartupFailure();
            assertNotNull(failure, String.join(", ", properties));
            Throwable root = failure;
            while (root.getCause() != null) {
                root = root.getCause();
            }
            assertTrue(root.getMessage().contains(message), root.getMessage());
        });
    }

    private static ModelInferResponse vectors(int rows, int dim, long tokens) {
        ByteBuffer buf = ByteBuffer.allocate(rows * dim * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < rows * dim; i++) {
            buf.putFloat(1.0f);
        }
        return ModelInferResponse.newBuilder()
                .setModelName(EMBED_MODEL)
                .addOutputs(InferOutputTensor.newBuilder()
                        .setName("vectors")
                        .setDatatype("FP32")
                        .addShape(rows)
                        .addShape(dim))
                .addRawOutputContents(ByteString.copyFrom(buf.array()))
                .putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(tokens).build())
                .build();
    }
}
