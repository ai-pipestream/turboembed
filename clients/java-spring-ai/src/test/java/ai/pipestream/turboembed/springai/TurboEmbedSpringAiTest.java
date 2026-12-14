package ai.pipestream.turboembed.springai;

import static ai.pipestream.turboembed.springai.SpringAiTestSupport.repoRoot;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboException;
import ai.pipestream.turboembed.TurboModelInfo;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.TurboSessionOptions;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Metadata;
import io.grpc.StatusRuntimeException;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerInterceptors;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import java.lang.reflect.Proxy;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import turbo.result.v1.AnalysisServiceGrpc;
import turbo.result.v1.TurboAnalysis.AnalyzePipelineRequest;
import turbo.result.v1.TurboAnalysis.AnalyzeProgressiveEvent;
import turbo.result.v1.TurboAnalysis.DocumentGraphResponse;
import turbo.result.v1.TurboTypedAnnotations.ChunkAnnotation;
import turbo.result.v1.TurboTypedAnnotations.OffsetMode;
import turbo.result.v1.TurboTypedAnnotations.LayerWireStatus;
import turbo.result.v1.TurboTypedAnnotations.SpanFragment;
import turbo.result.v1.TurboTypedAnnotations.TypedAnnotation;
import turbo.result.v1.TurboTypedAnnotations.TypedDocumentResult;
import turbo.result.v1.TurboTypedAnnotations.TypedLayer;

class TurboEmbedSpringAiTest {
    private static final Metadata.Key<String> AUTHORIZATION_KEY =
            Metadata.Key.of("authorization", Metadata.ASCII_STRING_MARSHALLER);

    private final ApplicationContextRunner contextRunner =
            new ApplicationContextRunner().withConfiguration(AutoConfigurations.of(TurboEmbedAutoConfiguration.class));

    @Test
    void inProcessAutoConfigurationBindsEmbedsChunksAndClosesCleanly() {
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        AtomicReference<TurboEmbedEmbeddingModel> capturedModel = new AtomicReference<>();

        contextRunner
                .withPropertyValues(
                        "spring.ai.turboembed.bundle-path=" + tinyBundle,
                        "spring.ai.turboembed.max-chunk-chars=45")
                .run(context -> {
                    assertTrue(context.containsBean("turboEmbedEmbeddingModel"));
                    assertTrue(context.containsBean("turboEmbedDocumentChunker"));
                    assertFalse(context.containsBean("turboEmbedReranker"));

                    TurboEmbedEmbeddingModel model = context.getBean(TurboEmbedEmbeddingModel.class);
                    EmbeddingModel asInterface = context.getBean(EmbeddingModel.class);
                    assertNotNull(asInterface);
                    capturedModel.set(model);
                    assertFalse(model.isClosed());

                    try (TurboSession direct = TurboSession.open(tinyBundle)) {
                        assertEquals(direct.modelInfo().dim(), model.dimensions());
                        float[][] expected = direct.embed(List.of("hello world", "second text"));
                        EmbeddingResponse resp = model.call(new EmbeddingRequest(List.of("hello world", "second text"), null));
                        assertEquals(2, resp.getResults().size());
                        assertArrayEquals(expected[0], resp.getResults().get(0).getOutput(), 0.0f);
                        assertArrayEquals(expected[1], resp.getResults().get(1).getOutput(), 0.0f);
                    }

                    TurboEmbedDocumentChunker chunker = context.getBean(TurboEmbedDocumentChunker.class);
                    Document doc = new Document(
                            "First sentence here. Second sentence follows. Third sentence ends it.",
                            Map.of("source", "spring-test"));
                    List<Document> chunks = chunker.chunk(doc);
                    assertTrue(chunks.size() >= 2, "expected multiple chunks: " + chunks.size());
                    assertEquals("spring-test", chunks.get(0).getMetadata().get("source"));
                    int start = (Integer) chunks.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_START);
                    int end = (Integer) chunks.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_END);
                    assertEquals(doc.getText().substring(start, end), chunks.get(0).getText());
                });

        assertNotNull(capturedModel.get());
        assertTrue(capturedModel.get().isClosed(), "closing the Spring context must close the native session");
    }

    @Test
    void inProcessEmbedsAndScoresSplitByTheSessionShapeOpenedNarrow() {
        int total = 20;
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        List<String> texts = new ArrayList<>(total);
        for (int i = 0; i < total; i++) {
            texts.add("Spring AI narrow session input " + i + " asks for run splitting.");
        }

        // Embeds through inProcess(session, options, ownsSession): no maxBatch argument,
        // so the model must read the session's own shape, 8, not the model's 64.
        try (TurboSession session = TurboSession.open(tinyBundle, TurboSessionOptions.DEFAULT.withShape(8, 0));
                TurboEmbedEmbeddingModel model =
                        TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, false)) {
            assertEquals(8, session.sessionMaxBatch());
            assertEquals(64, session.modelInfo().maxBatch());
            assertThrows(RuntimeException.class, () -> session.embed(texts.subList(0, 9)));

            EmbeddingResponse resp = model.call(new EmbeddingRequest(texts, null));
            assertEquals(total, resp.getResults().size());
            for (int i = 0; i < total; i++) {
                float[] expected = session.embed(List.of(texts.get(i)))[0];
                assertArrayEquals(expected, resp.getResults().get(i).getOutput(), 0.0f);
            }
        }

        // Scores the same way over a session-shaped stub standing in for withShape(8, 0).
        try (ShapeLimitedSession session = new ShapeLimitedSession(8);
                TurboEmbedReranker reranker = TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, true)) {
            assertEquals(8, session.sessionMaxBatch());
            assertEquals(64, session.modelInfo().maxBatch());
            List<String> passages = new ArrayList<>(total);
            for (int i = 0; i < total; i++) {
                passages.add("passage-" + i);
            }
            assertThrows(IllegalStateException.class, () -> session.rerank("query", passages));

            float[] scores = reranker.rerank("query", passages);
            assertEquals(List.of(8, 8, 4), session.observedRerankBatches());
            float[] expected = new float[total];
            for (int i = 0; i < total; i++) {
                expected[i] = session.rerank("query", List.of(passages.get(i)))[0];
            }
            assertArrayEquals(expected, scores, 0.0f);
        }
    }

    @Test
    void inProcessRefusesANonPositiveSessionMaxBatch() {
        // The JNI and Panama bridges refuse a non-positive turbo_session_get_info max_batch with
        // an IllegalStateException naming the native call; a stub standing in for that native
        // answer must fail construction instead of storing a bogus limit the first run trips on.
        try (ShapeLimitedSession session = new ShapeLimitedSession(0)) {
            IllegalStateException embedFailure = assertThrows(
                    IllegalStateException.class,
                    () -> TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, false));
            assertTrue(
                    embedFailure.getMessage().contains("sessionMaxBatch must be positive"),
                    embedFailure.getMessage());
            IllegalStateException rerankFailure = assertThrows(
                    IllegalStateException.class,
                    () -> TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, true));
            assertTrue(
                    rerankFailure.getMessage().contains("sessionMaxBatch must be positive"),
                    rerankFailure.getMessage());
        }
    }

    @Test
    void remoteAutoConfigurationUsesBearerTokenAndClosesChannel(@TempDir Path tempDir) throws Exception {
        Path tokenFile = tempDir.resolve("bearer.token");
        Files.writeString(tokenFile, "secret-token-123\n", StandardCharsets.UTF_8);

        FakeInferenceService inference = new FakeInferenceService();
        FakeAnalysisService analysis = new FakeAnalysisService();
        AtomicReference<String> seenAuth = new AtomicReference<>();
        ServerInterceptor authCapture = new ServerInterceptor() {
            @Override
            public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
                    ServerCall<ReqT, RespT> call, Metadata headers, ServerCallHandler<ReqT, RespT> next) {
                seenAuth.set(headers.get(AUTHORIZATION_KEY));
                return next.startCall(call, headers);
            }
        };

        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(ServerInterceptors.intercept(inference, authCapture))
                .addService(ServerInterceptors.intercept(analysis, authCapture))
                .build()
                .start();

        AtomicReference<TurboEmbedAutoConfiguration.ManagedGrpcChannel> capturedChannel = new AtomicReference<>();
        try {
            contextRunner
                    .withPropertyValues(
                            "spring.ai.turboembed.endpoint=127.0.0.1:" + server.getPort(),
                            "spring.ai.turboembed.model-name=tiny-embed",
                            "spring.ai.turboembed.rerank-model-name=tiny-rerank",
                            "spring.ai.turboembed.bearer-token-file=" + tokenFile)
                    .run(context -> {
                        capturedChannel.set(context.getBean(TurboEmbedAutoConfiguration.ManagedGrpcChannel.class));
                        assertFalse(capturedChannel.get().isShutdown());

                        EmbeddingModel embedder = context.getBean(EmbeddingModel.class);
                        EmbeddingResponse resp =
                                embedder.call(new EmbeddingRequest(List.of("first", "second"), null));
                        assertEquals("Bearer secret-token-123", seenAuth.get());
                        assertEquals(2, resp.getResults().size());
                        assertArrayEquals(new float[] {1.0f, -0.5f}, resp.getResults().get(0).getOutput(), 0.0f);
                        assertArrayEquals(new float[] {0.25f, 0.75f}, resp.getResults().get(1).getOutput(), 0.0f);
                        assertEquals(7, resp.getMetadata().getUsage().getPromptTokens());

                        TurboEmbedReranker reranker = context.getBean(TurboEmbedReranker.class);
                        float[] scores = reranker.rerank("query", List.of("a", "b"));
                        assertArrayEquals(new float[] {0.125f, 0.875f}, scores, 0.0f);

                        TurboEmbedDocumentChunker chunker = context.getBean(TurboEmbedDocumentChunker.class);
                        String text = "Alpha sentence. Beta sentence.";
                        List<Document> chunks = chunker.chunk(new Document(text, Map.of("k", "v")));
                        assertEquals(2, chunks.size());
                        assertEquals("Alpha sentence.", chunks.get(0).getText());
                        assertEquals("Beta sentence.", chunks.get(1).getText());
                        assertEquals("v", chunks.get(0).getMetadata().get("k"));
                        assertEquals(FakeAnalysisService.SERVER_CHUNKER_STEPS, analysis.seenSteps);
                        int start = (Integer) chunks.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_START);
                        int end = (Integer) chunks.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_END);
                        assertEquals(text.substring(start, end), chunks.get(0).getText());
                    });

            assertNotNull(capturedChannel.get());
            assertTrue(capturedChannel.get().isShutdown(), "closing the Spring context must shut down the gRPC channel");
        } finally {
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void inProcessChunkerHardSplitsOversizedRun() {
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        contextRunner
                .withPropertyValues(
                        "spring.ai.turboembed.bundle-path=" + tinyBundle,
                        "spring.ai.turboembed.max-chunk-chars=20")
                .run(context -> {
                    TurboEmbedDocumentChunker chunker = context.getBean(TurboEmbedDocumentChunker.class);

                    String longText = "a".repeat(55);
                    List<Document> chunks = chunker.chunk(new Document(longText, Map.of()));
                    assertEquals(3, chunks.size());
                    StringBuilder joined = new StringBuilder();
                    for (Document chunk : chunks) {
                        assertTrue(chunk.getText().length() <= 20, "chunk over the limit: " + chunk.getText().length());
                        joined.append(chunk.getText());
                    }
                    assertEquals(longText, joined.toString());

                    String emojiText = "a".repeat(19) + "\uD83D\uDE00" + "b".repeat(10);
                    List<Document> emojiChunks = chunker.chunk(new Document(emojiText, Map.of()));
                    assertEquals("a".repeat(19), emojiChunks.get(0).getText());
                    StringBuilder joinedEmoji = new StringBuilder();
                    for (Document chunk : emojiChunks) {
                        assertTrue(chunk.getText().length() <= 20, "chunk over the limit: " + chunk.getText().length());
                        joinedEmoji.append(chunk.getText());
                    }
                    assertEquals(emojiText, joinedEmoji.toString());
                });
    }

    @Test
    void remoteEmbedRejectsBatchAndDimensionMismatch() throws Exception {
        FakeInferenceService fake = new FakeInferenceService();
        fake.embedRows = 1;
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try {
            TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                    GRPCInferenceServiceGrpc.newBlockingStub(channel), channel, "tiny-embed", 2);
            assertThrows(
                    IllegalStateException.class,
                    () -> model.call(new EmbeddingRequest(List.of("a", "b", "c"), null)));

            fake.embedRows = 2;
            EmbeddingResponse ok = model.call(new EmbeddingRequest(List.of("a", "b"), null));
            assertEquals(2, ok.getResults().size());
            assertEquals(2, model.dimensions());

            TurboEmbedEmbeddingModel wrongDim = TurboEmbedEmbeddingModel.remote(
                    GRPCInferenceServiceGrpc.newBlockingStub(channel), null, "tiny-embed", 7);
            assertThrows(
                    IllegalStateException.class,
                    () -> wrongDim.call(new EmbeddingRequest(List.of("a", "b"), null)));
            wrongDim.close();
            model.close();
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void remoteChunkRejectsOutOfRangeAndSurrogateSplitSpans() throws Exception {
        FakeAnalysisService fake = new FakeAnalysisService();
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try {
            TurboEmbedDocumentChunker chunker = TurboEmbedDocumentChunker.remote(
                    AnalysisServiceGrpc.newBlockingStub(channel), "tiny-embed");

            fake.chunkSpans = List.of(new int[] {0, 9999});
            assertThrows(
                    IllegalStateException.class,
                    () -> chunker.chunk(new Document("Alpha sentence. Beta sentence.", Map.of())));

            fake.chunkSpans = List.of(new int[] {2, 3});
            assertThrows(
                    IllegalStateException.class,
                    () -> chunker.chunk(new Document("a\uD83D\uDE00b", Map.of())));

            fake.chunkSpans = List.of(new int[] {0, 15});
            List<Document> ok = chunker.chunk(new Document("Alpha sentence. Beta sentence.", Map.of()));
            assertEquals(1, ok.size());
            assertEquals("Alpha sentence.", ok.get(0).getText());

            String emojiSlice = "hi \uD83D\uDE00.";
            fake.chunkSpans = List.of(new int[] {0, emojiSlice.length()});
            List<Document> emoji = chunker.chunk(new Document(emojiSlice + " tail", Map.of()));
            int emojiStart = (Integer) emoji.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_START);
            int emojiEnd = (Integer) emoji.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_END);
            assertEquals(emojiSlice, (emojiSlice + " tail").substring(emojiStart, emojiEnd));
            assertEquals(emojiSlice, emoji.get(0).getText());
            chunker.close();
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void disabledPropertyRegistersNoBeans() {
        contextRunner
                .withPropertyValues("spring.ai.turboembed.enabled=false")
                .run(context -> {
                    assertFalse(context.containsBean("turboEmbedEmbeddingModel"));
                    assertFalse(context.containsBean("turboEmbedReranker"));
                    assertFalse(context.containsBean("turboEmbedDocumentChunker"));
                });
    }

    @Test
    void emptyTextBatchAndZeroPieceDocumentDoNotHang() throws Exception {
        FakeInferenceService inference = new FakeInferenceService();
        FakeAnalysisService analysis = new FakeAnalysisService();
        analysis.emptyChunks = true;
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(inference)
                .addService(analysis)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(channel), null, "tiny-embed", 2);
                TurboEmbedDocumentChunker chunker = TurboEmbedDocumentChunker.remote(
                        AnalysisServiceGrpc.newBlockingStub(channel), "tiny-embed")) {
            assertTimeoutPreemptively(Duration.ofSeconds(3), () -> {
                EmbeddingResponse emptyBatch = model.call(new EmbeddingRequest(List.of(), null));
                assertTrue(emptyBatch.getResults().isEmpty());
                assertEquals(0, inference.inferCalls);

                inference.embedRows = 1;
                EmbeddingResponse oneEmpty = model.call(new EmbeddingRequest(List.of(""), null));
                assertEquals(1, oneEmpty.getResults().size());
                assertEquals(2, oneEmpty.getResults().get(0).getOutput().length);
                assertEquals(List.of(""), inference.seenTexts);
                float[] fromDocument = model.embed(new Document("", Map.of()));
                assertEquals(2, fromDocument.length);

                inference.embedRows = 2;
                EmbeddingResponse batch = model.call(new EmbeddingRequest(List.of("first", "second"), null));
                assertEquals(2, batch.getResults().size());
                assertArrayEquals(new float[] {1.0f, -0.5f}, batch.getResults().get(0).getOutput(), 0.0f);

                String text = "Alpha sentence. Beta sentence.";
                List<Document> pieces = chunker.chunk(new Document(text, Map.of()));
                assertTrue(pieces.isEmpty());
                int calls = inference.inferCalls;
                EmbeddingResponse embedded = model.call(
                        new EmbeddingRequest(pieces.stream().map(Document::getText).toList(), null));
                assertTrue(embedded.getResults().isEmpty());
                assertEquals(calls, inference.inferCalls);
            });
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void inProcessEmptyDocumentIsNotEmbedded() {
        try (TurboEmbedDocumentChunker chunker =
                        TurboEmbedDocumentChunker.inProcess(analyzerThatMustNotRun(), 40, 0, false);
                TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.inProcess(
                        new StubSession(new float[0]), TurboEmbedOptions.DEFAULT.withOutputDim(4), true)) {
            assertTimeoutPreemptively(Duration.ofSeconds(2), () -> {
                List<Document> pieces = chunker.chunk(new Document("", Map.of("source", "empty")));
                assertTrue(pieces.isEmpty());
                EmbeddingResponse embedded = model.call(
                        new EmbeddingRequest(pieces.stream().map(Document::getText).toList(), null));
                assertTrue(embedded.getResults().isEmpty());
            });
        }
    }

    @Test
    void remoteChunkerKeepsLevelZeroCutsAndRejectsAParentOnlyLayer() throws Exception {
        String text = "Alpha sentence. Beta sentence.";
        FakeAnalysisService fake = new FakeAnalysisService();
        fake.scriptedAnnotations = List.of(
                chunkAnnotation(1, 0, text.length()),
                chunkAnnotation(0, 0, 15),
                chunkAnnotation(0, 16, text.length()));
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedDocumentChunker chunker =
                TurboEmbedDocumentChunker.remote(AnalysisServiceGrpc.newBlockingStub(channel), "tiny-embed")) {
            List<Document> chunks = chunker.chunk(new Document(text, Map.of()));
            assertEquals(2, chunks.size());
            assertEquals("Alpha sentence.", chunks.get(0).getText());
            assertEquals("Beta sentence.", chunks.get(1).getText());
            assertEquals(0, chunks.get(0).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_INDEX));
            assertEquals(1, chunks.get(1).getMetadata().get(TurboEmbedDocumentChunker.META_CHUNK_INDEX));
            assertEquals(text.substring(0, 15), chunks.get(0).getText());
            assertEquals(text.substring(16, text.length()), chunks.get(1).getText());
            assertEquals(FakeAnalysisService.SERVER_CHUNKER_STEPS, fake.seenSteps);
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }

        fake.scriptedAnnotations = List.of(chunkAnnotation(1, 0, text.length()));
        Server parentsOnly = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel parentsChannel = ManagedChannelBuilder.forAddress("127.0.0.1", parentsOnly.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedDocumentChunker chunker = TurboEmbedDocumentChunker.remote(
                AnalysisServiceGrpc.newBlockingStub(parentsChannel), "tiny-embed")) {
            IllegalStateException ex = assertThrows(
                    IllegalStateException.class, () -> chunker.chunk(new Document(text, Map.of())));
            assertTrue(ex.getMessage().contains("level-0"), ex.getMessage());
        } finally {
            parentsChannel.shutdownNow();
            parentsOnly.shutdownNow();
            parentsOnly.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void remoteRerankRequiresScoresShapeAndRefusesInsideABound() throws Exception {
        FakeInferenceService fake = new FakeInferenceService();
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedReranker reranker =
                TurboEmbedReranker.remote(GRPCInferenceServiceGrpc.newBlockingStub(channel), "tiny-rerank")) {
            assertTimeoutPreemptively(Duration.ofSeconds(3), () -> {
                fake.rerankShape = new long[] {2};
                IllegalStateException flat = assertThrows(
                        IllegalStateException.class, () -> reranker.rerank("query", List.of("a", "b")));
                assertTrue(flat.getMessage().contains("scores"), flat.getMessage());

                fake.rerankShape = null;
                fake.rerankOutputName = "logits";
                IllegalStateException named = assertThrows(
                        IllegalStateException.class, () -> reranker.rerank("query", List.of("a", "b")));
                assertTrue(named.getMessage().contains("logits"), named.getMessage());

                fake.rerankOutputName = "scores";
                assertArrayEquals(new float[] {0.125f, 0.875f}, reranker.rerank("query", List.of("a", "b")), 0.0f);

                assertThrows(StatusRuntimeException.class, () -> reranker.rerank("", List.of("passage")));
                assertThrows(
                        StatusRuntimeException.class, () -> reranker.rerank("which passage", List.of("refuse")));
            });
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void remoteEmbedRejectsAMisnamedTensor() throws Exception {
        FakeInferenceService fake = new FakeInferenceService();
        fake.embedOutputName = "embedding";
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(channel), null, "tiny-embed", 2)) {
            IllegalStateException ex = assertThrows(
                    IllegalStateException.class, () -> model.call(new EmbeddingRequest(List.of("a", "b"), null)));
            assertTrue(ex.getMessage().contains("embedding"), ex.getMessage());
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void inProcessRerankRejectsAShortScoreVector() {
        try (TurboEmbedReranker reranker = TurboEmbedReranker.inProcess(
                new StubSession(new float[] {0.5f}), TurboRerankOptions.DEFAULT, true)) {
            IllegalStateException ex = assertThrows(
                    IllegalStateException.class, () -> reranker.rerank("query", List.of("alpha", "beta")));
            assertTrue(ex.getMessage().contains("2"), ex.getMessage());
        }
    }

    @Test
    void remoteAndInProcessEmbeddingsAgreeOnOneFixture() throws Exception {
        List<String> fixture = List.of("hello world", "second text");
        try (TurboSession session = TurboSession.open(repoRoot().resolve("testdata/tiny-bert-bundle"))) {
            float[][] expected = session.embed(fixture);
            FakeInferenceService fake = new FakeInferenceService();
            fake.scriptedRows = expected.length;
            fake.scriptedDim = expected[0].length;
            fake.scriptedEmbed = new float[expected.length * expected[0].length];
            for (int row = 0; row < expected.length; row++) {
                System.arraycopy(expected[row], 0, fake.scriptedEmbed, row * expected[0].length, expected[0].length);
            }
            Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                    .addService(fake)
                    .build()
                    .start();
            ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                    .usePlaintext()
                    .build();
            try (TurboEmbedEmbeddingModel local =
                            TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, false);
                    TurboEmbedEmbeddingModel remote = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(channel), null, "tiny-embed", expected[0].length);
                    TurboEmbedReranker reranker =
                            TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, false)) {
                EmbeddingResponse inProcess = local.call(new EmbeddingRequest(fixture, null));
                EmbeddingResponse overGrpc = remote.call(new EmbeddingRequest(fixture, null));
                assertEquals(fixture, fake.seenTexts);
                assertEquals(inProcess.getResults().size(), overGrpc.getResults().size());
                for (int i = 0; i < expected.length; i++) {
                    assertArrayEquals(expected[i], inProcess.getResults().get(i).getOutput(), 0.0f);
                    assertArrayEquals(
                            inProcess.getResults().get(i).getOutput(),
                            overGrpc.getResults().get(i).getOutput(),
                            0.0f);
                }
                float[] empty = assertTimeoutPreemptively(Duration.ofSeconds(5), () -> local.embed(""));
                assertEquals(local.dimensions(), empty.length);
                assertTimeoutPreemptively(
                        Duration.ofSeconds(5),
                        () -> assertThrows(TurboException.class, () -> reranker.rerank("", List.of("passage"))));
            } finally {
                channel.shutdownNow();
                channel.awaitTermination(5, TimeUnit.SECONDS);
                server.shutdownNow();
                server.awaitTermination(5, TimeUnit.SECONDS);
            }
        }
    }

    @Test
    void aModelGivenBothInProcessAndRemoteIsRefused() {
        contextRunner
                .withPropertyValues(
                        "spring.ai.turboembed.bundle-path=" + repoRoot().resolve("testdata/tiny-bert-bundle"),
                        "spring.ai.turboembed.endpoint=127.0.0.1:1",
                        "spring.ai.turboembed.model-name=tiny-embed")
                .run(context -> {
                    Throwable failure = context.getStartupFailure();
                    assertNotNull(failure, "an embedding model named twice must not start");
                    Throwable root = failure;
                    while (root.getCause() != null) {
                        root = root.getCause();
                    }
                    assertTrue(root.getMessage().contains("name one model twice"), root.getMessage());
                });
    }

    @Test
    void aBundlePathWithAnApostropheStarts(@TempDir Path tempDir) throws Exception {
        Path quoted = Files.createSymbolicLink(
                tempDir.resolve("o'brien-bundle"), repoRoot().resolve("testdata/tiny-bert-bundle"));
        contextRunner
                .withPropertyValues("spring.ai.turboembed.bundle-path=" + quoted)
                .run(context -> {
                    assertNull(context.getStartupFailure());
                    assertEquals(2, context.getBean(TurboEmbedEmbeddingModel.class).embed(List.of("a", "b")).size());
                });
    }

    @Test
    void remoteEmbedRefusesADimensionThatWrapsTheByteCount() throws Exception {
        FakeInferenceService fake = new FakeInferenceService();
        fake.scriptedRows = 1;
        fake.scriptedDim = 1 << 30;
        fake.scriptedEmbed = new float[0];
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(fake)
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(channel), null, "tiny-embed", 0)) {
            // 1 * 2^30 * 4 bytes is 2^32, which wraps to 0 in int arithmetic.
            IllegalStateException e = assertThrows(
                    IllegalStateException.class, () -> model.call(new EmbeddingRequest(List.of("a"), null)));
            assertTrue(e.getMessage().contains("raw byte length 0"), e.getMessage());
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    private static TypedAnnotation chunkAnnotation(int level, int start, int end) {
        return TypedAnnotation.newBuilder()
                .addSpans(SpanFragment.newBuilder().setStart(start).setEnd(end).build())
                .setChunk(ChunkAnnotation.newBuilder().setLevel(level).build())
                .build();
    }

    private static TurboAnalyzer analyzerThatMustNotRun() {
        return (TurboAnalyzer) Proxy.newProxyInstance(
                TurboAnalyzer.class.getClassLoader(),
                new Class<?>[] {TurboAnalyzer.class},
                (proxy, method, args) -> {
                    if ("close".equals(method.getName()) || "retain".equals(method.getName())) {
                        return "retain".equals(method.getName()) ? proxy : null;
                    }
                    if ("isClosed".equals(method.getName())) {
                        return false;
                    }
                    throw new AssertionError("analyzer was called: " + method.getName());
                });
    }

    /** A session stub shaped like {@code withShape(8, 0)} on a 64-row model: modelInfo 64, session shape 8. */
    private static final class ShapeLimitedSession implements TurboSession {
        private final int maxBatch;
        private final List<Integer> observedRerankBatches = new ArrayList<>();

        ShapeLimitedSession(int maxBatch) {
            this.maxBatch = maxBatch;
        }

        List<Integer> observedRerankBatches() {
            return List.copyOf(observedRerankBatches);
        }

        @Override
        public float[][] embed(List<String> texts, TurboEmbedOptions options) {
            throw new UnsupportedOperationException();
        }

        @Override
        public byte[][] embedCodes(List<String> texts, TurboEmbedOptions options) {
            throw new UnsupportedOperationException();
        }

        @Override
        public float[] rerank(String query, List<String> passages, TurboRerankOptions options) {
            if (passages.size() > maxBatch) {
                throw new IllegalStateException(
                        "TURBO_E_CAPACITY: pair count " + passages.size() + " exceeds max_batch " + maxBatch);
            }
            observedRerankBatches.add(passages.size());
            float[] scores = new float[passages.size()];
            for (int i = 0; i < passages.size(); i++) {
                scores[i] = Float.parseFloat(passages.get(i).substring("passage-".length()));
            }
            return scores;
        }

        @Override
        public TurboModelInfo modelInfo() {
            return new TurboModelInfo(
                    0,
                    TurboSessionOptions.Task.RERANK,
                    1,
                    TurboEmbedOptions.Pooling.MODEL,
                    TurboEmbedOptions.Normalize.MODEL,
                    64,
                    64,
                    0,
                    "stub-rerank",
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
            return maxBatch;
        }

        @Override
        public boolean isClosed() {
            return false;
        }

        @Override
        public void close() {}
    }

    private static final class StubSession implements TurboSession {
        private static final int MAX_BATCH = 8;
        private final float[] scores;
        private boolean closed;

        StubSession(float[] scores) {
            this.scores = scores;
        }

        @Override
        public float[][] embed(List<String> texts, TurboEmbedOptions options) {
            throw new AssertionError("embed was called");
        }

        @Override
        public byte[][] embedCodes(List<String> texts, TurboEmbedOptions options) {
            throw new UnsupportedOperationException();
        }

        @Override
        public float[] rerank(String query, List<String> passages, TurboRerankOptions options) {
            return scores.clone();
        }

        @Override
        public TurboModelInfo modelInfo() {
            return new TurboModelInfo(
                    0,
                    TurboSessionOptions.Task.EMBED,
                    4,
                    TurboEmbedOptions.Pooling.MODEL,
                    TurboEmbedOptions.Normalize.MODEL,
                    64,
                    MAX_BATCH,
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
            return MAX_BATCH;
        }

        @Override
        public boolean isClosed() {
            return closed;
        }

        @Override
        public void close() {
            closed = true;
        }
    }

    private static final class FakeInferenceService extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
        private int embedRows = 2;
        private int embedDim = 2;
        private String embedOutputName = "vectors";
        private String rerankOutputName = "scores";
        private long[] rerankShape;
        private int scriptedRows;
        private int scriptedDim;
        private float[] scriptedEmbed;
        private int inferCalls;
        private List<String> seenTexts = List.of();
        /** What the real turbo-kserve refuses, so this fake holds the client to that contract. */
        private static String rerankWireError(ModelInferRequest request) {
            InferInputTensor query = null;
            InferInputTensor passages = null;
            for (InferInputTensor input : request.getInputsList()) {
                switch (input.getName()) {
                    case "query" -> query = input;
                    case "passages" -> passages = input;
                    default -> {
                        return "input `" + input.getName() + "`: rerank inputs are `query` + `passages`";
                    }
                }
            }
            if (query == null || passages == null) {
                return "rerank request requires `query` + `passages`";
            }
            if (query.getShape(0) != 1 || query.getContents().getBytesContentsCount() != 1) {
                return "input `query` must have 1 row";
            }
            if (passages.getContents().getBytesContentsCount() != passages.getShape(0)) {
                return "input `passages` is shaped [" + passages.getShape(0) + "] and has "
                        + passages.getContents().getBytesContentsCount() + " elements";
            }
            return null;
        }

        /** What the real turbo-kserve's embed task refuses, so this fake holds the client to that contract. */
        private static String embedWireError(ModelInferRequest request) {
            if (request.getInputsCount() != 1 || !"texts".equals(request.getInputs(0).getName())) {
                return "embed requests give one `texts` input";
            }
            InferInputTensor texts = request.getInputs(0);
            if (texts.getContents().getBytesContentsCount() != texts.getShape(0)) {
                return "input `texts` is shaped [" + texts.getShape(0) + "] and has "
                        + texts.getContents().getBytesContentsCount() + " elements";
            }
            return null;
        }

        @Override
        public void modelMetadata(ModelMetadataRequest request, StreamObserver<ModelMetadataResponse> observer) {
            observer.onNext(ModelMetadataResponse.newBuilder()
                    .setName(request.getName())
                    .putProperties("session_info.max_batch", "64")
                    .putProperties("model_info.max_batch", "64")
                    .build());
            observer.onCompleted();
        }

        @Override
        public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            inferCalls++;
            if ("tiny-rerank".equals(request.getModelName())) {
                String wireError = rerankWireError(request);
                if (wireError != null) {
                    responseObserver.onError(
                            io.grpc.Status.INVALID_ARGUMENT.withDescription(wireError).asRuntimeException());
                    return;
                }
                InferInputTensor query = null;
                InferInputTensor passages = null;
                for (InferInputTensor input : request.getInputsList()) {
                    if ("query".equals(input.getName())) {
                        query = input;
                    } else if ("passages".equals(input.getName())) {
                        passages = input;
                    }
                }
                if (query.getContents().getBytesContents(0).isEmpty()) {
                    responseObserver.onError(io.grpc.Status.INVALID_ARGUMENT
                            .withDescription("query cannot be empty")
                            .asRuntimeException());
                    return;
                }
                for (ByteString passage : passages.getContents().getBytesContentsList()) {
                    if ("refuse".equals(passage.toStringUtf8())) {
                        responseObserver.onError(io.grpc.Status.INVALID_ARGUMENT
                                .withDescription("candidate list refused")
                                .asRuntimeException());
                        return;
                    }
                }
                byte[] bytes = floatsToLittleEndian(0.125f, 0.875f);
                InferOutputTensor.Builder output = InferOutputTensor.newBuilder()
                        .setName(rerankOutputName)
                        .setDatatype("FP32");
                if (rerankShape != null) {
                    for (long dim : rerankShape) {
                        output.addShape(dim);
                    }
                } else {
                    output.addShape(2).addShape(1);
                }
                ModelInferResponse resp = ModelInferResponse.newBuilder()
                        .setModelName("tiny-rerank")
                        .addOutputs(output)
                        .addRawOutputContents(ByteString.copyFrom(bytes))
                        .putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(5).build())
                        .build();
                responseObserver.onNext(resp);
                responseObserver.onCompleted();
                return;
            }
            String embedWireError = embedWireError(request);
            if (embedWireError != null) {
                responseObserver.onError(
                        io.grpc.Status.INVALID_ARGUMENT.withDescription(embedWireError).asRuntimeException());
                return;
            }
            seenTexts = new ArrayList<>();
            for (ByteString raw : request.getInputs(0).getContents().getBytesContentsList()) {
                seenTexts.add(raw.toString(StandardCharsets.UTF_8));
            }
            int rows;
            int dim;
            float[] floats;
            if (scriptedEmbed != null) {
                rows = scriptedRows;
                dim = scriptedDim;
                floats = scriptedEmbed;
            } else if (embedRows == 2 && embedDim == 2) {
                rows = 2;
                dim = 2;
                floats = new float[] {1.0f, -0.5f, 0.25f, 0.75f};
            } else {
                rows = embedRows;
                dim = embedDim;
                floats = new float[rows * dim];
                for (int i = 0; i < floats.length; i++) {
                    floats[i] = i * 0.25f;
                }
            }
            byte[] bytes = floatsToLittleEndian(floats);
            ModelInferResponse resp = ModelInferResponse.newBuilder()
                    .setModelName(request.getModelName())
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName(embedOutputName)
                            .setDatatype("FP32")
                            .addShape(rows)
                            .addShape(dim)
                            .build())
                    .addRawOutputContents(ByteString.copyFrom(bytes))
                    .putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(7).build())
                    .build();
            responseObserver.onNext(resp);
            responseObserver.onCompleted();
        }

        private static byte[] floatsToLittleEndian(float... values) {
            ByteBuffer buf = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : values) {
                buf.putFloat(v);
            }
            return buf.array();
        }
    }

    private static final class FakeAnalysisService extends AnalysisServiceGrpc.AnalysisServiceImplBase {
        /** Steps a real server accepts for the chunker. A loopback that accepts any list hides a bad client. */
        static final List<String> SERVER_CHUNKER_STEPS = List.of(
                "turbo-structure:blocks",
                "turbo-sentdetect:rules",
                "turbo:subwords",
                "turbo:structure-boundaries",
                "turbo:chunker");

        private List<int[]> chunkSpans = List.of(new int[] {0, 15}, new int[] {16, 30});
        private boolean emptyChunks;
        private List<TypedAnnotation> scriptedAnnotations;
        private List<String> seenSteps = List.of();

        @Override
        public void analyzeDocumentProgressive(
                AnalyzePipelineRequest request, StreamObserver<AnalyzeProgressiveEvent> responseObserver) {
            seenSteps = List.copyOf(request.getStepsList());
            String pipelineError = pipelineError(request);
            if (pipelineError != null) {
                responseObserver.onError(
                        io.grpc.Status.INVALID_ARGUMENT.withDescription(pipelineError).asRuntimeException());
                return;
            }
            TypedLayer.Builder chunksBuilder = TypedLayer.newBuilder()
                    .setId("turbo:chunks")
                    .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK);
            if (scriptedAnnotations != null) {
                chunksBuilder.addAllAnnotations(scriptedAnnotations);
            } else if (!emptyChunks) {
                for (int[] span : chunkSpans) {
                    chunksBuilder.addAnnotations(TypedAnnotation.newBuilder()
                            .addSpans(SpanFragment.newBuilder().setStart(span[0]).setEnd(span[1]).build())
                            .setChunk(ChunkAnnotation.newBuilder().setLevel(0).build())
                            .build());
                }
            }
            TypedLayer chunks = chunksBuilder.build();
            TypedDocumentResult typed = TypedDocumentResult.newBuilder()
                    .setRawText(request.getText())
                    .addLayers(chunks)
                    .build();
            AnalyzeProgressiveEvent complete = AnalyzeProgressiveEvent.newBuilder()
                    .setSequence(1)
                    .setComplete(DocumentGraphResponse.newBuilder().setTyped(typed).build())
                    .build();
            responseObserver.onNext(complete);
            responseObserver.onCompleted();
        }

        /**
         * The chunker reads sentences, subwords and boundaries. A call that names only
         * {@code turbo:chunker}, or that asks for a unit other than UTF-16, is the refusal a
         * real server returns before it streams. {@code turbo:subwords} is what makes the model
         * name legal.
         */
        private static String pipelineError(AnalyzePipelineRequest request) {
            if (request.getModel().isBlank()) {
                return "turbo:subwords requires an embed model";
            }
            if (request.getOffsets() != OffsetMode.OFFSET_MODE_UTF16
                    || !request.hasTypedResult()
                    || request.getTypedResult().getOffsets() != OffsetMode.OFFSET_MODE_UTF16) {
                return "chunk spans must be UTF-16";
            }
            if (!request.getStepsList().equals(SERVER_CHUNKER_STEPS)) {
                return "turbo:chunker reads sentences, subwords, and boundaries; steps were " + request.getStepsList();
            }
            return null;
        }
    }
}
