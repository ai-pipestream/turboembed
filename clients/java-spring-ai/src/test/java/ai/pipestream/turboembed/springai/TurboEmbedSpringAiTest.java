package ai.pipestream.turboembed.springai;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.pipestream.turboembed.TurboSession;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Metadata;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerInterceptors;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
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

    private static Path repoRoot() {
        String configured = System.getProperty("turbo.repo.root");
        if (configured != null && !configured.isBlank()) {
            return Path.of(configured);
        }
        return Path.of("..").toAbsolutePath().normalize();
    }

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
    void remoteAutoConfigurationUsesBearerTokenAndClosesChannel(@TempDir Path tempDir) throws Exception {
        Path tokenFile = tempDir.resolve("bearer.token");
        Files.writeString(tokenFile, "secret-token-123\n", StandardCharsets.UTF_8);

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
                .addService(ServerInterceptors.intercept(new FakeInferenceService(), authCapture))
                .addService(ServerInterceptors.intercept(new FakeAnalysisService(), authCapture))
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
                        List<Document> chunks = chunker.chunk(new Document("Alpha sentence. Beta sentence.", Map.of("k", "v")));
                        assertEquals(2, chunks.size());
                        assertEquals("Alpha sentence.", chunks.get(0).getText());
                        assertEquals("Beta sentence.", chunks.get(1).getText());
                        assertEquals("v", chunks.get(0).getMetadata().get("k"));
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

    private static final class FakeInferenceService extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
        private int embedRows = 2;
        private int embedDim = 2;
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
        public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            if ("tiny-rerank".equals(request.getModelName())) {
                String wireError = rerankWireError(request);
                if (wireError != null) {
                    responseObserver.onError(
                            io.grpc.Status.INVALID_ARGUMENT.withDescription(wireError).asRuntimeException());
                    return;
                }
                byte[] bytes = floatsToLittleEndian(0.125f, 0.875f);
                ModelInferResponse resp = ModelInferResponse.newBuilder()
                        .setModelName("tiny-rerank")
                        .addOutputs(InferOutputTensor.newBuilder()
                                .setName("scores")
                                .setDatatype("FP32")
                                .addShape(2)
                                .build())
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
            float[] floats;
            if (embedRows == 2 && embedDim == 2) {
                floats = new float[] {1.0f, -0.5f, 0.25f, 0.75f};
            } else {
                floats = new float[embedRows * embedDim];
                for (int i = 0; i < floats.length; i++) {
                    floats[i] = i * 0.25f;
                }
            }
            byte[] bytes = floatsToLittleEndian(floats);
            ModelInferResponse resp = ModelInferResponse.newBuilder()
                    .setModelName(request.getModelName())
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName("vectors")
                            .setDatatype("FP32")
                            .addShape(embedRows)
                            .addShape(embedDim)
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
        private List<int[]> chunkSpans = List.of(new int[] {0, 15}, new int[] {16, 30});

        @Override
        public void analyzeDocumentProgressive(
                AnalyzePipelineRequest request, StreamObserver<AnalyzeProgressiveEvent> responseObserver) {
            TypedLayer.Builder chunksBuilder = TypedLayer.newBuilder()
                    .setId("turbo:chunks")
                    .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK);
            for (int[] span : chunkSpans) {
                chunksBuilder.addAnnotations(TypedAnnotation.newBuilder()
                        .addSpans(SpanFragment.newBuilder().setStart(span[0]).setEnd(span[1]).build())
                        .setChunk(ChunkAnnotation.newBuilder().setLevel(0).build())
                        .build());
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
    }
}
