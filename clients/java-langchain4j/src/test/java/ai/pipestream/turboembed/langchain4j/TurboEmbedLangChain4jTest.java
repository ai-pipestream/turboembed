package ai.pipestream.turboembed.langchain4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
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
import com.google.protobuf.ByteString;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.output.Response;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.StatusRuntimeException;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import turbo.result.v1.AnalysisServiceGrpc;
import turbo.result.v1.TurboAnalysis.AnalyzePipelineRequest;
import turbo.result.v1.TurboAnalysis.AnalyzeProgressiveEvent;
import turbo.result.v1.TurboAnalysis.DocumentGraphResponse;
import turbo.result.v1.TurboTypedAnnotations.ChunkAnnotation;
import turbo.result.v1.TurboTypedAnnotations.LayerWireStatus;
import turbo.result.v1.TurboTypedAnnotations.OffsetMode;
import turbo.result.v1.TurboTypedAnnotations.SpanFragment;
import turbo.result.v1.TurboTypedAnnotations.TypedAnnotation;
import turbo.result.v1.TurboTypedAnnotations.TypedDocumentResult;
import turbo.result.v1.TurboTypedAnnotations.TypedLayer;

class TurboEmbedLangChain4jTest {
    private static Path repoRoot() {
        String configured = System.getProperty("turbo.repo.root");
        if (configured != null && !configured.isBlank()) {
            return Path.of(configured);
        }
        return Path.of("..").toAbsolutePath().normalize();
    }

    @Test
    void inProcessEmbeddingAndDocumentSplittingMatchNativeSession() {
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        try (TurboSession session = TurboSession.open(tinyBundle);
                TurboAnalyzer analyzer = TurboAnalyzer.create();
                TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.inProcess(session);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.inProcess(analyzer, 45, 0, false)) {

            assertEquals(session.modelInfo().dim(), model.dimension());

            List<TextSegment> segments = List.of(TextSegment.from("hello world"), TextSegment.from("second text"));
            float[][] expected = session.embed(List.of("hello world", "second text"));
            Response<List<Embedding>> resp = model.embedAll(segments);
            assertEquals(2, resp.content().size());
            assertArrayEquals(expected[0], resp.content().get(0).vector(), 0.0f);
            assertArrayEquals(expected[1], resp.content().get(1).vector(), 0.0f);
            assertTrue(model.embedAll(List.of()).content().isEmpty());

            Document doc = Document.from(
                    "First sentence here. Second sentence follows. Third sentence ends it.",
                    Metadata.from("source", "unit-test"));
            List<EmbeddedSegment> embedded = model.embedDocument(doc, splitter);
            assertTrue(embedded.size() >= 2, "expected multiple sentence-aligned chunks: " + embedded.size());
            for (int i = 0; i < embedded.size(); i++) {
                EmbeddedSegment item = embedded.get(i);
                assertEquals("unit-test", item.segment().metadata().getString("source"));
                assertEquals(i, item.segment().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
                int start = item.segment().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_START);
                int end = item.segment().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_END);
                assertEquals(doc.text().substring(start, end), item.segment().text());
                assertEquals(model.dimension(), item.embedding().dimension());
            }

            Document unicode = Document.from(
                    "Rocket \uD83D\uDE80 lifts. Second sentence follows.", Metadata.from("source", "unicode"));
            List<EmbeddedSegment> unicodeEmbedded = model.embedDocument(unicode, splitter);
            assertFalse(unicodeEmbedded.isEmpty());
            boolean sawRocket = false;
            for (EmbeddedSegment item : unicodeEmbedded) {
                int start = item.segment().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_START);
                int end = item.segment().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_END);
                assertEquals(unicode.text().substring(start, end), item.segment().text());
                assertFalse(Character.isLowSurrogate(unicode.text().charAt(start)));
                if (end < unicode.text().length()) {
                    assertFalse(Character.isLowSurrogate(unicode.text().charAt(end)));
                }
                sawRocket |= item.segment().text().contains("\uD83D\uDE80");
            }
            assertTrue(sawRocket, "UTF-16 chunk offsets must keep the emoji inside a chunk");
        }
    }

    @Test
    void inProcessScoringModelDelegatesToSessionRerank() {
        StubRerankSession stubSession = new StubRerankSession(new float[] {0.25f, 0.91f});
        try (TurboEmbedScoringModel scorer = TurboEmbedScoringModel.inProcess(stubSession, TurboRerankOptions.DEFAULT, true)) {
            Response<List<Double>> resp = scorer.scoreAll(
                    List.of(TextSegment.from("alpha"), TextSegment.from("beta")), "query text");
            assertEquals(2, resp.content().size());
            assertEquals(0.25, resp.content().get(0), 1e-6);
            assertEquals(0.91, resp.content().get(1), 1e-6);
            assertTrue(scorer.scoreAll(List.of(), "query text").content().isEmpty());
        }
        assertTrue(stubSession.isClosed());
    }

    @Test
    void remoteProvidersWorkOverLoopbackGrpc() throws Exception {
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeInferenceService())
                .addService(new FakeAnalysisService())
                .build()
                .start();
        ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try {
            var inferStub = GRPCInferenceServiceGrpc.newBlockingStub(channel);
            var analysisStub = AnalysisServiceGrpc.newBlockingStub(channel);

            try (TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(inferStub, "tiny-embed", 2);
                    TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(inferStub, "tiny-rerank");
                    TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(analysisStub, "tiny-embed")) {

                Response<List<Embedding>> emb = embedder.embedAll(
                        List.of(TextSegment.from("first"), TextSegment.from("second")));
                assertEquals(2, emb.content().size());
                assertArrayEquals(new float[] {1.0f, -0.5f}, emb.content().get(0).vector(), 0.0f);
                assertArrayEquals(new float[] {0.25f, 0.75f}, emb.content().get(1).vector(), 0.0f);
                assertEquals(7, emb.tokenUsage().inputTokenCount());

                Response<List<Double>> scores = scorer.scoreAll(
                        List.of(TextSegment.from("doc a"), TextSegment.from("doc b")), "my query");
                assertEquals(List.of(0.125, 0.875), scores.content());
                assertNull(scores.tokenUsage());

                Document doc = Document.from("Alpha sentence. Beta sentence.", Metadata.from("doc_id", "d1"));
                List<TextSegment> chunks = splitter.split(doc);
                assertEquals(2, chunks.size());
                assertEquals("Alpha sentence.", chunks.get(0).text());
                assertEquals("Beta sentence.", chunks.get(1).text());
                assertEquals("d1", chunks.get(0).metadata().getString("doc_id"));
                assertEquals(0, chunks.get(0).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_START));
                assertEquals(15, chunks.get(0).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_END));
                assertEquals(1, chunks.get(1).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));

                List<EmbeddedSegment> paired = embedder.embedDocument(doc, splitter);
                assertEquals(2, paired.size());
                assertFalse(paired.get(0).embedding().vectorAsList().isEmpty());
            }
        } finally {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void validatesArguments() {
        assertThrows(NullPointerException.class, () -> TurboEmbedEmbeddingModel.remote(null, "m"));
        assertThrows(NullPointerException.class, () -> TurboEmbedEmbeddingModel.inProcess(null));
        assertThrows(NullPointerException.class, () -> TurboEmbedScoringModel.inProcess(null));
        assertThrows(NullPointerException.class, () -> TurboEmbedDocumentSplitter.inProcess(null, 100, 0, false));
        ManagedChannel channel =
                NettyChannelBuilder.forAddress(new InetSocketAddress("127.0.0.1", 1)).usePlaintext().build();
        try {
            var stub = GRPCInferenceServiceGrpc.newBlockingStub(channel);
            assertThrows(IllegalArgumentException.class, () -> TurboEmbedEmbeddingModel.remote(stub, "m", 0));
            assertThrows(IllegalArgumentException.class, () -> TurboEmbedEmbeddingModel.remote(stub, "m", -3));
        } finally {
            channel.shutdownNow();
        }
    }

    @Test
    void remoteEmbedRejectsRowCountMismatch() throws Exception {
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeInferenceService(1))
                .build()
                .start();
        ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try {
            var embedder = TurboEmbedEmbeddingModel.remote(GRPCInferenceServiceGrpc.newBlockingStub(channel), "tiny-embed", 2);
            assertThrows(
                    IllegalStateException.class,
                    () -> embedder.embedAll(List.of(
                            TextSegment.from("one"), TextSegment.from("two"), TextSegment.from("three"))));
        } finally {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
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

    private static TypedLayer chunksLayer(TypedAnnotation... annotations) {
        return TypedLayer.newBuilder()
                .setId("turbo:chunks")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .addAllAnnotations(List.of(annotations))
                .build();
    }

    private static TypedLayer chunksLayer(int start, int end) {
        return chunksLayer(chunkAnnotation(0, start, end));
    }

    @Test
    void remoteSplitterUsesOnlyTheChunksLayerAndRejectsBadSpans() throws Exception {
        TypedLayer other = TypedLayer.newBuilder()
                .setId("turbo:other")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .addAnnotations(TypedAnnotation.newBuilder()
                        .addSpans(SpanFragment.newBuilder().setStart(0).setEnd(5).build())
                        .setChunk(ChunkAnnotation.newBuilder().setLevel(0).build())
                        .build())
                .build();
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeAnalysisService(List.of(chunksLayer(0, 5), other)))
                .build()
                .start();
        ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try {
            var splitter = TurboEmbedDocumentSplitter.remote(
                    AnalysisServiceGrpc.newBlockingStub(channel), "tiny-embed");
            List<TextSegment> chunks = splitter.split(Document.from("Alpha beta."));
            assertEquals(1, chunks.size());
            assertEquals("Alpha", chunks.get(0).text());
        } finally {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }

        Server badServer = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeAnalysisService(List.of(chunksLayer(0, 9999))))
                .build()
                .start();
        ManagedChannel badChannel = NettyChannelBuilder.forAddress("127.0.0.1", badServer.getPort())
                .usePlaintext()
                .build();
        try {
            var splitter = TurboEmbedDocumentSplitter.remote(
                    AnalysisServiceGrpc.newBlockingStub(badChannel), "tiny-embed");
            assertThrows(IllegalStateException.class, () -> splitter.split(Document.from("Alpha beta.")));
        } finally {
            badChannel.shutdownNow();
            badChannel.awaitTermination(5, TimeUnit.SECONDS);
            badServer.shutdownNow();
            badServer.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void remoteSplitterReturnsLevelZeroCutsAndRejectsAParentOnlyLayer() throws Exception {
        String text = "Alpha sentence. Beta sentence.";
        TypedLayer withParent = chunksLayer(
                chunkAnnotation(1, 0, text.length()),
                chunkAnnotation(0, 0, 15),
                chunkAnnotation(0, 16, text.length()));
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeAnalysisService(List.of(withParent)))
                .build()
                .start();
        ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try {
            var splitter = TurboEmbedDocumentSplitter.remote(
                    AnalysisServiceGrpc.newBlockingStub(channel), "tiny-embed");
            List<TextSegment> chunks = splitter.split(Document.from(text));
            assertEquals(2, chunks.size());
            assertEquals("Alpha sentence.", chunks.get(0).text());
            assertEquals("Beta sentence.", chunks.get(1).text());
            assertEquals(0, chunks.get(0).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
            assertEquals(1, chunks.get(1).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
            assertEquals(16, chunks.get(1).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_START));
        } finally {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }

        Server parentsOnly = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeAnalysisService(List.of(chunksLayer(chunkAnnotation(1, 0, text.length())))))
                .build()
                .start();
        ManagedChannel parentsChannel = NettyChannelBuilder.forAddress("127.0.0.1", parentsOnly.getPort())
                .usePlaintext()
                .build();
        try {
            var splitter = TurboEmbedDocumentSplitter.remote(
                    AnalysisServiceGrpc.newBlockingStub(parentsChannel), "tiny-embed");
            IllegalStateException ex =
                    assertThrows(IllegalStateException.class, () -> splitter.split(Document.from(text)));
            assertTrue(ex.getMessage().contains("level-0"), ex.getMessage());
        } finally {
            parentsChannel.shutdownNow();
            parentsChannel.awaitTermination(5, TimeUnit.SECONDS);
            parentsOnly.shutdownNow();
            parentsOnly.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void emptyTextBlankDocumentAndEmptySplitDoNotHang() {
        try (TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.inProcess(
                new StubRerankSession(new float[0]) {
                    @Override
                    public float[][] embed(List<String> texts, TurboEmbedOptions options) {
                        throw new AssertionError("embed was called for an empty input");
                    }
                },
                TurboEmbedOptions.DEFAULT.withOutputDim(4),
                true)) {
            IllegalArgumentException blank =
                    assertThrows(IllegalArgumentException.class, () -> model.embed(""));
            assertTrue(blank.getMessage().contains("blank"), blank.getMessage());
            assertThrows(IllegalArgumentException.class, () -> model.embed(" \n\t "));
            assertThrows(IllegalArgumentException.class, () -> Document.from(""));
            Document dropped = Document.from("text the splitter drops");
            assertTimeoutPreemptively(
                    Duration.ofSeconds(2),
                    () -> assertTrue(model.embedDocument(dropped, document -> List.of()).isEmpty()));
        }
        Document customBlank = new Document() {
            @Override
            public String text() {
                return " \n ";
            }

            @Override
            public Metadata metadata() {
                return new Metadata();
            }
        };
        try (TurboAnalyzer analyzer = TurboAnalyzer.create();
                TurboEmbedDocumentSplitter splitter =
                        TurboEmbedDocumentSplitter.inProcess(analyzer, 40, 0, false)) {
            IllegalArgumentException ex =
                    assertThrows(IllegalArgumentException.class, () -> splitter.split(customBlank));
            assertTrue(ex.getMessage().contains("blank"), ex.getMessage());
        }
    }

    @Test
    void remoteAndInProcessEmbeddingsAgreeOnOneFixture() throws Exception {
        List<String> fixture = List.of("hello world", "second text");
        try (TurboSession session = TurboSession.open(repoRoot().resolve("testdata/tiny-bert-bundle"))) {
            float[][] expected = session.embed(fixture);
            Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                    .addService(new FakeInferenceService(fixture, expected))
                    .build()
                    .start();
            ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                    .usePlaintext()
                    .build();
            try (TurboEmbedEmbeddingModel local = TurboEmbedEmbeddingModel.inProcess(session);
                    TurboEmbedEmbeddingModel remote = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(channel), "tiny-embed", expected[0].length)) {
                List<TextSegment> segments =
                        List.of(TextSegment.from(fixture.get(0)), TextSegment.from(fixture.get(1)));
                Response<List<Embedding>> inProcess = local.embedAll(segments);
                Response<List<Embedding>> overGrpc = remote.embedAll(segments);
                assertEquals(inProcess.content().size(), overGrpc.content().size());
                for (int i = 0; i < expected.length; i++) {
                    assertArrayEquals(expected[i], inProcess.content().get(i).vector(), 0.0f);
                    assertArrayEquals(inProcess.content().get(i).vector(), overGrpc.content().get(i).vector(), 0.0f);
                }
            } finally {
                channel.shutdownNow();
                channel.awaitTermination(5, TimeUnit.SECONDS);
                server.shutdownNow();
                server.awaitTermination(5, TimeUnit.SECONDS);
            }
        }
    }

    @Test
    void emptyQueryAndRefusedCandidatesSurfaceAsErrors() throws Exception {
        try (TurboSession session = TurboSession.open(repoRoot().resolve("testdata/tiny-bert-bundle"));
                TurboEmbedScoringModel scorer = TurboEmbedScoringModel.inProcess(session)) {
            assertTimeoutPreemptively(
                    Duration.ofSeconds(5),
                    () -> assertThrows(
                            TurboException.class,
                            () -> scorer.scoreAll(List.of(TextSegment.from("passage")), "")));
        }

        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeInferenceService())
                .build()
                .start();
        ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedScoringModel scorer =
                TurboEmbedScoringModel.remote(GRPCInferenceServiceGrpc.newBlockingStub(channel), "tiny-rerank")) {
            assertTimeoutPreemptively(
                    Duration.ofSeconds(3),
                    () -> assertThrows(
                            StatusRuntimeException.class,
                            () -> scorer.scoreAll(List.of(TextSegment.from("passage")), "")));
            assertTimeoutPreemptively(
                    Duration.ofSeconds(3),
                    () -> assertThrows(
                            StatusRuntimeException.class,
                            () -> scorer.scoreAll(List.of(TextSegment.from("refuse")), "which passage")));
        } finally {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void zeroChunkLayerAndAnalysisRefusalDoNotHang() throws Exception {
        TypedLayer emptyChunks = TypedLayer.newBuilder()
                .setId("turbo:chunks")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .build();
        Server server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new FakeInferenceService() {
                    @Override
                    public void modelInfer(
                            ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
                        responseObserver.onError(io.grpc.Status.FAILED_PRECONDITION
                                .withDescription("embed must not run")
                                .asRuntimeException());
                    }
                })
                .addService(new FakeAnalysisService(List.of(emptyChunks)))
                .build()
                .start();
        ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedEmbeddingModel embedder =
                        TurboEmbedEmbeddingModel.remote(
                                GRPCInferenceServiceGrpc.newBlockingStub(channel), "tiny-embed", 2);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(channel), "tiny-embed")) {
            Document doc = Document.from("Alpha sentence. Beta sentence.");
            assertTimeoutPreemptively(Duration.ofSeconds(3), () -> {
                assertTrue(splitter.split(doc).isEmpty());
                assertTrue(embedder.embedDocument(doc, splitter).isEmpty());
            });
        } finally {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
        }

        Server refused = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                .addService(new RefusingAnalysisService())
                .build()
                .start();
        ManagedChannel refusedChannel = NettyChannelBuilder.forAddress("127.0.0.1", refused.getPort())
                .usePlaintext()
                .build();
        try (TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                AnalysisServiceGrpc.newBlockingStub(refusedChannel), "tiny-embed")) {
            assertTimeoutPreemptively(
                    Duration.ofSeconds(3),
                    () -> assertThrows(
                            StatusRuntimeException.class, () -> splitter.split(Document.from("Hello there."))));
        } finally {
            refusedChannel.shutdownNow();
            refusedChannel.awaitTermination(5, TimeUnit.SECONDS);
            refused.shutdownNow();
            refused.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void inProcessScoringRejectsAShortScoreVector() {
        try (TurboEmbedScoringModel scorer =
                TurboEmbedScoringModel.inProcess(new StubRerankSession(new float[] {0.5f}), TurboRerankOptions.DEFAULT, true)) {
            assertThrows(
                    IllegalStateException.class,
                    () -> scorer.scoreAll(List.of(TextSegment.from("alpha"), TextSegment.from("beta")), "query"));
        }
    }

    private static class StubRerankSession implements TurboSession {
        private final float[] scores;
        private boolean closed;

        StubRerankSession(float[] scores) {
            this.scores = scores;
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
            return scores.clone();
        }

        @Override
        public TurboModelInfo modelInfo() {
            throw new UnsupportedOperationException();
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

    private static class FakeInferenceService extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
        private final int embedRows;
        private final float[][] fixedRows;
        private final List<String> expectedTexts;

        FakeInferenceService() {
            this(-1, null, null);
        }

        FakeInferenceService(int embedRows) {
            this(embedRows, null, null);
        }

        /** Answers embed with {@code rows}, and only for {@code texts} in that order. */
        FakeInferenceService(List<String> texts, float[][] rows) {
            this(-1, rows, texts);
        }

        private FakeInferenceService(int embedRows, float[][] fixedRows, List<String> expectedTexts) {
            this.embedRows = embedRows;
            this.fixedRows = fixedRows;
            this.expectedTexts = expectedTexts;
        }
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
                int passageCount = passages.getContents().getBytesContentsCount();
                for (ByteString passage : passages.getContents().getBytesContentsList()) {
                    if ("refuse".equals(passage.toStringUtf8())) {
                        responseObserver.onError(io.grpc.Status.INVALID_ARGUMENT
                                .withDescription("candidate list refused")
                                .asRuntimeException());
                        return;
                    }
                }
                if (passageCount != 2) {
                    responseObserver.onError(io.grpc.Status.INVALID_ARGUMENT
                            .withDescription("this fake scores two passages")
                            .asRuntimeException());
                    return;
                }
                byte[] bytes = floatsToLittleEndian(0.125f, 0.875f);
                ModelInferResponse resp = ModelInferResponse.newBuilder()
                        .setModelName("tiny-rerank")
                        .addOutputs(InferOutputTensor.newBuilder()
                                .setName("scores")
                                .setDatatype("FP32")
                                .addShape(passageCount)
                                .addShape(1)
                                .build())
                        .addRawOutputContents(ByteString.copyFrom(bytes))
                        .putParameters("query_tokens", InferParameter.newBuilder().setInt64Param(5).build())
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
            int rows;
            int dim;
            float[] values;
            if (fixedRows != null) {
                if (expectedTexts.size() != request.getInputs(0).getContents().getBytesContentsCount()) {
                    responseObserver.onError(io.grpc.Status.INVALID_ARGUMENT
                            .withDescription("texts row count does not match the fixture")
                            .asRuntimeException());
                    return;
                }
                for (int i = 0; i < expectedTexts.size(); i++) {
                    String got = request.getInputs(0)
                            .getContents()
                            .getBytesContents(i)
                            .toString(StandardCharsets.UTF_8);
                    if (!expectedTexts.get(i).equals(got)) {
                        responseObserver.onError(io.grpc.Status.INVALID_ARGUMENT
                                .withDescription("texts[" + i + "] is not the fixture")
                                .asRuntimeException());
                        return;
                    }
                }
                rows = fixedRows.length;
                dim = fixedRows[0].length;
                values = new float[rows * dim];
                for (int r = 0; r < rows; r++) {
                    System.arraycopy(fixedRows[r], 0, values, r * dim, dim);
                }
            } else {
                rows = embedRows >= 0 ? embedRows : Math.toIntExact(request.getInputs(0).getShape(0));
                dim = 2;
                values = new float[rows * dim];
                for (int r = 0; r < rows; r++) {
                    values[r * dim] = r % 2 == 0 ? 1.0f : 0.25f;
                    values[r * dim + 1] = r % 2 == 0 ? -0.5f : 0.75f;
                }
            }
            byte[] bytes = floatsToLittleEndian(values);
            ModelInferResponse resp = ModelInferResponse.newBuilder()
                    .setModelName(request.getModelName())
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName("vectors")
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
        private final List<TypedLayer> customLayers;

        FakeAnalysisService() {
            this(null);
        }

        FakeAnalysisService(List<TypedLayer> customLayers) {
            this.customLayers = customLayers;
        }

        @Override
        public void analyzeDocumentProgressive(
                AnalyzePipelineRequest request, StreamObserver<AnalyzeProgressiveEvent> responseObserver) {
            String pipelineError = pipelineError(request);
            if (pipelineError != null) {
                responseObserver.onError(
                        io.grpc.Status.INVALID_ARGUMENT.withDescription(pipelineError).asRuntimeException());
                return;
            }
            TypedDocumentResult typed;
            if (customLayers != null) {
                typed = TypedDocumentResult.newBuilder()
                        .setRawText(request.getText())
                        .addAllLayers(customLayers)
                        .build();
            } else {
                TypedLayer chunks = TypedLayer.newBuilder()
                        .setId("turbo:chunks")
                        .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                        .addAnnotations(TypedAnnotation.newBuilder()
                                .addSpans(SpanFragment.newBuilder().setStart(0).setEnd(15).build())
                                .setChunk(ChunkAnnotation.newBuilder().setLevel(0).build())
                                .build())
                        .addAnnotations(TypedAnnotation.newBuilder()
                                .addSpans(SpanFragment.newBuilder().setStart(16).setEnd(30).build())
                                .setChunk(ChunkAnnotation.newBuilder().setLevel(0).build())
                                .build())
                        .build();
                typed = TypedDocumentResult.newBuilder()
                        .setRawText(request.getText())
                        .addLayers(chunks)
                        .build();
            }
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
         * real server returns before it streams.
         */
        private static String pipelineError(AnalyzePipelineRequest request) {
            if (request.getModel().isBlank()) {
                return "turbo:subwords requires an embed model";
            }
            if (request.getOffsets() != OffsetMode.OFFSET_MODE_UTF16
                    || request.getTypedResult().getOffsets() != OffsetMode.OFFSET_MODE_UTF16) {
                return "chunk spans must be UTF-16";
            }
            for (String step : List.of(
                    "turbo-structure:blocks",
                    "turbo-sentdetect:rules",
                    "turbo:subwords",
                    "turbo:structure-boundaries",
                    "turbo:chunker")) {
                if (!request.getStepsList().contains(step)) {
                    return "turbo:chunker reads " + step + ", which nothing writes";
                }
            }
            return null;
        }
    }

    /** A server that refuses the pipeline the way planning does, before any event. */
    private static final class RefusingAnalysisService extends AnalysisServiceGrpc.AnalysisServiceImplBase {
        @Override
        public void analyzeDocumentProgressive(
                AnalyzePipelineRequest request, StreamObserver<AnalyzeProgressiveEvent> responseObserver) {
            responseObserver.onError(io.grpc.Status.FAILED_PRECONDITION
                    .withDescription("pipeline refused")
                    .asRuntimeException());
        }
    }
}
