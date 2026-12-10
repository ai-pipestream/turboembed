package ai.pipestream.turboembed.langchain4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboEmbedOptions;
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
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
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
                assertEquals(5, scores.tokenUsage().inputTokenCount());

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

    private static TypedLayer chunksLayer(int start, int end) {
        return TypedLayer.newBuilder()
                .setId("turbo:chunks")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .addAnnotations(TypedAnnotation.newBuilder()
                        .addSpans(SpanFragment.newBuilder().setStart(start).setEnd(end).build())
                        .setChunk(ChunkAnnotation.newBuilder().setLevel(0).build())
                        .build())
                .build();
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

    private static final class StubRerankSession implements TurboSession {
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

    private static final class FakeInferenceService extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
        private final int embedRows;

        FakeInferenceService() {
            this(-1);
        }

        FakeInferenceService(int embedRows) {
            this.embedRows = embedRows;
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
            int rows = embedRows >= 0 ? embedRows : Math.toIntExact(request.getInputs(0).getShape(0));
            float[] values = new float[rows * 2];
            for (int r = 0; r < rows; r++) {
                values[r * 2] = r % 2 == 0 ? 1.0f : 0.25f;
                values[r * 2 + 1] = r % 2 == 0 ? -0.5f : 0.75f;
            }
            byte[] bytes = floatsToLittleEndian(values);
            ModelInferResponse resp = ModelInferResponse.newBuilder()
                    .setModelName(request.getModelName())
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName("vectors")
                            .setDatatype("FP32")
                            .addShape(rows)
                            .addShape(2)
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
    }
}
