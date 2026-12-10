package ai.pipestream.turboembed.langchain4j;

import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.chunkAnnotation;
import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.chunksLayer;
import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.inputTensor;
import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.repoRoot;
import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.utf16AnalyzeRequest;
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
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.LoopbackGrpc;
import ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.RefusingAnalysisService;
import ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.StubRerankSession;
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
import io.grpc.BindableService;
import io.grpc.ManagedChannel;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.stub.StreamObserver;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.junit.jupiter.api.Test;
import turbo.result.v1.AnalysisServiceGrpc;
import turbo.result.v1.TurboAnalysis.AnalyzePipelineRequest;
import turbo.result.v1.TurboAnalysis.AnalyzeProgressiveEvent;
import turbo.result.v1.TurboAnalysis.DocumentGraphResponse;
import turbo.result.v1.TurboTypedAnnotations.LayerWireStatus;
import turbo.result.v1.TurboTypedAnnotations.OffsetMode;
import turbo.result.v1.TurboTypedAnnotations.TypedAnnotation;
import turbo.result.v1.TurboTypedAnnotations.TypedDocumentResult;
import turbo.result.v1.TurboTypedAnnotations.TypedLayer;

class TurboEmbedLangChain4jTest {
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
        try (TurboEmbedScoringModel scorer =
                TurboEmbedScoringModel.inProcess(stubSession, TurboRerankOptions.DEFAULT, true)) {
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
        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeInferenceService(), new FakeAnalysisService())) {
            var inferStub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
            var analysisStub = AnalysisServiceGrpc.newBlockingStub(grpc.channel());

            try (TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(inferStub, "tiny-embed", 2);
                    TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(inferStub, "tiny-rerank");
                    TurboEmbedDocumentSplitter splitter =
                            TurboEmbedDocumentSplitter.remote(analysisStub, "tiny-embed")) {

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
        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeInferenceService(1));
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2)) {
            assertThrows(
                    IllegalStateException.class,
                    () -> embedder.embedAll(
                            List.of(TextSegment.from("one"), TextSegment.from("two"), TextSegment.from("three"))));
        }
    }

    @Test
    void remoteEmbedRejectsByteCountOverflowAndInvalidShapes() throws Exception {
        FakeInferenceService fake = new FakeInferenceService();
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            List<TextSegment> one = List.of(TextSegment.from("alpha"));

            // 1 * 2^30 * 4 wraps to 0 in 32-bit int arithmetic.
            fake.scriptEmbedResponse(1, 1L << 30, new byte[0]);
            IllegalStateException wrapOne =
                    assertThrows(IllegalStateException.class, () -> embedder.embedAll(one));
            assertTrue(wrapOne.getMessage().contains("raw byte length 0"), wrapOne.getMessage());

            // 16 * 2^26 * 4 also wraps to 0 in 32-bit int arithmetic without overflowing int dim.
            List<TextSegment> sixteen = Collections.nCopies(16, TextSegment.from("alpha"));
            fake.scriptEmbedResponse(16, 1L << 26, new byte[0]);
            IllegalStateException wrapBatch =
                    assertThrows(IllegalStateException.class, () -> embedder.embedAll(sixteen));
            assertTrue(wrapBatch.getMessage().contains("raw byte length 0"), wrapBatch.getMessage());

            // Mismatched and non-Float.BYTES-aligned byte payloads must fail cleanly.
            fake.scriptEmbedResponse(1, 2, new byte[7]);
            assertThrows(IllegalStateException.class, () -> embedder.embedAll(one));
            fake.scriptEmbedResponse(1, 2, new byte[4]);
            assertThrows(IllegalStateException.class, () -> embedder.embedAll(one));

            // Non-positive or > Integer.MAX_VALUE shape extents must throw IllegalStateException, not ArithmeticException.
            for (long badDim : new long[] {0L, -4L, (long) Integer.MAX_VALUE + 1L, Long.MAX_VALUE}) {
                fake.scriptEmbedResponse(1, badDim, new byte[0]);
                assertThrows(IllegalStateException.class, () -> embedder.embedAll(one));
            }
            for (long badBatch : new long[] {0L, -1L, (long) Integer.MAX_VALUE + 1L}) {
                fake.scriptEmbedResponse(badBatch, 2, new byte[8]);
                assertThrows(IllegalStateException.class, () -> embedder.embedAll(one));
            }
        }
    }

    @Test
    void remoteEmbedVerifiesConfiguredDimensionAgainstResponse() throws Exception {
        FakeInferenceService fake = new FakeInferenceService();
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake)) {
            var stub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
            List<TextSegment> two = List.of(TextSegment.from("first"), TextSegment.from("second"));

            try (TurboEmbedEmbeddingModel mismatch = TurboEmbedEmbeddingModel.remote(stub, "tiny-embed", 7)) {
                assertEquals(7, mismatch.dimension());
                assertNull(fake.seenOutputDim);
                IllegalStateException ex =
                        assertThrows(IllegalStateException.class, () -> mismatch.embedAll(two));
                assertEquals(7L, fake.seenOutputDim);
                assertTrue(ex.getMessage().contains("2") && ex.getMessage().contains("7"), ex.getMessage());

                fake.scriptEmbedResponse(2, 7, new byte[2 * 7 * Float.BYTES]);
                Response<List<Embedding>> matching = mismatch.embedAll(two);
                assertEquals(2, matching.content().size());
                assertEquals(7, matching.content().get(0).dimension());
            }

            fake.clearScriptedResponse();
            try (TurboEmbedEmbeddingModel unpinned = TurboEmbedEmbeddingModel.remote(stub, "tiny-embed")) {
                Response<List<Embedding>> resp = unpinned.embedAll(two);
                assertNull(fake.seenOutputDim);
                assertEquals(2, resp.content().get(0).dimension());
                assertEquals(2, unpinned.dimension());
            }
        }
    }

    @Test
    void remoteSplitterUsesOnlyTheChunksLayerAndRejectsBadSpans() throws Exception {
        TypedLayer other = TypedLayer.newBuilder()
                .setId("turbo:other")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .addAnnotations(chunkAnnotation(0, 0, 5))
                .build();
        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeAnalysisService(List.of(chunksLayer(0, 5), other)));
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            List<TextSegment> chunks = splitter.split(Document.from("Alpha beta."));
            assertEquals(1, chunks.size());
            assertEquals("Alpha", chunks.get(0).text());
        }

        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeAnalysisService(List.of(chunksLayer(0, 9999))));
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            assertThrows(IllegalStateException.class, () -> splitter.split(Document.from("Alpha beta.")));
        }
    }

    @Test
    void remoteSplitterValidatesSurrogateBoundariesAndEveryFragment() throws Exception {
        FakeAnalysisService fake = new FakeAnalysisService();
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            // Surrogate pair occupies UTF-16 indices 1..3 (index 2 is the low surrogate).
            Document emojiDoc = Document.from("a\uD83D\uDE00b");
            for (TypedAnnotation splitPair : List.of(
                    chunkAnnotation(0, 0, 2),
                    chunkAnnotation(0, 2, 4),
                    chunkAnnotation(0, 2, 3),
                    chunkAnnotation(0, 0, 2, 2, 4))) {
                fake.setCustomLayers(List.of(chunksLayer(splitPair)));
                IllegalStateException ex =
                        assertThrows(IllegalStateException.class, () -> splitter.split(emojiDoc));
                assertTrue(ex.getMessage().contains("surrogate"), ex.getMessage());
            }

            fake.setCustomLayers(List.of(chunksLayer(chunkAnnotation(0, 1, 3))));
            List<TextSegment> aligned = splitter.split(emojiDoc);
            assertEquals(1, aligned.size());
            assertEquals("\uD83D\uDE00", aligned.get(0).text());
            assertEquals(1, aligned.get(0).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_START));
            assertEquals(3, aligned.get(0).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_END));

            // Multi-fragment spans must validate every fragment's bounds, ordering, and non-emptiness.
            Document plainDoc = Document.from("Alpha sentence.");
            for (TypedAnnotation badMulti : List.of(
                    chunkAnnotation(0),
                    chunkAnnotation(0, 0, 9999, 0, 5),
                    chunkAnnotation(0, 5, 2, 6, 15),
                    chunkAnnotation(0, 0, 6, 4, 15),
                    chunkAnnotation(0, -1, 5, 6, 15),
                    chunkAnnotation(0, 3, 3, 3, 3))) {
                fake.setCustomLayers(List.of(chunksLayer(badMulti)));
                assertThrows(IllegalStateException.class, () -> splitter.split(plainDoc));
            }

            fake.setCustomLayers(List.of(chunksLayer(chunkAnnotation(0, 0, 5, 6, 15))));
            List<TextSegment> validMulti = splitter.split(plainDoc);
            assertEquals(1, validMulti.size());
            assertEquals("Alpha sentence.", validMulti.get(0).text());
        }
    }

    @Test
    void remoteSplitterReturnsLevelZeroCutsAndRejectsAParentOnlyLayer() throws Exception {
        String text = "Alpha sentence. Beta sentence.";
        TypedLayer withParent = chunksLayer(
                chunkAnnotation(1, 0, text.length()),
                chunkAnnotation(0, 0, 15),
                chunkAnnotation(0, 16, text.length()));
        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeAnalysisService(List.of(withParent)));
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            List<TextSegment> chunks = splitter.split(Document.from(text));
            assertEquals(2, chunks.size());
            assertEquals("Alpha sentence.", chunks.get(0).text());
            assertEquals("Beta sentence.", chunks.get(1).text());
            assertEquals(0, chunks.get(0).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
            assertEquals(1, chunks.get(1).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
            assertEquals(16, chunks.get(1).metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_START));
        }

        TypedLayer parentsOnly = chunksLayer(chunkAnnotation(1, 0, text.length()));
        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeAnalysisService(List.of(parentsOnly)));
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            IllegalStateException ex =
                    assertThrows(IllegalStateException.class, () -> splitter.split(Document.from(text)));
            assertTrue(ex.getMessage().contains("level-0"), ex.getMessage());
        }
    }

    @Test
    void loopbackFakesEnforceExactChunkerStepsAndKServeWireTypes() throws Exception {
        assertEquals(FakeAnalysisService.CHUNKER_STEPS, TurboEmbedDocumentSplitter.CHUNKER_STEPS);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeInferenceService(), new FakeAnalysisService())) {
            var analysisStub = AnalysisServiceGrpc.newBlockingStub(grpc.channel());
            var inferStub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());

            List<String> duplicateSteps = new ArrayList<>(FakeAnalysisService.CHUNKER_STEPS);
            duplicateSteps.add("turbo:chunker");
            List<String> extraSteps = new ArrayList<>(FakeAnalysisService.CHUNKER_STEPS);
            extraSteps.add("turbo:unknown");
            List<String> reorderedSteps = List.of(
                    "turbo:chunker",
                    "turbo-structure:blocks",
                    "turbo-sentdetect:rules",
                    "turbo:subwords",
                    "turbo:structure-boundaries");
            for (List<String> badSteps : List.of(duplicateSteps, extraSteps, reorderedSteps)) {
                AnalyzePipelineRequest badPipe = utf16AnalyzeRequest("tiny-embed", badSteps);
                StatusRuntimeException err = assertThrows(
                        StatusRuntimeException.class,
                        () -> analysisStub.analyzeDocumentProgressive(badPipe).next());
                assertEquals(Status.Code.INVALID_ARGUMENT, err.getStatus().getCode());
            }

            List<ModelInferRequest> badInferRequests = List.of(
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-embed")
                            .addInputs(inputTensor("texts", "FP32", 1))
                            .build(),
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-embed")
                            .addInputs(inputTensor("texts", "BYTES", 1, 1))
                            .build(),
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-embed")
                            .addInputs(inputTensor("texts", "BYTES"))
                            .build(),
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-embed")
                            .addInputs(inputTensor("texts", "BYTES", 1))
                            .putParameters("output_dim", InferParameter.newBuilder().setStringParam("2").build())
                            .build(),
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-embed")
                            .addInputs(inputTensor("texts", "BYTES", 1))
                            .putParameters("output_dim", InferParameter.newBuilder().setInt64Param(0).build())
                            .build(),
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-rerank")
                            .addInputs(inputTensor("query", "INT32", 1))
                            .addInputs(inputTensor("passages", "BYTES", 1))
                            .build(),
                    ModelInferRequest.newBuilder()
                            .setModelName("tiny-rerank")
                            .addInputs(inputTensor("query", "BYTES", 1))
                            .addInputs(inputTensor("passages", "BYTES", 1, 1))
                            .build());
            for (ModelInferRequest badInfer : badInferRequests) {
                StatusRuntimeException err =
                        assertThrows(StatusRuntimeException.class, () -> inferStub.modelInfer(badInfer));
                assertEquals(Status.Code.INVALID_ARGUMENT, err.getStatus().getCode());
            }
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
            try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeInferenceService(fixture, expected));
                    TurboEmbedEmbeddingModel local = TurboEmbedEmbeddingModel.inProcess(session);
                    TurboEmbedEmbeddingModel remote = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()),
                            "tiny-embed",
                            expected[0].length)) {
                List<TextSegment> segments =
                        List.of(TextSegment.from(fixture.get(0)), TextSegment.from(fixture.get(1)));
                Response<List<Embedding>> inProcess = local.embedAll(segments);
                Response<List<Embedding>> overGrpc = remote.embedAll(segments);
                assertEquals(inProcess.content().size(), overGrpc.content().size());
                for (int i = 0; i < expected.length; i++) {
                    assertArrayEquals(expected[i], inProcess.content().get(i).vector(), 0.0f);
                    assertArrayEquals(inProcess.content().get(i).vector(), overGrpc.content().get(i).vector(), 0.0f);
                }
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

        try (LoopbackGrpc grpc = LoopbackGrpc.start(new FakeInferenceService());
                TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-rerank")) {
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
        }
    }

    @Test
    void zeroChunkLayerAndAnalysisRefusalDoNotHang() throws Exception {
        TypedLayer emptyChunks = TypedLayer.newBuilder()
                .setId("turbo:chunks")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .build();
        BindableService forbiddenInfer = new FakeInferenceService() {
            @Override
            public void modelInfer(
                    ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
                responseObserver.onError(
                        Status.FAILED_PRECONDITION.withDescription("embed must not run").asRuntimeException());
            }
        };
        try (LoopbackGrpc grpc = LoopbackGrpc.start(forbiddenInfer, new FakeAnalysisService(List.of(emptyChunks)));
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            Document doc = Document.from("Alpha sentence. Beta sentence.");
            assertTimeoutPreemptively(Duration.ofSeconds(3), () -> {
                assertTrue(splitter.split(doc).isEmpty());
                assertTrue(embedder.embedDocument(doc, splitter).isEmpty());
            });
        }

        try (LoopbackGrpc grpc = LoopbackGrpc.start(new RefusingAnalysisService());
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.remote(
                        AnalysisServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            assertTimeoutPreemptively(
                    Duration.ofSeconds(3),
                    () -> assertThrows(
                            StatusRuntimeException.class, () -> splitter.split(Document.from("Hello there."))));
        }
    }

    @Test
    void inProcessScoringRejectsAShortScoreVector() {
        try (TurboEmbedScoringModel scorer = TurboEmbedScoringModel.inProcess(
                new StubRerankSession(new float[] {0.5f}), TurboRerankOptions.DEFAULT, true)) {
            assertThrows(
                    IllegalStateException.class,
                    () -> scorer.scoreAll(List.of(TextSegment.from("alpha"), TextSegment.from("beta")), "query"));
        }
    }

    private static class FakeInferenceService extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
        private final int embedRows;
        private final float[][] fixedRows;
        private final List<String> expectedTexts;
        private long scriptedShapeRows = -1;
        private long scriptedShapeDim = -1;
        private byte[] scriptedRawBytes;
        private Long seenOutputDim;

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

        void scriptEmbedResponse(long shapeRows, long shapeDim, byte[] rawBytes) {
            this.scriptedShapeRows = shapeRows;
            this.scriptedShapeDim = shapeDim;
            this.scriptedRawBytes = rawBytes;
        }

        void clearScriptedResponse() {
            this.scriptedShapeRows = -1;
            this.scriptedShapeDim = -1;
            this.scriptedRawBytes = null;
        }

        /** What the real turbo-kserve refuses, so this fake holds the client to that contract. */
        private static String rerankWireError(ModelInferRequest request) {
            if (!request.getParametersMap().isEmpty()) {
                return "unexpected rerank parameters: " + request.getParametersMap().keySet();
            }
            InferInputTensor query = null;
            InferInputTensor passages = null;
            for (InferInputTensor input : request.getInputsList()) {
                if (!"BYTES".equals(input.getDatatype())) {
                    return "input `" + input.getName() + "` is " + input.getDatatype() + "; it takes BYTES";
                }
                if (input.getShapeCount() != 1) {
                    return "input `" + input.getName() + "` has rank " + input.getShapeCount() + "; it takes rank 1";
                }
                switch (input.getName()) {
                    case "query" -> {
                        if (query != null) {
                            return "input `query` is given more than once";
                        }
                        query = input;
                    }
                    case "passages" -> {
                        if (passages != null) {
                            return "input `passages` is given more than once";
                        }
                        passages = input;
                    }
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
            if (passages.getShape(0) <= 0 || passages.getContents().getBytesContentsCount() != passages.getShape(0)) {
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
            if (!"BYTES".equals(texts.getDatatype())) {
                return "input `texts` is " + texts.getDatatype() + "; it takes BYTES";
            }
            if (texts.getShapeCount() != 1) {
                return "input `texts` has rank " + texts.getShapeCount() + "; it takes rank 1";
            }
            if (texts.getShape(0) < 0 || texts.getContents().getBytesContentsCount() != texts.getShape(0)) {
                return "input `texts` is shaped [" + texts.getShape(0) + "] and has "
                        + texts.getContents().getBytesContentsCount() + " elements";
            }
            for (var entry : request.getParametersMap().entrySet()) {
                if (!"output_dim".equals(entry.getKey())) {
                    return "parameter `" + entry.getKey() + "` is not supported by this embed fake";
                }
                InferParameter param = entry.getValue();
                if (!param.hasInt64Param()
                        || param.getInt64Param() <= 0
                        || param.getInt64Param() > Integer.MAX_VALUE) {
                    return "parameter `output_dim` takes a positive int64_param";
                }
            }
            return null;
        }

        @Override
        public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            if ("tiny-rerank".equals(request.getModelName())) {
                handleRerank(request, responseObserver);
                return;
            }
            handleEmbed(request, responseObserver);
        }

        private static void handleRerank(
                ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            String wireError = rerankWireError(request);
            if (wireError != null) {
                responseObserver.onError(Status.INVALID_ARGUMENT.withDescription(wireError).asRuntimeException());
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
                responseObserver.onError(
                        Status.INVALID_ARGUMENT.withDescription("query cannot be empty").asRuntimeException());
                return;
            }
            int passageCount = passages.getContents().getBytesContentsCount();
            for (ByteString passage : passages.getContents().getBytesContentsList()) {
                if ("refuse".equals(passage.toStringUtf8())) {
                    responseObserver.onError(Status.INVALID_ARGUMENT
                            .withDescription("candidate list refused")
                            .asRuntimeException());
                    return;
                }
            }
            if (passageCount != 2) {
                responseObserver.onError(Status.INVALID_ARGUMENT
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
        }

        private void handleEmbed(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            String embedWireError = embedWireError(request);
            if (embedWireError != null) {
                responseObserver.onError(Status.INVALID_ARGUMENT.withDescription(embedWireError).asRuntimeException());
                return;
            }
            InferParameter outputDimParam = request.getParametersMap().get("output_dim");
            seenOutputDim = outputDimParam != null ? outputDimParam.getInt64Param() : null;
            if (scriptedRawBytes != null) {
                ModelInferResponse scripted = ModelInferResponse.newBuilder()
                        .setModelName(request.getModelName())
                        .addOutputs(InferOutputTensor.newBuilder()
                                .setName("vectors")
                                .setDatatype("FP32")
                                .addShape(scriptedShapeRows)
                                .addShape(scriptedShapeDim)
                                .build())
                        .addRawOutputContents(ByteString.copyFrom(scriptedRawBytes))
                        .putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(7).build())
                        .build();
                responseObserver.onNext(scripted);
                responseObserver.onCompleted();
                return;
            }
            int rows;
            int dim;
            float[] values;
            if (fixedRows != null) {
                if (expectedTexts.size() != request.getInputs(0).getContents().getBytesContentsCount()) {
                    responseObserver.onError(Status.INVALID_ARGUMENT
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
                        responseObserver.onError(Status.INVALID_ARGUMENT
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
            ModelInferResponse resp = ModelInferResponse.newBuilder()
                    .setModelName(request.getModelName())
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName("vectors")
                            .setDatatype("FP32")
                            .addShape(rows)
                            .addShape(dim)
                            .build())
                    .addRawOutputContents(ByteString.copyFrom(floatsToLittleEndian(values)))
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
        static final List<String> CHUNKER_STEPS = List.of(
                "turbo-structure:blocks",
                "turbo-sentdetect:rules",
                "turbo:subwords",
                "turbo:structure-boundaries",
                "turbo:chunker");

        private List<TypedLayer> customLayers;

        FakeAnalysisService() {
            this(null);
        }

        FakeAnalysisService(List<TypedLayer> customLayers) {
            this.customLayers = customLayers;
        }

        void setCustomLayers(List<TypedLayer> customLayers) {
            this.customLayers = customLayers;
        }

        @Override
        public void analyzeDocumentProgressive(
                AnalyzePipelineRequest request, StreamObserver<AnalyzeProgressiveEvent> responseObserver) {
            String pipelineError = pipelineError(request);
            if (pipelineError != null) {
                responseObserver.onError(Status.INVALID_ARGUMENT.withDescription(pipelineError).asRuntimeException());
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
                        .addAnnotations(chunkAnnotation(0, 0, 15))
                        .addAnnotations(chunkAnnotation(0, 16, 30))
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
         * The chunker reads sentences, subwords and boundaries. A call that omits, duplicates,
         * reorders, or appends steps, or that asks for a unit other than UTF-16, is refused before
         * streaming begins.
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
            if (!request.getStepsList().equals(CHUNKER_STEPS)) {
                return "turbo:chunker requires exact steps " + CHUNKER_STEPS + "; got " + request.getStepsList();
            }
            return null;
        }
    }
}
