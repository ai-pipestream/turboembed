package ai.pipestream.turboembed.langchain4j;

import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.createTempRerankBundle;
import static ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.repoRoot;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.TurboSessionOptions;
import ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.FakeInferenceService;
import ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.LoopbackGrpc;
import ai.pipestream.turboembed.langchain4j.LangChain4jTestSupport.StubRerankSession;
import com.google.protobuf.ByteString;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;
import dev.langchain4j.store.embedding.IngestionResult;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import io.grpc.stub.StreamObserver;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class TurboEmbedBatchingTest {
    @Test
    void inProcessEmbedAllAndEmbedDocumentHandleMoreThanMaxBatchSegments() {
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        try (TurboSession session = TurboSession.open(tinyBundle);
                TurboAnalyzer analyzer = TurboAnalyzer.create();
                TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.inProcess(session);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.inProcess(analyzer, 28, 0, false)) {

            int maxBatch = session.modelInfo().maxBatch();
            assertEquals(64, maxBatch);

            int total = maxBatch + 1;
            List<TextSegment> segments = new ArrayList<>(total);
            List<String> texts = new ArrayList<>(total);
            for (int i = 0; i < total; i++) {
                String text = "Segment number " + i + " for batch boundary verification.";
                texts.add(text);
                segments.add(TextSegment.from(text));
            }

            Response<List<Embedding>> resp = model.embedAll(segments);
            assertEquals(total, resp.content().size());
            assertNull(resp.tokenUsage());

            float[][] expectedFirst = session.embed(texts.subList(0, maxBatch));
            float[][] expectedTail = session.embed(texts.subList(maxBatch, total));
            for (int i = 0; i < maxBatch; i++) {
                assertArrayEquals(expectedFirst[i], resp.content().get(i).vector(), 0.0f, "index " + i);
            }
            assertArrayEquals(expectedTail[0], resp.content().get(maxBatch).vector(), 0.0f);

            StringBuilder longDoc = new StringBuilder();
            for (int i = 0; i < total + 5; i++) {
                if (i > 0) {
                    longDoc.append(' ');
                }
                longDoc.append("Sentence ").append(i).append(" stays distinct.");
            }
            List<EmbeddedSegment> docEmbedded = model.embedDocument(Document.from(longDoc.toString()), splitter);
            assertTrue(docEmbedded.size() > maxBatch, "expected > " + maxBatch + " chunks, got " + docEmbedded.size());
            for (int i = 0; i < docEmbedded.size(); i++) {
                assertEquals(i, docEmbedded.get(i).segment().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
                assertEquals(model.dimension(), docEmbedded.get(i).embedding().dimension());
            }
        }
    }

    @Test
    void inProcessEmbedAndScoreSplitByTheSessionShapeOpenedNarrow(@TempDir Path tempDir) throws Exception {
        int shapedMaxBatch = 8;
        int total = 20;
        List<String> texts = new ArrayList<>(total);
        List<TextSegment> segments = new ArrayList<>(total);
        for (int i = 0; i < total; i++) {
            String text = "Narrow session sentence " + i + " asks for run splitting.";
            texts.add(text);
            segments.add(TextSegment.from(text));
        }

        // Embeds over the embedding bundle opened at withShape(8, 0).
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        try (TurboSession session = TurboSession.open(
                        tinyBundle, TurboSessionOptions.DEFAULT.withShape(shapedMaxBatch, 0));
                TurboEmbedEmbeddingModel embedder =
                        TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, false)) {
            assertEquals(shapedMaxBatch, session.sessionMaxBatch());
            assertEquals(64, session.modelInfo().maxBatch());
            assertThrows(RuntimeException.class, () -> session.embed(texts.subList(0, shapedMaxBatch + 1)));

            Response<List<Embedding>> resp = embedder.embedAll(segments);
            assertEquals(total, resp.content().size());
            assertNull(resp.tokenUsage());
            for (int i = 0; i < total; i++) {
                float[] expected = session.embed(List.of(texts.get(i)))[0];
                assertArrayEquals(expected, resp.content().get(i).vector(), 0.0f, "index " + i);
            }
        }

        // Scores over a rerank session opened just as narrow: runs of 8, 8, 4.
        Path rerankBundle = createTempRerankBundle(tempDir.resolve("rerank-bundle"), 64);
        try (TurboSession session =
                        TurboSession.open(rerankBundle, TurboSessionOptions.DEFAULT.withShape(shapedMaxBatch, 0));
                TurboEmbedScoringModel scorer = TurboEmbedScoringModel.inProcess(session)) {
            assertEquals(shapedMaxBatch, session.sessionMaxBatch());
            assertEquals(64, session.modelInfo().maxBatch());
            String query = "What is France?";
            List<String> passages = new ArrayList<>(total);
            List<TextSegment> passageSegments = new ArrayList<>(total);
            for (int i = 0; i < total; i++) {
                String passage = "Candidate passage number " + i + " about Paris in France.";
                passages.add(passage);
                passageSegments.add(TextSegment.from(passage));
            }
            assertThrows(RuntimeException.class, () -> session.rerank(query, passages));

            Response<List<Double>> resp = scorer.scoreAll(passageSegments, query);
            assertEquals(total, resp.content().size());
            assertNull(resp.tokenUsage());
            for (int i = 0; i < total; i++) {
                float[] expected = session.rerank(query, List.of(passages.get(i)));
                assertEquals(expected[0], resp.content().get(i), 1e-6, "index " + i);
            }
        }
    }

    @Test
    void remoteEmbedAllSplitsByMetadataLimitSumsTokensAndPreservesOrder() throws Exception {
        FakeInferenceService fake = new FakeInferenceService()
                .withMaxBatch(64)
                .withEmbedEncoder(text -> {
                    int index = Integer.parseInt(text.substring("seg-".length()));
                    return new float[] {index, -index - 0.5f};
                })
                .withBatchTokensCalculator(rows -> rows * 3L + 1L);

        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake)) {
            var stub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
            try (TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(stub, "tiny-embed", 2)) {
                int total = 65;
                List<TextSegment> segments = new ArrayList<>(total);
                for (int i = 0; i < total; i++) {
                    segments.add(TextSegment.from("seg-" + i));
                }

                Response<List<Embedding>> resp = embedder.embedAll(segments);
                assertEquals(List.of(64, 1), fake.embedBatchSizes());
                assertEquals(1, fake.metadataCalls());
                assertEquals(total, resp.content().size());
                for (int i = 0; i < total; i++) {
                    assertArrayEquals(new float[] {i, -i - 0.5f}, resp.content().get(i).vector(), 0.0f, "index " + i);
                }
                // Batch 1: 64*3 + 1 = 193; Batch 2: 1*3 + 1 = 4; total = 197.
                assertNotNull(resp.tokenUsage());
                assertEquals(197, resp.tokenUsage().inputTokenCount());

                // Second multi-item call reuses the cached ModelMetadata max_batch.
                Response<List<Embedding>> second = embedder.embedAll(segments);
                assertEquals(total, second.content().size());
                assertEquals(1, fake.metadataCalls());
            }

            // Calling single-item embed first must not prevent discovering ModelMetadata on a later batch.
            FakeInferenceService singleThenBatchFake = new FakeInferenceService().withMaxBatch(3);
            try (LoopbackGrpc inner = LoopbackGrpc.start(singleThenBatchFake);
                    TurboEmbedEmbeddingModel staged = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(inner.channel()), "tiny-embed", 2)) {
                assertEquals(1, staged.embed("single").content() != null ? 1 : 0);
                assertEquals(0, singleThenBatchFake.metadataCalls());
                List<TextSegment> seven = new ArrayList<>(7);
                for (int i = 0; i < 7; i++) {
                    seven.add(TextSegment.from("s-" + i));
                }
                assertEquals(7, staged.embedAll(seven).content().size());
                assertEquals(1, singleThenBatchFake.metadataCalls());
                assertEquals(List.of(1, 3, 3, 1), singleThenBatchFake.embedBatchSizes());
            }

            // Explicit maxBatch exceeding the fake's limit must trigger server-side capacity refusal.
            try (TurboEmbedEmbeddingModel tooWide = TurboEmbedEmbeddingModel.remote(stub, "tiny-embed", 2, 100)) {
                List<TextSegment> sixtyFive = new ArrayList<>(65);
                for (int i = 0; i < 65; i++) {
                    sixtyFive.add(TextSegment.from("seg-" + i));
                }
                StatusRuntimeException err =
                        assertThrows(StatusRuntimeException.class, () -> tooWide.embedAll(sixtyFive));
                assertEquals(Status.Code.OUT_OF_RANGE, err.getStatus().getCode());
                // A configured limit is the caller's: no metadata re-read and no retry.
                assertEquals(1, fake.metadataCalls());
                assertEquals(List.of(64, 1, 64, 1, 65), fake.embedBatchSizes());
            }
        }
    }

    @Test
    void remoteEmbedWithExplicitMaxBatchDoesNotCallMetadataAndHandlesAbsentTokens() throws Exception {
        FakeInferenceService fake = new FakeInferenceService()
                .withMaxBatch(4)
                .withUnimplementedMetadata(true)
                .withOmitInputTokens(true)
                .withEmbedEncoder(text -> {
                    int index = Integer.parseInt(text.substring("item-".length()));
                    return new float[] {index + 0.25f, index * 2.0f};
                });

        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake)) {
            var stub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
            try (TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(stub, "tiny-embed", 2, 3)) {
                List<TextSegment> segments = new ArrayList<>(7);
                for (int i = 0; i < 7; i++) {
                    segments.add(TextSegment.from("item-" + i));
                }

                Response<List<Embedding>> resp = embedder.embedAll(segments);
                assertEquals(0, fake.metadataCalls());
                assertEquals(List.of(3, 3, 1), fake.embedBatchSizes());
                assertEquals(7, resp.content().size());
                assertNull(resp.tokenUsage());
                for (int i = 0; i < 7; i++) {
                    assertArrayEquals(
                            new float[] {i + 0.25f, i * 2.0f}, resp.content().get(i).vector(), 0.0f, "index " + i);
                }
            }
        }
    }

    @Test
    void inProcessScoringSplitsAcrossRealNativeAndStubSessions(@TempDir Path tempDir) throws Exception {
        int nativeMaxBatch = 4;
        Path rerankBundle = createTempRerankBundle(tempDir.resolve("rerank-bundle"), nativeMaxBatch);
        int total = nativeMaxBatch + 1;
        List<TextSegment> segments = new ArrayList<>(total);
        List<String> passages = new ArrayList<>(total);
        for (int i = 0; i < total; i++) {
            String passage = "Candidate passage number " + i + " about Paris in France.";
            passages.add(passage);
            segments.add(TextSegment.from(passage));
        }

        try (TurboSession session = TurboSession.open(rerankBundle);
                TurboEmbedScoringModel scorer = TurboEmbedScoringModel.inProcess(session)) {
            assertEquals(nativeMaxBatch, session.modelInfo().maxBatch());
            // Native session refuses more than maxBatch in one direct rerank call.
            assertThrows(RuntimeException.class, () -> session.rerank("What is France?", passages));

            Response<List<Double>> resp = scorer.scoreAll(segments, "What is France?");
            assertEquals(total, resp.content().size());
            assertNull(resp.tokenUsage());

            float[] expectedFirst = session.rerank("What is France?", passages.subList(0, nativeMaxBatch));
            float[] expectedTail = session.rerank("What is France?", passages.subList(nativeMaxBatch, total));
            for (int i = 0; i < nativeMaxBatch; i++) {
                assertEquals(expectedFirst[i], resp.content().get(i), 1e-6, "index " + i);
            }
            assertEquals(expectedTail[0], resp.content().get(nativeMaxBatch), 1e-6);
        }

        StubRerankSession stubSession = new StubRerankSession(null, 4);
        try (TurboEmbedScoringModel scorer =
                TurboEmbedScoringModel.inProcess(stubSession, TurboRerankOptions.DEFAULT, true)) {
            List<TextSegment> nine = new ArrayList<>(9);
            for (int i = 0; i < 9; i++) {
                nine.add(TextSegment.from("passage-" + i));
            }
            Response<List<Double>> resp = scorer.scoreAll(nine, "query");
            assertEquals(List.of(4, 4, 1), stubSession.observedRerankBatches());
            assertEquals(9, resp.content().size());
            for (int i = 0; i < 9; i++) {
                assertEquals((double) i, resp.content().get(i), 1e-6);
            }
        }
    }

    @Test
    void inProcessFactoriesRefuseANonPositiveSessionMaxBatchAtConstruction() {
        // The JNI and Panama bridges refuse a non-positive turbo_session_get_info max_batch with
        // an IllegalStateException naming the native call; a stub standing in for that native
        // answer must fail construction the same way, not the first wide call, so a bogus limit
        // is never stored for a run to split on.
        for (int bad : new int[] {0, -1}) {
            IllegalStateException scoring = assertThrows(
                    IllegalStateException.class,
                    () -> TurboEmbedScoringModel.inProcess(
                            new StubRerankSession(null, bad), TurboRerankOptions.DEFAULT, true),
                    "sessionMaxBatch " + bad);
            assertTrue(scoring.getMessage().contains("sessionMaxBatch must be positive"), scoring.getMessage());
            assertTrue(scoring.getMessage().contains(String.valueOf(bad)), scoring.getMessage());
            IllegalStateException embedding = assertThrows(
                    IllegalStateException.class,
                    () -> TurboEmbedEmbeddingModel.inProcess(
                            new StubRerankSession(null, bad), TurboEmbedOptions.DEFAULT, true),
                    "sessionMaxBatch " + bad);
            assertTrue(embedding.getMessage().contains("sessionMaxBatch must be positive"), embedding.getMessage());
            assertTrue(embedding.getMessage().contains(String.valueOf(bad)), embedding.getMessage());
        }
    }

    @Test
    void remoteScoringSplitsPastMaxBatchAndEnforcesServerLimit() throws Exception {
        FakeInferenceService fake = new FakeInferenceService()
                .withMaxBatch(64)
                .withRerankScoreEncoder(text -> Integer.parseInt(text.substring("p-".length())) * 0.5);

        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake)) {
            var stub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
            int total = 65;
            List<TextSegment> passages = new ArrayList<>(total);
            for (int i = 0; i < total; i++) {
                passages.add(TextSegment.from("p-" + i));
            }

            try (TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(stub, "tiny-rerank")) {
                Response<List<Double>> resp = scorer.scoreAll(passages, "find match");
                assertEquals(List.of(64, 1), fake.rerankBatchSizes());
                assertEquals(1, fake.metadataCalls());
                assertNull(resp.tokenUsage());
                assertEquals(total, resp.content().size());
                for (int i = 0; i < total; i++) {
                    assertEquals(i * 0.5, resp.content().get(i), 1e-6, "index " + i);
                }
            }

            try (TurboEmbedScoringModel explicit = TurboEmbedScoringModel.remote(stub, "tiny-rerank", 16)) {
                Response<List<Double>> resp = explicit.scoreAll(passages, "find match");
                assertEquals(List.of(64, 1, 16, 16, 16, 16, 1), fake.rerankBatchSizes());
                assertEquals(1, fake.metadataCalls());
                assertEquals(total, resp.content().size());
                for (int i = 0; i < total; i++) {
                    assertEquals(i * 0.5, resp.content().get(i), 1e-6, "index " + i);
                }
            }

            try (TurboEmbedScoringModel tooWide = TurboEmbedScoringModel.remote(stub, "tiny-rerank", 100)) {
                StatusRuntimeException err =
                        assertThrows(StatusRuntimeException.class, () -> tooWide.scoreAll(passages, "find match"));
                assertEquals(Status.Code.OUT_OF_RANGE, err.getStatus().getCode());
                // A configured limit is the caller's: no metadata re-read and no retry.
                assertEquals(1, fake.metadataCalls());
                assertEquals(List.of(64, 1, 16, 16, 16, 16, 1, 65), fake.rerankBatchSizes());
            }
        }
    }

    @Test
    void remoteEmbedRereadsNarrowedServerLimitOnceAndRetriesTheRun() throws Exception {
        FakeInferenceService fake = new FakeInferenceService()
                .withMaxBatch(64)
                .withEmbedEncoder(text -> {
                    int index = Integer.parseInt(text.substring("seg-".length()));
                    return new float[] {index, -index - 0.5f};
                });
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2)) {
            assertEquals(2, embedder.embedAll(segments("seg-", 2)).content().size());
            assertEquals(1, fake.metadataCalls());
            assertEquals(List.of(2), fake.embedBatchSizes());

            // The server reloads the model under the same name with a smaller limit.
            fake.withMaxBatch(16);
            Response<List<Embedding>> resp = embedder.embedAll(segments("seg-", 65));

            assertEquals(2, fake.metadataCalls());
            assertEquals(List.of(2, 64, 16, 16, 16, 16, 1), fake.embedBatchSizes());
            assertEquals(65, resp.content().size());
            for (int i = 0; i < 65; i++) {
                assertArrayEquals(new float[] {i, -i - 0.5f}, resp.content().get(i).vector(), 0.0f, "index " + i);
            }
        }
    }

    @Test
    void remoteScoringRereadsNarrowedServerLimitOnceAndRetriesTheRun() throws Exception {
        FakeInferenceService fake = new FakeInferenceService()
                .withMaxBatch(64)
                .withRerankScoreEncoder(text -> Integer.parseInt(text.substring("p-".length())) * 0.5);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-rerank")) {
            assertEquals(2, scorer.scoreAll(segments("p-", 2), "find match").content().size());
            assertEquals(1, fake.metadataCalls());
            assertEquals(List.of(2), fake.rerankBatchSizes());

            fake.withMaxBatch(16);
            Response<List<Double>> resp = scorer.scoreAll(segments("p-", 65), "find match");

            assertEquals(2, fake.metadataCalls());
            assertEquals(List.of(2, 64, 16, 16, 16, 16, 1), fake.rerankBatchSizes());
            assertEquals(65, resp.content().size());
            for (int i = 0; i < 65; i++) {
                assertEquals(i * 0.5, resp.content().get(i), 1e-6, "index " + i);
            }
        }
    }

    @Test
    void secondCapacityRefusalAfterTheRereadReachesTheCaller() throws Exception {
        FakeInferenceService fake = new FakeInferenceService().withMaxBatch(64);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2)) {
            assertEquals(2, embedder.embedAll(segments("seg-", 2)).content().size());
            assertEquals(1, fake.metadataCalls());

            // The re-read states 32, but the reloaded model takes only 16.
            fake.withMaxBatch(16)
                    .withCustomMetadataProperties(
                            Map.of("session_info.max_batch", "32", "model_info.max_batch", "32"));
            StatusRuntimeException err =
                    assertThrows(StatusRuntimeException.class, () -> embedder.embedAll(segments("seg-", 65)));
            assertEquals(Status.Code.OUT_OF_RANGE, err.getStatus().getCode());
            assertTrue(err.getStatus().getDescription().contains("TURBO_E_CAPACITY"), err.getMessage());
            assertEquals(2, fake.metadataCalls());
            assertEquals(List.of(2, 64, 32), fake.embedBatchSizes());
        }
    }

    @Test
    void remoteCallsRefuseLocallyWhenTheServerStatesNoLimit() throws Exception {
        FakeInferenceService unimplemented = new FakeInferenceService().withMaxBatch(2).withUnimplementedMetadata(true);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(unimplemented)) {
            var stub = GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel());
            try (TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(stub, "tiny-embed", 2);
                    TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(stub, "tiny-rerank")) {
                IllegalStateException e =
                        assertThrows(IllegalStateException.class, () -> embedder.embedAll(segments("seg-", 3)));
                assertTrue(e.getMessage().contains("max_batch is unknown"), e.getMessage());
                assertThrows(IllegalStateException.class, () -> scorer.scoreAll(segments("p-", 3), "find match"));
                assertEquals(List.of(), unimplemented.embedBatchSizes());
                assertEquals(List.of(), unimplemented.rerankBatchSizes());
                assertEquals(2, unimplemented.metadataCalls());

                // Nothing was cached, so the same models work once a limit is stated.
                unimplemented.withUnimplementedMetadata(false);
                assertEquals(3, embedder.embedAll(segments("seg-", 3)).content().size());
                assertEquals(3, scorer.scoreAll(segments("p-", 3), "find match").content().size());
                assertEquals(List.of(2, 1), unimplemented.embedBatchSizes());
                assertEquals(List.of(2, 1), unimplemented.rerankBatchSizes());
                assertEquals(4, unimplemented.metadataCalls());
            }
        }

        FakeInferenceService noProperty =
                new FakeInferenceService().withMaxBatch(2).withCustomMetadataProperties(Map.of());
        try (LoopbackGrpc grpc = LoopbackGrpc.start(noProperty);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2)) {
            IllegalStateException e =
                    assertThrows(IllegalStateException.class, () -> embedder.embedAll(segments("seg-", 3)));
            assertTrue(e.getMessage().contains("max_batch is unknown"), e.getMessage());
            assertEquals(List.of(), noProperty.embedBatchSizes());
            assertEquals(1, noProperty.metadataCalls());

            noProperty.withCustomMetadataProperties(null);
            assertEquals(3, embedder.embedAll(segments("seg-", 3)).content().size());
            assertEquals(List.of(2, 1), noProperty.embedBatchSizes());
            assertEquals(2, noProperty.metadataCalls());
        }
    }

    @Test
    void remoteNonCapacityRefusalIsNotRetriedAndDoesNotRereadTheLimit() throws Exception {
        FakeInferenceService fake = new FakeInferenceService().withMaxBatch(64);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboEmbedScoringModel scorer = TurboEmbedScoringModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-rerank")) {
            assertEquals(2, scorer.scoreAll(segments("p-", 2), "find match").content().size());
            assertEquals(1, fake.metadataCalls());

            List<TextSegment> refused = List.of(TextSegment.from("p-0"), TextSegment.from("refuse"), TextSegment.from("p-2"));
            StatusRuntimeException err =
                    assertThrows(StatusRuntimeException.class, () -> scorer.scoreAll(refused, "find match"));
            assertEquals(Status.Code.INVALID_ARGUMENT, err.getStatus().getCode());
            assertEquals(1, fake.metadataCalls());
            assertEquals(List.of(2, 3), fake.rerankBatchSizes());
        }
    }

    private static List<TextSegment> segments(String prefix, int count) {
        List<TextSegment> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            out.add(TextSegment.from(prefix + i));
        }
        return out;
    }

    @Test
    void embeddingStoreIngestorIngestsMoreThanMaxBatchSegmentsIntoInMemoryStore() throws Exception {
        Path tinyBundle = repoRoot().resolve("testdata/tiny-bert-bundle");
        try (TurboSession session = TurboSession.open(tinyBundle);
                TurboAnalyzer analyzer = TurboAnalyzer.create();
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.inProcess(session);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.inProcess(analyzer, 32, 0, false)) {

            int segmentCount = 70;
            StringBuilder text = new StringBuilder();
            for (int i = 0; i < segmentCount; i++) {
                if (i > 0) {
                    text.append(' ');
                }
                text.append("Unique catalog item ").append(i).append(" description.");
            }
            Document doc = Document.from(text.toString(), Metadata.from("source", "ingestor-test"));
            InMemoryEmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();

            EmbeddingStoreIngestor ingestor = EmbeddingStoreIngestor.builder()
                    .documentSplitter(splitter)
                    .embeddingModel(embedder)
                    .embeddingStore(store)
                    .build();
            IngestionResult result = ingestor.ingest(doc);
            assertNotNull(result);
            assertTrue(store.size() > session.modelInfo().maxBatch(), "store size " + store.size());
            assertEquals(segmentCount, store.size());

            Embedding queryVector = embedder.embed("Unique catalog item 68 description.").content();
            EmbeddingSearchResult<TextSegment> found = store.search(EmbeddingSearchRequest.builder()
                    .queryEmbedding(queryVector)
                    .maxResults(1)
                    .build());
            assertEquals(1, found.matches().size());
            EmbeddingMatch<TextSegment> top = found.matches().get(0);
            assertEquals("Unique catalog item 68 description.", top.embedded().text());
            assertEquals("ingestor-test", top.embedded().metadata().getString("source"));
            assertEquals(68, top.embedded().metadata().getInteger(TurboEmbedDocumentSplitter.META_CHUNK_INDEX));
        }

        // Also verify remote ingestor sums token usage across batches over loopback gRPC.
        FakeInferenceService fake = new FakeInferenceService()
                .withMaxBatch(16)
                .withBatchTokensCalculator(rows -> rows * 2L);
        try (LoopbackGrpc grpc = LoopbackGrpc.start(fake);
                TurboAnalyzer analyzer = TurboAnalyzer.create();
                TurboEmbedEmbeddingModel remoteEmbedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2);
                TurboEmbedDocumentSplitter splitter = TurboEmbedDocumentSplitter.inProcess(analyzer, 24, 0, false)) {

            StringBuilder text = new StringBuilder();
            for (int i = 0; i < 65; i++) {
                if (i > 0) {
                    text.append(' ');
                }
                text.append("Remote chunk ").append(i).append(" payload.");
            }
            InMemoryEmbeddingStore<TextSegment> remoteStore = new InMemoryEmbeddingStore<>();
            IngestionResult result = EmbeddingStoreIngestor.builder()
                    .documentSplitter(splitter)
                    .embeddingModel(remoteEmbedder)
                    .embeddingStore(remoteStore)
                    .build()
                    .ingest(Document.from(text.toString()));

            assertEquals(65, remoteStore.size());
            assertEquals(List.of(16, 16, 16, 16, 1), fake.embedBatchSizes());
            assertNotNull(result.tokenUsage());
            assertEquals(130, result.tokenUsage().inputTokenCount());
        }
    }

    @Test
    void rejectsInvalidBatchLimitsAndCrossBatchMismatches() throws Exception {
        // A non-positive session read refuses at construction, so no local model holds it.
        assertThrows(
                IllegalStateException.class,
                () -> TurboEmbedEmbeddingModel.inProcess(new StubRerankSession(new float[0], 0) {
                    @Override
                    public float[][] embed(List<String> texts, ai.pipestream.turboembed.TurboEmbedOptions opts) {
                        return new float[][] {{1.0f, 2.0f}};
                    }
                }));
        assertThrows(
                IllegalStateException.class,
                () -> TurboEmbedScoringModel.inProcess(new StubRerankSession(new float[] {0.1f}, 0)));

        FakeInferenceService badMeta =
                new FakeInferenceService().withCustomMetadataProperties(Map.of("session_info.max_batch", "0"));
        try (LoopbackGrpc grpc = LoopbackGrpc.start(badMeta);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed")) {
            List<TextSegment> two = List.of(TextSegment.from("a"), TextSegment.from("b"));
            assertThrows(IllegalStateException.class, () -> embedder.embedAll(two));
            badMeta.withCustomMetadataProperties(Map.of("model_info.max_batch", "not-a-number"));
            assertThrows(IllegalStateException.class, () -> embedder.embedAll(two));
        }

        // Fallback to model_info.max_batch when session_info.max_batch is absent.
        FakeInferenceService modelInfoOnly =
                new FakeInferenceService().withMaxBatch(2).withCustomMetadataProperties(Map.of("model_info.max_batch", "2"));
        try (LoopbackGrpc grpc = LoopbackGrpc.start(modelInfoOnly);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2)) {
            List<TextSegment> five = List.of(
                    TextSegment.from("a"),
                    TextSegment.from("b"),
                    TextSegment.from("c"),
                    TextSegment.from("d"),
                    TextSegment.from("e"));
            assertEquals(5, embedder.embedAll(five).content().size());
            assertEquals(List.of(2, 2, 1), modelInfoOnly.embedBatchSizes());
        }

        // Non-UNIMPLEMENTED ModelMetadata failures (e.g. NOT_FOUND) propagate cleanly.
        FakeInferenceService notFoundMeta = new FakeInferenceService() {
            @Override
            public void modelMetadata(
                    inference.OpenInferenceGrpc.ModelMetadataRequest request,
                    StreamObserver<inference.OpenInferenceGrpc.ModelMetadataResponse> responseObserver) {
                responseObserver.onError(Status.NOT_FOUND.withDescription("missing model").asRuntimeException());
            }
        };
        try (LoopbackGrpc grpc = LoopbackGrpc.start(notFoundMeta);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "missing", 2)) {
            List<TextSegment> two = List.of(TextSegment.from("a"), TextSegment.from("b"));
            StatusRuntimeException err = assertThrows(StatusRuntimeException.class, () -> embedder.embedAll(two));
            assertEquals(Status.Code.NOT_FOUND, err.getStatus().getCode());
        }

        // Cross-batch dimension drift and token-count overflow across batches must fail cleanly.
        AtomicInteger call = new AtomicInteger();
        FakeInferenceService changingDimOrTokens = new FakeInferenceService() {
            @Override
            public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
                int n = call.incrementAndGet();
                int dim = n == 1 ? 2 : 3;
                int rows = request.getInputs(0).getContents().getBytesContentsCount();
                ByteBuffer buf = ByteBuffer.allocate(rows * dim * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < rows * dim; i++) {
                    buf.putFloat(1.0f);
                }
                responseObserver.onNext(ModelInferResponse.newBuilder()
                        .setModelName(request.getModelName())
                        .addOutputs(InferOutputTensor.newBuilder()
                                .setName("vectors")
                                .setDatatype("FP32")
                                .addShape(rows)
                                .addShape(dim)
                                .build())
                        .addRawOutputContents(ByteString.copyFrom(buf.array()))
                        .build());
                responseObserver.onCompleted();
            }
        };
        try (LoopbackGrpc grpc = LoopbackGrpc.start(changingDimOrTokens);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", null, 2)) {
            assertThrows(
                    IllegalStateException.class,
                    () -> embedder.embedAll(
                            List.of(TextSegment.from("a"), TextSegment.from("b"), TextSegment.from("c"))));
        }

        call.set(0);
        FakeInferenceService overflowingTokens = new FakeInferenceService() {
            @Override
            public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
                call.incrementAndGet();
                int rows = request.getInputs(0).getContents().getBytesContentsCount();
                ByteBuffer buf = ByteBuffer.allocate(rows * 2 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < rows * 2; i++) {
                    buf.putFloat(1.0f);
                }
                responseObserver.onNext(ModelInferResponse.newBuilder()
                        .setModelName(request.getModelName())
                        .addOutputs(InferOutputTensor.newBuilder()
                                .setName("vectors")
                                .setDatatype("FP32")
                                .addShape(rows)
                                .addShape(2)
                                .build())
                        .addRawOutputContents(ByteString.copyFrom(buf.array()))
                        .putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(Integer.MAX_VALUE).build())
                        .build());
                responseObserver.onCompleted();
            }
        };
        try (LoopbackGrpc grpc = LoopbackGrpc.start(overflowingTokens);
                TurboEmbedEmbeddingModel embedder = TurboEmbedEmbeddingModel.remote(
                        GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), "tiny-embed", 2, 2)) {
            IllegalStateException ex = assertThrows(
                    IllegalStateException.class,
                    () -> embedder.embedAll(
                            List.of(TextSegment.from("a"), TextSegment.from("b"), TextSegment.from("c"))));
            assertTrue(ex.getMessage().contains("input_tokens"), ex.getMessage());
        }
    }
}
