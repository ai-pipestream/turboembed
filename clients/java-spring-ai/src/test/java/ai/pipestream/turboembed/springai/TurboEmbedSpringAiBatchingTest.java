package ai.pipestream.turboembed.springai;

import static ai.pipestream.turboembed.springai.SessionBackedInference.EMBED_MODEL;
import static ai.pipestream.turboembed.springai.SessionBackedInference.RERANK_MODEL;
import static ai.pipestream.turboembed.springai.SpringAiTestSupport.createRerankBundle;
import static ai.pipestream.turboembed.springai.SpringAiTestSupport.tinyBundle;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboException;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.springai.SpringAiTestSupport.LoopbackGrpc;
import inference.GRPCInferenceServiceGrpc;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.embedding.TokenCountBatchingStrategy;

/**
 * Inputs past the model's {@code max_batch} (#3834). The engine refuses a run over the session's
 * {@code max_batch} with {@code TURBO_E_CAPACITY}; the embedding model and the reranker split
 * such inputs into runs the model takes, keep input order, and sum token usage.
 */
class TurboEmbedSpringAiBatchingTest {
    /** A row embedded on its own pads to a different length than in a run of 64; the vectors agree to this. */
    private static final float ALONE = 1e-5f;

    @Test
    void inProcessCallPastMaxBatchMatchesEachInputAlone() {
        try (TurboSession session = TurboSession.open(tinyBundle());
                TurboEmbedEmbeddingModel model =
                        TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, false)) {
            int maxBatch = session.modelInfo().maxBatch();
            assertEquals(64, maxBatch);
            List<String> inputs = numbered("In-process input number ", maxBatch + 1);
            TurboException refused = assertThrows(TurboException.class, () -> session.embed(inputs));
            assertEquals("TURBO_E_CAPACITY", refused.statusName());

            EmbeddingResponse resp = model.call(new EmbeddingRequest(inputs, null));

            assertRunsAndAlone(session, inputs, maxBatch, resp.getResults());
            assertEquals(inputs.size(), model.embed(inputs).size());
        }
    }

    @Test
    void remoteCallPastMaxBatchSplitsByServerMetadataAndSumsTokens() throws Exception {
        try (TurboSession session = TurboSession.open(tinyBundle())) {
            SessionBackedInference server = new SessionBackedInference(session, null);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedEmbeddingModel model = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0)) {
                List<String> inputs = numbered("Remote input number ", 65);

                EmbeddingResponse resp = model.call(new EmbeddingRequest(inputs, null));

                assertEquals(List.of(64, 1), server.embedBatches());
                assertEquals(1, server.metadataCalls());
                assertRunsAndAlone(session, inputs, 64, resp.getResults());
                // Each run reports rows * 3 + 1 tokens: (64 * 3 + 1) + (1 * 3 + 1).
                assertEquals(197, resp.getMetadata().getUsage().getPromptTokens());
                assertEquals(197, resp.getMetadata().getUsage().getTotalTokens());

                // The limit is read once per model, not once per call.
                model.call(new EmbeddingRequest(inputs, null));
                assertEquals(List.of(64, 1, 64, 1), server.embedBatches());
                assertEquals(1, server.metadataCalls());
            }
        }
    }

    /** {@code VectorStore.add} embeds through this overload; the default strategy batches by tokens, not rows. */
    @Test
    void tokenCountBatchingIngestsSixtyFiveDocumentsInProcessAndRemote() throws Exception {
        List<Document> documents = new ArrayList<>();
        for (int i = 0; i < 65; i++) {
            documents.add(new Document("doc-" + i, "Catalog entry " + i + " describes item " + i + ".", Map.of()));
        }
        EmbeddingOptions options = EmbeddingOptions.builder().build();
        try (TurboSession session = TurboSession.open(tinyBundle())) {
            SessionBackedInference server = new SessionBackedInference(session, null);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedEmbeddingModel local =
                            TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, false);
                    TurboEmbedEmbeddingModel remote = TurboEmbedEmbeddingModel.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), null, EMBED_MODEL, 0)) {
                for (EmbeddingModel model : List.<EmbeddingModel>of(local, remote)) {
                    List<float[]> vectors = model.embed(documents, options, new TokenCountBatchingStrategy());

                    assertEquals(documents.size(), vectors.size());
                    for (int i = 0; i < documents.size(); i++) {
                        float[] alone = session.embed(List.of(documents.get(i).getText()))[0];
                        assertArrayEquals(alone, vectors.get(i), ALONE, "document " + i);
                    }
                    // A store keyed in input order finds each document by its own text.
                    float[] query = model.embed(documents.get(42).getText());
                    assertEquals(42, nearest(vectors, query));
                }
                assertEquals(List.of(64, 1, 1), server.embedBatches());
            }
        }
    }

    @Test
    void inProcessRerankPastMaxBatchMatchesEachPassageAlone(@TempDir Path tempDir) throws Exception {
        int maxBatch = 4;
        Path bundle = createRerankBundle(tempDir.resolve("rerank"), maxBatch);
        try (TurboSession session = TurboSession.open(bundle);
                TurboEmbedReranker reranker = TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, false)) {
            assertEquals(maxBatch, session.modelInfo().maxBatch());
            List<String> passages = numbered("Candidate passage about Paris number ", maxBatch + 1);
            assertThrows(TurboException.class, () -> session.rerank("What is France?", passages));

            float[] scores = reranker.rerank("What is France?", passages);

            assertRerankRunsAndAlone(session, passages, maxBatch, scores);
        }
    }

    @Test
    void remoteRerankPastMaxBatchSplitsByServerMetadata(@TempDir Path tempDir) throws Exception {
        int maxBatch = 4;
        Path bundle = createRerankBundle(tempDir.resolve("rerank"), maxBatch);
        try (TurboSession session = TurboSession.open(bundle)) {
            SessionBackedInference server = new SessionBackedInference(null, session);
            try (LoopbackGrpc grpc = LoopbackGrpc.start(server);
                    TurboEmbedReranker reranker = TurboEmbedReranker.remote(
                            GRPCInferenceServiceGrpc.newBlockingStub(grpc.channel()), RERANK_MODEL)) {
                List<String> passages = numbered("Remote passage about Paris number ", 2 * maxBatch + 1);

                float[] scores = reranker.rerank("What is France?", passages);

                assertEquals(List.of(4, 4, 1), server.rerankBatches());
                assertEquals(1, server.metadataCalls());
                assertRerankRunsAndAlone(session, passages, maxBatch, scores);
            }
        }
    }

    static List<String> numbered(String prefix, int count) {
        List<String> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            out.add(prefix + i + ".");
        }
        return out;
    }

    /**
     * Each result carries its input index, equals the row of the run it was cut into exactly, and
     * equals that input embedded alone.
     */
    static void assertRunsAndAlone(TurboSession session, List<String> inputs, int runSize, List<Embedding> results) {
        assertEquals(inputs.size(), results.size());
        for (int start = 0; start < inputs.size(); start += runSize) {
            List<String> run = inputs.subList(start, Math.min(inputs.size(), start + runSize));
            float[][] expected = session.embed(run);
            for (int j = 0; j < run.size(); j++) {
                Embedding got = results.get(start + j);
                assertEquals(start + j, got.getIndex(), "index of result " + (start + j));
                assertArrayEquals(expected[j], got.getOutput(), 0.0f, "run row " + (start + j));
                float[] alone = session.embed(List.of(run.get(j)))[0];
                assertArrayEquals(alone, got.getOutput(), ALONE, "alone " + (start + j));
            }
        }
    }

    static void assertRerankRunsAndAlone(TurboSession session, List<String> passages, int runSize, float[] scores) {
        assertEquals(passages.size(), scores.length);
        for (int start = 0; start < passages.size(); start += runSize) {
            List<String> run = passages.subList(start, Math.min(passages.size(), start + runSize));
            float[] expected = session.rerank("What is France?", run);
            for (int j = 0; j < run.size(); j++) {
                assertEquals(expected[j], scores[start + j], 0.0f, "run score " + (start + j));
                float alone = session.rerank("What is France?", List.of(run.get(j)))[0];
                assertEquals(alone, scores[start + j], ALONE, "alone " + (start + j));
            }
        }
    }

    private static int nearest(List<float[]> vectors, float[] query) {
        int best = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < vectors.size(); i++) {
            double dot = 0;
            for (int d = 0; d < query.length; d++) {
                dot += (double) query[d] * vectors.get(i)[d];
            }
            if (dot > bestScore) {
                bestScore = dot;
                best = i;
            }
        }
        return best;
    }
}
