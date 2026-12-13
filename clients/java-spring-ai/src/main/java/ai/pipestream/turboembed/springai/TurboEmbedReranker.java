package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.InferTensorContents;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Objects;

/** Cross-encoder passage reranker bean backed by in-process {@link TurboSession} or remote {@code turbo-kserve}. */
public final class TurboEmbedReranker implements AutoCloseable {
    private final TurboSession session;
    private final TurboRerankOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final String modelName;
    private final Integer maxBatch;

    private TurboEmbedReranker(
            TurboSession session,
            TurboRerankOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            String modelName,
            Integer maxBatch) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.modelName = modelName;
        this.maxBatch = maxBatch;
    }

    public static TurboEmbedReranker inProcess(
            TurboSession session, TurboRerankOptions options, boolean ownsSession) {
        return inProcess(session, options, ownsSession, null);
    }

    /**
     * Creates an in-process reranker over {@code session}. A non-null {@code maxBatch} must be
     * positive and caps each run, and a null one reads the limit from the session.
     */
    public static TurboEmbedReranker inProcess(
            TurboSession session, TurboRerankOptions options, boolean ownsSession, Integer maxBatch) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        if (maxBatch != null && maxBatch <= 0) {
            throw new IllegalArgumentException("maxBatch must be positive when given");
        }
        return new TurboEmbedReranker(session, options, ownsSession, null, null, maxBatch);
    }

    public static TurboEmbedReranker remote(GRPCInferenceServiceBlockingStub stub, String modelName) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        return new TurboEmbedReranker(null, null, false, stub, modelName, null);
    }

    private int inProcessMaxBatch() {
        if (maxBatch != null) {
            return maxBatch;
        }
        int limit = session.sessionMaxBatch();
        if (limit <= 0) {
            throw new IllegalStateException("session sessionMaxBatch must be positive, got " + limit);
        }
        return limit;
    }

    /** Scores {@code passages} against {@code query}, returning one float score per passage. */
    public float[] rerank(String query, List<String> passages) {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(passages, "passages");
        if (passages.isEmpty()) {
            return new float[0];
        }
        if (session != null) {
            int limit = inProcessMaxBatch();
            float[] scores = new float[passages.size()];
            for (int start = 0; start < passages.size(); start += limit) {
                List<String> batch = passages.subList(start, Math.min(start + limit, passages.size()));
                float[] batchScores = session.rerank(query, batch, options);
                if (batchScores == null || batchScores.length != batch.size()) {
                    throw new IllegalStateException(
                            "session returned " + (batchScores == null ? "no" : batchScores.length) + " scores for "
                                    + batch.size() + " passages");
                }
                System.arraycopy(batchScores, 0, scores, start, batchScores.length);
            }
            return scores;
        }
        // The rerank task takes one `query` row and one `passages` row per
        // document; the server broadcasts the query across the passages.
        InferTensorContents.Builder queryContents = InferTensorContents.newBuilder()
                .addBytesContents(ByteString.copyFrom(query, StandardCharsets.UTF_8));
        InferTensorContents.Builder docs = InferTensorContents.newBuilder();
        for (String passage : passages) {
            docs.addBytesContents(ByteString.copyFrom(passage, StandardCharsets.UTF_8));
        }
        ModelInferRequest req = ModelInferRequest.newBuilder()
                .setModelName(modelName)
                .addInputs(InferInputTensor.newBuilder()
                        .setName("query")
                        .setDatatype("BYTES")
                        .addShape(1)
                        .setContents(queryContents)
                        .build())
                .addInputs(InferInputTensor.newBuilder()
                        .setName("passages")
                        .setDatatype("BYTES")
                        .addShape(passages.size())
                        .setContents(docs)
                        .build())
                .build();
        ModelInferResponse resp = stub.modelInfer(req);
        if (resp.getOutputsCount() == 0 || resp.getRawOutputContentsCount() == 0) {
            throw new IllegalStateException("ModelInfer rerank response contained no output tensor");
        }
        InferOutputTensor outTensor = resp.getOutputs(0);
        // The rerank task returns one FP32 score per passage, named scores, shape [passages, 1].
        // A width of 2 is the pair of class logits. This client follows the in-process session
        // and accepts only the single score column.
        if (!"scores".equals(outTensor.getName())
                || !"FP32".equals(outTensor.getDatatype())
                || outTensor.getShapeCount() != 2
                || outTensor.getShape(0) != passages.size()
                || outTensor.getShape(1) != 1L) {
            throw new IllegalStateException(
                    "Unexpected rerank output: " + outTensor.getName() + " " + outTensor.getDatatype() + " "
                            + outTensor.getShapeList() + " for " + passages.size() + " passages");
        }
        byte[] raw = resp.getRawOutputContents(0).toByteArray();
        if (raw.length != passages.size() * Float.BYTES) {
            throw new IllegalStateException(
                    "Unexpected rerank byte length " + raw.length + " for " + passages.size() + " passages");
        }
        ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        float[] scores = new float[passages.size()];
        for (int i = 0; i < scores.length; i++) {
            scores[i] = buf.getFloat();
        }
        return scores;
    }

    @Override
    public void close() {
        if (ownsSession && session != null) {
            session.close();
        }
    }
}
