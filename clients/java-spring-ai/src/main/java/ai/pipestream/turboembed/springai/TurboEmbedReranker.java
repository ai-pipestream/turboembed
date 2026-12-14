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
import io.grpc.StatusRuntimeException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Objects;

/**
 * Cross-encoder passage reranker bean backed by in-process {@link TurboSession} or remote
 * {@code turbo-kserve}. More passages than one run takes are scored in runs of the session's or
 * the server's {@code max_batch}, and the scores come back in passage order.
 */
public final class TurboEmbedReranker implements AutoCloseable {
    private final TurboSession session;
    private final TurboRerankOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final String modelName;
    private final int inProcessLimit;
    private final BatchSupport.RemoteLimit remoteLimit;

    private TurboEmbedReranker(
            TurboSession session,
            TurboRerankOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            String modelName,
            int inProcessLimit,
            BatchSupport.RemoteLimit remoteLimit) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.modelName = modelName;
        this.inProcessLimit = inProcessLimit;
        this.remoteLimit = remoteLimit;
    }

    /** Creates an in-process reranker over {@code session}: runs are cut at the session's own {@code sessionMaxBatch()}. */
    public static TurboEmbedReranker inProcess(
            TurboSession session, TurboRerankOptions options, boolean ownsSession) {
        return inProcess(session, options, ownsSession, null);
    }

    /**
     * Creates an in-process reranker over {@code session}. A non-null {@code maxBatch} is the
     * {@code maxBatch} the session was opened with, positive and at most the session's {@code
     * sessionMaxBatch()} and the model's. Null means the session's own {@code sessionMaxBatch()},
     * which a {@code withShape} session may have opened narrower than the model's.
     */
    public static TurboEmbedReranker inProcess(
            TurboSession session, TurboRerankOptions options, boolean ownsSession, Integer maxBatch) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        int limit = BatchSupport.inProcessLimit(session.modelInfo(), session.sessionMaxBatch(), maxBatch);
        return new TurboEmbedReranker(session, options, ownsSession, null, null, limit, null);
    }

    /**
     * Creates a remote reranker; its {@code max_batch} is read from {@code ModelMetadata} and
     * re-read once on a capacity refusal.
     */
    public static TurboEmbedReranker remote(GRPCInferenceServiceBlockingStub stub, String modelName) {
        return remote(stub, modelName, null);
    }

    /**
     * Creates a remote reranker. A non-null {@code maxBatch} must be positive; each
     * {@code ModelInfer} carries at most that many passages and {@code ModelMetadata} is not called.
     */
    public static TurboEmbedReranker remote(
            GRPCInferenceServiceBlockingStub stub, String modelName, Integer maxBatch) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        BatchSupport.RemoteLimit limit = new BatchSupport.RemoteLimit(stub, modelName, maxBatch);
        return new TurboEmbedReranker(null, null, false, stub, modelName, 0, limit);
    }

    /** The most passages one run carries; a remote model may read it from the server. */
    int batchLimit(int passages) {
        return session != null ? inProcessLimit : remoteLimit.forRows(passages);
    }

    /** Scores {@code passages} against {@code query}, returning one float score per passage. */
    public float[] rerank(String query, List<String> passages) {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(passages, "passages");
        if (passages.isEmpty()) {
            return new float[0];
        }
        float[] scores = new float[passages.size()];
        int filled = 0;
        int limit = batchLimit(passages.size());
        boolean rereadDone = false;
        for (int start = 0; start < passages.size(); ) {
            List<String> run = passages.subList(start, Math.min(passages.size(), start + limit));
            float[] runScores;
            try {
                runScores = session != null ? session.rerank(query, run, options) : rerankRemote(query, run);
            } catch (StatusRuntimeException e) {
                // A server-read limit may be stale after a narrower reload: re-read it once
                // and retry this run cut to the new limit. A second refusal reaches the caller.
                if (session != null || rereadDone || run.size() <= 1 || !remoteLimit.canReread()
                        || !BatchSupport.isCapacityRefusal(e)) {
                    throw e;
                }
                rereadDone = true;
                int fresh = remoteLimit.reread();
                if (fresh >= run.size()) {
                    throw e;
                }
                limit = fresh;
                continue;
            }
            if (runScores == null || runScores.length != run.size()) {
                throw new IllegalStateException("rerank returned " + (runScores == null ? "no" : runScores.length)
                        + " scores for " + run.size() + " passages");
            }
            System.arraycopy(runScores, 0, scores, filled, runScores.length);
            filled += runScores.length;
            start += run.size();
        }
        return scores;
    }

    private float[] rerankRemote(String query, List<String> passages) {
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
