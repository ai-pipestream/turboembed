package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.langchain4j.BatchSupport.BatchLimitResolver;
import com.google.protobuf.ByteString;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.model.scoring.ScoringModel;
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
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * LangChain4j {@link ScoringModel} for cross-encoder passage reranking over either an in-process
 * {@link TurboSession} or a remote {@code turbo-kserve} gRPC stub.
 */
public final class TurboEmbedScoringModel implements ScoringModel, AutoCloseable {
    private static final String INPUT_QUERY = "query";
    private static final String INPUT_PASSAGES = "passages";
    private static final String OUTPUT_SCORES = "scores";

    private final TurboSession session;
    private final TurboRerankOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final String modelName;
    private final BatchLimitResolver batchLimitResolver;

    private TurboEmbedScoringModel(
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
        this.batchLimitResolver = new BatchLimitResolver(session, stub, modelName, maxBatch);
    }

    /** Creates an in-process scoring model over {@code session} (caller retains ownership). */
    public static TurboEmbedScoringModel inProcess(TurboSession session) {
        return inProcess(session, TurboRerankOptions.DEFAULT, false);
    }

    /**
     * Creates an in-process scoring model over {@code session} with explicit rerank options.
     * Runs are cut at the session's own {@code sessionMaxBatch()}, and a non-positive read of it
     * refuses at once.
     */
    public static TurboEmbedScoringModel inProcess(
            TurboSession session, TurboRerankOptions options, boolean ownsSession) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        return new TurboEmbedScoringModel(session, options, ownsSession, null, null, null);
    }

    /**
     * Creates a remote scoring model calling {@code ModelInfer} on {@code stub}.
     *
     * @param stub remote inference gRPC stub
     * @param modelName served rerank model name
     * @return remote scoring model
     */
    public static TurboEmbedScoringModel remote(GRPCInferenceServiceBlockingStub stub, String modelName) {
        return remote(stub, modelName, null);
    }

    /**
     * Creates a remote scoring model calling {@code ModelInfer} on {@code stub} with an optional
     * per-call batch ceiling. A non-null {@code maxBatch} must be positive and caps each
     * {@code ModelInfer} call; when null, the client queries {@code ModelMetadata} for the server's
     * {@code session_info.max_batch} or {@code model_info.max_batch}.
     *
     * @param stub remote inference gRPC stub
     * @param modelName served rerank model name
     * @param maxBatch optional per-call batch limit, or null to discover from {@code ModelMetadata}
     * @return remote scoring model
     */
    public static TurboEmbedScoringModel remote(
            GRPCInferenceServiceBlockingStub stub, String modelName, Integer maxBatch) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        BatchSupport.requirePositiveWhenGiven(maxBatch, "maxBatch");
        return new TurboEmbedScoringModel(null, null, false, stub, modelName, maxBatch);
    }

    @Override
    public Response<List<Double>> scoreAll(List<TextSegment> segments, String query) {
        Objects.requireNonNull(segments, "segments");
        Objects.requireNonNull(query, "query");
        if (segments.isEmpty()) {
            return Response.from(List.of());
        }
        List<String> passages = new ArrayList<>(segments.size());
        for (TextSegment segment : segments) {
            Objects.requireNonNull(segment, "segment");
            passages.add(segment.text());
        }
        int maxBatch = batchLimitResolver.maxBatchFor(passages.size());
        return session != null ? scoreInProcess(query, passages, maxBatch) : scoreRemote(query, passages, maxBatch);
    }

    @Override
    public void close() {
        if (ownsSession && session != null) {
            session.close();
        }
    }

    private Response<List<Double>> scoreInProcess(String query, List<String> passages, int maxBatch) {
        List<Double> scores = new ArrayList<>(passages.size());
        for (List<String> batch : BatchSupport.batches(passages, maxBatch)) {
            float[] raw = session.rerank(query, batch, options);
            if (raw == null || raw.length != batch.size()) {
                throw new IllegalStateException(
                        "session returned " + (raw == null ? "no" : raw.length) + " scores for " + batch.size()
                                + " passages");
            }
            for (float v : raw) {
                scores.add((double) v);
            }
        }
        return Response.from(scores);
    }

    private Response<List<Double>> scoreRemote(String query, List<String> passages, int maxBatch) {
        List<Double> scores = new ArrayList<>(passages.size());
        // The rerank task takes one `query` row and one `passages` row per
        // document; the server broadcasts the query across the passages.
        InferTensorContents queryContents = InferTensorContents.newBuilder()
                .addBytesContents(ByteString.copyFrom(query, StandardCharsets.UTF_8))
                .build();
        InferInputTensor queryTensor = InferInputTensor.newBuilder()
                .setName(INPUT_QUERY)
                .setDatatype(BatchSupport.DATATYPE_BYTES)
                .addShape(1)
                .setContents(queryContents)
                .build();

        int limit = maxBatch;
        boolean rereadDone = false;
        for (int start = 0; start < passages.size(); ) {
            List<String> batch = passages.subList(start, Math.min(passages.size(), start + limit));
            InferTensorContents.Builder docs = InferTensorContents.newBuilder();
            for (String passage : batch) {
                docs.addBytesContents(ByteString.copyFrom(passage, StandardCharsets.UTF_8));
            }
            InferInputTensor docTensor = InferInputTensor.newBuilder()
                    .setName(INPUT_PASSAGES)
                    .setDatatype(BatchSupport.DATATYPE_BYTES)
                    .addShape(batch.size())
                    .setContents(docs)
                    .build();
            ModelInferRequest req = ModelInferRequest.newBuilder()
                    .setModelName(modelName)
                    .addInputs(queryTensor)
                    .addInputs(docTensor)
                    .build();
            ModelInferResponse resp;
            try {
                resp = stub.modelInfer(req);
            } catch (StatusRuntimeException e) {
                // A server-read limit may be stale after a narrower reload: re-read it once
                // and retry this run cut to the new limit. A second refusal reaches the caller.
                if (rereadDone || batch.size() <= 1 || !batchLimitResolver.canReread()
                        || !BatchSupport.isCapacityRefusal(e)) {
                    throw e;
                }
                rereadDone = true;
                int fresh = batchLimitResolver.rereadMaxBatch();
                if (fresh >= batch.size()) {
                    throw e;
                }
                limit = fresh;
                continue;
            }
            if (resp.getOutputsCount() == 0 || resp.getRawOutputContentsCount() == 0) {
                throw new IllegalStateException("ModelInfer rerank response contained no output tensor");
            }
            InferOutputTensor outTensor = resp.getOutputs(0);
            int batchSize = batch.size();
            // The rerank task returns one FP32 score per passage, shape [batch, 1].
            // A width of 2 is the pair of class logits; this client follows the
            // in-process session and accepts only the single score column.
            if (!OUTPUT_SCORES.equals(outTensor.getName())
                    || !BatchSupport.DATATYPE_FP32.equals(outTensor.getDatatype())
                    || outTensor.getShapeCount() != 2
                    || outTensor.getShape(0) != batchSize
                    || outTensor.getShape(1) != 1L) {
                throw new IllegalStateException(
                        "Unexpected rerank output: " + outTensor.getName() + " " + outTensor.getDatatype() + " "
                                + outTensor.getShapeList() + " for " + batchSize + " passages");
            }
            ByteString rawOutput = resp.getRawOutputContents(0);
            int rawLength = rawOutput.size();
            if (rawLength % Float.BYTES != 0 || rawLength / Float.BYTES != (long) batchSize) {
                throw new IllegalStateException(
                        "Unexpected rerank byte length " + rawLength + " for " + batchSize + " passages");
            }
            ByteBuffer buf = rawOutput.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < batchSize; i++) {
                scores.add((double) buf.getFloat());
            }
            start += batch.size();
        }
        // query_tokens counts the query when every pair agrees. It is not the
        // call's input total, so it is not reported as TokenUsage.
        return Response.from(scores);
    }
}
