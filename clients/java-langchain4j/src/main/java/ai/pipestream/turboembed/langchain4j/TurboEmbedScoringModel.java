package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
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
    private final TurboSession session;
    private final TurboRerankOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final String modelName;

    private TurboEmbedScoringModel(
            TurboSession session,
            TurboRerankOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            String modelName) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.modelName = modelName;
    }

    /** Creates an in-process scoring model over {@code session} (caller retains ownership). */
    public static TurboEmbedScoringModel inProcess(TurboSession session) {
        return inProcess(session, TurboRerankOptions.DEFAULT, false);
    }

    /** Creates an in-process scoring model over {@code session} with explicit rerank options. */
    public static TurboEmbedScoringModel inProcess(
            TurboSession session, TurboRerankOptions options, boolean ownsSession) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        return new TurboEmbedScoringModel(session, options, ownsSession, null, null);
    }

    /** Creates a remote scoring model calling {@code ModelInfer} on {@code stub}. */
    public static TurboEmbedScoringModel remote(GRPCInferenceServiceBlockingStub stub, String modelName) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        return new TurboEmbedScoringModel(null, null, false, stub, modelName);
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
        if (session != null) {
            float[] raw = session.rerank(query, passages, options);
            if (raw == null || raw.length != passages.size()) {
                throw new IllegalStateException(
                        "session returned " + (raw == null ? "no" : raw.length) + " scores for " + passages.size()
                                + " passages");
            }
            List<Double> scores = new ArrayList<>(raw.length);
            for (float v : raw) {
                scores.add((double) v);
            }
            return Response.from(scores);
        }
        return scoreRemote(query, passages);
    }

    @Override
    public void close() {
        if (ownsSession && session != null) {
            session.close();
        }
    }

    private Response<List<Double>> scoreRemote(String query, List<String> passages) {
        // The rerank task takes one `query` row and one `passages` row per
        // document; the server broadcasts the query across the passages.
        InferTensorContents.Builder queryContents = InferTensorContents.newBuilder()
                .addBytesContents(ByteString.copyFrom(query, StandardCharsets.UTF_8));
        InferTensorContents.Builder docs = InferTensorContents.newBuilder();
        for (String passage : passages) {
            docs.addBytesContents(ByteString.copyFrom(passage, StandardCharsets.UTF_8));
        }
        InferInputTensor queryTensor = InferInputTensor.newBuilder()
                .setName("query")
                .setDatatype("BYTES")
                .addShape(1)
                .setContents(queryContents)
                .build();
        InferInputTensor docTensor = InferInputTensor.newBuilder()
                .setName("passages")
                .setDatatype("BYTES")
                .addShape(passages.size())
                .setContents(docs)
                .build();
        ModelInferRequest req = ModelInferRequest.newBuilder()
                .setModelName(modelName)
                .addInputs(queryTensor)
                .addInputs(docTensor)
                .build();
        ModelInferResponse resp = stub.modelInfer(req);
        if (resp.getOutputsCount() == 0 || resp.getRawOutputContentsCount() == 0) {
            throw new IllegalStateException("ModelInfer rerank response contained no output tensor");
        }
        InferOutputTensor outTensor = resp.getOutputs(0);
        // The rerank task returns one FP32 score per passage, shape [batch, 1].
        // A width of 2 is the pair of class logits; this client follows the
        // in-process session and accepts only the single score column.
        if (!"scores".equals(outTensor.getName())
                || !"FP32".equals(outTensor.getDatatype())
                || outTensor.getShapeCount() != 2
                || outTensor.getShape(0) != passages.size()
                || outTensor.getShape(1) != 1) {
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
        List<Double> scores = new ArrayList<>(passages.size());
        for (int i = 0; i < passages.size(); i++) {
            scores.add((double) buf.getFloat());
        }
        // query_tokens counts the query when every pair agrees. It is not the
        // call's input total, so it is not reported as TokenUsage.
        return Response.from(scores);
    }
}
