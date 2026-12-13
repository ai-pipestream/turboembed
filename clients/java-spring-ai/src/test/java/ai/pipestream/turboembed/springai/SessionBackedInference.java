package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboException;
import ai.pipestream.turboembed.TurboSession;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.LongUnaryOperator;

/**
 * A loopback {@code GRPCInferenceService} that answers {@code ModelInfer} with a real
 * {@link TurboSession}, so the engine's own {@code max_batch} refusal reaches the client the
 * way {@code turbo-kserve} sends it: {@code TURBO_E_CAPACITY} as {@code OUT_OF_RANGE}.
 * {@code ModelMetadata} reports the session's limit under the property names
 * {@code server/src/kserve.rs} uses.
 */
class SessionBackedInference extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
    static final String EMBED_MODEL = "tiny-embed";
    static final String RERANK_MODEL = "tiny-rerank";

    private final TurboSession embedSession;
    private final TurboSession rerankSession;
    private final List<Integer> embedBatches = Collections.synchronizedList(new ArrayList<>());
    private final List<Integer> rerankBatches = Collections.synchronizedList(new ArrayList<>());
    private final AtomicInteger metadataCalls = new AtomicInteger();
    private volatile Map<String, String> metadataProperties;
    private volatile Status metadataFailure;
    private volatile Status inferFailure;
    private volatile LongUnaryOperator tokensForRows = rows -> rows * 3 + 1;

    SessionBackedInference(TurboSession embedSession, TurboSession rerankSession) {
        this.embedSession = embedSession;
        this.rerankSession = rerankSession;
    }

    /** Answers {@code ModelMetadata} with exactly {@code properties} instead of the session's limit. */
    SessionBackedInference withMetadataProperties(Map<String, String> properties) {
        this.metadataProperties = properties;
        return this;
    }

    /** Fails every {@code ModelMetadata} call with {@code status}. */
    SessionBackedInference withMetadataFailure(Status status) {
        this.metadataFailure = status;
        return this;
    }

    /** Fails embed {@code ModelInfer} calls with {@code status} after recording the run size; null clears it. */
    SessionBackedInference withInferFailure(Status status) {
        this.inferFailure = status;
        return this;
    }

    /** Reports {@code input_tokens} for an embed call of {@code rows} rows, or none for a negative answer. */
    SessionBackedInference withTokensForRows(LongUnaryOperator tokensForRows) {
        this.tokensForRows = tokensForRows;
        return this;
    }

    List<Integer> embedBatches() {
        return List.copyOf(embedBatches);
    }

    List<Integer> rerankBatches() {
        return List.copyOf(rerankBatches);
    }

    int metadataCalls() {
        return metadataCalls.get();
    }

    @Override
    public void modelMetadata(ModelMetadataRequest request, StreamObserver<ModelMetadataResponse> observer) {
        metadataCalls.incrementAndGet();
        Status failure = metadataFailure;
        if (failure != null) {
            observer.onError(failure.asRuntimeException());
            return;
        }
        TurboSession session = sessionFor(request.getName());
        if (session == null) {
            observer.onError(Status.NOT_FOUND.withDescription("model " + request.getName()).asRuntimeException());
            return;
        }
        ModelMetadataResponse.Builder resp = ModelMetadataResponse.newBuilder().setName(request.getName());
        Map<String, String> scripted = metadataProperties;
        if (scripted != null) {
            resp.putAllProperties(scripted);
        } else {
            String maxBatch = Integer.toString(session.modelInfo().maxBatch());
            resp.putProperties("model_info.max_batch", maxBatch);
            resp.putProperties("session_info.max_batch", maxBatch);
        }
        observer.onNext(resp.build());
        observer.onCompleted();
    }

    @Override
    public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> observer) {
        try {
            if (RERANK_MODEL.equals(request.getModelName()) && rerankSession != null) {
                observer.onNext(rerank(request));
            } else if (EMBED_MODEL.equals(request.getModelName()) && embedSession != null) {
                observer.onNext(embed(request));
            } else {
                throw Status.NOT_FOUND.withDescription("model " + request.getModelName()).asRuntimeException();
            }
            observer.onCompleted();
        } catch (TurboException e) {
            // Only TURBO_E_CAPACITY maps as server/src/status.rs maps it; every other engine
            // refusal becomes INVALID_ARGUMENT here, so no test may rely on those codes.
            Status status = "TURBO_E_CAPACITY".equals(e.statusName()) ? Status.OUT_OF_RANGE : Status.INVALID_ARGUMENT;
            observer.onError(status.withDescription(e.getMessage()).asRuntimeException());
        } catch (RuntimeException e) {
            observer.onError(e);
        }
    }

    private TurboSession sessionFor(String model) {
        if (EMBED_MODEL.equals(model)) {
            return embedSession;
        }
        return RERANK_MODEL.equals(model) ? rerankSession : null;
    }

    private ModelInferResponse embed(ModelInferRequest request) {
        if (request.getInputsCount() != 1 || !"texts".equals(request.getInputs(0).getName())) {
            throw invalid("embed requests give one `texts` input");
        }
        if (!request.getParametersMap().isEmpty()) {
            throw invalid("unexpected embed parameters " + request.getParametersMap().keySet());
        }
        List<String> texts = rows(request.getInputs(0));
        embedBatches.add(texts.size());
        Status failure = inferFailure;
        if (failure != null) {
            throw failure.asRuntimeException();
        }
        float[][] vectors = embedSession.embed(texts);
        int dim = vectors[0].length;
        ByteBuffer buf = ByteBuffer.allocate(texts.size() * dim * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float[] row : vectors) {
            for (float v : row) {
                buf.putFloat(v);
            }
        }
        ModelInferResponse.Builder resp = ModelInferResponse.newBuilder()
                .setModelName(request.getModelName())
                .addOutputs(InferOutputTensor.newBuilder()
                        .setName("vectors")
                        .setDatatype("FP32")
                        .addShape(texts.size())
                        .addShape(dim))
                .addRawOutputContents(ByteString.copyFrom(buf.array()));
        long tokens = tokensForRows.applyAsLong(texts.size());
        if (tokens >= 0) {
            resp.putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(tokens).build());
        }
        return resp.build();
    }

    private ModelInferResponse rerank(ModelInferRequest request) {
        if (request.getInputsCount() != 2
                || !"query".equals(request.getInputs(0).getName())
                || !"passages".equals(request.getInputs(1).getName())) {
            throw invalid("rerank inputs are `query` + `passages`");
        }
        List<String> query = rows(request.getInputs(0));
        if (query.size() != 1) {
            throw invalid("input `query` must have 1 row");
        }
        List<String> passages = rows(request.getInputs(1));
        rerankBatches.add(passages.size());
        float[] scores = rerankSession.rerank(query.get(0), passages);
        ByteBuffer buf = ByteBuffer.allocate(scores.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float s : scores) {
            buf.putFloat(s);
        }
        return ModelInferResponse.newBuilder()
                .setModelName(request.getModelName())
                .addOutputs(InferOutputTensor.newBuilder()
                        .setName("scores")
                        .setDatatype("FP32")
                        .addShape(scores.length)
                        .addShape(1))
                .addRawOutputContents(ByteString.copyFrom(buf.array()))
                .build();
    }

    private static List<String> rows(InferInputTensor tensor) {
        if (!"BYTES".equals(tensor.getDatatype())
                || tensor.getShapeCount() != 1
                || tensor.getShape(0) != tensor.getContents().getBytesContentsCount()) {
            throw invalid("input `" + tensor.getName() + "` must be BYTES, rank 1, one element per row");
        }
        List<String> out = new ArrayList<>(tensor.getContents().getBytesContentsCount());
        for (ByteString raw : tensor.getContents().getBytesContentsList()) {
            out.add(raw.toString(StandardCharsets.UTF_8));
        }
        return out;
    }

    private static RuntimeException invalid(String message) {
        return Status.INVALID_ARGUMENT.withDescription(message).asRuntimeException();
    }
}
