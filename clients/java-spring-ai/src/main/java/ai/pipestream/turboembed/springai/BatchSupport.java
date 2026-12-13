package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboModelInfo;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Splits inputs into runs of at most a model's {@code max_batch} rows. The engine refuses a run
 * over the session's {@code max_batch} with {@code TURBO_E_CAPACITY}, in process and through
 * {@code turbo-kserve} alike, so the embedding model and the reranker cut what they are given.
 */
final class BatchSupport {
    private static final String SESSION_MAX_BATCH = "session_info.max_batch";
    private static final String MODEL_MAX_BATCH = "model_info.max_batch";
    private static final String INPUT_TOKENS = "input_tokens";

    private BatchSupport() {}

    /** Refuses a given limit that is not positive. A null limit means "find it out". */
    static void requirePositiveWhenGiven(Integer value, String name) {
        if (value != null && value <= 0) {
            throw new IllegalArgumentException(name + " must be positive when given: " + value);
        }
    }

    /** {@code items} cut into consecutive views of at most {@code maxBatch}, in order. */
    static <T> List<List<T>> runs(List<T> items, int maxBatch) {
        if (maxBatch <= 0) {
            throw new IllegalArgumentException("maxBatch must be positive: " + maxBatch);
        }
        int total = items.size();
        if (total <= maxBatch) {
            return List.of(items);
        }
        List<List<T>> out = new ArrayList<>((total - 1) / maxBatch + 1);
        for (int start = 0; start < total; start += maxBatch) {
            out.add(items.subList(start, Math.min(total, start + maxBatch)));
        }
        return out;
    }

    /**
     * The {@code max_batch} of an in-process session. {@code TurboSession.modelInfo()} reports the
     * model's limit, which is the session's when it was opened at the model's shape; a session
     * opened narrower ({@code TurboSessionOptions.withShape}) names its own, which may not exceed
     * the model's.
     */
    static int inProcessLimit(TurboModelInfo info, Integer opened) {
        int model = info.maxBatch();
        if (model <= 0) {
            throw new IllegalStateException("session modelInfo maxBatch must be positive, got " + model);
        }
        requirePositiveWhenGiven(opened, "maxBatch");
        if (opened != null && opened > model) {
            throw new IllegalArgumentException("maxBatch " + opened + " is over the model's max_batch " + model);
        }
        return opened != null ? opened : model;
    }

    /** Adds one run's {@code input_tokens} to {@code total}, refusing a count outside int range. */
    static long addInputTokens(long total, ModelInferResponse resp) {
        InferParameter param = resp.getParametersMap().get(INPUT_TOKENS);
        if (param == null || !param.hasInt64Param()) {
            return total;
        }
        long tokens = param.getInt64Param();
        if (tokens < 0 || tokens > Integer.MAX_VALUE - total) {
            throw new IllegalStateException("ModelInfer input_tokens out of range: " + tokens + " after " + total);
        }
        return total + tokens;
    }

    /**
     * A remote model's {@code max_batch}: the configured one, or else what {@code ModelMetadata}
     * reports (the server's session limit, then the model's), read once on the first call of more
     * than one row and kept. A server without {@code ModelMetadata} or without either property
     * states no limit, so the call is refused rather than sent unsplit.
     */
    static final class RemoteLimit {
        private final GRPCInferenceServiceBlockingStub stub;
        private final String modelName;
        private volatile int limit;

        RemoteLimit(GRPCInferenceServiceBlockingStub stub, String modelName, Integer configured) {
            requirePositiveWhenGiven(configured, "maxBatch");
            this.stub = stub;
            this.modelName = modelName;
            this.limit = configured != null ? configured : 0;
        }

        int forRows(int rows) {
            int known = limit;
            if (known > 0) {
                return known;
            }
            if (rows <= 1) {
                return 1;
            }
            synchronized (this) {
                if (limit == 0) {
                    limit = read();
                }
                return limit;
            }
        }

        private int read() {
            ModelMetadataResponse meta;
            try {
                meta = stub.modelMetadata(ModelMetadataRequest.newBuilder().setName(modelName).build());
            } catch (StatusRuntimeException e) {
                if (e.getStatus().getCode() == Status.Code.UNIMPLEMENTED) {
                    throw new IllegalStateException(
                            "ModelMetadata of model " + modelName + " is not implemented, so its max_batch is unknown", e);
                }
                throw e;
            }
            Map<String, String> properties = meta.getPropertiesMap();
            String key = properties.containsKey(SESSION_MAX_BATCH) ? SESSION_MAX_BATCH : MODEL_MAX_BATCH;
            String raw = properties.get(key);
            if (raw == null) {
                throw new IllegalStateException(
                        "ModelMetadata of model " + modelName + " carries neither " + SESSION_MAX_BATCH + " nor "
                                + MODEL_MAX_BATCH + ", so its max_batch is unknown");
            }
            int parsed;
            try {
                parsed = Integer.parseInt(raw.trim());
            } catch (NumberFormatException e) {
                throw new IllegalStateException(
                        "ModelMetadata " + key + " of model " + modelName + " is not an integer: " + raw, e);
            }
            if (parsed <= 0) {
                throw new IllegalStateException(
                        "ModelMetadata " + key + " of model " + modelName + " must be positive: " + parsed);
            }
            return parsed;
        }
    }
}
