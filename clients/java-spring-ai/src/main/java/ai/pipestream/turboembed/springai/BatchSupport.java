package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboModelInfo;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
import io.grpc.Metadata;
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

    /**
     * Whether {@code e} is the server's capacity refusal: {@code OUT_OF_RANGE} carrying
     * {@code TURBO_E_CAPACITY} (turbo code 771), in its description or its {@code turbo-code}
     * trailer. Any other failure is not a batch limit problem and is never retried.
     */
    static boolean isCapacityRefusal(StatusRuntimeException e) {
        Status status = e.getStatus();
        if (status.getCode() != Status.Code.OUT_OF_RANGE) {
            return false;
        }
        String description = status.getDescription();
        if (description != null && description.contains("TURBO_E_CAPACITY")) {
            return true;
        }
        Metadata trailers = e.getTrailers();
        if (trailers == null) {
            return false;
        }
        String code = trailers.get(Metadata.Key.of("turbo-code", Metadata.ASCII_STRING_MARSHALLER));
        return "771".equals(code);
    }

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
     * The {@code max_batch} an in-process run may take: {@code opened}, or the session's own shape
     * when null. {@code TurboSession.modelInfo()} reports the model's limit, which is the
     * session's when it was opened at the model's shape; a session opened narrower ({@code
     * TurboSessionOptions.withShape}) names its own, so a non-null {@code opened} must be
     * positive and at most both the session's {@code sessionMaxBatch()} and the model's, and the
     * session read itself must be positive.
     */
    static int inProcessLimit(TurboModelInfo info, int sessionMaxBatch, Integer opened) {
        int model = info.maxBatch();
        if (model <= 0) {
            throw new IllegalStateException("session modelInfo maxBatch must be positive, got " + model);
        }
        if (sessionMaxBatch <= 0) {
            throw new IllegalStateException("session sessionMaxBatch must be positive, got " + sessionMaxBatch);
        }
        requirePositiveWhenGiven(opened, "maxBatch");
        if (opened != null && opened > model) {
            throw new IllegalArgumentException("maxBatch " + opened + " is over the model's max_batch " + model);
        }
        if (opened != null && opened > sessionMaxBatch) {
            throw new IllegalArgumentException(
                    "maxBatch " + opened + " is over the session's max_batch " + sessionMaxBatch);
        }
        return opened != null ? opened : sessionMaxBatch;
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
     * reports (the server's session limit, then the model's), read on the first call of more
     * than one row and kept. A server-read limit can be re-read after a capacity refusal,
     * because the server may have reloaded the model narrower under the same name. A configured
     * limit is the caller's and is never re-read. A server without {@code ModelMetadata} or
     * without either property states no limit, so the client refuses the call rather than
     * sending it unsplit.
     */
    static final class RemoteLimit {
        private final GRPCInferenceServiceBlockingStub stub;
        private final String modelName;
        private final boolean configured;
        private volatile int limit;

        RemoteLimit(GRPCInferenceServiceBlockingStub stub, String modelName, Integer configured) {
            requirePositiveWhenGiven(configured, "maxBatch");
            this.stub = stub;
            this.modelName = modelName;
            this.configured = configured != null;
            this.limit = configured != null ? configured : 0;
        }

        /** Whether the limit came from the server, so a capacity refusal may re-read it. */
        boolean canReread() {
            return !configured;
        }

        /** Forgets the cached limit and reads {@code ModelMetadata} again. */
        int reread() {
            synchronized (this) {
                limit = 0;
                limit = read();
                return limit;
            }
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
