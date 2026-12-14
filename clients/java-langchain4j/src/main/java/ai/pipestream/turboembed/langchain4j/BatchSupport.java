package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboSession;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
import io.grpc.Metadata;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Shared batching and {@code max_batch} resolution helpers for LangChain4j model adapters. */
final class BatchSupport {
    static final String DATATYPE_BYTES = "BYTES";
    static final String DATATYPE_FP32 = "FP32";

    private static final String SESSION_MAX_BATCH_KEY = "session_info.max_batch";
    private static final String MODEL_MAX_BATCH_KEY = "model_info.max_batch";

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

    static void requirePositiveWhenGiven(Integer value, String name) {
        if (value != null && value <= 0) {
            throw new IllegalArgumentException(name + " must be positive when given");
        }
    }

    static <T> List<List<T>> batches(List<T> items, int maxBatch) {
        if (maxBatch <= 0) {
            throw new IllegalArgumentException("maxBatch must be positive: " + maxBatch);
        }
        int total = items.size();
        if (total <= maxBatch) {
            return List.of(items);
        }
        List<List<T>> slices = new ArrayList<>((total - 1) / maxBatch + 1);
        for (int start = 0; start < total; ) {
            int end = start + Math.min(maxBatch, total - start);
            slices.add(items.subList(start, end));
            start = end;
        }
        return slices;
    }

    /**
     * Lazily resolves and caches the effective batch ceiling for an in-process or remote model.
     * A remote limit read from the server can be re-read after a capacity refusal, because the
     * server may have reloaded the model narrower under the same name. A configured limit is
     * the caller's and is never re-read.
     */
    static final class BatchLimitResolver {
        private final TurboSession session;
        private final GRPCInferenceServiceBlockingStub stub;
        private final String modelName;
        private final boolean configured;
        private volatile int resolvedMaxBatch;

        BatchLimitResolver(
                TurboSession session,
                GRPCInferenceServiceBlockingStub stub,
                String modelName,
                Integer configuredMaxBatch) {
            requirePositiveWhenGiven(configuredMaxBatch, "maxBatch");
            if (session != null) {
                // The shape is known here, so a bad read or a stated limit wider than it
                // refuses at construction instead of at the first wide call.
                int sessionMaxBatch = session.sessionMaxBatch();
                if (sessionMaxBatch <= 0) {
                    throw new IllegalStateException(
                            "session sessionMaxBatch must be positive, got " + sessionMaxBatch);
                }
                if (configuredMaxBatch != null && configuredMaxBatch > sessionMaxBatch) {
                    throw new IllegalArgumentException(
                            "maxBatch " + configuredMaxBatch + " is over the session's max_batch " + sessionMaxBatch);
                }
            }
            this.session = session;
            this.stub = stub;
            this.modelName = modelName;
            this.configured = configuredMaxBatch != null;
            this.resolvedMaxBatch = configuredMaxBatch != null ? configuredMaxBatch : 0;
        }

        /** Whether the limit came from the server, so a capacity refusal may re-read it. */
        boolean canReread() {
            return session == null && !configured;
        }

        /** Forgets the cached remote limit and reads {@code ModelMetadata} again. */
        int rereadMaxBatch() {
            synchronized (this) {
                resolvedMaxBatch = 0;
                int limit = readRemoteMaxBatch();
                resolvedMaxBatch = limit;
                return limit;
            }
        }

        int maxBatchFor(int itemCount) {
            int cached = resolvedMaxBatch;
            if (cached > 0) {
                return cached;
            }
            if (session == null && itemCount <= 1) {
                return 1;
            }
            synchronized (this) {
                if (resolvedMaxBatch > 0) {
                    return resolvedMaxBatch;
                }
                int limit = session != null ? readInProcessMaxBatch() : readRemoteMaxBatch();
                resolvedMaxBatch = limit;
                return limit;
            }
        }

        private int readInProcessMaxBatch() {
            // The session's own shape is the limit a run is refused over; the model's
            // maxBatch stays the answer for a session opened with the model's defaults.
            int maxBatch = session.sessionMaxBatch();
            if (maxBatch <= 0) {
                throw new IllegalStateException("session sessionMaxBatch must be positive, got " + maxBatch);
            }
            return maxBatch;
        }

        private int readRemoteMaxBatch() {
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
            String raw = properties.get(SESSION_MAX_BATCH_KEY);
            String key = SESSION_MAX_BATCH_KEY;
            if (raw == null) {
                raw = properties.get(MODEL_MAX_BATCH_KEY);
                key = MODEL_MAX_BATCH_KEY;
            }
            if (raw == null) {
                throw new IllegalStateException(
                        "ModelMetadata of model " + modelName + " carries neither " + SESSION_MAX_BATCH_KEY + " nor "
                                + MODEL_MAX_BATCH_KEY + ", so its max_batch is unknown");
            }
            int parsed;
            try {
                parsed = Integer.parseInt(raw.trim());
            } catch (NumberFormatException e) {
                throw new IllegalStateException(
                        "ModelMetadata " + key + " for model " + modelName + " is not a valid integer: " + raw, e);
            }
            if (parsed <= 0) {
                throw new IllegalStateException(
                        "ModelMetadata " + key + " for model " + modelName + " must be positive: " + parsed);
            }
            return parsed;
        }
    }
}
