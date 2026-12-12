package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboModelInfo;
import ai.pipestream.turboembed.TurboSession;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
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

    /** Lazily resolves and caches the effective batch ceiling for an in-process or remote model. */
    static final class BatchLimitResolver {
        private final TurboSession session;
        private final GRPCInferenceServiceBlockingStub stub;
        private final String modelName;
        private volatile int resolvedMaxBatch;

        BatchLimitResolver(
                TurboSession session,
                GRPCInferenceServiceBlockingStub stub,
                String modelName,
                Integer configuredMaxBatch) {
            requirePositiveWhenGiven(configuredMaxBatch, "maxBatch");
            this.session = session;
            this.stub = stub;
            this.modelName = modelName;
            this.resolvedMaxBatch = configuredMaxBatch != null ? configuredMaxBatch : 0;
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
            TurboModelInfo info = session.modelInfo();
            if (info == null || info.maxBatch() <= 0) {
                throw new IllegalStateException(
                        "session modelInfo maxBatch must be positive, got "
                                + (info == null ? "null" : info.maxBatch()));
            }
            return info.maxBatch();
        }

        private int readRemoteMaxBatch() {
            ModelMetadataResponse meta;
            try {
                meta = stub.modelMetadata(ModelMetadataRequest.newBuilder().setName(modelName).build());
            } catch (StatusRuntimeException e) {
                if (e.getStatus().getCode() == Status.Code.UNIMPLEMENTED) {
                    return Integer.MAX_VALUE;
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
                return Integer.MAX_VALUE;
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
