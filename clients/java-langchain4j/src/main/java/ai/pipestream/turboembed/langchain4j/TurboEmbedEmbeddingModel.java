package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.langchain4j.BatchSupport.BatchLimitResolver;
import com.google.protobuf.ByteString;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.model.output.TokenUsage;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.InferParameter;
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
 * LangChain4j {@link EmbeddingModel} backed by either an in-process {@link TurboSession}
 * ({@code libturbo} via JNI or Panama) or a remote {@code turbo-kserve} gRPC stub.
 */
public final class TurboEmbedEmbeddingModel implements EmbeddingModel, AutoCloseable {
    private static final String INPUT_TEXTS = "texts";
    private static final String OUTPUT_VECTORS = "vectors";
    private static final String PARAM_OUTPUT_DIM = "output_dim";
    private static final String PARAM_INPUT_TOKENS = "input_tokens";

    private final TurboSession session;
    private final TurboEmbedOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final String modelName;
    private final Integer knownDimension;
    private final BatchLimitResolver batchLimitResolver;

    private TurboEmbedEmbeddingModel(
            TurboSession session,
            TurboEmbedOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            String modelName,
            Integer knownDimension,
            Integer maxBatch) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.modelName = modelName;
        this.knownDimension = knownDimension;
        this.batchLimitResolver = new BatchLimitResolver(session, stub, modelName, maxBatch);
    }

    /** Creates an in-process embedding model over {@code session} (caller retains ownership). */
    public static TurboEmbedEmbeddingModel inProcess(TurboSession session) {
        return inProcess(session, TurboEmbedOptions.DEFAULT, false);
    }

    /**
     * Creates an in-process embedding model over {@code session} with explicit embed options.
     * Runs are cut at the session's own {@code sessionMaxBatch()}, and a non-positive read of it
     * refuses at once.
     */
    public static TurboEmbedEmbeddingModel inProcess(
            TurboSession session, TurboEmbedOptions options, boolean ownsSession) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        int dim = options.outputDim() > 0 ? options.outputDim() : session.modelInfo().dim();
        return new TurboEmbedEmbeddingModel(session, options, ownsSession, null, null, dim, null);
    }

    /**
     * Creates a remote embedding model calling {@code ModelInfer} on {@code stub}.
     *
     * @param stub remote inference gRPC stub
     * @param modelName served model name
     * @return remote embedding model
     */
    public static TurboEmbedEmbeddingModel remote(GRPCInferenceServiceBlockingStub stub, String modelName) {
        return remote(stub, modelName, null, null);
    }

    /**
     * Creates a remote embedding model calling {@code ModelInfer} on {@code stub}. A non-null
     * {@code dimension} must be positive; it is sent on every call as the {@code output_dim}
     * parameter, verified against the response shape, and returned by {@link #dimension()} without
     * a probe call. A null {@code dimension} uses the model's native width.
     *
     * @param stub remote inference gRPC stub
     * @param modelName served model name
     * @param dimension optional Matryoshka output width, or null for the model's native width
     * @return remote embedding model
     */
    public static TurboEmbedEmbeddingModel remote(
            GRPCInferenceServiceBlockingStub stub, String modelName, Integer dimension) {
        return remote(stub, modelName, dimension, null);
    }

    /**
     * Creates a remote embedding model calling {@code ModelInfer} on {@code stub} with an optional
     * per-call batch ceiling. A non-null {@code dimension} must be positive and is sent as
     * {@code output_dim} on every call. A non-null {@code maxBatch} must be positive and caps each
     * {@code ModelInfer} call; when null, the client queries {@code ModelMetadata} for the server's
     * {@code session_info.max_batch} or {@code model_info.max_batch}.
     *
     * @param stub remote inference gRPC stub
     * @param modelName served model name
     * @param dimension optional Matryoshka output width, or null for the model's native width
     * @param maxBatch optional per-call batch limit, or null to discover from {@code ModelMetadata}
     * @return remote embedding model
     */
    public static TurboEmbedEmbeddingModel remote(
            GRPCInferenceServiceBlockingStub stub,
            String modelName,
            Integer dimension,
            Integer maxBatch) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        BatchSupport.requirePositiveWhenGiven(dimension, "dimension");
        BatchSupport.requirePositiveWhenGiven(maxBatch, "maxBatch");
        return new TurboEmbedEmbeddingModel(null, null, false, stub, modelName, dimension, maxBatch);
    }

    @Override
    public Response<List<Embedding>> embedAll(List<TextSegment> textSegments) {
        Objects.requireNonNull(textSegments, "textSegments");
        if (textSegments.isEmpty()) {
            return Response.from(List.of());
        }
        List<String> texts = new ArrayList<>(textSegments.size());
        for (TextSegment segment : textSegments) {
            Objects.requireNonNull(segment, "textSegment");
            texts.add(segment.text());
        }
        int maxBatch = batchLimitResolver.maxBatchFor(texts.size());
        return session != null ? embedInProcess(texts, maxBatch) : embedRemote(texts, maxBatch);
    }

    @Override
    public int dimension() {
        if (knownDimension != null && knownDimension > 0) {
            return knownDimension;
        }
        return EmbeddingModel.super.dimension();
    }

    /**
     * Splits {@code document} with {@code splitter} and embeds every resulting segment through
     * {@link #embedAll(List)}.
     *
     * @param document source document to split and embed
     * @param splitter splitter producing segments from {@code document}
     * @return split segments paired with their embeddings in input order
     */
    public List<EmbeddedSegment> embedDocument(Document document, DocumentSplitter splitter) {
        Objects.requireNonNull(document, "document");
        Objects.requireNonNull(splitter, "splitter");
        List<TextSegment> segments = splitter.split(document);
        if (segments.isEmpty()) {
            return List.of();
        }
        List<Embedding> embeddings = embedAll(segments).content();
        List<EmbeddedSegment> out = new ArrayList<>(segments.size());
        for (int i = 0; i < segments.size(); i++) {
            out.add(new EmbeddedSegment(segments.get(i), embeddings.get(i)));
        }
        return out;
    }

    @Override
    public void close() {
        if (ownsSession && session != null) {
            session.close();
        }
    }

    private Response<List<Embedding>> embedInProcess(List<String> texts, int maxBatch) {
        List<Embedding> embeddings = new ArrayList<>(texts.size());
        for (List<String> batch : BatchSupport.batches(texts, maxBatch)) {
            float[][] rows = session.embed(batch, options);
            if (rows == null || rows.length != batch.size()) {
                throw new IllegalStateException(
                        "session returned " + (rows == null ? "no" : rows.length) + " embedding rows for "
                                + batch.size() + " texts");
            }
            for (float[] row : rows) {
                if (row == null) {
                    throw new IllegalStateException("session returned null embedding row");
                }
                if (knownDimension != null && knownDimension > 0 && row.length != knownDimension) {
                    throw new IllegalStateException(
                            "session returned dimension " + row.length + " but expected " + knownDimension);
                }
                embeddings.add(Embedding.from(row));
            }
        }
        return Response.from(embeddings);
    }

    private Response<List<Embedding>> embedRemote(List<String> texts, int maxBatch) {
        List<Embedding> embeddings = new ArrayList<>(texts.size());
        Integer expectedDim = knownDimension;
        long totalInputTokens = 0L;
        boolean sawInputTokens = false;

        int limit = maxBatch;
        boolean rereadDone = false;
        for (int start = 0; start < texts.size(); ) {
            List<String> batch = texts.subList(start, Math.min(texts.size(), start + limit));
            ModelInferResponse resp;
            try {
                resp = inferRemoteBatch(batch);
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
                throw new IllegalStateException("ModelInfer response contained no output tensor");
            }
            InferOutputTensor outTensor = resp.getOutputs(0);
            if (!OUTPUT_VECTORS.equals(outTensor.getName())
                    || !BatchSupport.DATATYPE_FP32.equals(outTensor.getDatatype())
                    || outTensor.getShapeCount() != 2) {
                throw new IllegalStateException("Unexpected ModelInfer output: " + outTensor.getName() + " "
                        + outTensor.getDatatype() + " " + outTensor.getShapeList());
            }
            long rawBatch = outTensor.getShape(0);
            long rawDim = outTensor.getShape(1);
            if (rawDim <= 0 || rawDim > Integer.MAX_VALUE) {
                throw new IllegalStateException("ModelInfer output dimension out of range: " + rawDim);
            }
            if (rawBatch != batch.size()) {
                throw new IllegalStateException(
                        "ModelInfer returned batch " + rawBatch + " for " + batch.size() + " texts");
            }
            int batchSize = batch.size();
            int dim = (int) rawDim;
            if (knownDimension != null && dim != knownDimension) {
                throw new IllegalStateException(
                        "ModelInfer returned dimension " + dim + " but the configured dimension is " + knownDimension);
            }
            if (expectedDim != null && dim != expectedDim) {
                throw new IllegalStateException(
                        "ModelInfer returned inconsistent dimension " + dim + " after " + expectedDim);
            }
            expectedDim = dim;
            ByteString rawOutput = resp.getRawOutputContents(0);
            int rawLength = rawOutput.size();
            // Compare element counts in long so batch * dim * Float.BYTES cannot wrap 32-bit int.
            if (rawLength % Float.BYTES != 0 || rawLength / Float.BYTES != (long) batchSize * dim) {
                throw new IllegalStateException(
                        "Unexpected ModelInfer raw byte length " + rawLength + " for shape [" + batchSize + ", "
                                + dim + "]");
            }
            ByteBuffer buf = rawOutput.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
            for (int row = 0; row < batchSize; row++) {
                float[] vector = new float[dim];
                for (int col = 0; col < dim; col++) {
                    vector[col] = buf.getFloat();
                }
                embeddings.add(Embedding.from(vector));
            }
            InferParameter tokensParam = resp.getParametersMap().get(PARAM_INPUT_TOKENS);
            if (tokensParam != null && tokensParam.hasInt64Param()) {
                long rawTokens = tokensParam.getInt64Param();
                if (rawTokens < 0
                        || rawTokens > Integer.MAX_VALUE
                        || totalInputTokens > Integer.MAX_VALUE - rawTokens) {
                    throw new IllegalStateException("ModelInfer input_tokens out of range: " + rawTokens);
                }
                totalInputTokens += rawTokens;
                sawInputTokens = true;
            }
            start += batch.size();
        }
        return sawInputTokens
                ? Response.from(embeddings, new TokenUsage((int) totalInputTokens))
                : Response.from(embeddings);
    }

    private ModelInferResponse inferRemoteBatch(List<String> batch) {
        InferTensorContents.Builder contents = InferTensorContents.newBuilder();
        for (String text : batch) {
            contents.addBytesContents(ByteString.copyFrom(text, StandardCharsets.UTF_8));
        }
        InferInputTensor input = InferInputTensor.newBuilder()
                .setName(INPUT_TEXTS)
                .setDatatype(BatchSupport.DATATYPE_BYTES)
                .addShape(batch.size())
                .setContents(contents)
                .build();
        ModelInferRequest.Builder req = ModelInferRequest.newBuilder()
                .setModelName(modelName)
                .addInputs(input);
        if (knownDimension != null) {
            req.putParameters(
                    PARAM_OUTPUT_DIM,
                    InferParameter.newBuilder().setInt64Param(knownDimension).build());
        }
        return stub.modelInfer(req.build());
    }
}
