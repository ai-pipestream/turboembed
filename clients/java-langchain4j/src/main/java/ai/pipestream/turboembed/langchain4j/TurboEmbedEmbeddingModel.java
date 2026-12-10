package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboSession;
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
    private static final String DATATYPE_BYTES = "BYTES";
    private static final String DATATYPE_FP32 = "FP32";
    private static final String PARAM_OUTPUT_DIM = "output_dim";
    private static final String PARAM_INPUT_TOKENS = "input_tokens";

    private final TurboSession session;
    private final TurboEmbedOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final String modelName;
    private final Integer knownDimension;

    private TurboEmbedEmbeddingModel(
            TurboSession session,
            TurboEmbedOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            String modelName,
            Integer knownDimension) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.modelName = modelName;
        this.knownDimension = knownDimension;
    }

    /** Creates an in-process embedding model over {@code session} (caller retains ownership). */
    public static TurboEmbedEmbeddingModel inProcess(TurboSession session) {
        return inProcess(session, TurboEmbedOptions.DEFAULT, false);
    }

    /** Creates an in-process embedding model over {@code session} with explicit embed options. */
    public static TurboEmbedEmbeddingModel inProcess(
            TurboSession session, TurboEmbedOptions options, boolean ownsSession) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        int dim = options.outputDim() > 0 ? options.outputDim() : session.modelInfo().dim();
        return new TurboEmbedEmbeddingModel(session, options, ownsSession, null, null, dim);
    }

    /** Creates a remote embedding model calling {@code ModelInfer} on {@code stub}. */
    public static TurboEmbedEmbeddingModel remote(GRPCInferenceServiceBlockingStub stub, String modelName) {
        return remote(stub, modelName, null);
    }

    /**
     * Creates a remote embedding model calling {@code ModelInfer} on {@code stub}. A non-null
     * {@code dimension} must be positive; it is sent on every call as the {@code output_dim}
     * parameter, verified against the response shape, and returned by {@link #dimension()} without
     * a probe call. A null {@code dimension} uses the model's native width.
     */
    public static TurboEmbedEmbeddingModel remote(
            GRPCInferenceServiceBlockingStub stub, String modelName, Integer dimension) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        if (dimension != null && dimension <= 0) {
            throw new IllegalArgumentException("dimension must be positive when given");
        }
        return new TurboEmbedEmbeddingModel(null, null, false, stub, modelName, dimension);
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
        if (session != null) {
            float[][] rows = session.embed(texts, options);
            if (rows.length != texts.size()) {
                throw new IllegalStateException(
                        "session returned " + rows.length + " embedding rows for " + texts.size() + " texts");
            }
            List<Embedding> embeddings = new ArrayList<>(rows.length);
            for (float[] row : rows) {
                embeddings.add(Embedding.from(row));
            }
            return Response.from(embeddings);
        }
        return embedRemote(texts);
    }

    @Override
    public int dimension() {
        if (knownDimension != null && knownDimension > 0) {
            return knownDimension;
        }
        return EmbeddingModel.super.dimension();
    }

    /**
     * Splits {@code document} with {@code splitter} and embeds every resulting segment in one
     * batched {@link #embedAll(List)} pass.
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

    private Response<List<Embedding>> embedRemote(List<String> texts) {
        InferTensorContents.Builder contents = InferTensorContents.newBuilder();
        for (String text : texts) {
            contents.addBytesContents(ByteString.copyFrom(text, StandardCharsets.UTF_8));
        }
        InferInputTensor input = InferInputTensor.newBuilder()
                .setName(INPUT_TEXTS)
                .setDatatype(DATATYPE_BYTES)
                .addShape(texts.size())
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
        ModelInferResponse resp = stub.modelInfer(req.build());
        if (resp.getOutputsCount() == 0 || resp.getRawOutputContentsCount() == 0) {
            throw new IllegalStateException("ModelInfer response contained no output tensor");
        }
        InferOutputTensor outTensor = resp.getOutputs(0);
        if (!OUTPUT_VECTORS.equals(outTensor.getName())
                || !DATATYPE_FP32.equals(outTensor.getDatatype())
                || outTensor.getShapeCount() != 2) {
            throw new IllegalStateException("Unexpected ModelInfer output: " + outTensor.getName() + " "
                    + outTensor.getDatatype() + " " + outTensor.getShapeList());
        }
        long rawBatch = outTensor.getShape(0);
        long rawDim = outTensor.getShape(1);
        if (rawDim <= 0 || rawDim > Integer.MAX_VALUE) {
            throw new IllegalStateException("ModelInfer output dimension out of range: " + rawDim);
        }
        if (rawBatch != texts.size()) {
            throw new IllegalStateException(
                    "ModelInfer returned batch " + rawBatch + " for " + texts.size() + " texts");
        }
        int batch = texts.size();
        int dim = (int) rawDim;
        if (knownDimension != null && dim != knownDimension) {
            throw new IllegalStateException(
                    "ModelInfer returned dimension " + dim + " but the configured dimension is " + knownDimension);
        }
        ByteString rawOutput = resp.getRawOutputContents(0);
        int rawLength = rawOutput.size();
        // Compare element counts in long so batch * dim * Float.BYTES cannot wrap 32-bit int.
        if (rawLength % Float.BYTES != 0 || rawLength / Float.BYTES != (long) batch * dim) {
            throw new IllegalStateException(
                    "Unexpected ModelInfer raw byte length " + rawLength + " for shape [" + batch + ", " + dim + "]");
        }
        ByteBuffer buf = rawOutput.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
        List<Embedding> embeddings = new ArrayList<>(batch);
        for (int row = 0; row < batch; row++) {
            float[] vector = new float[dim];
            for (int col = 0; col < dim; col++) {
                vector[col] = buf.getFloat();
            }
            embeddings.add(Embedding.from(vector));
        }
        InferParameter tokensParam = resp.getParametersMap().get(PARAM_INPUT_TOKENS);
        if (tokensParam != null && tokensParam.hasInt64Param()) {
            long rawTokens = tokensParam.getInt64Param();
            if (rawTokens < 0 || rawTokens > Integer.MAX_VALUE) {
                throw new IllegalStateException("ModelInfer input_tokens out of range: " + rawTokens);
            }
            return Response.from(embeddings, new TokenUsage((int) rawTokens));
        }
        return Response.from(embeddings);
    }
}
