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
     * {@code dimension} is sent on every call as the {@code output_dim} parameter, which truncates
     * the vectors of a model that supports it to that width, and {@link #dimension()} returns it
     * without a probe call. A null {@code dimension} leaves the model's native width.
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
                .setName("texts")
                .setDatatype("BYTES")
                .addShape(texts.size())
                .setContents(contents)
                .build();
        ModelInferRequest.Builder req = ModelInferRequest.newBuilder()
                .setModelName(modelName)
                .addInputs(input);
        if (knownDimension != null && knownDimension > 0) {
            req.putParameters(
                    "output_dim",
                    InferParameter.newBuilder().setInt64Param(knownDimension).build());
        }
        ModelInferResponse resp = stub.modelInfer(req.build());
        if (resp.getOutputsCount() == 0 || resp.getRawOutputContentsCount() == 0) {
            throw new IllegalStateException("ModelInfer response contained no output tensor");
        }
        InferOutputTensor outTensor = resp.getOutputs(0);
        if (!"vectors".equals(outTensor.getName())
                || !"FP32".equals(outTensor.getDatatype())
                || outTensor.getShapeCount() != 2) {
            throw new IllegalStateException("Unexpected ModelInfer output: " + outTensor.getName() + " "
                    + outTensor.getDatatype() + " " + outTensor.getShapeList());
        }
        int batch = Math.toIntExact(outTensor.getShape(0));
        int dim = Math.toIntExact(outTensor.getShape(1));
        if (dim <= 0) {
            throw new IllegalStateException("ModelInfer output dimension must be positive");
        }
        if (batch != texts.size()) {
            throw new IllegalStateException(
                    "ModelInfer returned batch " + batch + " for " + texts.size() + " texts");
        }
        byte[] raw = resp.getRawOutputContents(0).toByteArray();
        if (raw.length != batch * dim * Float.BYTES) {
            throw new IllegalStateException(
                    "Unexpected ModelInfer raw byte length " + raw.length + " for shape [" + batch + ", " + dim + "]");
        }
        ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        List<Embedding> embeddings = new ArrayList<>(batch);
        for (int row = 0; row < batch; row++) {
            float[] vector = new float[dim];
            for (int col = 0; col < dim; col++) {
                vector[col] = buf.getFloat();
            }
            embeddings.add(Embedding.from(vector));
        }
        InferParameter tokensParam = resp.getParametersMap().get("input_tokens");
        if (tokensParam != null && tokensParam.hasInt64Param()) {
            int tokens = Math.toIntExact(tokensParam.getInt64Param());
            return Response.from(embeddings, new TokenUsage(tokens));
        }
        return Response.from(embeddings);
    }
}
