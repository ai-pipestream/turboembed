package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboSession;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.InferTensorContents;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import io.grpc.ManagedChannel;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.AbstractEmbeddingModel;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.embedding.EmbeddingResponseMetadata;
import org.springframework.ai.chat.metadata.DefaultUsage;

/**
 * Spring AI {@link org.springframework.ai.embedding.EmbeddingModel} backed by either an in-process
 * {@link TurboSession} ({@code libturbo}) or a remote {@code turbo-kserve} gRPC stub.
 */
public final class TurboEmbedEmbeddingModel extends AbstractEmbeddingModel implements AutoCloseable {
    private final TurboSession session;
    private final TurboEmbedOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final ManagedChannel ownedChannel;
    private final String modelName;
    private final int knownDimension;
    private final Integer maxBatch;
    private volatile boolean closed;

    private TurboEmbedEmbeddingModel(
            TurboSession session,
            TurboEmbedOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            ManagedChannel ownedChannel,
            String modelName,
            int knownDimension,
            Integer maxBatch) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.ownedChannel = ownedChannel;
        this.modelName = modelName;
        this.knownDimension = knownDimension;
        this.maxBatch = maxBatch;
    }

    /** Creates an in-process embedding model over {@code session}. */
    public static TurboEmbedEmbeddingModel inProcess(
            TurboSession session, TurboEmbedOptions options, boolean ownsSession) {
        return inProcess(session, options, ownsSession, null);
    }

    /**
     * Creates an in-process embedding model over {@code session}. A non-null {@code maxBatch}
     * must be positive and caps each run, and a null one reads the limit from the session.
     */
    public static TurboEmbedEmbeddingModel inProcess(
            TurboSession session, TurboEmbedOptions options, boolean ownsSession, Integer maxBatch) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        if (maxBatch != null && maxBatch <= 0) {
            throw new IllegalArgumentException("maxBatch must be positive when given");
        }
        int dim = options.outputDim() > 0 ? options.outputDim() : session.modelInfo().dim();
        return new TurboEmbedEmbeddingModel(
                session, options, ownsSession, null, null, session.modelInfo().modelId(), dim, maxBatch);
    }

    /** Creates a remote embedding model calling {@code ModelInfer} on {@code stub}. */
    public static TurboEmbedEmbeddingModel remote(
            GRPCInferenceServiceBlockingStub stub, ManagedChannel ownedChannel, String modelName, int dimension) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        return new TurboEmbedEmbeddingModel(null, null, false, stub, ownedChannel, modelName, dimension, null);
    }

    private int inProcessMaxBatch() {
        if (maxBatch != null) {
            return maxBatch;
        }
        int limit = session.sessionMaxBatch();
        if (limit <= 0) {
            throw new IllegalStateException("session sessionMaxBatch must be positive, got " + limit);
        }
        return limit;
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        Objects.requireNonNull(request, "request");
        List<String> inputs = request.getInstructions();
        if (inputs == null || inputs.isEmpty()) {
            return new EmbeddingResponse(List.of(), new EmbeddingResponseMetadata(modelName, new DefaultUsage(0, 0, 0)));
        }
        if (session != null) {
            int limit = inProcessMaxBatch();
            List<Embedding> out = new ArrayList<>(inputs.size());
            for (int start = 0; start < inputs.size(); start += limit) {
                List<String> batch = inputs.subList(start, Math.min(start + limit, inputs.size()));
                float[][] rows = session.embed(batch, options);
                if (rows == null || rows.length != batch.size()) {
                    throw new IllegalStateException(
                            "Embedding session returned " + (rows == null ? "no" : rows.length) + " rows for "
                                    + batch.size() + " inputs");
                }
                for (float[] row : rows) {
                    out.add(new Embedding(row, out.size()));
                }
            }
            return new EmbeddingResponse(out, new EmbeddingResponseMetadata(modelName, new DefaultUsage(0, 0, 0)));
        }
        return callRemote(inputs);
    }

    @Override
    public float[] embed(Document document) {
        Objects.requireNonNull(document, "document");
        String text = document.getText();
        return embed(text == null ? "" : text);
    }

    @Override
    public int dimensions() {
        if (knownDimension > 0) {
            return knownDimension;
        }
        return super.dimensions();
    }

    public boolean isClosed() {
        return closed || (session != null && session.isClosed());
    }

    @Override
    public void close() {
        closed = true;
        if (ownsSession && session != null) {
            session.close();
        }
        if (ownedChannel != null) {
            ownedChannel.shutdown();
            try {
                if (!ownedChannel.awaitTermination(5, TimeUnit.SECONDS)) {
                    ownedChannel.shutdownNow();
                }
            } catch (InterruptedException e) {
                ownedChannel.shutdownNow();
                Thread.currentThread().interrupt();
            }
        }
    }

    private EmbeddingResponse callRemote(List<String> inputs) {
        InferTensorContents.Builder contents = InferTensorContents.newBuilder();
        for (String text : inputs) {
            contents.addBytesContents(ByteString.copyFrom(text, StandardCharsets.UTF_8));
        }
        InferInputTensor input = InferInputTensor.newBuilder()
                .setName("texts")
                .setDatatype("BYTES")
                .addShape(inputs.size())
                .setContents(contents)
                .build();
        ModelInferRequest.Builder req = ModelInferRequest.newBuilder()
                .setModelName(modelName)
                .addInputs(input);
        if (knownDimension > 0) {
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
        if (batch != inputs.size()) {
            throw new IllegalStateException(
                    "ModelInfer returned batch " + batch + " for " + inputs.size() + " inputs");
        }
        if (knownDimension > 0 && dim != knownDimension) {
            throw new IllegalStateException(
                    "ModelInfer returned dimension " + dim + " but the configured dimension is " + knownDimension);
        }
        byte[] raw = resp.getRawOutputContents(0).toByteArray();
        // Compared in values, in long: a server-given dimension must not wrap the product.
        if (raw.length % Float.BYTES != 0 || raw.length / Float.BYTES != (long) batch * dim) {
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
            embeddings.add(new Embedding(vector, row));
        }
        int tokens = 0;
        InferParameter tokensParam = resp.getParametersMap().get("input_tokens");
        if (tokensParam != null && tokensParam.hasInt64Param()) {
            tokens = Math.toIntExact(tokensParam.getInt64Param());
        }
        EmbeddingResponseMetadata metadata =
                new EmbeddingResponseMetadata(modelName, new DefaultUsage(tokens, 0, tokens));
        return new EmbeddingResponse(embeddings, metadata);
    }
}
