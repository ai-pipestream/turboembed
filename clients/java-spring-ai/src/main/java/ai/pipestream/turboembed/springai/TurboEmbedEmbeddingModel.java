package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboModelInfo;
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
import io.grpc.StatusRuntimeException;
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
 *
 * <p>A call of more inputs than one run takes is cut into runs of the session's or the server's
 * {@code max_batch}, one {@code embed} or {@code ModelInfer} per run; the embeddings come back in
 * input order with their input index, and a remote call's token usage is the sum over its runs.
 */
public final class TurboEmbedEmbeddingModel extends AbstractEmbeddingModel implements AutoCloseable {
    private final TurboSession session;
    private final TurboEmbedOptions options;
    private final boolean ownsSession;
    private final GRPCInferenceServiceBlockingStub stub;
    private final ManagedChannel ownedChannel;
    private final String modelName;
    private final int knownDimension;
    private final int inProcessLimit;
    private final BatchSupport.RemoteLimit remoteLimit;
    private volatile boolean closed;

    private TurboEmbedEmbeddingModel(
            TurboSession session,
            TurboEmbedOptions options,
            boolean ownsSession,
            GRPCInferenceServiceBlockingStub stub,
            ManagedChannel ownedChannel,
            String modelName,
            int knownDimension,
            int inProcessLimit,
            BatchSupport.RemoteLimit remoteLimit) {
        this.session = session;
        this.options = options;
        this.ownsSession = ownsSession;
        this.stub = stub;
        this.ownedChannel = ownedChannel;
        this.modelName = modelName;
        this.knownDimension = knownDimension;
        this.inProcessLimit = inProcessLimit;
        this.remoteLimit = remoteLimit;
    }

    /**
     * Creates an in-process embedding model over {@code session}: a call is cut into runs of the
     * session's own {@code sessionMaxBatch()}, which a {@code withShape} session may have opened
     * narrower than the model's {@code max_batch}.
     */
    public static TurboEmbedEmbeddingModel inProcess(
            TurboSession session, TurboEmbedOptions options, boolean ownsSession) {
        return inProcess(session, options, ownsSession, null);
    }

    /**
     * Creates an in-process embedding model over {@code session}. A non-null {@code maxBatch} is
     * the {@code maxBatch} the session was opened with ({@code TurboSessionOptions.withShape}),
     * positive and at most the session's {@code sessionMaxBatch()} and the model's; a call is cut
     * into runs of it. Null means the session's own {@code sessionMaxBatch()}, which a {@code
     * withShape} session may have opened narrower than the model's.
     */
    public static TurboEmbedEmbeddingModel inProcess(
            TurboSession session, TurboEmbedOptions options, boolean ownsSession, Integer maxBatch) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(options, "options");
        TurboModelInfo info = session.modelInfo();
        int limit = BatchSupport.inProcessLimit(info, session.sessionMaxBatch(), maxBatch);
        int dim = options.outputDim() > 0 ? options.outputDim() : info.dim();
        return new TurboEmbedEmbeddingModel(session, options, ownsSession, null, null, info.modelId(), dim, limit, null);
    }

    /**
     * Creates a remote embedding model calling {@code ModelInfer} on {@code stub}. A call of more
     * than one input reads the model's {@code max_batch} from {@code ModelMetadata} and cuts
     * calls into runs of it. The limit is kept, and re-read once if a run meets a capacity refusal.
     */
    public static TurboEmbedEmbeddingModel remote(
            GRPCInferenceServiceBlockingStub stub, ManagedChannel ownedChannel, String modelName, int dimension) {
        return remote(stub, ownedChannel, modelName, dimension, null);
    }

    /**
     * Creates a remote embedding model calling {@code ModelInfer} on {@code stub}. A non-null
     * {@code maxBatch} must be positive; each {@code ModelInfer} carries at most that many inputs
     * and {@code ModelMetadata} is not called. Null reads the server's limit as {@link
     * #remote(GRPCInferenceServiceBlockingStub, ManagedChannel, String, int)} does.
     */
    public static TurboEmbedEmbeddingModel remote(
            GRPCInferenceServiceBlockingStub stub,
            ManagedChannel ownedChannel,
            String modelName,
            int dimension,
            Integer maxBatch) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        BatchSupport.RemoteLimit limit = new BatchSupport.RemoteLimit(stub, modelName, maxBatch);
        return new TurboEmbedEmbeddingModel(null, null, false, stub, ownedChannel, modelName, dimension, 0, limit);
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        Objects.requireNonNull(request, "request");
        List<String> inputs = request.getInstructions();
        if (inputs == null || inputs.isEmpty()) {
            return new EmbeddingResponse(List.of(), new EmbeddingResponseMetadata(modelName, new DefaultUsage(0, 0, 0)));
        }
        if (session != null) {
            return callInProcess(inputs);
        }
        return callRemote(inputs);
    }

    /** The most inputs one run carries; a remote model may read it from the server. */
    int batchLimit(int rows) {
        return session != null ? inProcessLimit : remoteLimit.forRows(rows);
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

    private EmbeddingResponse callInProcess(List<String> inputs) {
        List<Embedding> out = new ArrayList<>(inputs.size());
        for (List<String> run : BatchSupport.runs(inputs, inProcessLimit)) {
            float[][] rows = session.embed(run, options);
            if (rows == null || rows.length != run.size()) {
                throw new IllegalStateException("Embedding session returned "
                        + (rows == null ? "no" : rows.length) + " rows for " + run.size() + " inputs");
            }
            for (float[] row : rows) {
                out.add(new Embedding(row, out.size()));
            }
        }
        return new EmbeddingResponse(out, new EmbeddingResponseMetadata(modelName, new DefaultUsage(0, 0, 0)));
    }

    private EmbeddingResponse callRemote(List<String> inputs) {
        List<Embedding> embeddings = new ArrayList<>(inputs.size());
        long tokens = 0;
        int runDim = knownDimension;
        int limit = remoteLimit.forRows(inputs.size());
        boolean rereadDone = false;
        for (int start = 0; start < inputs.size(); ) {
            List<String> run = inputs.subList(start, Math.min(inputs.size(), start + limit));
            ModelInferResponse resp;
            try {
                resp = stub.modelInfer(inferRequest(run));
            } catch (StatusRuntimeException e) {
                // A server-read limit may be stale after a narrower reload: re-read it once
                // and retry this run cut to the new limit. A second refusal reaches the caller.
                if (rereadDone || run.size() <= 1 || !remoteLimit.canReread() || !BatchSupport.isCapacityRefusal(e)) {
                    throw e;
                }
                rereadDone = true;
                int fresh = remoteLimit.reread();
                if (fresh >= run.size()) {
                    throw e;
                }
                limit = fresh;
                continue;
            }
            int dim = readVectors(resp, run.size(), embeddings);
            if (runDim > 0 && dim != runDim) {
                throw new IllegalStateException(
                        "ModelInfer returned dimension " + dim + " after runs of dimension " + runDim);
            }
            runDim = dim;
            tokens = BatchSupport.addInputTokens(tokens, resp);
            start += run.size();
        }
        int total = (int) tokens;
        EmbeddingResponseMetadata metadata =
                new EmbeddingResponseMetadata(modelName, new DefaultUsage(total, 0, total));
        return new EmbeddingResponse(embeddings, metadata);
    }

    private ModelInferRequest inferRequest(List<String> run) {
        InferTensorContents.Builder contents = InferTensorContents.newBuilder();
        for (String text : run) {
            contents.addBytesContents(ByteString.copyFrom(text, StandardCharsets.UTF_8));
        }
        InferInputTensor input = InferInputTensor.newBuilder()
                .setName("texts")
                .setDatatype("BYTES")
                .addShape(run.size())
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
        return req.build();
    }

    /** Appends one run's vectors to {@code out}, numbered on from its size, and returns their width. */
    private int readVectors(ModelInferResponse resp, int runSize, List<Embedding> out) {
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
        if (batch != runSize) {
            throw new IllegalStateException("ModelInfer returned batch " + batch + " for " + runSize + " inputs");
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
        for (int row = 0; row < batch; row++) {
            float[] vector = new float[dim];
            for (int col = 0; col < dim; col++) {
                vector[col] = buf.getFloat();
            }
            out.add(new Embedding(vector, out.size()));
        }
        return dim;
    }
}
