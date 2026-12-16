package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboModelInfo;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.TurboSessionOptions;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc;
import inference.OpenInferenceGrpc.InferParameter;
import inference.OpenInferenceGrpc.InferTensorContents;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import inference.OpenInferenceGrpc.ModelInferResponse;
import inference.OpenInferenceGrpc.ModelInferResponse.InferOutputTensor;
import inference.OpenInferenceGrpc.ModelMetadataRequest;
import inference.OpenInferenceGrpc.ModelMetadataResponse;
import io.grpc.BindableService;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.Status;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.function.ToDoubleFunction;
import java.util.function.ToLongFunction;
import turbo.result.v1.AnalysisServiceGrpc;
import turbo.result.v1.TurboAnalysis.AnalyzePipelineRequest;
import turbo.result.v1.TurboAnalysis.AnalyzeProgressiveEvent;
import turbo.result.v1.TurboAnalysis.TypedResultOptions;
import turbo.result.v1.TurboTypedAnnotations.ChunkAnnotation;
import turbo.result.v1.TurboTypedAnnotations.LayerWireStatus;
import turbo.result.v1.TurboTypedAnnotations.OffsetMode;
import turbo.result.v1.TurboTypedAnnotations.SpanFragment;
import turbo.result.v1.TurboTypedAnnotations.TypedAnnotation;
import turbo.result.v1.TurboTypedAnnotations.TypedLayer;

/** Shared loopback gRPC harness, stub session, rerank fixture builder, and protobuf builders. */
final class LangChain4jTestSupport {
    private static final ObjectMapper JSON = new ObjectMapper();

    private LangChain4jTestSupport() {}

    static Path repoRoot() {
        String configured = System.getProperty("turbo.repo.root");
        if (configured != null && !configured.isBlank()) {
            return Path.of(configured);
        }
        return Path.of("..").toAbsolutePath().normalize();
    }

    static TurboModelInfo stubModelInfo(TurboSessionOptions.Task task, int maxBatch) {
        return new TurboModelInfo(
                0,
                task,
                32,
                TurboEmbedOptions.Pooling.MEAN,
                TurboEmbedOptions.Normalize.L2,
                64,
                maxBatch,
                0,
                "stub-model",
                "1",
                "",
                "",
                "",
                "",
                "",
                List.of(),
                8,
                1);
    }

    /**
     * Builds a real native {@code TASK_RERANK} bundle in {@code dir} from
     * {@code testdata/tiny-bert-bundle} and {@code testdata/tiny-rerank-reference} with the
     * requested {@code maxBatch}.
     */
    static Path createTempRerankBundle(Path dir, int maxBatch) throws IOException {
        Path tiny = repoRoot().resolve("testdata/tiny-bert-bundle");
        Path reference = repoRoot().resolve("testdata/tiny-rerank-reference");
        Files.createDirectories(dir.resolve("weights"));
        Files.createDirectories(dir.resolve("reference"));

        ObjectNode manifest = (ObjectNode) JSON.readTree(tiny.resolve("manifest.json").toFile());
        manifest.remove("embed");
        manifest.put("task", "TASK_RERANK");

        ObjectNode rerank = manifest.putObject("rerank");
        rerank.put("max_seq", 32);
        rerank.put("max_batch", maxBatch);
        rerank.put("query_tokens", 8);
        rerank.put("pair_template", "PAIR_BERT");

        ObjectNode classifier = manifest.putObject("classifier");
        classifier.put("kind", "CLASSIFIER_SEQUENCE");
        classifier.putArray("labels").add("LABEL_0");

        ObjectNode artifact = (ObjectNode) manifest.withArray("artifacts").get(0);
        ArrayNode artifactFiles = artifact.putArray("files");
        artifactFiles.add("weights/model.safetensors");
        artifactFiles.add("weights/head.safetensors");
        ObjectNode tensorNames = (ObjectNode) artifact.get("tensor_names");
        tensorNames.put("pooler_weight", "bert.pooler.dense.weight");
        tensorNames.put("pooler_bias", "bert.pooler.dense.bias");
        tensorNames.put("classifier_weight", "classifier.weight");
        tensorNames.put("classifier_bias", "classifier.bias");

        JsonNode refCases = JSON.readTree(reference.resolve("cases.json").toFile());
        ((ObjectNode) manifest.get("reference")).set("cases", refCases);

        ArrayNode files = manifest.putArray("files");
        record BundleFile(Path src, String rel) {}
        List<BundleFile> entries = List.of(
                new BundleFile(tiny.resolve("tokenizer.json"), "tokenizer.json"),
                new BundleFile(tiny.resolve("weights/model.safetensors"), "weights/model.safetensors"),
                new BundleFile(reference.resolve("head.safetensors"), "weights/head.safetensors"),
                new BundleFile(reference.resolve("reference.safetensors"), "reference/reference.safetensors"));
        for (BundleFile entry : entries) {
            byte[] bytes = Files.readAllBytes(entry.src());
            Files.write(dir.resolve(entry.rel()), bytes);
            ObjectNode item = files.addObject();
            item.put("path", entry.rel());
            item.put("size", bytes.length);
            item.put("sha256", sha256Hex(bytes));
        }
        JSON.writerWithDefaultPrettyPrinter().writeValue(dir.resolve("manifest.json").toFile(), manifest);
        return dir;
    }

    private static String sha256Hex(byte[] bytes) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(bytes);
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    static TypedAnnotation chunkAnnotation(int level, int... spanPairs) {
        TypedAnnotation.Builder builder =
                TypedAnnotation.newBuilder().setChunk(ChunkAnnotation.newBuilder().setLevel(level).build());
        for (int i = 0; i < spanPairs.length; i += 2) {
            builder.addSpans(SpanFragment.newBuilder()
                    .setStart(spanPairs[i])
                    .setEnd(spanPairs[i + 1])
                    .build());
        }
        return builder.build();
    }

    static TypedLayer chunksLayer(TypedAnnotation... annotations) {
        return TypedLayer.newBuilder()
                .setId("turbo:chunks")
                .setStatus(LayerWireStatus.LAYER_WIRE_STATUS_OK)
                .addAllAnnotations(List.of(annotations))
                .build();
    }

    static TypedLayer chunksLayer(int start, int end) {
        return chunksLayer(chunkAnnotation(0, start, end));
    }

    static InferInputTensor inputTensor(String name, String datatype, long... shape) {
        InferInputTensor.Builder builder = InferInputTensor.newBuilder()
                .setName(name)
                .setDatatype(datatype)
                .setContents(InferTensorContents.newBuilder().addBytesContents(ByteString.copyFromUtf8("hello")));
        for (long dim : shape) {
            builder.addShape(dim);
        }
        return builder.build();
    }

    static AnalyzePipelineRequest utf16AnalyzeRequest(String model, List<String> steps) {
        return AnalyzePipelineRequest.newBuilder()
                .setText("Hello world.")
                .setModel(model)
                .addAllSteps(steps)
                .setOffsets(OffsetMode.OFFSET_MODE_UTF16)
                .setTypedResult(TypedResultOptions.newBuilder().setOffsets(OffsetMode.OFFSET_MODE_UTF16))
                .build();
    }

    record LoopbackGrpc(Server server, ManagedChannel channel) implements AutoCloseable {
        static LoopbackGrpc start(BindableService... services) throws IOException {
            NettyServerBuilder builder = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0));
            for (BindableService service : services) {
                builder.addService(service);
            }
            Server server = builder.build().start();
            ManagedChannel channel = NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                    .usePlaintext()
                    .build();
            return new LoopbackGrpc(server, channel);
        }

        @Override
        public void close() {
            channel.shutdownNow();
            server.shutdownNow();
            try {
                channel.awaitTermination(5, TimeUnit.SECONDS);
                server.awaitTermination(5, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    static class StubRerankSession implements TurboSession {
        private final float[] scores;
        private final int maxBatch;
        private final List<Integer> observedRerankBatches = new ArrayList<>();
        private boolean closed;

        StubRerankSession(float[] scores) {
            this(scores, 64);
        }

        StubRerankSession(float[] scores, int maxBatch) {
            this.scores = scores;
            this.maxBatch = maxBatch;
        }

        List<Integer> observedRerankBatches() {
            return Collections.unmodifiableList(observedRerankBatches);
        }

        @Override
        public float[][] embed(List<String> texts, TurboEmbedOptions options) {
            throw new UnsupportedOperationException();
        }

        @Override
        public byte[][] embedCodes(List<String> texts, TurboEmbedOptions options) {
            throw new UnsupportedOperationException();
        }

        @Override
        public float[] rerank(String query, List<String> passages, TurboRerankOptions options) {
            if (passages.size() > maxBatch) {
                throw new IllegalStateException(
                        "TURBO_E_CAPACITY: pair count " + passages.size() + " exceeds max_batch " + maxBatch);
            }
            observedRerankBatches.add(passages.size());
            if (scores != null) {
                return scores.clone();
            }
            float[] computed = new float[passages.size()];
            for (int i = 0; i < passages.size(); i++) {
                computed[i] = Float.parseFloat(passages.get(i).substring("passage-".length()));
            }
            return computed;
        }

        @Override
        public TurboModelInfo modelInfo() {
            return stubModelInfo(TurboSessionOptions.Task.RERANK, maxBatch);
        }

        @Override
        public int sessionMaxBatch() {
            return maxBatch;
        }

        @Override
        public boolean isClosed() {
            return closed;
        }

        @Override
        public void close() {
            closed = true;
        }
    }

    /**
     * Loopback {@code GRPCInferenceService} enforcing the real {@code turbo-kserve} wire
     * contracts and {@code max_batch} capacity limit.
     */
    static class FakeInferenceService extends GRPCInferenceServiceGrpc.GRPCInferenceServiceImplBase {
        private final int embedRows;
        private final float[][] fixedRows;
        private final List<String> expectedTexts;
        private final List<Integer> embedBatchSizes = Collections.synchronizedList(new ArrayList<>());
        private final List<Integer> rerankBatchSizes = Collections.synchronizedList(new ArrayList<>());
        private int maxBatch = 64;
        private int metadataCalls;
        private boolean unimplementedMetadata;
        private Map<String, String> customMetadataProperties;
        private boolean omitInputTokens;
        private Function<String, float[]> embedEncoder;
        private ToDoubleFunction<String> rerankScoreEncoder;
        private ToLongFunction<Integer> batchTokensCalculator;
        private long scriptedShapeRows = -1;
        private long scriptedShapeDim = -1;
        private byte[] scriptedRawBytes;
        private Long seenOutputDim;

        FakeInferenceService() {
            this(-1, null, null);
        }

        FakeInferenceService(int embedRows) {
            this(embedRows, null, null);
        }

        /** Answers embed with {@code rows}, and only for {@code texts} in that order. */
        FakeInferenceService(List<String> texts, float[][] rows) {
            this(-1, rows, texts);
        }

        private FakeInferenceService(int embedRows, float[][] fixedRows, List<String> expectedTexts) {
            this.embedRows = embedRows;
            this.fixedRows = fixedRows;
            this.expectedTexts = expectedTexts;
        }

        FakeInferenceService withMaxBatch(int maxBatch) {
            this.maxBatch = maxBatch;
            return this;
        }

        FakeInferenceService withUnimplementedMetadata(boolean unimplementedMetadata) {
            this.unimplementedMetadata = unimplementedMetadata;
            return this;
        }

        FakeInferenceService withCustomMetadataProperties(Map<String, String> customMetadataProperties) {
            this.customMetadataProperties = customMetadataProperties;
            return this;
        }

        FakeInferenceService withOmitInputTokens(boolean omitInputTokens) {
            this.omitInputTokens = omitInputTokens;
            return this;
        }

        FakeInferenceService withEmbedEncoder(Function<String, float[]> embedEncoder) {
            this.embedEncoder = embedEncoder;
            return this;
        }

        FakeInferenceService withRerankScoreEncoder(ToDoubleFunction<String> rerankScoreEncoder) {
            this.rerankScoreEncoder = rerankScoreEncoder;
            return this;
        }

        FakeInferenceService withBatchTokensCalculator(ToLongFunction<Integer> batchTokensCalculator) {
            this.batchTokensCalculator = batchTokensCalculator;
            return this;
        }

        List<Integer> embedBatchSizes() {
            return List.copyOf(embedBatchSizes);
        }

        List<Integer> rerankBatchSizes() {
            return List.copyOf(rerankBatchSizes);
        }

        int metadataCalls() {
            return metadataCalls;
        }

        Long seenOutputDim() {
            return seenOutputDim;
        }

        void scriptEmbedResponse(long shapeRows, long shapeDim, byte[] rawBytes) {
            this.scriptedShapeRows = shapeRows;
            this.scriptedShapeDim = shapeDim;
            this.scriptedRawBytes = rawBytes;
        }

        void clearScriptedResponse() {
            this.scriptedShapeRows = -1;
            this.scriptedShapeDim = -1;
            this.scriptedRawBytes = null;
        }

        @Override
        public void modelMetadata(
                ModelMetadataRequest request, StreamObserver<ModelMetadataResponse> responseObserver) {
            metadataCalls++;
            if (unimplementedMetadata) {
                responseObserver.onError(Status.UNIMPLEMENTED.withDescription("no metadata").asRuntimeException());
                return;
            }
            ModelMetadataResponse.Builder resp =
                    ModelMetadataResponse.newBuilder().setName(request.getName());
            if (customMetadataProperties != null) {
                resp.putAllProperties(customMetadataProperties);
            } else {
                resp.putProperties("session_info.max_batch", Integer.toString(maxBatch));
                resp.putProperties("model_info.max_batch", Integer.toString(maxBatch));
            }
            responseObserver.onNext(resp.build());
            responseObserver.onCompleted();
        }

        /** What the real turbo-kserve refuses, so this fake holds the client to that contract. */
        private static String rerankWireError(ModelInferRequest request) {
            if (!request.getParametersMap().isEmpty()) {
                return "unexpected rerank parameters: " + request.getParametersMap().keySet();
            }
            InferInputTensor query = null;
            InferInputTensor passages = null;
            for (InferInputTensor input : request.getInputsList()) {
                if (!"BYTES".equals(input.getDatatype())) {
                    return "input `" + input.getName() + "` is " + input.getDatatype() + "; it takes BYTES";
                }
                if (input.getShapeCount() != 1) {
                    return "input `" + input.getName() + "` has rank " + input.getShapeCount() + "; it takes rank 1";
                }
                switch (input.getName()) {
                    case "query" -> {
                        if (query != null) {
                            return "input `query` is given more than once";
                        }
                        query = input;
                    }
                    case "passages" -> {
                        if (passages != null) {
                            return "input `passages` is given more than once";
                        }
                        passages = input;
                    }
                    default -> {
                        return "input `" + input.getName() + "`: rerank inputs are `query` + `passages`";
                    }
                }
            }
            if (query == null || passages == null) {
                return "rerank request requires `query` + `passages`";
            }
            if (query.getShape(0) != 1 || query.getContents().getBytesContentsCount() != 1) {
                return "input `query` must have 1 row";
            }
            if (passages.getShape(0) <= 0 || passages.getContents().getBytesContentsCount() != passages.getShape(0)) {
                return "input `passages` is shaped [" + passages.getShape(0) + "] and has "
                        + passages.getContents().getBytesContentsCount() + " elements";
            }
            return null;
        }

        /** What the real turbo-kserve's embed task refuses, so this fake holds the client to that contract. */
        private static String embedWireError(ModelInferRequest request) {
            if (request.getInputsCount() != 1 || !"texts".equals(request.getInputs(0).getName())) {
                return "embed requests give one `texts` input";
            }
            InferInputTensor texts = request.getInputs(0);
            if (!"BYTES".equals(texts.getDatatype())) {
                return "input `texts` is " + texts.getDatatype() + "; it takes BYTES";
            }
            if (texts.getShapeCount() != 1) {
                return "input `texts` has rank " + texts.getShapeCount() + "; it takes rank 1";
            }
            if (texts.getShape(0) < 0 || texts.getContents().getBytesContentsCount() != texts.getShape(0)) {
                return "input `texts` is shaped [" + texts.getShape(0) + "] and has "
                        + texts.getContents().getBytesContentsCount() + " elements";
            }
            for (var entry : request.getParametersMap().entrySet()) {
                if (!"output_dim".equals(entry.getKey())) {
                    return "parameter `" + entry.getKey() + "` is not supported by this embed fake";
                }
                InferParameter param = entry.getValue();
                if (!param.hasInt64Param()
                        || param.getInt64Param() <= 0
                        || param.getInt64Param() > Integer.MAX_VALUE) {
                    return "parameter `output_dim` takes a positive int64_param";
                }
            }
            return null;
        }

        @Override
        public void modelInfer(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            if ("tiny-rerank".equals(request.getModelName())) {
                handleRerank(request, responseObserver);
                return;
            }
            handleEmbed(request, responseObserver);
        }

        private void handleRerank(
                ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            String wireError = rerankWireError(request);
            if (wireError != null) {
                responseObserver.onError(Status.INVALID_ARGUMENT.withDescription(wireError).asRuntimeException());
                return;
            }
            InferInputTensor query = null;
            InferInputTensor passages = null;
            for (InferInputTensor input : request.getInputsList()) {
                if ("query".equals(input.getName())) {
                    query = input;
                } else if ("passages".equals(input.getName())) {
                    passages = input;
                }
            }
            if (query.getContents().getBytesContents(0).isEmpty()) {
                responseObserver.onError(
                        Status.INVALID_ARGUMENT.withDescription("query cannot be empty").asRuntimeException());
                return;
            }
            int passageCount = passages.getContents().getBytesContentsCount();
            // Record what was sent before any refusal, so refused runs stay visible.
            rerankBatchSizes.add(passageCount);
            for (ByteString passage : passages.getContents().getBytesContentsList()) {
                if ("refuse".equals(passage.toStringUtf8())) {
                    responseObserver.onError(Status.INVALID_ARGUMENT
                            .withDescription("candidate list refused")
                            .asRuntimeException());
                    return;
                }
            }
            if (passageCount > maxBatch) {
                responseObserver.onError(Status.OUT_OF_RANGE
                        .withDescription("TURBO_E_CAPACITY: batch of " + passageCount + " exceeds max_batch " + maxBatch)
                        .asRuntimeException());
                return;
            }
            float[] scoreValues = new float[passageCount];
            if (rerankScoreEncoder != null) {
                for (int i = 0; i < passageCount; i++) {
                    String text = passages.getContents().getBytesContents(i).toStringUtf8();
                    scoreValues[i] = (float) rerankScoreEncoder.applyAsDouble(text);
                }
            } else if (passageCount == 2) {
                scoreValues[0] = 0.125f;
                scoreValues[1] = 0.875f;
            } else {
                for (int i = 0; i < passageCount; i++) {
                    scoreValues[i] = (i + 1) * 0.1f;
                }
            }
            byte[] bytes = floatsToLittleEndian(scoreValues);
            ModelInferResponse resp = ModelInferResponse.newBuilder()
                    .setModelName("tiny-rerank")
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName("scores")
                            .setDatatype("FP32")
                            .addShape(passageCount)
                            .addShape(1)
                            .build())
                    .addRawOutputContents(ByteString.copyFrom(bytes))
                    .putParameters("query_tokens", InferParameter.newBuilder().setInt64Param(5).build())
                    .build();
            responseObserver.onNext(resp);
            responseObserver.onCompleted();
        }

        private void handleEmbed(ModelInferRequest request, StreamObserver<ModelInferResponse> responseObserver) {
            String embedWireError = embedWireError(request);
            if (embedWireError != null) {
                responseObserver.onError(Status.INVALID_ARGUMENT.withDescription(embedWireError).asRuntimeException());
                return;
            }
            InferParameter outputDimParam = request.getParametersMap().get("output_dim");
            seenOutputDim = outputDimParam != null ? outputDimParam.getInt64Param() : null;
            if (scriptedRawBytes != null) {
                ModelInferResponse.Builder scripted = ModelInferResponse.newBuilder()
                        .setModelName(request.getModelName())
                        .addOutputs(InferOutputTensor.newBuilder()
                                .setName("vectors")
                                .setDatatype("FP32")
                                .addShape(scriptedShapeRows)
                                .addShape(scriptedShapeDim)
                                .build())
                        .addRawOutputContents(ByteString.copyFrom(scriptedRawBytes));
                if (!omitInputTokens) {
                    scripted.putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(7).build());
                }
                responseObserver.onNext(scripted.build());
                responseObserver.onCompleted();
                return;
            }
            int requestedRows = request.getInputs(0).getContents().getBytesContentsCount();
            // Record what was sent before any refusal, so refused runs stay visible.
            embedBatchSizes.add(requestedRows);
            if (requestedRows > maxBatch) {
                responseObserver.onError(Status.OUT_OF_RANGE
                        .withDescription(
                                "TURBO_E_CAPACITY: " + requestedRows + " texts is over the session's max_batch "
                                        + maxBatch)
                        .asRuntimeException());
                return;
            }

            int rows;
            int dim;
            float[] values;
            if (fixedRows != null) {
                if (expectedTexts.size() != requestedRows) {
                    responseObserver.onError(Status.INVALID_ARGUMENT
                            .withDescription("texts row count does not match the fixture")
                            .asRuntimeException());
                    return;
                }
                for (int i = 0; i < expectedTexts.size(); i++) {
                    String got = request.getInputs(0)
                            .getContents()
                            .getBytesContents(i)
                            .toString(StandardCharsets.UTF_8);
                    if (!expectedTexts.get(i).equals(got)) {
                        responseObserver.onError(Status.INVALID_ARGUMENT
                                .withDescription("texts[" + i + "] is not the fixture")
                                .asRuntimeException());
                        return;
                    }
                }
                rows = fixedRows.length;
                dim = fixedRows[0].length;
                values = new float[rows * dim];
                for (int r = 0; r < rows; r++) {
                    System.arraycopy(fixedRows[r], 0, values, r * dim, dim);
                }
            } else if (embedEncoder != null) {
                rows = requestedRows;
                float[] firstVec = embedEncoder.apply(
                        request.getInputs(0).getContents().getBytesContents(0).toStringUtf8());
                dim = firstVec.length;
                values = new float[rows * dim];
                System.arraycopy(firstVec, 0, values, 0, dim);
                for (int r = 1; r < rows; r++) {
                    String text = request.getInputs(0).getContents().getBytesContents(r).toStringUtf8();
                    float[] vec = embedEncoder.apply(text);
                    System.arraycopy(vec, 0, values, r * dim, dim);
                }
            } else {
                rows = embedRows >= 0 ? embedRows : Math.toIntExact(request.getInputs(0).getShape(0));
                dim = 2;
                values = new float[rows * dim];
                for (int r = 0; r < rows; r++) {
                    values[r * dim] = r % 2 == 0 ? 1.0f : 0.25f;
                    values[r * dim + 1] = r % 2 == 0 ? -0.5f : 0.75f;
                }
            }
            ModelInferResponse.Builder resp = ModelInferResponse.newBuilder()
                    .setModelName(request.getModelName())
                    .addOutputs(InferOutputTensor.newBuilder()
                            .setName("vectors")
                            .setDatatype("FP32")
                            .addShape(rows)
                            .addShape(dim)
                            .build())
                    .addRawOutputContents(ByteString.copyFrom(floatsToLittleEndian(values)));
            if (!omitInputTokens) {
                long tokens = batchTokensCalculator != null ? batchTokensCalculator.applyAsLong(requestedRows) : 7L;
                resp.putParameters("input_tokens", InferParameter.newBuilder().setInt64Param(tokens).build());
            }
            responseObserver.onNext(resp.build());
            responseObserver.onCompleted();
        }

        private static byte[] floatsToLittleEndian(float... values) {
            ByteBuffer buf = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : values) {
                buf.putFloat(v);
            }
            return buf.array();
        }
    }

    /** A server that refuses the pipeline the way planning does, before any event. */
    static final class RefusingAnalysisService extends AnalysisServiceGrpc.AnalysisServiceImplBase {
        @Override
        public void analyzeDocumentProgressive(
                AnalyzePipelineRequest request, StreamObserver<AnalyzeProgressiveEvent> responseObserver) {
            responseObserver.onError(
                    Status.FAILED_PRECONDITION.withDescription("pipeline refused").asRuntimeException());
        }
    }
}
