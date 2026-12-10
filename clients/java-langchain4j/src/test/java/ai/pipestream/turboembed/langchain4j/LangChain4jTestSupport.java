package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboModelInfo;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import com.google.protobuf.ByteString;
import inference.OpenInferenceGrpc.InferTensorContents;
import inference.OpenInferenceGrpc.ModelInferRequest.InferInputTensor;
import io.grpc.BindableService;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.Status;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.TimeUnit;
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

/** Shared loopback gRPC harness, stub session, and protobuf builders for LangChain4j adapter tests. */
final class LangChain4jTestSupport {
    private LangChain4jTestSupport() {}

    static Path repoRoot() {
        String configured = System.getProperty("turbo.repo.root");
        if (configured != null && !configured.isBlank()) {
            return Path.of(configured);
        }
        return Path.of("..").toAbsolutePath().normalize();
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
        private boolean closed;

        StubRerankSession(float[] scores) {
            this.scores = scores;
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
            return scores.clone();
        }

        @Override
        public TurboModelInfo modelInfo() {
            throw new UnsupportedOperationException();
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
