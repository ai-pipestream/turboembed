package ai.pipestream.turboembed;

import com.google.protobuf.ByteString;
import inference.GRPCInferenceServiceGrpc;
import inference.GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub;
import inference.OpenInferenceGrpc.InferTensorContents;
import inference.OpenInferenceGrpc.ModelInferRequest;
import inference.OpenInferenceGrpc.ModelInferResponse;
import io.grpc.ManagedChannelBuilder;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;

/** The manual's ModelInfer call with the packaged Java stubs. */
public final class EmbeddingSmoke {
    private EmbeddingSmoke() {}

    static ModelInferResponse infer(GRPCInferenceServiceBlockingStub stub,
                                    String model, List<String> texts) {
        var contents = InferTensorContents.newBuilder();
        for (String text : texts) {
            contents.addBytesContents(ByteString.copyFromUtf8(text));
        }
        var tensor = ModelInferRequest.InferInputTensor.newBuilder()
                .setName("texts").setDatatype("BYTES").addShape(texts.size())
                .setContents(contents);
        var request = ModelInferRequest.newBuilder()
                .setModelName(model).addInputs(tensor).build();
        return stub.withDeadlineAfter(30, TimeUnit.SECONDS).modelInfer(request);
    }

    public static void main(String[] args) {
        if (args.length < 3) {
            throw new IllegalArgumentException("Pass the address, model and at least one text.");
        }
        String model = args[1];
        var texts = Arrays.asList(args).subList(2, args.length);
        var channel = ManagedChannelBuilder.forTarget(args[0]).usePlaintext().build();
        try {
            var answer = infer(GRPCInferenceServiceGrpc.newBlockingStub(channel), model, texts);
            var out = answer.getOutputs(0);
            var raw = answer.getRawOutputContents(0);
            long width = out.getShape(1);
            if (answer.getOutputsCount() != 1 || answer.getRawOutputContentsCount() != 1
                    || !out.getName().equals("vectors") || !out.getDatatype().equals("FP32")
                    || out.getShapeCount() != 2 || out.getShape(0) != texts.size()
                    || width < 1 || width > raw.size() || raw.size() != 4L * texts.size() * width) {
                throw new IllegalStateException("Expected one FP32 vector per text.");
            }
            float first = raw.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN).getFloat();
            System.out.printf(Locale.ROOT, "%s [%d, %d] first %.6f%n", model, texts.size(), width, first);
        } finally {
            channel.shutdownNow();
        }
    }
}
