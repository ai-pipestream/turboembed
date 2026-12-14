package ai.pipestream.turboembed.springai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import io.grpc.BindableService;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.concurrent.TimeUnit;

/** Repo fixtures, a loopback gRPC server, and a native rerank bundle built from the tiny test data. */
final class SpringAiTestSupport {
    private static final ObjectMapper JSON = new ObjectMapper();

    private SpringAiTestSupport() {}

    static Path repoRoot() {
        String configured = System.getProperty("turbo.repo.root");
        if (configured != null && !configured.isBlank()) {
            return Path.of(configured);
        }
        return Path.of("..").toAbsolutePath().normalize();
    }

    static Path tinyBundle() {
        return repoRoot().resolve("testdata/tiny-bert-bundle");
    }

    /**
     * Builds a native {@code TASK_RERANK} bundle in {@code dir} from {@code testdata/tiny-bert-bundle}
     * and {@code testdata/tiny-rerank-reference}, sealed for {@code maxBatch} pairs a run.
     */
    static Path createRerankBundle(Path dir, int maxBatch) throws IOException {
        Path tiny = tinyBundle();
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

        JsonNode cases = JSON.readTree(reference.resolve("cases.json").toFile());
        ((ObjectNode) manifest.get("reference")).set("cases", cases);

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
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    /** One in-process loopback gRPC server and a plaintext channel to it. */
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

        String target() {
            return "127.0.0.1:" + server.getPort();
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
}
