package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
import ai.pipestream.turboembed.TurboSessionOptions;
import inference.GRPCInferenceServiceGrpc;
import io.grpc.CallOptions;
import io.grpc.Channel;
import io.grpc.ClientCall;
import io.grpc.ClientInterceptor;
import io.grpc.ForwardingClientCall;
import io.grpc.ManagedChannel;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Condition;
import org.springframework.context.annotation.ConditionContext;
import org.springframework.context.annotation.Conditional;
import org.springframework.core.env.Environment;
import org.springframework.core.type.AnnotatedTypeMetadata;
import turbo.result.v1.AnalysisServiceGrpc;

/**
 * Spring Boot auto-configuration wiring {@link TurboEmbedEmbeddingModel},
 * {@link TurboEmbedReranker}, and {@link TurboEmbedDocumentChunker} from
 * {@code spring.ai.turboembed.*}.
 */
@AutoConfiguration
@EnableConfigurationProperties(TurboEmbedProperties.class)
@ConditionalOnProperty(prefix = "spring.ai.turboembed", name = "enabled", havingValue = "true", matchIfMissing = true)
public class TurboEmbedAutoConfiguration {
    private static final String PREFIX = "spring.ai.turboembed.";
    private static final Metadata.Key<String> AUTHORIZATION_KEY =
            Metadata.Key.of("authorization", Metadata.ASCII_STRING_MARSHALLER);

    /** Shared managed gRPC channel when {@code spring.ai.turboembed.endpoint} is set. */
    public static final class ManagedGrpcChannel implements AutoCloseable {
        private final ManagedChannel channel;

        ManagedGrpcChannel(ManagedChannel channel) {
            this.channel = channel;
        }

        ManagedChannel channel() {
            return channel;
        }

        public boolean isShutdown() {
            return channel.isShutdown();
        }

        @Override
        public void close() {
            channel.shutdown();
            try {
                if (!channel.awaitTermination(5, TimeUnit.SECONDS)) {
                    channel.shutdownNow();
                }
            } catch (InterruptedException e) {
                channel.shutdownNow();
                Thread.currentThread().interrupt();
            }
        }
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @ConditionalOnProperty(prefix = "spring.ai.turboembed", name = "endpoint")
    public ManagedGrpcChannel turboEmbedGrpcChannel(TurboEmbedProperties props) throws IOException {
        NettyChannelBuilder builder = NettyChannelBuilder.forTarget(props.getEndpoint());
        if (props.isPlaintext()) {
            builder.usePlaintext();
        }
        Path tokenFile = props.getBearerTokenFile();
        if (tokenFile != null) {
            String token = Files.readString(tokenFile, StandardCharsets.UTF_8).trim();
            if (!token.isEmpty()) {
                builder.intercept(bearerInterceptor(token));
            }
        }
        return new ManagedGrpcChannel(builder.build());
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @Conditional(EmbeddingConfigured.class)
    public TurboEmbedEmbeddingModel turboEmbedEmbeddingModel(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        requireOne(props.getBundlePath(), props.getModelName(), "bundle-path", "model-name");
        Integer maxBatch = positiveWhenSet(props.getMaxBatch(), "max-batch");
        if (isSet(props.getBundlePath())) {
            TurboSession session = openSession(props.getBundlePath(), maxBatch);
            try {
                return TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, true, maxBatch);
            } catch (RuntimeException e) {
                session.close();
                throw e;
            }
        }
        ManagedGrpcChannel managed = channelProvider.getObject();
        return TurboEmbedEmbeddingModel.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(managed.channel()), null, props.getModelName(), 0, maxBatch);
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @Conditional(RerankerConfigured.class)
    public TurboEmbedReranker turboEmbedReranker(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        requireOne(props.getRerankBundlePath(), props.getRerankModelName(), "rerank-bundle-path", "rerank-model-name");
        Integer maxBatch = positiveWhenSet(props.getRerankMaxBatch(), "rerank-max-batch");
        if (isSet(props.getRerankBundlePath())) {
            TurboSession session = openSession(props.getRerankBundlePath(), maxBatch);
            try {
                return TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, true, maxBatch);
            } catch (RuntimeException e) {
                session.close();
                throw e;
            }
        }
        ManagedGrpcChannel managed = channelProvider.getObject();
        return TurboEmbedReranker.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(managed.channel()), props.getRerankModelName(), maxBatch);
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @Conditional(EmbeddingConfigured.class)
    public TurboEmbedDocumentChunker turboEmbedDocumentChunker(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        requireOne(props.getBundlePath(), props.getModelName(), "bundle-path", "model-name");
        if (!isSet(props.getBundlePath())) {
            ManagedGrpcChannel managed = channelProvider.getObject();
            return TurboEmbedDocumentChunker.remote(
                    AnalysisServiceGrpc.newBlockingStub(managed.channel()), props.getModelName());
        }
        TurboAnalyzer analyzer = TurboAnalyzer.create(TurboAnalyzer.Config.forLanguage(props.getLanguage()));
        return TurboEmbedDocumentChunker.inProcess(
                analyzer, props.getMaxChunkChars(), props.getOverlapSentences(), true);
    }

    /**
     * Refuses a model given both in-process and remote. The embedding model and the chunker would
     * otherwise pick different sides of the same setting.
     */
    private static void requireOne(Path bundlePath, String modelName, String pathKey, String nameKey) {
        if (isSet(bundlePath) && modelName != null && !modelName.isBlank()) {
            throw new IllegalStateException(
                    PREFIX + pathKey + " and " + PREFIX + nameKey + " name one model twice; set one of them");
        }
    }

    /**
     * Opens a bundle at the model's shape, or with {@code maxBatch} rows a run. The engine refuses
     * a {@code maxBatch} over the model's at open, so a bad setting fails at startup.
     */
    private static TurboSession openSession(Path bundle, Integer maxBatch) {
        if (maxBatch == null) {
            return TurboSession.open(bundle);
        }
        return TurboSession.open(bundle, TurboSessionOptions.DEFAULT.withShape(maxBatch, 0));
    }

    private static Integer positiveWhenSet(Integer value, String key) {
        if (value != null && value <= 0) {
            throw new IllegalStateException(PREFIX + key + " must be positive: " + value);
        }
        return value;
    }

    private static boolean isSet(Path path) {
        return path != null && !path.toString().isBlank();
    }

    private static boolean isSet(Environment env, String key) {
        String value = env.getProperty(PREFIX + key);
        return value != null && !value.isBlank();
    }

    /** An embedding model is configured: a local bundle, or an endpoint and a model name. */
    static final class EmbeddingConfigured implements Condition {
        @Override
        public boolean matches(ConditionContext context, AnnotatedTypeMetadata metadata) {
            Environment env = context.getEnvironment();
            return isSet(env, "bundle-path") || (isSet(env, "endpoint") && isSet(env, "model-name"));
        }
    }

    /** A reranker is configured: a local rerank bundle, or an endpoint and a rerank model name. */
    static final class RerankerConfigured implements Condition {
        @Override
        public boolean matches(ConditionContext context, AnnotatedTypeMetadata metadata) {
            Environment env = context.getEnvironment();
            return isSet(env, "rerank-bundle-path") || (isSet(env, "endpoint") && isSet(env, "rerank-model-name"));
        }
    }

    private static ClientInterceptor bearerInterceptor(String token) {
        String headerValue = "Bearer " + token;
        return new ClientInterceptor() {
            @Override
            public <ReqT, RespT> ClientCall<ReqT, RespT> interceptCall(
                    MethodDescriptor<ReqT, RespT> method, CallOptions callOptions, Channel next) {
                return new ForwardingClientCall.SimpleForwardingClientCall<>(next.newCall(method, callOptions)) {
                    @Override
                    public void start(Listener<RespT> responseListener, Metadata headers) {
                        headers.put(AUTHORIZATION_KEY, headerValue);
                        super.start(responseListener, headers);
                    }
                };
            }
        };
    }
}
