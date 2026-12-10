package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboEmbedOptions;
import ai.pipestream.turboembed.TurboRerankOptions;
import ai.pipestream.turboembed.TurboSession;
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
        if (isSet(props.getBundlePath())) {
            TurboSession session = TurboSession.open(props.getBundlePath());
            return TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, true);
        }
        ManagedGrpcChannel managed = channelProvider.getObject();
        return TurboEmbedEmbeddingModel.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(managed.channel()), null, props.getModelName(), 0);
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @Conditional(RerankerConfigured.class)
    public TurboEmbedReranker turboEmbedReranker(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        requireOne(props.getRerankBundlePath(), props.getRerankModelName(), "rerank-bundle-path", "rerank-model-name");
        if (isSet(props.getRerankBundlePath())) {
            TurboSession session = TurboSession.open(props.getRerankBundlePath());
            return TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, true);
        }
        ManagedGrpcChannel managed = channelProvider.getObject();
        return TurboEmbedReranker.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(managed.channel()), props.getRerankModelName());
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
