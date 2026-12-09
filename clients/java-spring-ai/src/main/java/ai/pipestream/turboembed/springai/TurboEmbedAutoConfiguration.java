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
import org.springframework.boot.autoconfigure.condition.ConditionalOnExpression;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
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
    @ConditionalOnExpression(
            "!'${spring.ai.turboembed.bundle-path:}'.isEmpty() || "
                    + "( !'${spring.ai.turboembed.endpoint:}'.isEmpty() && !'${spring.ai.turboembed.model-name:}'.isEmpty() )")
    public TurboEmbedEmbeddingModel turboEmbedEmbeddingModel(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        if (props.getBundlePath() != null) {
            TurboSession session = TurboSession.open(props.getBundlePath());
            return TurboEmbedEmbeddingModel.inProcess(session, TurboEmbedOptions.DEFAULT, true);
        }
        ManagedGrpcChannel managed = channelProvider.getObject();
        return TurboEmbedEmbeddingModel.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(managed.channel()), null, props.getModelName(), 0);
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @ConditionalOnExpression(
            "!'${spring.ai.turboembed.rerank-bundle-path:}'.isEmpty() || "
                    + "( !'${spring.ai.turboembed.endpoint:}'.isEmpty() && !'${spring.ai.turboembed.rerank-model-name:}'.isEmpty() )")
    public TurboEmbedReranker turboEmbedReranker(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        if (props.getRerankBundlePath() != null) {
            TurboSession session = TurboSession.open(props.getRerankBundlePath());
            return TurboEmbedReranker.inProcess(session, TurboRerankOptions.DEFAULT, true);
        }
        ManagedGrpcChannel managed = channelProvider.getObject();
        return TurboEmbedReranker.remote(
                GRPCInferenceServiceGrpc.newBlockingStub(managed.channel()), props.getRerankModelName());
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    @ConditionalOnExpression(
            "!'${spring.ai.turboembed.bundle-path:}'.isEmpty() || "
                    + "( !'${spring.ai.turboembed.endpoint:}'.isEmpty() && !'${spring.ai.turboembed.model-name:}'.isEmpty() )")
    public TurboEmbedDocumentChunker turboEmbedDocumentChunker(
            TurboEmbedProperties props, ObjectProvider<ManagedGrpcChannel> channelProvider) {
        ManagedGrpcChannel managed = channelProvider.getIfAvailable();
        if (managed != null && props.getModelName() != null && !props.getModelName().isBlank()) {
            return TurboEmbedDocumentChunker.remote(
                    AnalysisServiceGrpc.newBlockingStub(managed.channel()), props.getModelName());
        }
        TurboAnalyzer analyzer = TurboAnalyzer.create(TurboAnalyzer.Config.forLanguage(props.getLanguage()));
        return TurboEmbedDocumentChunker.inProcess(
                analyzer, props.getMaxChunkChars(), props.getOverlapSentences(), true);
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
