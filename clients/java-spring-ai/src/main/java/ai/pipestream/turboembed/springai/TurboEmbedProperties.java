package ai.pipestream.turboembed.springai;

import java.nio.file.Path;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Configuration properties under {@code spring.ai.turboembed.*} for in-process {@code libturbo}
 * bundles and remote {@code turbo-kserve} gRPC endpoints.
 */
@ConfigurationProperties(prefix = "spring.ai.turboembed")
public class TurboEmbedProperties {
    private boolean enabled = true;
    private Path bundlePath;
    private Path rerankBundlePath;
    private String endpoint;
    private String modelName;
    private String rerankModelName;
    private Path bearerTokenFile;
    private boolean plaintext = true;
    private String language = "en";
    private int maxChunkChars = 1000;
    private int overlapSentences = 0;
    private Integer maxBatch;
    private Integer rerankMaxBatch;

    public boolean isEnabled() {
        return enabled;
    }

    public void setEnabled(boolean enabled) {
        this.enabled = enabled;
    }

    public Path getBundlePath() {
        return bundlePath;
    }

    public void setBundlePath(Path bundlePath) {
        this.bundlePath = bundlePath;
    }

    public Path getRerankBundlePath() {
        return rerankBundlePath;
    }

    public void setRerankBundlePath(Path rerankBundlePath) {
        this.rerankBundlePath = rerankBundlePath;
    }

    public String getEndpoint() {
        return endpoint;
    }

    public void setEndpoint(String endpoint) {
        this.endpoint = endpoint;
    }

    public String getModelName() {
        return modelName;
    }

    public void setModelName(String modelName) {
        this.modelName = modelName;
    }

    public String getRerankModelName() {
        return rerankModelName;
    }

    public void setRerankModelName(String rerankModelName) {
        this.rerankModelName = rerankModelName;
    }

    public Path getBearerTokenFile() {
        return bearerTokenFile;
    }

    public void setBearerTokenFile(Path bearerTokenFile) {
        this.bearerTokenFile = bearerTokenFile;
    }

    public boolean isPlaintext() {
        return plaintext;
    }

    public void setPlaintext(boolean plaintext) {
        this.plaintext = plaintext;
    }

    public String getLanguage() {
        return language;
    }

    public void setLanguage(String language) {
        this.language = language;
    }

    public int getMaxChunkChars() {
        return maxChunkChars;
    }

    public void setMaxChunkChars(int maxChunkChars) {
        this.maxChunkChars = maxChunkChars;
    }

    public int getOverlapSentences() {
        return overlapSentences;
    }

    public void setOverlapSentences(int overlapSentences) {
        this.overlapSentences = overlapSentences;
    }

    /** Most inputs per embedding run; unset means the model's {@code max_batch}. */
    public Integer getMaxBatch() {
        return maxBatch;
    }

    public void setMaxBatch(Integer maxBatch) {
        this.maxBatch = maxBatch;
    }

    /** Most passages per rerank run; unset means the rerank model's {@code max_batch}. */
    public Integer getRerankMaxBatch() {
        return rerankMaxBatch;
    }

    public void setRerankMaxBatch(Integer rerankMaxBatch) {
        this.rerankMaxBatch = rerankMaxBatch;
    }
}
