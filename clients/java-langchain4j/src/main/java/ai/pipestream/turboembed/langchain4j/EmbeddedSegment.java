package ai.pipestream.turboembed.langchain4j;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import java.util.Objects;

/**
 * One split {@link TextSegment} paired with its computed {@link Embedding}.
 *
 * @param segment   the document segment with preserved metadata and chunk offsets
 * @param embedding the embedding vector computed for {@code segment}
 */
public record EmbeddedSegment(TextSegment segment, Embedding embedding) {
    public EmbeddedSegment {
        Objects.requireNonNull(segment, "segment");
        Objects.requireNonNull(embedding, "embedding");
    }
}
