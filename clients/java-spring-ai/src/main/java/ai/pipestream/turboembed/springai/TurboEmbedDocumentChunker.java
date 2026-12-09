package ai.pipestream.turboembed.springai;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboSpanData;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import org.springframework.ai.document.Document;
import turbo.result.v1.AnalysisServiceGrpc.AnalysisServiceBlockingStub;
import turbo.result.v1.TurboAnalysis.AnalyzePipelineRequest;
import turbo.result.v1.TurboAnalysis.AnalyzeProgressiveEvent;
import turbo.result.v1.TurboAnalysis.TypedResultOptions;
import turbo.result.v1.TurboTypedAnnotations.OffsetMode;
import turbo.result.v1.TurboTypedAnnotations.SpanFragment;
import turbo.result.v1.TurboTypedAnnotations.TypedAnnotation;
import turbo.result.v1.TurboTypedAnnotations.TypedDocumentResult;
import turbo.result.v1.TurboTypedAnnotations.TypedLayer;

/**
 * Spring AI {@link Document} chunker backed by either remote {@code AnalyzeDocumentProgressive}
 * ({@code turbo:chunker}, UTF-16 offsets) or an in-process {@link TurboAnalyzer} sentence packer.
 */
public final class TurboEmbedDocumentChunker implements AutoCloseable {
    public static final String META_CHUNK_INDEX = "chunk_index";
    public static final String META_CHUNK_START = "chunk_start";
    public static final String META_CHUNK_END = "chunk_end";

    private final TurboAnalyzer analyzer;
    private final boolean ownsAnalyzer;
    private final int maxChunkChars;
    private final int overlapSentences;
    private final AnalysisServiceBlockingStub stub;
    private final String modelName;

    private TurboEmbedDocumentChunker(
            TurboAnalyzer analyzer,
            boolean ownsAnalyzer,
            int maxChunkChars,
            int overlapSentences,
            AnalysisServiceBlockingStub stub,
            String modelName) {
        this.analyzer = analyzer;
        this.ownsAnalyzer = ownsAnalyzer;
        this.maxChunkChars = maxChunkChars;
        this.overlapSentences = overlapSentences;
        this.stub = stub;
        this.modelName = modelName;
    }

    public static TurboEmbedDocumentChunker inProcess(
            TurboAnalyzer analyzer, int maxChunkChars, int overlapSentences, boolean ownsAnalyzer) {
        Objects.requireNonNull(analyzer, "analyzer");
        if (maxChunkChars <= 0) {
            throw new IllegalArgumentException("maxChunkChars must be positive");
        }
        if (overlapSentences < 0) {
            throw new IllegalArgumentException("overlapSentences must be non-negative");
        }
        return new TurboEmbedDocumentChunker(analyzer, ownsAnalyzer, maxChunkChars, overlapSentences, null, null);
    }

    public static TurboEmbedDocumentChunker remote(AnalysisServiceBlockingStub stub, String modelName) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        return new TurboEmbedDocumentChunker(null, false, 0, 0, stub, modelName);
    }

    /** Splits {@code document} into chunk {@link Document}s with preserved metadata and UTF-16 offsets. */
    public List<Document> chunk(Document document) {
        Objects.requireNonNull(document, "document");
        String text = document.getText();
        if (text == null || text.isEmpty()) {
            return List.of();
        }
        return analyzer != null ? chunkInProcess(document, text) : chunkRemote(document, text);
    }

    @Override
    public void close() {
        if (ownsAnalyzer && analyzer != null) {
            analyzer.close();
        }
    }

    private List<Document> chunkInProcess(Document document, String text) {
        List<TurboSpanData> sentences = analyzer.detectSentencesCopied(text);
        if (sentences.isEmpty()) {
            return List.of(chunkOf(document, text, 0, 0, text.length()));
        }
        List<Document> out = new ArrayList<>();
        int i = 0;
        while (i < sentences.size()) {
            TurboSpanData.CoordinateRange firstRange = sentences.get(i).sourceRange().orElseThrow();
            int start = Math.toIntExact(firstRange.utf16Start());
            int end = Math.toIntExact(firstRange.utf16End());
            int j = i + 1;
            while (j < sentences.size()) {
                int nextEnd = Math.toIntExact(sentences.get(j).sourceRange().orElseThrow().utf16End());
                if (nextEnd - start > maxChunkChars) {
                    break;
                }
                end = nextEnd;
                j++;
            }
            out.add(chunkOf(document, text.substring(start, end), out.size(), start, end));
            if (j >= sentences.size()) {
                break;
            }
            i = Math.max(i + 1, j - overlapSentences);
        }
        return out;
    }

    private List<Document> chunkRemote(Document document, String text) {
        AnalyzePipelineRequest req = AnalyzePipelineRequest.newBuilder()
                .setText(text)
                .setModel(modelName)
                .addSteps("turbo:chunker")
                .setOffsets(OffsetMode.OFFSET_MODE_UTF16)
                .setTypedResult(TypedResultOptions.newBuilder()
                        .setOffsets(OffsetMode.OFFSET_MODE_UTF16)
                        .build())
                .build();
        Iterator<AnalyzeProgressiveEvent> events = stub.analyzeDocumentProgressive(req);
        TypedDocumentResult typed = null;
        while (events.hasNext()) {
            AnalyzeProgressiveEvent event = events.next();
            if (event.hasComplete() && event.getComplete().hasTyped()) {
                typed = event.getComplete().getTyped();
            }
        }
        if (typed == null) {
            throw new IllegalStateException("AnalyzeDocumentProgressive returned no typed result");
        }
        List<Document> out = new ArrayList<>();
        for (TypedLayer layer : typed.getLayersList()) {
            for (TypedAnnotation ann : layer.getAnnotationsList()) {
                if (!ann.hasChunk() || ann.getSpansCount() == 0) {
                    continue;
                }
                SpanFragment first = ann.getSpans(0);
                SpanFragment last = ann.getSpans(ann.getSpansCount() - 1);
                int start = first.getStart();
                int end = last.getEnd();
                if (start >= 0 && end >= start && end <= text.length()) {
                    out.add(chunkOf(document, text.substring(start, end), out.size(), start, end));
                }
            }
        }
        return out;
    }

    private static Document chunkOf(Document source, String slice, int index, int start, int end) {
        Map<String, Object> metadata = new HashMap<>(source.getMetadata());
        metadata.put(META_CHUNK_INDEX, index);
        metadata.put(META_CHUNK_START, start);
        metadata.put(META_CHUNK_END, end);
        return new Document(slice, metadata);
    }
}
