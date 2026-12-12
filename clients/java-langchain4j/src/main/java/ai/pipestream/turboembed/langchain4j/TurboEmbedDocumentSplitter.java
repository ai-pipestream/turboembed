package ai.pipestream.turboembed.langchain4j;

import ai.pipestream.turboembed.TurboAnalyzer;
import ai.pipestream.turboembed.TurboSpanData;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Objects;
import turbo.result.v1.AnalysisServiceGrpc.AnalysisServiceBlockingStub;
import turbo.result.v1.TurboAnalysis.AnalyzePipelineRequest;
import turbo.result.v1.TurboAnalysis.AnalyzeProgressiveEvent;
import turbo.result.v1.TurboAnalysis.TypedResultOptions;
import turbo.result.v1.TurboTypedAnnotations.LayerWireStatus;
import turbo.result.v1.TurboTypedAnnotations.OffsetMode;
import turbo.result.v1.TurboTypedAnnotations.SpanFragment;
import turbo.result.v1.TurboTypedAnnotations.TypedAnnotation;
import turbo.result.v1.TurboTypedAnnotations.TypedDocumentResult;
import turbo.result.v1.TurboTypedAnnotations.TypedLayer;

/**
 * LangChain4j {@link DocumentSplitter} backed by either a remote {@code turbo-kserve} DP chunker
 * ({@code AnalyzeDocumentProgressive}) or an in-process {@link TurboAnalyzer} sentence-boundary
 * splitter.
 *
 * <p>The remote call names the layers the chunker reads: structure, rule sentences, the embed
 * model's subwords, structural boundaries, then {@code turbo:chunker}. A call that names only the
 * chunker is refused, because nothing writes those layers and a model on a pipeline that never
 * reads one is refused too. Spans come back as UTF-16 code units. With structure present the
 * chunker also writes a level-1 parent for each section run. This splitter returns the level-0
 * cuts, which are the segments to embed.
 */
public final class TurboEmbedDocumentSplitter implements DocumentSplitter, AutoCloseable {
    public static final String META_CHUNK_INDEX = "chunk_index";
    public static final String META_CHUNK_START = "chunk_start";
    public static final String META_CHUNK_END = "chunk_end";

    private static final String CHUNKS_LAYER_ID = "turbo:chunks";

    /**
     * Writers for the layers {@code turbo:chunker} requires, plus document structure. The chunker
     * requires sentences, subwords and boundary costs. Rule sentences, {@code turbo:subwords} and
     * {@code turbo:structure-boundaries} write those. {@code turbo-structure:blocks} supplies the
     * breaks those costs use. The server runs a step once each required layer has a writer.
     * {@code turbo:subwords} is the step that reads the request's embed model.
     */
    static final List<String> CHUNKER_STEPS = List.of(
            "turbo-structure:blocks",
            "turbo-sentdetect:rules",
            "turbo:subwords",
            "turbo:structure-boundaries",
            "turbo:chunker");

    private final TurboAnalyzer analyzer;
    private final boolean ownsAnalyzer;
    private final int maxChunkChars;
    private final int overlapSentences;
    private final AnalysisServiceBlockingStub stub;
    private final String modelName;

    private TurboEmbedDocumentSplitter(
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

    /**
     * Creates an in-process sentence-boundary splitter over {@code analyzer}.
     *
     * <p>{@code maxChunkChars} is a packing target in UTF-16 code units, not a hard bound:
     * sentences join a chunk while it stays within the target, and one sentence longer than the
     * target becomes a chunk of its own, unsplit. {@code overlapSentences} repeats that many
     * trailing sentences at the start of the next chunk.
     */
    public static TurboEmbedDocumentSplitter inProcess(
            TurboAnalyzer analyzer, int maxChunkChars, int overlapSentences, boolean ownsAnalyzer) {
        Objects.requireNonNull(analyzer, "analyzer");
        if (maxChunkChars <= 0) {
            throw new IllegalArgumentException("maxChunkChars must be positive");
        }
        if (overlapSentences < 0) {
            throw new IllegalArgumentException("overlapSentences must be non-negative");
        }
        return new TurboEmbedDocumentSplitter(analyzer, ownsAnalyzer, maxChunkChars, overlapSentences, null, null);
    }

    /** Creates a remote splitter backed by {@code AnalyzeDocumentProgressive} ({@code turbo:chunker}). */
    public static TurboEmbedDocumentSplitter remote(AnalysisServiceBlockingStub stub, String modelName) {
        Objects.requireNonNull(stub, "stub");
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("modelName must be non-blank");
        }
        return new TurboEmbedDocumentSplitter(null, false, 0, 0, stub, modelName);
    }

    @Override
    public List<TextSegment> split(Document document) {
        Objects.requireNonNull(document, "document");
        String text = document.text();
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text cannot be null or blank");
        }
        return analyzer != null ? splitInProcess(document, text) : splitRemote(document, text);
    }

    @Override
    public void close() {
        if (ownsAnalyzer && analyzer != null) {
            analyzer.close();
        }
    }

    private List<TextSegment> splitInProcess(Document document, String text) {
        List<TurboSpanData> sentences = analyzer.detectSentencesCopied(text);
        if (sentences.isEmpty()) {
            return List.of(segmentOf(document, text, 0, 0, text.length()));
        }
        List<TextSegment> out = new ArrayList<>();
        int i = 0;
        while (i < sentences.size()) {
            TurboSpanData.CoordinateRange firstRange = sentences.get(i).sourceRange().orElseThrow();
            int chunkStart = Math.toIntExact(firstRange.utf16Start());
            int chunkEnd = Math.toIntExact(firstRange.utf16End());
            int j = i + 1;
            while (j < sentences.size()) {
                int nextEnd = Math.toIntExact(sentences.get(j).sourceRange().orElseThrow().utf16End());
                if (nextEnd - chunkStart > maxChunkChars) {
                    break;
                }
                chunkEnd = nextEnd;
                j++;
            }
            out.add(segmentOf(document, text.substring(chunkStart, chunkEnd), out.size(), chunkStart, chunkEnd));
            if (j >= sentences.size()) {
                break;
            }
            int nextIndex = Math.max(i + 1, j - overlapSentences);
            i = nextIndex;
        }
        return out;
    }

    private List<TextSegment> splitRemote(Document document, String text) {
        AnalyzePipelineRequest req = AnalyzePipelineRequest.newBuilder()
                .setText(text)
                .setModel(modelName)
                .addAllSteps(CHUNKER_STEPS)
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
        TypedLayer chunks = null;
        for (TypedLayer layer : typed.getLayersList()) {
            if (CHUNKS_LAYER_ID.equals(layer.getId())) {
                chunks = layer;
                break;
            }
        }
        if (chunks == null) {
            throw new IllegalStateException("AnalyzeDocumentProgressive returned no turbo:chunks layer");
        }
        if (chunks.getStatus() != LayerWireStatus.LAYER_WIRE_STATUS_OK) {
            throw new IllegalStateException("turbo:chunks layer status is " + chunks.getStatus());
        }
        List<TextSegment> out = new ArrayList<>();
        int parents = 0;
        for (TypedAnnotation ann : chunks.getAnnotationsList()) {
            if (!ann.hasChunk()) {
                throw new IllegalStateException("turbo:chunks annotation has no chunk span");
            }
            // Level 1 is the section parent the chunker writes when structure is present.
            // It covers the leaves, so embedding it would repeat the section.
            if (ann.getChunk().getLevel() != 0) {
                parents++;
                continue;
            }
            int[] bounds = validatedChunkBounds(ann, text);
            int start = bounds[0];
            int end = bounds[1];
            out.add(segmentOf(document, text.substring(start, end), out.size(), start, end));
        }
        if (out.isEmpty() && parents > 0) {
            throw new IllegalStateException("turbo:chunks layer has no level-0 span");
        }
        return out;
    }

    private static int[] validatedChunkBounds(TypedAnnotation ann, String text) {
        if (ann.getSpansCount() == 0) {
            throw new IllegalStateException("turbo:chunks annotation without spans");
        }
        int prevEnd = -1;
        for (SpanFragment span : ann.getSpansList()) {
            int spanStart = span.getStart();
            int spanEnd = span.getEnd();
            if (spanStart < 0 || spanEnd < spanStart || spanEnd > text.length() || spanStart < prevEnd) {
                throw new IllegalStateException(
                        "turbo:chunks span " + spanStart + ".." + spanEnd + " outside " + text.length()
                                + " units or out of order");
            }
            if (!onBoundary(text, spanStart) || !onBoundary(text, spanEnd)) {
                throw new IllegalStateException(
                        "turbo:chunks span " + spanStart + ".." + spanEnd + " splits a surrogate pair");
            }
            prevEnd = spanEnd;
        }
        int start = ann.getSpans(0).getStart();
        int end = ann.getSpans(ann.getSpansCount() - 1).getEnd();
        if (end <= start) {
            throw new IllegalStateException("turbo:chunks span " + start + ".." + end + " is empty");
        }
        return new int[] {start, end};
    }

    private static boolean onBoundary(String text, int at) {
        return at == 0 || at == text.length() || !Character.isLowSurrogate(text.charAt(at));
    }

    private static TextSegment segmentOf(Document document, String slice, int index, int start, int end) {
        if (slice.isBlank()) {
            throw new IllegalStateException("blank chunk span [" + start + ", " + end + ")");
        }
        Metadata metadata = document.metadata() == null ? new Metadata() : document.metadata().copy();
        metadata.put(META_CHUNK_INDEX, index);
        metadata.put(META_CHUNK_START, start);
        metadata.put(META_CHUNK_END, end);
        return TextSegment.from(slice, metadata);
    }
}
