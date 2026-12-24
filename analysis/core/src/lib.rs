//! Typed, layered document analysis: a document's text, the views made
//! from it, and the layers annotators add to it.
//!
//! Every layer is its own Rust type, stored by column, so reading one
//! gives that type and an index into one layer cannot index another.
//! Every offset is a UTF-8 byte offset into one text view, and every view
//! maps back to exact source bytes. The layers add-ons share are in
//! turbo-analysis-layers; each add-on, the chunker first, is a crate of
//! its own. docs/analysis.md describes the model.

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

pub mod alternatives;
pub mod analyzer;
pub mod annotate;
pub mod bytes;
mod contain;
pub mod corpus_idf;
pub mod doc;
pub mod error;
pub mod evidence;
pub mod export;
pub mod graph;
pub mod hash;
pub mod ids;
pub mod iri;
pub mod layer;
pub mod markup;
pub mod math;
pub mod offsets;
pub mod phrase;
pub mod predicate;
pub mod project;
pub mod registry;
pub mod shape;
pub mod span;
pub mod splice;
pub mod text;
pub mod topk;
pub mod xray;

pub use alternatives::{Alternative, Alternatives, ModeSet, NBest, SplitMode};
pub use analyzer::{
    Analyzer, DagNode, DagStep, ExecutionReport, IncrementalReport, LayerExecution, SpliceReport, StageCacheStatus,
    StageIncrementalReport, StepEvent, StepExecution, StepRun, StepTiming, WorkerPool,
};
pub use annotate::{Annotator, Bound, Locality, Placed, Refs, Step};
pub use bytes::{DecodeBuilder, MAX_SOURCE_LEN, SourceBytes, SourceError};
pub use contain::panic_is_contained;
pub use corpus_idf::{CORPUS_IDF_MAGIC, CorpusIdf};
pub use doc::{
    ContentDigest, Document, DuplicateLayerPolicy, InputSnapshotDigest, LayerStatus, PROCESSING_CONFIG_DIGEST_RULE,
    PolicyDigest, ProcessingConfigDigest, ProjectedFragment, ProjectedSpan, ProvenanceDigest, SourceBytesDigest,
    SpanOutcome, Status, View, ViewTextDigest,
};
pub use error::Error;
pub use evidence::{Evidence, EvidenceError, EvidenceStep, Evidenced, Producer, Support};
pub use export::{
    Codecs, DocumentGraph, ErrorRecord, ExportCx, ExportError, FORMAT_VERSION, ImportCx, LayerCodec, LayerRecord,
    LayerRef, NodeRef, ProvenanceRecord, Reader, SourceRecord, StatusRecord, ViewRecord, Writer, export, get_spans,
    get_tagset, get_tagset_concepts, import, layer_ref, node_ref, put_spans, put_tagset, put_tagset_concepts,
};
pub use graph::{Edge, Edges, Groups, ReachScratch};
pub use hash::{FNV1A_OFFSET_BASIS, FNV1A_PRIME, Fnv1a, fnv1a};
pub use layer::{Anchor, Execution, Key, KeyId, Layer, LayerName, ModelRef, Provenance, Tag, TagConcept, TagSet};
pub use markup::{MarkupError, MarkupText, TagKind, TagSpan, TextRun, TextRunKind};
pub use offsets::{
    CodePointOffset, CodePointSpan, OffsetCursor, OffsetError, OffsetTable, OffsetUnit, Utf16Offset, Utf16Span,
};
pub use phrase::PhraseIndex;
pub use predicate::{
    ConditionalAnnotator, ConditionalStep, DocPredicate, FilterAnnotator, FilterableLayer, SpanFilter,
    co_written_aligned_anchors, retain_aligned_anchor,
};
pub use project::{ProjectView, ProjectableLayer};
pub use shape::{DocumentWindow, PreparedSegments, ShapeMember, ShapeSegment, WindowShape};
pub use span::{
    ContainedJoin, FilterRule, FragmentError, Fragments, Ix, IxRange, Overlap, OverlappingJoin, Span, Spans, TextSpans,
    filter_spans,
};
pub use splice::{LayerSplicer, Splice, SpliceCx, Splicer};
pub use text::{Alignment, AlignmentCursor, Edit, Side, ViewBuilder, ViewId};
pub use topk::TopK;
pub use xray::{NormalizationXray, ViewStepSummary, XrayProjection, XrayRun, XrayRunKind};
