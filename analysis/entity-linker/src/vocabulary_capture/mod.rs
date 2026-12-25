//! Vocabulary capture pipeline step, incremental multi-layer evidence store,
//! PII filter with consent/policy tracking, and SKOS [`OntologyTrainer`].

mod cluster;
mod codec;
mod codec_decode;
mod config;
mod error;
mod extract_doc;
mod extract_relations;
mod extract_syntax;
mod links;
mod pii_filter;
mod revision;
mod revision_types;
mod seed_sanitize;
mod shards;
mod span_index;
mod step;
mod store;
mod trainer;
mod types;
mod writer;

pub use config::{MAX_PROPOSALS_LIMIT, TrainerConfig};
pub use error::TrainerError;
pub use extract_syntax::{RawSyntaxColumns, SyntaxTable};
pub use pii_filter::{DocumentPiiGuard, PiiFilterConfig, PiiKindPolicy, PiiTag, SpanPiiVerdict};
pub use revision_types::{
    ConceptEmbeddingRow, ConceptEmbeddingSet, ConceptStatus, DecisionEvidence, DecisionKind, ExtractiveDefinition,
    LocalizedLabel, OntologyConcept, OntologyRevision, OntologySchemeHeader,
};
pub use span_index::SpanCover;
pub use step::{EvidenceCaptureStep, VocabularyEvidenceHook};
pub use store::VocabularyEvidenceStore;
pub use trainer::OntologyTrainer;
pub use types::{
    BroaderCueKind, ConceptLinkEvidence, ContextSentenceSample, EvidencePointer, MAX_CONTEXT_SENTENCE_BYTES,
    MAX_CUES_PER_TERM, MAX_POINTERS_PER_TERM, MAX_SURFACES_PER_TERM, RelationEvidence, SyntacticBroaderCue,
    TermEvidenceEntry, TermEvidenceKey, VariantCueKind, VariantSurfaceCue, VocabularyEvidenceSnapshot,
    trim_determiner_span, trim_whitespace_span,
};
pub use writer::{CandidateObservation, DocumentEvidenceWriter};
