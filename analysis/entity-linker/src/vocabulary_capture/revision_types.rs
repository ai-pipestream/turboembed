//! Output types for versioned SKOS [`OntologyRevision`]s, decision evidence,
//! and companion [`ConceptEmbeddingSet`]s.

use turbo_analysis::{ModelRef, Span};

use super::pii_filter::{PiiFilterConfig, PiiTag};
use super::types::{EvidencePointer, TermEvidenceKey};

/// Lifecycle status of a concept in an [`OntologyRevision`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConceptStatus {
    /// Newly proposed by the ontology trainer; awaits human or downstream review.
    Proposed,
    /// Accepted seed or reviewed concept active in the scheme.
    Accepted,
    /// Explicitly rejected proposal retained so incremental runs do not re-propose it blindly.
    Rejected,
}

impl ConceptStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
        }
    }
}

/// Language-tagged SKOS label (`prefLabel`, `altLabel`, or `hiddenLabel`) with optional PII provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalizedLabel {
    /// Trimmed non-empty lexical label text.
    pub text: String,
    /// BCP 47 language tag (for example `"en"`).
    pub lang: String,
    /// PII tags carried when this label was derived from opted-in PII evidence.
    pub pii_tags: Vec<PiiTag>,
}

/// Extractive definition (`skos:definition`) anchored to a non-PII (or opted-in PII) context sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractiveDefinition {
    /// Extractive context sentence text.
    pub text: String,
    /// BCP 47 language tag.
    pub lang: String,
    /// Source document identifier from which the definition sentence was extracted.
    pub source_doc_id: String,
    /// Source byte span of the sentence in `source_doc_id`.
    pub source_span: Span,
    /// PII tags carried when this sentence overlapped opted-in PII spans.
    pub pii_tags: Vec<PiiTag>,
}

/// Specific ontology trainer decision justified by a [`DecisionEvidence`] row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecisionKind {
    /// Proposing a new `skos:Concept` cluster.
    ProposeConcept,
    /// Selecting a concept's `skos:prefLabel`.
    PreferredLabel,
    /// Attaching a `skos:altLabel` to a newly proposed concept.
    AlternativeLabel,
    /// Attaching a `skos:broader` parent link.
    BroaderLink,
    /// Attaching a `skos:related` associative link.
    RelatedLink,
    /// Selecting an extractive `skos:definition`.
    Definition,
    /// Proposing a new `skos:altLabel` for an existing seed concept.
    ExistingConceptAltLabel,
}

impl DecisionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProposeConcept => "propose_concept",
            Self::PreferredLabel => "preferred_label",
            Self::AlternativeLabel => "alternative_label",
            Self::BroaderLink => "broader_link",
            Self::RelatedLink => "related_link",
            Self::Definition => "definition",
            Self::ExistingConceptAltLabel => "existing_concept_alt_label",
        }
    }
}

/// Auditable evidence record explaining why a concept, label, definition, or relation link was proposed.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionEvidence {
    /// Which decision this evidence supports.
    pub decision: DecisionKind,
    /// Concept IRI to which the decision applies.
    pub subject_iri: String,
    /// Proposed value (label text, target broader/related IRI, or definition document id).
    pub value: String,
    /// Analysis layer or signal that supplied this evidence (for example `"turbo:dependencies"`).
    pub source_layer: String,
    /// Evidence store key `(folded_surface, language)` backing this row.
    pub evidence_key: TermEvidenceKey,
    /// Total occurrences of `evidence_key` in the snapshot.
    pub term_count: u64,
    /// Document frequency of `evidence_key` in the snapshot.
    pub doc_frequency: u64,
    /// Confidence or salience score in `[0.0, 1.0]` behind the decision.
    pub score: f64,
    /// Source document and byte-span pointers.
    pub pointers: Vec<EvidencePointer>,
    /// Concise structured explanation (for example `"copula_predicate: Solar inverter"`).
    pub detail: String,
}

/// Scheme-level SKOS metadata on an [`OntologyRevision`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntologySchemeHeader {
    /// Canonical absolute IRI of the `skos:ConceptScheme`.
    pub scheme_id: String,
    /// IRI namespace prefix used when minting new concept IRIs (for example `"https://example.org/skos#"`).
    pub namespace: String,
    /// Human-readable scheme preferred labels.
    pub pref_labels: Vec<LocalizedLabel>,
    /// Observed domain categories across the corpus.
    pub categories: Vec<String>,
    /// Earliest corpus document date (`Date::epoch_day`), if dated documents were ingested.
    pub first_seen_epoch_day: Option<i64>,
    /// Latest corpus document date (`Date::epoch_day`), if dated documents were ingested.
    pub last_seen_epoch_day: Option<i64>,
}

/// One SKOS concept (seed or newly proposed) in an [`OntologyRevision`].
#[derive(Clone, Debug, PartialEq)]
pub struct OntologyConcept {
    pub iri: String,
    pub status: ConceptStatus,
    pub pref_labels: Vec<LocalizedLabel>,
    pub alt_labels: Vec<LocalizedLabel>,
    pub hidden_labels: Vec<LocalizedLabel>,
    pub definitions: Vec<ExtractiveDefinition>,
    pub broader: Vec<String>,
    pub narrower: Vec<String>,
    pub related: Vec<String>,
    pub entity_kinds: Vec<String>,
    pub categories: Vec<String>,
    pub first_seen_epoch_day: Option<i64>,
    pub last_seen_epoch_day: Option<i64>,
    pub pii_tags: Vec<PiiTag>,
    pub evidence: Vec<DecisionEvidence>,
}

/// Versioned SKOS scheme revision produced by [`super::OntologyTrainer`] or supplied as a seed scheme.
#[derive(Clone, Debug, PartialEq)]
pub struct OntologyRevision {
    pub revision_id: String,
    pub parent_revision_id: Option<String>,
    pub snapshot_version: u64,
    pub pii_filter: PiiFilterConfig,
    pub scheme: OntologySchemeHeader,
    pub concepts: Vec<OntologyConcept>,
}

/// One concept's dense embedding vector in a [`ConceptEmbeddingSet`].
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptEmbeddingRow {
    pub concept_iri: String,
    pub vector: Vec<f32>,
}

/// Companion concept embeddings published alongside an [`OntologyRevision`] for [`crate::OntologyProvider`].
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptEmbeddingSet {
    pub revision_id: String,
    pub scheme_id: String,
    pub model: ModelRef,
    pub dim: u32,
    pub l2_normalized: bool,
    pub entries: Vec<ConceptEmbeddingRow>,
}
