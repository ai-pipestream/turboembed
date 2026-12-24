//! Validated configuration for [`super::OntologyTrainer`], refusing out-of-range
//! thresholds, frequencies, caps, IRIs, and PII policies by exact field name.

use turbo::manifest::PromptRole;

use crate::ontology::build::validate_absolute_iri;

use super::error::TrainerError;
use super::pii_filter::PiiFilterConfig;

/// Maximum permitted `max_proposals` per trainer run.
pub const MAX_PROPOSALS_LIMIT: usize = 10_000;

/// Configuration governing candidate selection, existing-concept label attachment,
/// embedding clustering, broader-concept linking, and revision metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainerConfig {
    /// Target `skos:ConceptScheme` absolute IRI (for example `"https://purl.org/open-energy/skos#Scheme"`).
    pub scheme_id: String,
    /// Optional IRI namespace prefix for minted concept IRIs; when `None`, derived from `scheme_id`.
    pub scheme_namespace: Option<String>,
    /// Optional human-readable scheme preferred label when starting without a seed scheme.
    pub scheme_label: Option<String>,
    /// Optional explicit revision identifier; when `None`, derived deterministically from `snapshot_version`.
    pub revision_id: Option<String>,
    /// Minimum total occurrences across the stream required for an unlinked candidate cluster (`>= 1`).
    pub min_term_count: u64,
    /// Minimum distinct document frequency required for an unlinked candidate cluster (`>= 1`).
    pub min_doc_frequency: u64,
    /// Maximum newly proposed concepts emitted in one trainer run (`1..=10_000`).
    pub max_proposals: usize,
    /// Minimum linker score in `(0.0, 1.0]` for attaching a term as an `altLabel` of an existing concept.
    pub existing_link_threshold: f64,
    /// Minimum cosine similarity in `(0.0, 1.0]` for clustering unlinked candidate terms together.
    pub cluster_similarity_threshold: f32,
    /// Minimum cosine similarity in `(0.0, 1.0]` for proposing a dense `skos:broader` parent link.
    pub broader_similarity_threshold: f32,
    /// Prompt role applied when encoding candidate terms and concept passages on [`crate::ConceptEncoder`].
    pub concept_prompt: PromptRole,
    /// Optional PII filter policy enforced during training (defaults to the snapshot's recorded filter).
    pub pii_filter_override: Option<PiiFilterConfig>,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            scheme_id: "https://vocab.example.org/skos#Scheme".to_owned(),
            scheme_namespace: None,
            scheme_label: None,
            revision_id: None,
            min_term_count: 2,
            min_doc_frequency: 2,
            max_proposals: 64,
            existing_link_threshold: 0.78,
            cluster_similarity_threshold: 0.88,
            broader_similarity_threshold: 0.62,
            concept_prompt: PromptRole::Document,
            pii_filter_override: None,
        }
    }
}

impl TrainerConfig {
    /// Creates a default [`TrainerConfig`] targeting `scheme_id`.
    pub fn new(scheme_id: impl Into<String>) -> Self {
        Self { scheme_id: scheme_id.into(), ..Self::default() }
    }

    /// Validates all parameters, refusing out-of-range or malformed values by exact field name.
    pub fn validate(&self) -> Result<(), TrainerError> {
        validate_absolute_iri(&self.scheme_id)
            .map_err(|e| TrainerError::InvalidConfig { field: "scheme_id", detail: e.to_string() })?;
        if let Some(ns) = &self.scheme_namespace {
            let trimmed = ns.trim();
            if trimmed.is_empty() || trimmed != ns {
                return Err(TrainerError::InvalidConfig {
                    field: "scheme_namespace",
                    detail: "scheme_namespace must not be empty or contain surrounding whitespace".into(),
                });
            }
            let probe = format!("{trimmed}ProbeConcept");
            validate_absolute_iri(&probe)
                .map_err(|e| TrainerError::InvalidConfig { field: "scheme_namespace", detail: e.to_string() })?;
        }
        if let Some(rev) = &self.revision_id
            && rev.trim().is_empty()
        {
            return Err(TrainerError::InvalidConfig {
                field: "revision_id",
                detail: "revision_id must not be blank when set".into(),
            });
        }
        if let Some(lbl) = &self.scheme_label
            && lbl.trim().is_empty()
        {
            return Err(TrainerError::InvalidConfig {
                field: "scheme_label",
                detail: "scheme_label must not be blank when set".into(),
            });
        }
        if self.min_term_count == 0 {
            return Err(TrainerError::InvalidConfig {
                field: "min_term_count",
                detail: "min_term_count must be at least 1".into(),
            });
        }
        if self.min_doc_frequency == 0 {
            return Err(TrainerError::InvalidConfig {
                field: "min_doc_frequency",
                detail: "min_doc_frequency must be at least 1".into(),
            });
        }
        if self.min_term_count < self.min_doc_frequency {
            return Err(TrainerError::InvalidConfig {
                field: "min_term_count",
                detail: format!(
                    "min_term_count ({}) must be >= min_doc_frequency ({})",
                    self.min_term_count, self.min_doc_frequency
                ),
            });
        }
        if self.max_proposals == 0 || self.max_proposals > MAX_PROPOSALS_LIMIT {
            return Err(TrainerError::InvalidConfig {
                field: "max_proposals",
                detail: format!("max_proposals ({}) must be in 1..={MAX_PROPOSALS_LIMIT}", self.max_proposals),
            });
        }
        if !self.existing_link_threshold.is_finite()
            || self.existing_link_threshold <= 0.0
            || self.existing_link_threshold > 1.0
        {
            return Err(TrainerError::InvalidConfig {
                field: "existing_link_threshold",
                detail: format!(
                    "existing_link_threshold ({}) must be finite and in (0.0, 1.0]",
                    self.existing_link_threshold
                ),
            });
        }
        if !self.cluster_similarity_threshold.is_finite()
            || self.cluster_similarity_threshold <= 0.0
            || self.cluster_similarity_threshold > 1.0
        {
            return Err(TrainerError::InvalidConfig {
                field: "cluster_similarity_threshold",
                detail: format!(
                    "cluster_similarity_threshold ({}) must be finite and in (0.0, 1.0]",
                    self.cluster_similarity_threshold
                ),
            });
        }
        if !self.broader_similarity_threshold.is_finite()
            || self.broader_similarity_threshold <= 0.0
            || self.broader_similarity_threshold > 1.0
        {
            return Err(TrainerError::InvalidConfig {
                field: "broader_similarity_threshold",
                detail: format!(
                    "broader_similarity_threshold ({}) must be finite and in (0.0, 1.0]",
                    self.broader_similarity_threshold
                ),
            });
        }
        if let Some(pii) = &self.pii_filter_override {
            pii.validate()?;
        }
        Ok(())
    }

    /// Resolves the effective IRI namespace prefix used to mint proposed concept IRIs.
    pub fn effective_namespace(&self) -> String {
        if let Some(ns) = &self.scheme_namespace {
            return ns.clone();
        }
        derive_iri_namespace(&self.scheme_id)
    }
}

/// Derives an IRI namespace ending in `#` or `/` from an absolute scheme IRI.
pub(crate) fn derive_iri_namespace(scheme_id: &str) -> String {
    if let Some(hash_idx) = scheme_id.rfind('#') {
        return scheme_id[..=hash_idx].to_owned();
    }
    if let Some(slash_idx) = scheme_id.rfind('/') {
        let after = &scheme_id[..=slash_idx];
        if after.ends_with("://") {
            return format!("{scheme_id}#");
        }
        return after.to_owned();
    }
    format!("{scheme_id}#")
}
