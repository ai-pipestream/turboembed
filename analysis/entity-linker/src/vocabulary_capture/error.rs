//! Structured error types for vocabulary evidence capture and ontology training.

use std::fmt;

use crate::ontology::SchemeError;

/// Errors returned by vocabulary evidence capture, snapshot decoding, and [`super::OntologyTrainer`].
#[derive(Clone, Debug, PartialEq)]
pub enum TrainerError {
    /// A configuration field or threshold is out of range or malformed.
    InvalidConfig {
        /// Exact configuration parameter name that failed validation.
        field: &'static str,
        /// Human-readable reason for the refusal.
        detail: String,
    },
    /// Turning off PII filtering globally or for a PII kind lacked a non-blank permission reference.
    PiiPermissionRequired {
        /// PII kind wire name (or `"*"` for the global filter).
        kind: String,
        /// Configuration field name that must carry the permission reference.
        field: &'static str,
    },
    /// A seed or produced [`super::OntologyRevision`] or [`super::ConceptEmbeddingSet`] violated an invariant.
    InvalidRevision {
        /// Exact invariant violation detail.
        detail: String,
    },
    /// Binary vocabulary evidence snapshot bytes were truncated, malformed, or from an unknown format version.
    SnapshotFormat {
        /// Exact decoding failure detail.
        detail: String,
    },
    /// File-system read or write error while persisting or loading a store snapshot.
    Io {
        /// File path involved.
        path: String,
        /// Underlying OS error detail.
        detail: String,
    },
    /// Document layer validation or span projection error during evidence extraction.
    Analysis {
        /// Underlying analysis error detail.
        detail: String,
    },
    /// Underlying ontology scheme or dense encoder error.
    Scheme(SchemeError),
}

impl fmt::Display for TrainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, detail } => {
                write!(f, "invalid trainer configuration `{field}`: {detail}")
            }
            Self::PiiPermissionRequired { kind, field } => write!(
                f,
                "invalid trainer configuration `{field}`: allowing PII kind '{kind}' requires a non-empty permission_ref"
            ),
            Self::InvalidRevision { detail } => write!(f, "invalid ontology revision: {detail}"),
            Self::SnapshotFormat { detail } => write!(f, "invalid vocabulary evidence snapshot: {detail}"),
            Self::Io { path, detail } => write!(f, "vocabulary evidence I/O error at '{path}': {detail}"),
            Self::Analysis { detail } => write!(f, "vocabulary evidence analysis error: {detail}"),
            Self::Scheme(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for TrainerError {}

impl From<SchemeError> for TrainerError {
    fn from(value: SchemeError) -> Self {
        Self::Scheme(value)
    }
}
