//! Zero-shot relation extraction: relations between entity mentions for
//! relation labels the caller supplies at request time, as GLiREL frames
//! it. A [`RelationScorer`] first scores candidate pairs with the full
//! text and all labels. With no candidates, scoring is skipped. The
//! encoder's `max_sequence` covers the full prompt, including labels and
//! special tokens. On that overflow, with `within_sentence` enabled and a
//! `Sentences` layer present, the step retries only sentences with candidate
//! pairs, recursively halving the label list if a sentence prompt still
//! overflows. The overflow returns [`RelationError::OverLimit`] if sentence
//! retries are unavailable or if a one-label sentence prompt still exceeds
//! the limit. A split-label prompt can score a pair differently.
//! GLiNER2 also checks sentence predictions against nearby context if
//! the combined prompt fits, without admitting cross-sentence pairs.
//! This module owns what
//! happens around the model: the candidate pairs, the label semantics (a
//! threshold per label, directed or symmetric, the entity kinds a label
//! allows at each end) and the limits, refused by name when exceeded.
//!
//! The annotator ([`ZeroShotRelationAnnotator`]) writes the existing
//! relation layers, `turbo:relations` and `Edges<Entities, Entities>`,
//! so its output reads like the dependency-path extractor's, and
//! `Relations` implements `Evidenced`, so an evidence step can record
//! each relation's head and tail spans, score and model.
//!
//! The model sits behind the trait. [`LexicalRelationScorer`] is a
//! model-free baseline: it compares the words between and around a pair
//! with the words of each label.

mod annotate;
mod lexical;
mod windows;

pub use annotate::ZeroShotRelationAnnotator;
pub use lexical::LexicalRelationScorer;

use std::fmt;
use std::sync::Arc;

use turbo_analysis::{Error, ModelRef, Span};
use turbo_analysis_embed::RunFailure;

/// One relation label and how it applies.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationLabel {
    /// The label's name, as the model reads it ("founded by").
    pub name: String,
    /// The least score a pair needs; `None` takes the configuration's.
    pub threshold: Option<f64>,
    /// A symmetric label holds both ways ("sibling of"): the two orders
    /// of a pair are scored, the better score kept, and the relation
    /// written once, its head the mention that comes first. Its domain and
    /// range must then be the same.
    pub symmetric: bool,
    /// The entity kinds or concept IRIs the head may have; `None` allows any.
    pub domain: Option<Vec<String>>,
    /// The entity kinds or concept IRIs the tail may have; `None` allows any.
    pub range: Option<Vec<String>>,
    /// Optional absolute concept IRI (RFC 3987) copied onto every relation and
    /// evidence row this label produces.
    pub iri: Option<String>,
    /// Optional concept-scheme identifier copied alongside `iri`.
    pub scheme: Option<String>,
}

impl RelationLabel {
    /// A directed label with no constraints and the default threshold.
    pub fn new(name: impl Into<String>) -> RelationLabel {
        RelationLabel {
            name: name.into(),
            threshold: None,
            symmetric: false,
            domain: None,
            range: None,
            iri: None,
            scheme: None,
        }
    }

    /// Attaches an optional concept IRI and scheme identifier to `self`.
    pub fn with_concept(mut self, iri: Option<impl Into<String>>, scheme: Option<impl Into<String>>) -> Self {
        self.iri = iri.map(Into::into);
        self.scheme = scheme.map(Into::into);
        self
    }
}

/// What the annotator scores and keeps.
#[derive(Clone, Debug, PartialEq)]
pub struct ZeroShotRelationConfig {
    pub labels: Vec<RelationLabel>,
    /// The least score a pair needs under a label without its own.
    pub threshold: f64,
    /// Pairs only within one sentence, when the document has sentences.
    pub within_sentence: bool,
    /// The most labels a request may hold.
    pub max_labels: usize,
    /// The most entity mentions a document may hold.
    pub max_mentions: usize,
    /// The most candidate pairs a document may send the scorer, which
    /// bounds its output at this many pairs times the labels.
    pub max_pairs: usize,
    /// The least score an entity needs to be a mention
    /// ([`Entities::is_below`](turbo_analysis_layers::Entities::is_below)),
    /// for entities of a recognizer that reports what it doubts with a low
    /// score. 0 takes every entity.
    pub min_entity_score: f64,
}

impl ZeroShotRelationConfig {
    /// The defaults: a threshold of 0.5, pairs within a sentence, at most
    /// 64 labels, 512 mentions and 65,536 candidate pairs.
    pub fn new(labels: Vec<RelationLabel>) -> ZeroShotRelationConfig {
        ZeroShotRelationConfig {
            labels,
            threshold: 0.5,
            within_sentence: true,
            max_labels: 64,
            max_mentions: 512,
            max_pairs: 1 << 16,
            min_entity_score: 0.0,
        }
    }
}

/// One entity mention as the scorer sees it: its span in the view the
/// text is, and its kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Mention<'a> {
    pub span: Span,
    pub kind: &'a str,
}

/// A relation model: scores ordered mention pairs against labels.
pub trait RelationScorer: Send + Sync {
    /// The model, recorded as the layer's provenance; `None` for a
    /// scorer that runs none.
    fn model_ref(&self) -> Option<ModelRef>;
    /// Where the loaded encoder executed, when the scorer reports it.
    fn execution(&self) -> Option<turbo_analysis::Execution> {
        None
    }

    /// The most labels the model takes in one pass.
    fn max_labels(&self) -> usize;

    /// The most mentions the model takes in one pass.
    fn max_mentions(&self) -> usize;

    /// When a full prompt overflows, confirm sentence scores with a
    /// neighboring sentence. Only for scorers that can read context
    /// without adding more candidate mentions to the prompt.
    fn confirm_sentence_scores(&self) -> bool {
        false
    }

    /// Scores pair p, `(head, tail)` indexes into `mentions`, against
    /// label l at `out[p * labels.len() + l]`, a probability in [0, 1].
    /// `out` arrives empty.
    fn score(
        &self,
        text: &str,
        mentions: &[Mention<'_>],
        pairs: &[(u32, u32)],
        labels: &[&str],
        out: &mut Vec<f32>,
    ) -> Result<(), RelationError>;
}

impl<S: RelationScorer> RelationScorer for Arc<S> {
    fn model_ref(&self) -> Option<ModelRef> {
        (**self).model_ref()
    }

    fn execution(&self) -> Option<turbo_analysis::Execution> {
        (**self).execution()
    }

    fn max_labels(&self) -> usize {
        (**self).max_labels()
    }

    fn confirm_sentence_scores(&self) -> bool {
        (**self).confirm_sentence_scores()
    }

    fn max_mentions(&self) -> usize {
        (**self).max_mentions()
    }

    fn score(
        &self,
        text: &str,
        mentions: &[Mention<'_>],
        pairs: &[(u32, u32)],
        labels: &[&str],
        out: &mut Vec<f32>,
    ) -> Result<(), RelationError> {
        (**self).score(text, mentions, pairs, labels, out)
    }
}

/// Why zero-shot relation extraction refused a request.
#[derive(Clone, Debug, PartialEq)]
pub enum RelationError {
    NoLabels,
    BlankLabel(usize),
    DuplicateLabel(String),
    /// A symmetric label whose domain and range differ: its two ends are
    /// interchangeable, so the head written may not fit the domain.
    AsymmetricKinds(String),
    /// A threshold outside [0, 1].
    BadThreshold {
        label: Option<String>,
        threshold: f64,
    },
    /// A label's concept IRI is not a valid RFC 3987 absolute IRI.
    InvalidIri {
        label: String,
        detail: String,
    },
    /// A label's concept-scheme identifier is blank or contains control characters.
    InvalidScheme {
        label: String,
        detail: String,
    },
    /// A named limit exceeded: `limit` is the field (`max_labels`,
    /// `max_mentions`, `max_pairs`), `max` its value, `got` what the
    /// request held (for pairs, the count when the limit was passed).
    OverLimit {
        limit: &'static str,
        max: usize,
        got: usize,
    },
    /// An input layer that does not hold together or is not in the view
    /// given.
    InvalidInput(String),
    /// The scorer returned the wrong shape or a score outside [0, 1].
    BadScorerOutput(String),
    /// The scorer itself failed.
    Scorer(String),
    /// The scorer's model had no session free and no room left to wait
    /// for one: refused for now, so the same call may be made again.
    Busy(String),
}

impl RelationError {
    /// A scorer's encoder run that gave nothing: [`Busy`](Self::Busy)
    /// when it was only refused for now, else [`Scorer`](Self::Scorer).
    pub fn of_run(failure: RunFailure) -> Self {
        match failure.busy {
            true => RelationError::Busy(failure.detail),
            false => RelationError::Scorer(failure.detail),
        }
    }

    /// `annotator`'s error for this: a limit and a refusal for now keep
    /// their kinds, which a server may pass on; any other is its failure
    /// with this as the text.
    pub fn into_error(self, annotator: &'static str) -> Error {
        match self {
            RelationError::OverLimit { limit, max, got } => Error::over_limit(annotator, limit, max, got),
            RelationError::Busy(_) => Error::Busy { annotator },
            e => Error::Annotator { annotator, detail: e.to_string() },
        }
    }
}

impl fmt::Display for RelationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use RelationError::*;
        match self {
            NoLabels => write!(f, "no relation labels"),
            BlankLabel(i) => write!(f, "relation label {i} is blank"),
            DuplicateLabel(l) => write!(f, "relation label {l:?} appears twice"),
            AsymmetricKinds(l) => write!(f, "symmetric relation label {l:?} has a domain unlike its range"),
            BadThreshold { label: Some(l), threshold } => {
                write!(f, "label {l:?}: threshold {threshold} outside [0, 1]")
            }
            BadThreshold { label: None, threshold } => write!(f, "threshold {threshold} outside [0, 1]"),
            InvalidIri { label, detail } => write!(f, "label {label:?}: {detail}"),
            InvalidScheme { label, detail } => write!(f, "label {label:?}: {detail}"),
            OverLimit { limit, max, got } => write!(f, "{got} exceeds {limit} of {max}"),
            InvalidInput(d) => write!(f, "invalid input: {d}"),
            BadScorerOutput(d) => write!(f, "the scorer returned {d}"),
            Scorer(d) => write!(f, "the scorer failed: {d}"),
            Busy(d) => write!(f, "the scorer is busy: {d}"),
        }
    }
}

impl std::error::Error for RelationError {}

/// Checks the labels and thresholds, and the label count against both
/// the configuration's limit and the scorer's.
pub(crate) fn check(config: &ZeroShotRelationConfig, scorer: &dyn RelationScorer) -> Result<(), RelationError> {
    let labels = &config.labels;
    if labels.is_empty() {
        return Err(RelationError::NoLabels);
    }
    let max = config.max_labels.min(scorer.max_labels());
    let limit = if config.max_labels <= scorer.max_labels() { "max_labels" } else { "scorer max_labels" };
    if labels.len() > max {
        return Err(RelationError::OverLimit { limit, max, got: labels.len() });
    }
    if labels.len() > u16::MAX as usize {
        return Err(RelationError::OverLimit { limit: "tag set", max: u16::MAX as usize, got: labels.len() });
    }
    let unit = |t: f64| (0.0..=1.0).contains(&t);
    if !unit(config.threshold) {
        return Err(RelationError::BadThreshold { label: None, threshold: config.threshold });
    }
    if !unit(config.min_entity_score) {
        return Err(RelationError::BadThreshold { label: None, threshold: config.min_entity_score });
    }
    for (i, l) in labels.iter().enumerate() {
        if l.name.trim().is_empty() {
            return Err(RelationError::BlankLabel(i));
        }
        if let Some(iri) = &l.iri {
            turbo_analysis::iri::check_absolute_iri(iri)
                .map_err(|detail| RelationError::InvalidIri { label: l.name.clone(), detail })?;
        }
        if let Some(scheme) = &l.scheme {
            turbo_analysis::iri::check_scheme_id(scheme)
                .map_err(|detail| RelationError::InvalidScheme { label: l.name.clone(), detail })?;
        }
        if labels[..i].iter().any(|o| (&o.name, &o.iri, &o.scheme) == (&l.name, &l.iri, &l.scheme)) {
            return Err(RelationError::DuplicateLabel(l.name.clone()));
        }
        if l.symmetric && l.domain != l.range {
            return Err(RelationError::AsymmetricKinds(l.name.clone()));
        }
        if let Some(t) = l.threshold.filter(|&t| !unit(t)) {
            return Err(RelationError::BadThreshold { label: Some(l.name.clone()), threshold: t });
        }
    }
    Ok(())
}
