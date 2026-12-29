//! Validation, [`ConceptScheme`] / [`OntologyProvider`] bridging, and W3C SKOS
//! Turtle formatting for [`OntologyRevision`] and [`ConceptEmbeddingSet`].

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use turbo_analysis::Span;
use turbo_vector_index::{IndexBuilder, Metric, Normalization, Space, VectorIndex};

use crate::ontology::build::validate_absolute_iri;
use crate::ontology::{Concept, ConceptProviderOptions, ConceptScheme, LocalizedText, OntologyProvider, SchemeError};

use super::config::derive_iri_namespace;
use super::error::TrainerError;
use super::revision_types::{
    ConceptEmbeddingSet, ConceptStatus, ExtractiveDefinition, LocalizedLabel, OntologyConcept, OntologyRevision,
    OntologySchemeHeader,
};
use super::types::normalize_lang_tag;

impl OntologyRevision {
    /// Lifts a validated [`ConceptScheme`] into an initial seed [`OntologyRevision`]
    /// with all concepts marked [`ConceptStatus::Accepted`].
    pub fn from_concept_scheme(scheme: &ConceptScheme, revision_id: impl Into<String>) -> Self {
        let scheme_id = scheme.scheme_id().to_owned();
        let namespace = derive_iri_namespace(&scheme_id);
        let concepts = scheme
            .concepts()
            .iter()
            .map(|c| OntologyConcept {
                iri: c.iri.clone(),
                status: ConceptStatus::Accepted,
                pref_labels: c
                    .pref_labels
                    .iter()
                    .map(|l| LocalizedLabel {
                        text: l.text.clone(),
                        lang: l.lang.as_deref().map_or_else(|| "en".to_owned(), normalize_lang_tag),
                        pii_tags: Vec::new(),
                    })
                    .collect(),
                alt_labels: c
                    .alt_labels
                    .iter()
                    .map(|l| LocalizedLabel {
                        text: l.text.clone(),
                        lang: l.lang.as_deref().map_or_else(|| "en".to_owned(), normalize_lang_tag),
                        pii_tags: Vec::new(),
                    })
                    .collect(),
                hidden_labels: c
                    .hidden_labels
                    .iter()
                    .map(|l| LocalizedLabel {
                        text: l.text.clone(),
                        lang: l.lang.as_deref().map_or_else(|| "en".to_owned(), normalize_lang_tag),
                        pii_tags: Vec::new(),
                    })
                    .collect(),
                definitions: c
                    .definitions
                    .iter()
                    .map(|d| ExtractiveDefinition {
                        text: d.text.clone(),
                        lang: d.lang.as_deref().map_or_else(|| "en".to_owned(), normalize_lang_tag),
                        source_doc_id: String::new(),
                        source_span: Span::default(),
                        pii_tags: Vec::new(),
                    })
                    .collect(),
                broader: c.broader.clone(),
                narrower: c.narrower.clone(),
                related: c.related.clone(),
                entity_kinds: Vec::new(),
                categories: Vec::new(),
                first_seen_epoch_day: None,
                last_seen_epoch_day: None,
                pii_tags: Vec::new(),
                evidence: Vec::new(),
            })
            .collect();

        Self {
            revision_id: revision_id.into(),
            parent_revision_id: None,
            snapshot_version: 0,
            pii_filter: Default::default(),
            scheme: OntologySchemeHeader {
                scheme_id,
                namespace,
                pref_labels: vec![LocalizedLabel {
                    text: "Seed Concept Scheme".to_owned(),
                    lang: "en".to_owned(),
                    pii_tags: Vec::new(),
                }],
                categories: Vec::new(),
                first_seen_epoch_day: None,
                last_seen_epoch_day: None,
            },
            concepts,
        }
    }

    /// Validates all revision, IRI, label, and PII tag invariants.
    pub fn validate(&self) -> Result<(), TrainerError> {
        if self.revision_id.trim().is_empty() {
            return Err(TrainerError::InvalidRevision { detail: "revision_id must not be blank".into() });
        }
        self.pii_filter.validate()?;
        validate_absolute_iri(&self.scheme.scheme_id)
            .map_err(|e| TrainerError::InvalidRevision { detail: format!("scheme_id: {e}") })?;

        let mut seen_iris = HashSet::with_capacity(self.concepts.len());
        for c in &self.concepts {
            validate_absolute_iri(&c.iri).map_err(|e| TrainerError::InvalidRevision { detail: e.to_string() })?;
            if !seen_iris.insert(c.iri.as_str()) {
                return Err(TrainerError::InvalidRevision { detail: format!("duplicate concept IRI '{}'", c.iri) });
            }
            if c.pref_labels.is_empty() || c.pref_labels.iter().any(|l| l.text.trim().is_empty()) {
                return Err(TrainerError::InvalidRevision {
                    detail: format!("concept '{}' must carry at least one non-blank pref_label", c.iri),
                });
            }
            for tag in &c.pii_tags {
                if tag.kind.trim().is_empty() || tag.permission_ref.trim().is_empty() {
                    return Err(TrainerError::InvalidRevision {
                        detail: format!("concept '{}' carries a PiiTag with blank kind or permission_ref", c.iri),
                    });
                }
            }
            for link in c.broader.iter().chain(&c.narrower).chain(&c.related) {
                validate_absolute_iri(link)
                    .map_err(|e| TrainerError::InvalidRevision { detail: format!("concept '{}' link: {e}", c.iri) })?;
            }
            if c.status == ConceptStatus::Proposed && c.evidence.is_empty() {
                return Err(TrainerError::InvalidRevision {
                    detail: format!("proposed concept '{}' must carry DecisionEvidence", c.iri),
                });
            }
        }
        Ok(())
    }

    /// Iterates over all newly [`ConceptStatus::Proposed`] concepts in this revision.
    pub fn proposed_concepts(&self) -> impl Iterator<Item = &OntologyConcept> {
        self.concepts.iter().filter(|c| c.status == ConceptStatus::Proposed)
    }

    /// Converts this revision into a validated [`ConceptScheme`], including
    /// [`ConceptStatus::Proposed`] concepts when `include_proposed` is `true`
    /// and always excluding [`ConceptStatus::Rejected`] concepts.
    pub fn to_concept_scheme(&self, include_proposed: bool) -> Result<ConceptScheme, SchemeError> {
        let kept_iris: HashSet<&str> = self
            .concepts
            .iter()
            .filter(|c| match c.status {
                ConceptStatus::Accepted => true,
                ConceptStatus::Proposed => include_proposed,
                ConceptStatus::Rejected => false,
            })
            .map(|c| c.iri.as_str())
            .collect();

        let map_labels = |labels: &[LocalizedLabel]| -> Vec<LocalizedText> {
            labels
                .iter()
                .map(|l| LocalizedText {
                    text: l.text.clone(),
                    lang: (!l.lang.trim().is_empty()).then(|| l.lang.clone()),
                })
                .collect()
        };

        let concepts: Vec<Concept> = self
            .concepts
            .iter()
            .filter(|c| kept_iris.contains(c.iri.as_str()))
            .map(|c| Concept {
                iri: c.iri.clone(),
                pref_labels: map_labels(&c.pref_labels),
                alt_labels: map_labels(&c.alt_labels),
                hidden_labels: map_labels(&c.hidden_labels),
                definitions: c
                    .definitions
                    .iter()
                    .map(|d| LocalizedText {
                        text: d.text.clone(),
                        lang: (!d.lang.trim().is_empty()).then(|| d.lang.clone()),
                    })
                    .collect(),
                broader: c.broader.iter().filter(|i| kept_iris.contains(i.as_str())).cloned().collect(),
                narrower: c.narrower.iter().filter(|i| kept_iris.contains(i.as_str())).cloned().collect(),
                related: c.related.iter().filter(|i| kept_iris.contains(i.as_str())).cloned().collect(),
            })
            .collect();

        ConceptScheme::new(&self.scheme.scheme_id, concepts)
    }

    /// Renders active concepts (`Accepted`, plus `Proposed` when `include_proposed` is `true`)
    /// as valid W3C SKOS Turtle.
    pub fn to_skos_turtle(&self, include_proposed: bool) -> String {
        let mut out = String::from("@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n\n");
        out.push_str(&format!("<{}> a skos:ConceptScheme", self.scheme.scheme_id));
        for lbl in &self.scheme.pref_labels {
            out.push_str(&format!(" ;\n    skos:prefLabel {}", turtle_literal(&lbl.text, &lbl.lang)));
        }
        out.push_str(" .\n\n");

        for c in &self.concepts {
            let keep = match c.status {
                ConceptStatus::Accepted => true,
                ConceptStatus::Proposed => include_proposed,
                ConceptStatus::Rejected => false,
            };
            if !keep {
                continue;
            }
            out.push_str(&format!("<{}> a skos:Concept ;\n    skos:inScheme <{}>", c.iri, self.scheme.scheme_id));
            for l in &c.pref_labels {
                out.push_str(&format!(" ;\n    skos:prefLabel {}", turtle_literal(&l.text, &l.lang)));
            }
            for l in &c.alt_labels {
                out.push_str(&format!(" ;\n    skos:altLabel {}", turtle_literal(&l.text, &l.lang)));
            }
            for l in &c.hidden_labels {
                out.push_str(&format!(" ;\n    skos:hiddenLabel {}", turtle_literal(&l.text, &l.lang)));
            }
            for d in &c.definitions {
                out.push_str(&format!(" ;\n    skos:definition {}", turtle_literal(&d.text, &d.lang)));
            }
            for b in &c.broader {
                out.push_str(&format!(" ;\n    skos:broader <{b}>"));
            }
            for n in &c.narrower {
                out.push_str(&format!(" ;\n    skos:narrower <{n}>"));
            }
            for r in &c.related {
                out.push_str(&format!(" ;\n    skos:related <{r}>"));
            }
            out.push_str(" .\n\n");
        }
        out
    }
}

impl ConceptEmbeddingSet {
    /// Builds an exact [`VectorIndex<u32>`] aligned 1-to-1 with `scheme.concepts()`
    /// from the published embeddings without re-running the encoder.
    pub fn to_vector_index(&self, scheme: &ConceptScheme) -> Result<VectorIndex<u32>, SchemeError> {
        if self.dim == 0 {
            return Err(SchemeError::IndexError { detail: "ConceptEmbeddingSet.dim must be > 0".into() });
        }
        let norm = if self.l2_normalized { Normalization::Unit } else { Normalization::None };
        let space = Space::new(self.model.clone(), self.dim, norm);
        let mut builder =
            IndexBuilder::new(space, Metric::Cosine).map_err(|e| SchemeError::IndexError { detail: e.to_string() })?;

        let by_iri: BTreeMap<&str, &[f32]> =
            self.entries.iter().map(|r| (r.concept_iri.as_str(), r.vector.as_slice())).collect();

        for (idx, concept) in scheme.concepts().iter().enumerate() {
            let Some(vec) = by_iri.get(concept.iri.as_str()) else {
                return Err(SchemeError::IndexError {
                    detail: format!(
                        "ConceptEmbeddingSet '{}' is missing embedding for concept '{}'",
                        self.revision_id, concept.iri
                    ),
                });
            };
            if vec.len() != self.dim as usize {
                return Err(SchemeError::IndexError {
                    detail: format!(
                        "concept '{}' vector length {} does not match dim {}",
                        concept.iri,
                        vec.len(),
                        self.dim
                    ),
                });
            }
            builder
                .push(vec, idx as u32)
                .map_err(|e| SchemeError::IndexError { detail: format!("concept '{}': {e}", concept.iri) })?;
        }
        Ok(builder.build())
    }

    /// Loads `revision` and these published embeddings directly into a ready [`OntologyProvider`]
    /// so [`crate::ConceptTagger`] and [`crate::EntityLinker`] immediately link the proposed concepts.
    pub fn to_ontology_provider(
        &self,
        revision: &OntologyRevision,
        include_proposed: bool,
        options: ConceptProviderOptions,
    ) -> Result<OntologyProvider, SchemeError> {
        let scheme = revision.to_concept_scheme(include_proposed)?;
        let vindex = self.to_vector_index(&scheme)?;
        OntologyProvider::from_vector_index(scheme, Arc::new(vindex), options)
    }
}

fn turtle_literal(text: &str, lang: &str) -> String {
    let mut escaped = String::with_capacity(text.len() + 8);
    escaped.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            other => escaped.push(other),
        }
    }
    escaped.push('"');
    let clean_lang = lang.trim();
    if !clean_lang.is_empty() {
        escaped.push('@');
        escaped.push_str(clean_lang);
    }
    escaped
}
