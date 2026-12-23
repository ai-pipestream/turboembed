//! [`OntologyProvider`] implementing [`KbProvider`] over a [`ConceptScheme`]
//! with alias matching (`prefLabel`, `altLabel`, `hiddenLabel`, OWL `rdfs:label`,
//! Ossie `name`) and exact dense nearest-neighbour retrieval in [`VectorIndex`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use turbo::manifest::PromptRole;
use turbo_analysis_layers::ConceptCandidatePath;
use turbo_matcher::FuzzyMatchPolicy;
use turbo_vector_index::{Metric, Normalization, Space, VectorIndex};

use crate::kb::KnowledgeBase;
use crate::providers::{CatalogProvider, KbProvider, RawCandidate};
use crate::similarity::{alias_similarity, fold_alias};

use super::embed::ConceptEncoder;
use super::entry::{build_kb_entities, collect_alias_candidates, rank_and_cap_paths, raw_candidate_from_kb};
use super::{Concept, ConceptScheme, SchemeError, SchemeReadOptions, read_scheme_path};

/// Configuration for [`OntologyProvider`] concept indexing and candidate generation.
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptProviderOptions {
    /// Minimum cosine similarity in `[-1.0, 1.0]` required to admit a candidate
    /// found purely by dense retrieval without an alias match (and to mark an
    /// alias-matched candidate as [`ConceptCandidatePath::Both`]).
    pub min_dense_similarity: f32,
    /// Number of dense nearest neighbours retrieved per mention (`0` uses `max_candidates`).
    pub dense_top_k: usize,
    /// Semantic entity types assigned to every concept (defaults to `["CONCEPT"]`).
    pub entity_types: Vec<String>,
    /// Popularity prior in `[0.0, 1.0]` assigned to each concept (defaults to `0.65`).
    pub default_popularity_prior: f64,
    /// Prompt role applied when embedding concept texts at load time.
    pub concept_prompt: PromptRole,
}

impl Default for ConceptProviderOptions {
    fn default() -> Self {
        Self {
            min_dense_similarity: 0.45,
            dense_top_k: 16,
            entity_types: vec!["CONCEPT".to_owned()],
            default_popularity_prior: 0.65,
            concept_prompt: PromptRole::Document,
        }
    }
}

impl ConceptProviderOptions {
    pub fn validate(&self) -> Result<(), SchemeError> {
        if !self.min_dense_similarity.is_finite() || !(-1.0..=1.0).contains(&self.min_dense_similarity) {
            return Err(SchemeError::InvalidOptions {
                detail: format!("min_dense_similarity {} must be finite and in [-1.0, 1.0]", self.min_dense_similarity),
            });
        }
        if !self.default_popularity_prior.is_finite() || !(0.0..=1.0).contains(&self.default_popularity_prior) {
            return Err(SchemeError::InvalidOptions {
                detail: format!(
                    "default_popularity_prior {} must be finite and in [0.0, 1.0]",
                    self.default_popularity_prior
                ),
            });
        }
        Ok(())
    }
}

/// [`KbProvider`] over a validated [`ConceptScheme`] combining normalized alias
/// lookup with dense nearest-neighbour search in [`turbo_vector_index::VectorIndex`].
#[derive(Clone)]
pub struct OntologyProvider {
    provider_id: String,
    scheme: Arc<ConceptScheme>,
    kb: Arc<KnowledgeBase>,
    vector_index: Arc<VectorIndex<u32>>,
    options: ConceptProviderOptions,
}

impl std::fmt::Debug for OntologyProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OntologyProvider")
            .field("provider_id", &self.provider_id)
            .field("scheme_id", &self.scheme.scheme_id())
            .field("concepts", &self.scheme.len())
            .field("space", self.vector_index.space())
            .field("options", &self.options)
            .finish()
    }
}

impl OntologyProvider {
    /// Embeds `scheme` on `encoder`'s device in batched passes and builds an [`OntologyProvider`].
    pub fn load(
        scheme: ConceptScheme,
        encoder: &mut ConceptEncoder,
        options: ConceptProviderOptions,
    ) -> Result<Self, SchemeError> {
        options.validate()?;
        let vindex = encoder.embed_scheme(&scheme, options.concept_prompt)?;
        Self::from_vector_index(scheme, Arc::new(vindex), options)
    }

    /// Reads a concept scheme from `scheme_path`, embeds its concepts on `encoder`'s
    /// device, and returns the ready [`OntologyProvider`].
    pub fn load_path(
        scheme_path: &Path,
        read_options: &SchemeReadOptions,
        encoder: &mut ConceptEncoder,
        options: ConceptProviderOptions,
    ) -> Result<Self, SchemeError> {
        let scheme = read_scheme_path(scheme_path, read_options)?;
        Self::load(scheme, encoder, options)
    }

    /// Builds an [`OntologyProvider`] from a validated [`ConceptScheme`] and a pre-built
    /// [`VectorIndex<u32>`] whose row `i` carries metadata `i as u32`.
    pub fn from_vector_index(
        scheme: ConceptScheme,
        vector_index: Arc<VectorIndex<u32>>,
        options: ConceptProviderOptions,
    ) -> Result<Self, SchemeError> {
        Self::from_shared_scheme(Arc::new(scheme), vector_index, options)
    }

    /// Builds an [`OntologyProvider`] from a shared `Arc<ConceptScheme>` and a pre-built
    /// [`VectorIndex<u32>`].
    pub fn from_shared_scheme(
        scheme: Arc<ConceptScheme>,
        vector_index: Arc<VectorIndex<u32>>,
        options: ConceptProviderOptions,
    ) -> Result<Self, SchemeError> {
        options.validate()?;
        if vector_index.len() != scheme.len() {
            return Err(SchemeError::IndexError {
                detail: format!(
                    "vector index has {} rows, concept scheme '{}' has {} concepts",
                    vector_index.len(),
                    scheme.scheme_id(),
                    scheme.len()
                ),
            });
        }
        for row in 0..vector_index.len() as u32 {
            let meta = *vector_index.meta(row);
            if meta != row {
                return Err(SchemeError::IndexError {
                    detail: format!("vector index row {row} maps to concept index {meta}, expected {row}"),
                });
            }
        }
        let provider_id = scheme.scheme_id().to_owned();
        let entities = build_kb_entities(&scheme, &options);
        let kb = KnowledgeBase::from_entities(&provider_id, entities)
            .map_err(|e| SchemeError::IndexError { detail: e.to_string() })?;
        Ok(Self { provider_id, scheme, kb: Arc::new(kb), vector_index, options })
    }

    /// Overrides the provider identifier reported on emitted candidates while
    /// retaining `self.scheme().scheme_id()`.
    pub fn with_provider_id(mut self, provider_id: impl Into<String>) -> Result<Self, SchemeError> {
        let id = provider_id.into();
        turbo_analysis::iri::check_scheme_id(&id).map_err(|detail| SchemeError::InvalidOptions { detail })?;
        self.provider_id = id;
        Ok(self)
    }

    pub fn scheme(&self) -> &ConceptScheme {
        &self.scheme
    }

    pub fn shared_scheme(&self) -> &Arc<ConceptScheme> {
        &self.scheme
    }

    pub fn knowledge_base(&self) -> &KnowledgeBase {
        &self.kb
    }

    pub fn vector_index(&self) -> &Arc<VectorIndex<u32>> {
        &self.vector_index
    }

    pub fn space(&self) -> &Space {
        self.vector_index.space()
    }

    pub fn options(&self) -> &ConceptProviderOptions {
        &self.options
    }

    /// Returns an alias-only [`CatalogProvider`] over the exact same concept catalog
    /// without the dense vector index, for baseline evaluation against alias match alone.
    pub fn alias_only_provider(&self) -> CatalogProvider {
        CatalogProvider::from_arc(Arc::clone(&self.kb))
    }

    /// Generates ranked candidates paired with the exact [`ConceptCandidatePath`]
    /// (`Alias`, `Dense`, or `Both`) that retrieved each concept.
    pub fn generate_concept_candidates(
        &self,
        mention_text: &str,
        query_vector: Option<(&Space, &[f32])>,
        max_candidates: usize,
        fuzzy_threshold: f64,
        fuzzy_policy: FuzzyMatchPolicy,
    ) -> Vec<(RawCandidate, ConceptCandidatePath)> {
        if max_candidates == 0 {
            return Vec::new();
        }
        let query_folded = fold_alias(mention_text);
        let mut by_concept: HashMap<u32, (RawCandidate, bool, bool)> = HashMap::new();

        if fuzzy_policy.is_enabled() {
            let alias_cands = crate::policy::generate_with_policy(
                self,
                mention_text,
                None,
                max_candidates,
                fuzzy_threshold,
                fuzzy_policy,
            );
            for mut c in alias_cands {
                c.provider_id.clone_from(&self.provider_id);
                if let Some((idx, _)) = self.kb.entity_by_id(&c.kb_id) {
                    by_concept.insert(idx, (c, true, false));
                }
            }
        } else {
            collect_alias_candidates(
                &self.kb,
                &self.provider_id,
                &query_folded,
                max_candidates,
                fuzzy_threshold,
                &mut by_concept,
            );
        }

        if let Some((space, vec_slice)) = query_vector {
            self.merge_dense_candidates(&query_folded, space, vec_slice, max_candidates, &mut by_concept);
        }

        rank_and_cap_paths(by_concept.into_values().collect(), max_candidates)
    }

    fn candidate_from_idx(
        &self,
        idx: u32,
        matched_alias: String,
        alias_prior: f64,
        match_similarity: f64,
        vector_score: Option<f64>,
    ) -> Option<RawCandidate> {
        raw_candidate_from_kb(
            &self.kb,
            &self.provider_id,
            idx,
            matched_alias,
            alias_prior,
            match_similarity,
            vector_score,
        )
    }

    fn closest_concept_label<'a>(&'a self, concept: &'a Concept, query_folded: &str) -> (&'a str, f64) {
        let mut best_label = concept.canonical_label();
        let mut best_sim =
            if query_folded.is_empty() { 0.0 } else { alias_similarity(query_folded, &fold_alias(best_label)) };
        if query_folded.is_empty() {
            return (best_label, best_sim);
        }
        for label in concept.pref_labels.iter().chain(&concept.alt_labels).chain(&concept.hidden_labels) {
            let folded = fold_alias(&label.text);
            if folded.is_empty() {
                continue;
            }
            let sim = alias_similarity(query_folded, &folded);
            if sim > best_sim {
                best_sim = sim;
                best_label = &label.text;
            }
        }
        (best_label, best_sim)
    }

    fn merge_dense_candidates(
        &self,
        query_folded: &str,
        space: &Space,
        vec_slice: &[f32],
        max_candidates: usize,
        by_concept: &mut HashMap<u32, (RawCandidate, bool, bool)>,
    ) {
        for (&ent_idx, (cand, _, _)) in by_concept.iter_mut() {
            if let Ok(cos) = self.vector_index.score(space, vec_slice, ent_idx) {
                let vscore = f64::from(cos).clamp(0.0, 1.0);
                cand.vector_score = Some(cand.vector_score.map_or(vscore, |prev| prev.max(vscore)));
            }
        }

        let k =
            if self.options.dense_top_k > 0 { self.options.dense_top_k.max(max_candidates) } else { max_candidates };
        let Ok(hits) = self.vector_index.top_k(space, vec_slice, k) else {
            return;
        };
        for hit in hits {
            let ent_idx = *self.vector_index.meta(hit.row);
            let vscore = f64::from(hit.score).clamp(0.0, 1.0);
            let dense_admitted = hit.score >= self.options.min_dense_similarity;
            if let Some((existing, _, is_dense)) = by_concept.get_mut(&ent_idx) {
                existing.vector_score = Some(existing.vector_score.map_or(vscore, |prev| prev.max(vscore)));
                if dense_admitted {
                    *is_dense = true;
                }
                continue;
            }
            if !dense_admitted {
                continue;
            }
            let Some(concept) = self.scheme.concepts().get(ent_idx as usize) else {
                continue;
            };
            let (matched_label, lex_sim) = self.closest_concept_label(concept, query_folded);
            let match_sim = if lex_sim >= 0.75 { lex_sim } else { vscore * 0.25 };
            let alias_prior = (vscore * 0.25).clamp(0.0, 1.0);
            if let Some(cand) =
                self.candidate_from_idx(ent_idx, matched_label.to_owned(), alias_prior, match_sim, Some(vscore))
            {
                by_concept.insert(ent_idx, (cand, false, true));
            }
        }
    }
}

impl KbProvider for OntologyProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    fn generate_candidates(
        &self,
        mention_text: &str,
        query_vector: Option<(&Space, &[f32])>,
        max_candidates: usize,
        fuzzy_threshold: f64,
    ) -> Vec<RawCandidate> {
        self.generate_concept_candidates(
            mention_text,
            query_vector,
            max_candidates,
            fuzzy_threshold,
            FuzzyMatchPolicy::default(),
        )
        .into_iter()
        .map(|(c, _)| c)
        .collect()
    }

    fn generate_candidates_with_policy(
        &self,
        mention_text: &str,
        query_vector: Option<(&Space, &[f32])>,
        max_candidates: usize,
        fuzzy_threshold: f64,
        fuzzy_policy: FuzzyMatchPolicy,
    ) -> Vec<RawCandidate> {
        self.generate_concept_candidates(mention_text, query_vector, max_candidates, fuzzy_threshold, fuzzy_policy)
            .into_iter()
            .map(|(c, _)| c)
            .collect()
    }

    fn lookup_by_id(&self, kb_id: &str) -> Option<RawCandidate> {
        let (idx, ent) = self.kb.entity_by_id(kb_id)?;
        self.candidate_from_idx(idx, ent.name.clone(), 1.0, 1.0, None)
    }

    fn term_idf(&self, term: &str) -> f64 {
        self.kb.term_idf(term)
    }

    fn fingerprint(&self) -> u64 {
        let space = self.vector_index.space();
        let mut h = turbo_analysis::Fnv1a::with_seed(self.kb.fingerprint());
        h.str(&self.provider_id);
        h.f32(self.options.min_dense_similarity);
        h.usize(self.options.dense_top_k);
        h.u8(match self.options.concept_prompt {
            PromptRole::None => 0,
            PromptRole::Query => 1,
            PromptRole::Document => 2,
        });
        h.usize(self.vector_index.len());
        h.u32(space.dim);
        h.str(&space.model.id);
        h.str(&space.model.revision);
        h.str(&space.model.sha256);
        h.u8(match space.normalization {
            Normalization::Unit => 1,
            Normalization::None => 0,
        });
        h.u8(match self.vector_index.metric() {
            Metric::Dot => 0,
            Metric::Cosine => 1,
        });
        h.finish()
    }
}
