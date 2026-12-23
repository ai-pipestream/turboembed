//! [`ConceptProviderEntry`]: wraps either a dense + alias [`OntologyProvider`]
//! or an encoder-free alias-only [`ConceptScheme`] for [`super::ConceptTagger`].

use std::collections::HashMap;
use std::sync::Arc;

use turbo_analysis::Fnv1a;
use turbo_analysis_layers::ConceptCandidatePath;
use turbo_matcher::FuzzyMatchPolicy;
use turbo_vector_index::Space;

use crate::kb::{KbEntity, KnowledgeBase};
use crate::providers::{KbProvider, RawCandidate};
use crate::similarity::fold_alias;

use super::provider::{ConceptProviderOptions, OntologyProvider};
use super::{ConceptScheme, SchemeError};

const PREF_LABEL_WEIGHT: f64 = 2.0;
const ALT_LABEL_WEIGHT: f64 = 1.4;
const HIDDEN_LABEL_WEIGHT: f64 = 1.0;

/// One ontology provider registered on [`super::ConceptTagger`]: either a dense
/// + alias [`OntologyProvider`] or an encoder-free alias-only [`ConceptScheme`].
#[derive(Clone)]
pub enum ConceptProviderEntry {
    /// Hybrid alias + dense [`OntologyProvider`] backed by [`turbo_vector_index::VectorIndex`].
    Dense(Arc<OntologyProvider>),
    /// Lexical alias-only [`ConceptScheme`] provider used when no dense encoder is attached.
    AliasOnly { provider_id: String, scheme: Arc<ConceptScheme>, kb: Arc<KnowledgeBase> },
}

impl std::fmt::Debug for ConceptProviderEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConceptProviderEntry")
            .field("provider_id", &self.provider_id())
            .field("scheme_id", &self.scheme().scheme_id())
            .field("dense", &matches!(self, Self::Dense(_)))
            .finish()
    }
}

impl ConceptProviderEntry {
    /// Wraps a dense + alias [`OntologyProvider`].
    pub fn from_provider(provider: OntologyProvider) -> Self {
        Self::Dense(Arc::new(provider))
    }

    /// Wraps a shared `Arc<OntologyProvider>`.
    pub fn from_shared_provider(provider: Arc<OntologyProvider>) -> Self {
        Self::Dense(provider)
    }

    /// Builds an alias-only provider over `scheme` without requiring a dense encoder.
    pub fn alias_only(scheme: ConceptScheme, options: ConceptProviderOptions) -> Result<Self, SchemeError> {
        Self::alias_only_shared(Arc::new(scheme), options)
    }

    /// Builds an alias-only provider over a shared `Arc<ConceptScheme>`.
    pub fn alias_only_shared(scheme: Arc<ConceptScheme>, options: ConceptProviderOptions) -> Result<Self, SchemeError> {
        options.validate()?;
        let provider_id = scheme.scheme_id().to_owned();
        let entities = build_kb_entities(&scheme, &options);
        let kb = KnowledgeBase::from_entities(&provider_id, entities)
            .map_err(|e| SchemeError::IndexError { detail: e.to_string() })?;
        Ok(Self::AliasOnly { provider_id, scheme, kb: Arc::new(kb) })
    }

    /// Overrides the reported `provider_id` while retaining `scheme().scheme_id()`.
    pub fn with_provider_id(self, id: impl Into<String>) -> Result<Self, SchemeError> {
        let id = id.into();
        turbo_analysis::iri::check_scheme_id(&id).map_err(|detail| SchemeError::InvalidOptions { detail })?;
        match self {
            Self::Dense(arc) => {
                let updated = (*arc).clone().with_provider_id(id)?;
                Ok(Self::Dense(Arc::new(updated)))
            }
            Self::AliasOnly { scheme, kb, .. } => Ok(Self::AliasOnly { provider_id: id, scheme, kb }),
        }
    }

    pub fn scheme(&self) -> &ConceptScheme {
        match self {
            Self::Dense(p) => p.scheme(),
            Self::AliasOnly { scheme, .. } => scheme,
        }
    }

    pub fn space(&self) -> Option<&Space> {
        match self {
            Self::Dense(p) => Some(p.space()),
            Self::AliasOnly { .. } => None,
        }
    }

    pub fn generate_concept_candidates(
        &self,
        mention_text: &str,
        query_vector: Option<(&Space, &[f32])>,
        max_candidates: usize,
        fuzzy_threshold: f64,
        fuzzy_policy: FuzzyMatchPolicy,
    ) -> Vec<(RawCandidate, ConceptCandidatePath)> {
        match self {
            Self::Dense(p) => {
                p.generate_concept_candidates(mention_text, query_vector, max_candidates, fuzzy_threshold, fuzzy_policy)
            }
            Self::AliasOnly { provider_id, kb, .. } => {
                if max_candidates == 0 {
                    return Vec::new();
                }
                let mut by_concept: HashMap<u32, (RawCandidate, bool, bool)> = HashMap::new();
                if fuzzy_policy.is_enabled() {
                    let cands = crate::policy::generate_with_policy(
                        self,
                        mention_text,
                        None,
                        max_candidates,
                        fuzzy_threshold,
                        fuzzy_policy,
                    );
                    for mut c in cands {
                        c.provider_id.clone_from(provider_id);
                        if let Some((idx, _)) = kb.entity_by_id(&c.kb_id) {
                            by_concept.insert(idx, (c, true, false));
                        }
                    }
                } else {
                    let query_folded = fold_alias(mention_text);
                    collect_alias_candidates(
                        kb,
                        provider_id,
                        &query_folded,
                        max_candidates,
                        fuzzy_threshold,
                        &mut by_concept,
                    );
                }
                rank_and_cap_paths(by_concept.into_values().collect(), max_candidates)
            }
        }
    }
}

impl KbProvider for ConceptProviderEntry {
    fn provider_id(&self) -> &str {
        match self {
            Self::Dense(p) => p.provider_id(),
            Self::AliasOnly { provider_id, .. } => provider_id,
        }
    }

    fn generate_candidates(
        &self,
        mention: &str,
        qvec: Option<(&Space, &[f32])>,
        cap: usize,
        thresh: f64,
    ) -> Vec<RawCandidate> {
        self.generate_candidates_with_policy(mention, qvec, cap, thresh, FuzzyMatchPolicy::default())
    }

    fn generate_candidates_with_policy(
        &self,
        mention: &str,
        qvec: Option<(&Space, &[f32])>,
        cap: usize,
        thresh: f64,
        policy: FuzzyMatchPolicy,
    ) -> Vec<RawCandidate> {
        strip_candidate_paths(self.generate_concept_candidates(mention, qvec, cap, thresh, policy))
    }

    fn lookup_by_id(&self, kb_id: &str) -> Option<RawCandidate> {
        match self {
            Self::Dense(p) => p.lookup_by_id(kb_id),
            Self::AliasOnly { provider_id, kb, .. } => {
                let (idx, ent) = kb.entity_by_id(kb_id)?;
                raw_candidate_from_kb(kb, provider_id, idx, ent.name.clone(), 1.0, 1.0, None)
            }
        }
    }

    fn term_idf(&self, term: &str) -> f64 {
        match self {
            Self::Dense(p) => p.term_idf(term),
            Self::AliasOnly { kb, .. } => kb.term_idf(term),
        }
    }

    fn fingerprint(&self) -> u64 {
        match self {
            Self::Dense(p) => p.fingerprint(),
            Self::AliasOnly { provider_id, kb, .. } => {
                let mut h = Fnv1a::with_seed(kb.fingerprint());
                h.str(provider_id).u8(0);
                h.finish()
            }
        }
    }
}

pub(super) fn strip_candidate_paths(cands: Vec<(RawCandidate, ConceptCandidatePath)>) -> Vec<RawCandidate> {
    cands.into_iter().map(|(c, _)| c).collect()
}

pub(super) fn raw_candidate_from_kb(
    kb: &KnowledgeBase,
    provider_id: &str,
    idx: u32,
    matched_alias: String,
    alias_prior: f64,
    match_similarity: f64,
    vector_score: Option<f64>,
) -> Option<RawCandidate> {
    let ent = kb.entity(idx)?;
    Some(RawCandidate {
        kb_id: ent.id.clone(),
        provider_id: provider_id.to_owned(),
        canonical_name: ent.name.clone(),
        matched_alias,
        alias_prior: alias_prior.clamp(0.0, 1.0),
        popularity_prior: ent.popularity_prior.clamp(0.0, 1.0),
        match_similarity: match_similarity.clamp(0.0, 1.0),
        entity_types: ent.entity_types.clone(),
        context_terms: kb.context_terms(idx).to_vec(),
        related_ids: ent.related_ids.clone(),
        vector_score,
    })
}

pub(super) fn collect_alias_candidates(
    kb: &KnowledgeBase,
    provider_id: &str,
    query_folded: &str,
    max_candidates: usize,
    fuzzy_threshold: f64,
    by_concept: &mut HashMap<u32, (RawCandidate, bool, bool)>,
) {
    if !query_folded.is_empty()
        && let Some(postings) = kb.exact_postings(query_folded)
    {
        for p in postings.iter().take(max_candidates) {
            if let Some(c) =
                raw_candidate_from_kb(kb, provider_id, p.entity_idx, p.matched_alias.clone(), p.alias_prior, 1.0, None)
            {
                by_concept.insert(p.entity_idx, (c, true, false));
            }
        }
    }
    let threshold = fuzzy_threshold.clamp(0.0, 1.0);
    if !query_folded.is_empty() && threshold < 1.0 && by_concept.len() < max_candidates {
        let needed = max_candidates - by_concept.len();
        let hits = kb.fuzzy_match_entities(query_folded, threshold, needed, |id| by_concept.contains_key(&id));
        for (ent_idx, alias, prior, sim) in hits {
            if let Some(c) = raw_candidate_from_kb(kb, provider_id, ent_idx, alias, prior, sim, None) {
                by_concept.insert(ent_idx, (c, true, false));
            }
        }
    }
}

pub(super) fn build_kb_entities(scheme: &ConceptScheme, options: &ConceptProviderOptions) -> Vec<KbEntity> {
    scheme
        .concepts()
        .iter()
        .map(|c| {
            let mut ent = KbEntity::new(&c.iri, c.canonical_label())
                .with_types(options.entity_types.iter().cloned())
                .with_prior(options.default_popularity_prior)
                .with_related(c.related_iris());
            if !c.definitions.is_empty() {
                let desc: Vec<&str> = c.definitions.iter().map(|d| d.text.as_str()).collect();
                ent = ent.with_description(desc.join(" "));
            }
            for p in &c.pref_labels {
                ent = ent.with_alias(&p.text, PREF_LABEL_WEIGHT);
            }
            for a in &c.alt_labels {
                ent = ent.with_alias(&a.text, ALT_LABEL_WEIGHT);
            }
            for h in &c.hidden_labels {
                ent = ent.with_alias(&h.text, HIDDEN_LABEL_WEIGHT);
            }
            ent
        })
        .collect()
}

pub(super) fn rank_and_cap_paths(
    mut out: Vec<(RawCandidate, bool, bool)>,
    max_candidates: usize,
) -> Vec<(RawCandidate, ConceptCandidatePath)> {
    out.sort_by(|(a, _, _), (b, _, _)| {
        let a_best = a.match_similarity.max(a.vector_score.unwrap_or(0.0));
        let b_best = b.match_similarity.max(b.vector_score.unwrap_or(0.0));
        b_best
            .total_cmp(&a_best)
            .then_with(|| b.match_similarity.total_cmp(&a.match_similarity))
            .then_with(|| b.alias_prior.total_cmp(&a.alias_prior))
            .then_with(|| b.popularity_prior.total_cmp(&a.popularity_prior))
            .then_with(|| a.kb_id.cmp(&b.kb_id))
    });
    out.truncate(max_candidates);
    out.into_iter()
        .map(|(c, is_alias, is_dense)| {
            let path = match (is_alias, is_dense) {
                (true, true) => ConceptCandidatePath::Both,
                (false, true) => ConceptCandidatePath::Dense,
                _ => ConceptCandidatePath::Alias,
            };
            (c, path)
        })
        .collect()
}
