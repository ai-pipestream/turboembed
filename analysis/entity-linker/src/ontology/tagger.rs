//! [`ConceptTagger`]: links document occurrences (`Entities`, `Keywords`,
//! and/or `PhraseChunks` `NP` noun chunks) to concepts in one or more loaded
//! ontology [`super::ConceptScheme`]s and writes [`Concepts`] (`turbo:concepts`).

use std::collections::HashMap;

use turbo::manifest::PromptRole;
use turbo_analysis::{Document, Error, Execution, Fnv1a, Ix, Key, KeyId, Layer, ModelRef, Provenance, Span, View};
use turbo_analysis_layers::{
    ConceptCandidatePath, ConceptInputSource, ConceptOccurrence, Concepts, Entities, Language, Sentences, Tokens,
    Vectors,
};
use turbo_vector_index::{Normalization, Space};

use crate::providers::{KbProvider, RawCandidate};
use crate::scorer::{LinkerConfig, context_overlap_score, score_all_mentions, type_compatibility};

use super::embed::ConceptEncoder;
use super::entry::ConceptProviderEntry;
use super::occurrences::{ConceptInputSelection, ExtractedOccurrence, build_occurrence_contexts, collect_occurrences};
use super::provider::OntologyProvider;

/// Output tuple of [`ConceptTagger::tag_with_provenance`]: produced [`Concepts`],
/// upstream read layer keys, and optional `(ModelRef, Execution)` provenance.
pub type TaggedConcepts = (Concepts, Vec<KeyId>, Option<(ModelRef, Execution)>);

/// Configuration for [`ConceptTagger`].
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptTaggerConfig {
    /// Disambiguation weights, fuzzy threshold, and minimum score (`nil_threshold`).
    pub linker: LinkerConfig,
    /// Document occurrence families (`entities`, `keywords`, `noun_chunks`) to link.
    pub inputs: ConceptInputSelection,
    /// Preferred BCP 47 language tags when selecting `pref_label` on a matched concept;
    /// when empty, falls back to the document's `turbo:language` layer or the concept's canonical label.
    pub languages: Vec<String>,
    /// Prompt role applied when embedding occurrence query slices on a [`ConceptEncoder`].
    pub query_prompt: PromptRole,
    /// Collapses duplicate `(fragments, scheme_id, concept_iri)` hits across overlapping input sources.
    pub deduplicate_same_span: bool,
}

impl Default for ConceptTaggerConfig {
    fn default() -> Self {
        Self {
            linker: LinkerConfig::default(),
            inputs: ConceptInputSelection::entities_only(),
            languages: Vec::new(),
            query_prompt: PromptRole::Query,
            deduplicate_same_span: true,
        }
    }
}

impl ConceptTaggerConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.linker.validate()?;
        if self.inputs.is_empty() {
            return Err(
                "ConceptTaggerConfig.inputs must select at least one of entities, keywords, or noun_chunks".into()
            );
        }
        if self.languages.iter().any(|l| l.trim().is_empty()) {
            return Err("ConceptTaggerConfig.languages must not contain blank language tags".into());
        }
        Ok(())
    }
}

/// Ontology concept tagger producing [`Concepts`] (`turbo:concepts`) over
/// caller-selected document occurrences (`Entities`, `Keywords`, `NounChunk`s).
#[derive(Clone)]
pub struct ConceptTagger {
    providers: Vec<ConceptProviderEntry>,
    config: ConceptTaggerConfig,
    vector_normalization: Normalization,
}

impl std::fmt::Debug for ConceptTagger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConceptTagger")
            .field("providers", &self.providers)
            .field("config", &self.config)
            .field("vector_normalization", &self.vector_normalization)
            .finish()
    }
}

impl ConceptTagger {
    pub const ID: &'static str = "turbo-entity-linker:concepts";
    pub const VERSION: &'static str = "1";

    /// Creates a [`ConceptTagger`] with `config` and no providers registered yet.
    pub fn new(config: ConceptTaggerConfig) -> Self {
        Self { providers: Vec::new(), config, vector_normalization: Normalization::Unit }
    }

    /// Sets the [`Normalization`] assumed when reading precomputed `Vectors<Entities>`.
    pub fn with_vector_normalization(mut self, normalization: Normalization) -> Self {
        self.vector_normalization = normalization;
        self
    }

    /// Registers a dense + alias [`OntologyProvider`].
    pub fn add_provider(mut self, provider: OntologyProvider) -> Self {
        if let Some(first) = self.providers.is_empty().then_some(provider.space().normalization) {
            self.vector_normalization = first;
        }
        self.providers.push(ConceptProviderEntry::from_provider(provider));
        self
    }

    /// Registers a [`ConceptProviderEntry`] (dense [`OntologyProvider`] or alias-only [`super::ConceptScheme`]).
    pub fn add_entry(mut self, entry: ConceptProviderEntry) -> Self {
        if self.providers.is_empty()
            && let Some(space) = entry.space()
        {
            self.vector_normalization = space.normalization;
        }
        self.providers.push(entry);
        self
    }

    pub fn config(&self) -> &ConceptTaggerConfig {
        &self.config
    }

    pub fn providers(&self) -> &[ConceptProviderEntry] {
        &self.providers
    }

    /// Deterministic configuration fingerprint covering providers and tagger options.
    pub fn config_hash(&self) -> u64 {
        let w = &self.config.linker.weights;
        let mut h = Fnv1a::new();
        h.u8(self.config.inputs.bits())
            .bool(self.config.deduplicate_same_span)
            .u8(match self.config.query_prompt {
                PromptRole::None => 0,
                PromptRole::Query => 1,
                PromptRole::Document => 2,
            })
            .f64(w.prior_weight)
            .f64(w.type_weight)
            .f64(w.context_weight)
            .f64(w.coherence_weight)
            .f64(self.config.linker.nil_threshold)
            .f64(self.config.linker.min_type_compatibility)
            .f64(self.config.linker.fuzzy_threshold)
            .usize(self.config.linker.max_candidates_per_provider)
            .usize(self.config.linker.context_window_tokens)
            .usize(self.config.languages.len());
        for lang in &self.config.languages {
            h.str(lang);
        }
        h.usize(self.providers.len());
        for p in &self.providers {
            h.str(p.provider_id()).str(p.scheme().scheme_id()).u64(p.fingerprint());
        }
        h.finish()
    }

    /// Links selected occurrences on `doc` (using `encoder` for dense query vectors when provided)
    /// and returns the validated [`Concepts`] layer.
    pub fn tag(&self, doc: &Document, encoder: Option<&mut ConceptEncoder>) -> Result<Concepts, Error> {
        let (concepts, _, _) = self.tag_with_provenance(doc, encoder)?;
        Ok(concepts)
    }

    /// Links selected occurrences on `doc` and adds [`Concepts`] (`turbo:concepts`)
    /// with full model, execution, and read-layer [`Provenance`].
    pub fn annotate_document(&self, doc: &mut Document, encoder: Option<&mut ConceptEncoder>) -> Result<(), Error> {
        let (concepts, reads, model_exec) = self.tag_with_provenance(doc, encoder)?;
        let (model, execution) = match model_exec {
            Some((m, e)) => (Some(m), Some(e)),
            None => (None, None),
        };
        doc.add(
            &Key::<Concepts>::DEFAULT,
            concepts,
            Provenance {
                annotator: Self::ID,
                version: Self::VERSION,
                config: self.config_hash(),
                model,
                execution,
                reads,
                on: Vec::new(),
            },
        )
    }

    /// Core tagging pass returning `(Concepts, read_keys, Option<(ModelRef, Execution)>)`.
    pub fn tag_with_provenance(
        &self,
        doc: &Document,
        encoder: Option<&mut ConceptEncoder>,
    ) -> Result<TaggedConcepts, Error> {
        self.config.validate().map_err(|detail| Error::Annotator { annotator: Self::ID, detail })?;
        if self.providers.is_empty() {
            return Err(Error::Annotator {
                annotator: Self::ID,
                detail: "ConceptTagger requires at least one registered concept provider".into(),
            });
        }
        let view = doc.require(&Key::<View>::DEFAULT)?;
        let (occurrences, mut reads) = collect_occurrences(Self::ID, doc, view, self.config.inputs)?;
        let model_exec = encoder.as_deref().map(|enc| (enc.model().clone(), enc.execution().clone()));
        if occurrences.is_empty() {
            return Ok((Concepts::new(view.id()), reads, model_exec));
        }

        let sentences = doc.get_key(&Key::<Sentences>::DEFAULT).filter(|s| s.spans.view() == view.id());
        if sentences.is_some() {
            reads.push(Key::<Sentences>::DEFAULT.id());
        }
        let tokens = doc.get_key(&Key::<Tokens>::DEFAULT).filter(|t| t.spans.view() == view.id());
        if tokens.is_some() && !reads.contains(&Key::<Tokens>::DEFAULT.id()) {
            reads.push(Key::<Tokens>::DEFAULT.id());
        }
        let effective_langs = resolve_languages(doc, &self.config.languages, &mut reads);

        let dense_space = self.providers.iter().find_map(ConceptProviderEntry::space).cloned();
        let precomputed_ent_vecs = if self.config.inputs.entities {
            doc.get_key(&Key::<Vectors<Entities>>::DEFAULT)
                .filter(|v| dense_space.as_ref().is_some_and(|sp| sp.dim == v.dim && sp.model == v.model))
        } else {
            None
        };
        if precomputed_ent_vecs.is_some() {
            reads.push(Key::<Vectors<Entities>>::DEFAULT.id());
        }

        let encoded_slices = if dense_space.is_some()
            && let Some(enc) = encoder
        {
            let mut to_encode: Vec<&str> = Vec::with_capacity(occurrences.len());
            for occ in &occurrences {
                let reused = occ.entity_index.is_some_and(|ei| {
                    precomputed_ent_vecs.is_some_and(|v| ei < v.len() && !v.is_empty(Ix::new(ei as u32)))
                });
                to_encode.push(if reused { "" } else { occ.surface.as_ref() });
            }
            let emb = enc
                .embed_slices(&to_encode, self.config.query_prompt)
                .map_err(|e| Error::Annotator { annotator: Self::ID, detail: e.to_string() })?;
            Some((enc.space(), emb))
        } else {
            None
        };
        let precomputed_space = precomputed_ent_vecs.map(|v| Space::of(v, self.vector_normalization));

        let (local_contexts, doc_contexts) = build_occurrence_contexts(
            view.text(),
            &occurrences,
            sentences,
            tokens,
            self.config.linker.context_window_tokens,
        );
        let slotted: Vec<SlottedProvider<'_>> = self
            .providers
            .iter()
            .enumerate()
            .map(|(slot, entry)| SlottedProvider { slot_key: slot.to_string(), entry })
            .collect();
        let kb_refs: Vec<&dyn KbProvider> = slotted.iter().map(|p| p as &dyn KbProvider).collect();
        let mut raw_per_occ: Vec<Vec<RawCandidate>> = Vec::with_capacity(occurrences.len());
        let mut type_scores: Vec<Vec<f64>> = Vec::with_capacity(occurrences.len());
        let mut path_maps: Vec<HashMap<(usize, String), ConceptCandidatePath>> = Vec::with_capacity(occurrences.len());

        for (i, occ) in occurrences.iter().enumerate() {
            let qvec: Option<(&Space, &[f32])> = if let (Some(ei), Some(vecs), Some(sp)) =
                (occ.entity_index, precomputed_ent_vecs, precomputed_space.as_ref())
                && ei < vecs.len()
                && !vecs.is_empty(Ix::new(ei as u32))
            {
                Some((sp, vecs.row(Ix::new(ei as u32))))
            } else if let Some((sp, emb)) = encoded_slices.as_ref()
                && let Some(row) = emb.row(i)
            {
                Some((sp, row))
            } else {
                None
            };

            let mut cands = Vec::new();
            let mut paths = HashMap::new();
            for (slot, sp) in slotted.iter().enumerate() {
                for (mut cand, path) in sp.entry.generate_concept_candidates(
                    &occ.surface,
                    qvec,
                    self.config.linker.max_candidates_per_provider,
                    self.config.linker.fuzzy_threshold,
                    self.config.linker.fuzzy_policy,
                ) {
                    cand.provider_id.clone_from(&sp.slot_key);
                    paths.insert((slot, cand.kb_id.clone()), path);
                    cands.push(cand);
                }
            }
            let ts: Vec<f64> = cands.iter().map(|c| type_compatibility(occ.ner_kind, &c.entity_types)).collect();
            raw_per_occ.push(cands);
            type_scores.push(ts);
            path_maps.push(paths);
        }

        let context_scores: Vec<Vec<f64>> = (0..occurrences.len())
            .map(|i| {
                raw_per_occ[i]
                    .iter()
                    .map(|c| context_overlap_score(c, &local_contexts[i], &doc_contexts[i], &kb_refs))
                    .collect()
            })
            .collect();
        let empty_boost = vec![HashMap::new(); occurrences.len()];
        let all_scored =
            score_all_mentions(&self.config.linker, &raw_per_occ, &type_scores, &context_scores, &empty_boost);

        let concepts = self.assemble_concepts(view, &occurrences, &all_scored, &path_maps, &effective_langs)?;
        Ok((concepts, reads, model_exec))
    }

    fn assemble_concepts(
        &self,
        view: &View,
        occurrences: &[ExtractedOccurrence<'_>],
        all_scored: &[Vec<crate::layer::CandidateLink>],
        path_maps: &[HashMap<(usize, String), ConceptCandidatePath>],
        effective_langs: &[String],
    ) -> Result<Concepts, Error> {
        struct PendingRow<'a> {
            fragments: &'a [Span],
            envelope: Span,
            scheme_id: &'a str,
            concept_iri: &'a str,
            pref_label: &'a str,
            score: f64,
            provider_id: &'a str,
            candidate_path: ConceptCandidatePath,
            input_source: ConceptInputSource,
        }

        let mut rows: Vec<PendingRow<'_>> = Vec::new();
        for (i, occ) in occurrences.iter().enumerate() {
            let Some(best) = all_scored[i].iter().find(|c| {
                c.type_score >= self.config.linker.min_type_compatibility && c.score >= self.config.linker.nil_threshold
            }) else {
                continue;
            };
            let Some(slot) = best.provider_id.parse::<usize>().ok() else {
                continue;
            };
            let Some(provider) = self.providers.get(slot) else {
                continue;
            };
            let Some(concept) = provider.scheme().concept_by_iri(&best.kb_id) else {
                continue;
            };
            let path = path_maps[i].get(&(slot, best.kb_id.clone())).copied().unwrap_or(ConceptCandidatePath::Alias);
            rows.push(PendingRow {
                fragments: &occ.fragments,
                envelope: occ.envelope,
                scheme_id: provider.scheme().scheme_id(),
                concept_iri: &concept.iri,
                pref_label: concept.preferred_label(effective_langs),
                score: best.score.clamp(0.0, 1.0),
                provider_id: provider.provider_id(),
                candidate_path: path,
                input_source: occ.source,
            });
        }

        rows.sort_by(|a, b| {
            a.envelope
                .start
                .cmp(&b.envelope.start)
                .then_with(|| a.envelope.end.cmp(&b.envelope.end))
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| a.input_source.cmp(&b.input_source))
                .then_with(|| a.scheme_id.cmp(b.scheme_id))
                .then_with(|| a.concept_iri.cmp(b.concept_iri))
        });

        let mut layer = Concepts::with_capacity(view.id(), rows.len());
        let mut seen: HashMap<(&[Span], &str, &str), ()> = HashMap::new();
        for r in rows {
            if self.config.deduplicate_same_span && seen.insert((r.fragments, r.scheme_id, r.concept_iri), ()).is_some()
            {
                continue;
            }
            let occ = ConceptOccurrence {
                span: r.envelope,
                scheme_id: r.scheme_id,
                concept_iri: r.concept_iri,
                pref_label: r.pref_label,
                score: r.score,
                provider_id: r.provider_id,
                candidate_path: r.candidate_path,
                input_source: r.input_source,
            };
            if r.fragments.len() <= 1 {
                layer.push(occ);
            } else {
                layer
                    .try_push_fragments(r.fragments, occ)
                    .map_err(|e| Error::Annotator { annotator: Self::ID, detail: e.to_string() })?;
            }
        }
        layer.check().map_err(|detail| Error::Annotator { annotator: Self::ID, detail })?;
        Ok(layer)
    }
}

fn resolve_languages(doc: &Document, configured: &[String], reads: &mut Vec<KeyId>) -> Vec<String> {
    if !configured.is_empty() {
        return configured.to_vec();
    }
    if let Some(lang) = doc.get_key(&Key::<Language>::DEFAULT)
        && let Some((code, _)) = lang.best()
    {
        reads.push(Key::<Language>::DEFAULT.id());
        return vec![iso639_to_bcp47(code).to_owned()];
    }
    Vec::new()
}

fn iso639_to_bcp47(code: &str) -> &str {
    match code.trim() {
        "eng" => "en",
        "deu" | "ger" => "de",
        "fra" | "fre" => "fr",
        "spa" => "es",
        "ita" => "it",
        "por" => "pt",
        "nld" | "dut" => "nl",
        "rus" => "ru",
        "zho" | "chi" => "zh",
        "jpn" => "ja",
        "kor" => "ko",
        "ara" => "ar",
        other => other,
    }
}

struct SlottedProvider<'a> {
    slot_key: String,
    entry: &'a ConceptProviderEntry,
}

impl KbProvider for SlottedProvider<'_> {
    fn provider_id(&self) -> &str {
        &self.slot_key
    }

    fn generate_candidates(
        &self,
        mention: &str,
        qvec: Option<(&Space, &[f32])>,
        cap: usize,
        thresh: f64,
    ) -> Vec<RawCandidate> {
        self.entry.generate_candidates(mention, qvec, cap, thresh)
    }

    fn lookup_by_id(&self, kb_id: &str) -> Option<RawCandidate> {
        self.entry.lookup_by_id(kb_id)
    }

    fn term_idf(&self, term: &str) -> f64 {
        self.entry.term_idf(term)
    }

    fn fingerprint(&self) -> u64 {
        self.entry.fingerprint()
    }
}
