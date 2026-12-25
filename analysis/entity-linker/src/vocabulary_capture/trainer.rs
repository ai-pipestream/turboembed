//! [`OntologyTrainer`]: builds a versioned SKOS [`OntologyRevision`] and
//! companion [`ConceptEmbeddingSet`] from a [`VocabularyEvidenceSnapshot`] and
//! optional seed scheme, recording full [`DecisionEvidence`] behind every
//! proposed concept, label, definition, broader link, and related link.

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::build::validate_absolute_iri;
use crate::ontology::{ConceptEncoder, ConceptScheme};
use crate::similarity::fold_alias;

use super::cluster::{CandidateCluster, SeedAltLabelProposal, SeedIndex, partition_and_cluster};
use super::config::TrainerConfig;
use super::error::TrainerError;
use super::links::{
    TAGGED_IRI_STEM, build_revision_label_map, concept_embedding_passage, resolve_proposed_links,
    symmetrize_revision_links, withhold_tagged_names,
};
use super::pii_filter::{PiiFilterConfig, PiiTag, merge_pii_tags};
use super::revision_types::{
    ConceptEmbeddingRow, ConceptEmbeddingSet, ConceptStatus, DecisionEvidence, DecisionKind, ExtractiveDefinition,
    LocalizedLabel, OntologyConcept, OntologyRevision, OntologySchemeHeader,
};
use super::seed_sanitize::sanitize_seed_concepts;
use super::types::{EvidencePointer, TermEvidenceEntry, VariantCueKind, VocabularyEvidenceSnapshot};

/// Ontology vocabulary capture trainer producing versioned SKOS [`OntologyRevision`]s
/// and companion [`ConceptEmbeddingSet`]s.
#[derive(Debug, Default, Clone, Copy)]
pub struct OntologyTrainer;

impl OntologyTrainer {
    /// Runs ontology training over an immutable `snapshot`, building on an optional `seed`
    /// [`OntologyRevision`] without mutating `seed` in place.
    pub fn train(
        config: &TrainerConfig,
        snapshot: &VocabularyEvidenceSnapshot,
        seed: Option<&OntologyRevision>,
        encoder: &mut ConceptEncoder,
    ) -> Result<(OntologyRevision, ConceptEmbeddingSet), TrainerError> {
        config.validate()?;
        if let Some(s) = seed {
            s.validate()?;
        }
        let effective_pii = match &config.pii_filter_override {
            Some(override_cfg) => override_cfg.normalized()?,
            None => snapshot.pii_filter.normalized()?,
        };
        let revision_id = config
            .revision_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("rev-snap-{}", snapshot.snapshot_version));
        let namespace = config.effective_namespace();

        let mut concepts: Vec<OntologyConcept> = sanitize_seed_concepts(seed, snapshot, &effective_pii);
        let seed_index = SeedIndex::from_concepts(&concepts);
        let (seed_alt_proposals, clusters) =
            partition_and_cluster(config, snapshot, &effective_pii, &seed_index, encoder)?;

        apply_seed_alt_proposals(&mut concepts, seed_alt_proposals);

        let mut used_iris: BTreeSet<String> = concepts.iter().map(|c| c.iri.clone()).collect();
        let proposed_offset = concepts.len();
        let minting = Minting { namespace: &namespace, snapshot_version: snapshot.snapshot_version };
        for cluster in &clusters {
            concepts.push(build_cluster_concept(cluster, &effective_pii, &minting, &mut used_iris)?);
        }

        let label_map = build_revision_label_map(&concepts);
        let vec_by_concept_idx = embed_active_concepts(&concepts, config, encoder)?;
        resolve_proposed_links(config, &clusters, proposed_offset, &mut concepts, &label_map, &vec_by_concept_idx);
        symmetrize_revision_links(&mut concepts);
        withhold_tagged_names(&mut concepts, snapshot, &namespace);

        let scheme_header = build_scheme_header(config, seed, &concepts, &namespace);
        let revision = OntologyRevision {
            revision_id: revision_id.clone(),
            parent_revision_id: seed.map(|s| s.revision_id.clone()),
            snapshot_version: snapshot.snapshot_version,
            pii_filter: effective_pii,
            scheme: scheme_header,
            concepts,
        };
        revision.validate()?;
        let embedding_set = build_embedding_set(&revision, revision_id, config, encoder)?;
        Ok((revision, embedding_set))
    }

    /// Convenience wrapper accepting an optional [`ConceptScheme`] seed.
    pub fn train_from_scheme(
        config: &TrainerConfig,
        snapshot: &VocabularyEvidenceSnapshot,
        seed_scheme: Option<&ConceptScheme>,
        encoder: &mut ConceptEncoder,
    ) -> Result<(OntologyRevision, ConceptEmbeddingSet), TrainerError> {
        let lifted = seed_scheme.map(|s| OntologyRevision::from_concept_scheme(s, "seed-v0"));
        Self::train(config, snapshot, lifted.as_ref(), encoder)
    }
}

fn apply_seed_alt_proposals(concepts: &mut [OntologyConcept], proposals: Vec<SeedAltLabelProposal>) {
    for prop in proposals {
        let Some(concept) = concepts.iter_mut().find(|c| c.iri == prop.concept_iri) else { continue };
        let folded_new = fold_alias(&prop.surface);
        let already = concept
            .pref_labels
            .iter()
            .chain(&concept.alt_labels)
            .chain(&concept.hidden_labels)
            .any(|l| fold_alias(&l.text) == folded_new && l.lang == prop.lang);
        if already {
            continue;
        }
        merge_pii_tags(&mut concept.pii_tags, &prop.pii_tags);
        concept.alt_labels.push(LocalizedLabel { text: prop.surface, lang: prop.lang, pii_tags: prop.pii_tags });
        concept.evidence.push(prop.evidence);
    }
}

fn embed_active_concepts(
    concepts: &[OntologyConcept],
    config: &TrainerConfig,
    encoder: &mut ConceptEncoder,
) -> Result<BTreeMap<usize, Vec<f32>>, TrainerError> {
    let active_indices: Vec<usize> =
        concepts.iter().enumerate().filter(|(_, c)| c.status != ConceptStatus::Rejected).map(|(i, _)| i).collect();
    let passages: Vec<String> = active_indices.iter().map(|&idx| concept_embedding_passage(&concepts[idx])).collect();
    let passage_refs: Vec<&str> = passages.iter().map(String::as_str).collect();
    let embedded = encoder.embed_slices(&passage_refs, config.concept_prompt)?;
    let dim = embedded.dim as usize;
    let mut vec_by_concept_idx = BTreeMap::new();
    for (row_pos, &c_idx) in active_indices.iter().enumerate() {
        let v = embedded.row(row_pos).map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0f32; dim]);
        vec_by_concept_idx.insert(c_idx, v);
    }
    Ok(vec_by_concept_idx)
}

fn build_embedding_set(
    revision: &OntologyRevision,
    revision_id: String,
    config: &TrainerConfig,
    encoder: &mut ConceptEncoder,
) -> Result<ConceptEmbeddingSet, TrainerError> {
    let final_active: Vec<&OntologyConcept> =
        revision.concepts.iter().filter(|c| c.status != ConceptStatus::Rejected).collect();
    let final_passages: Vec<String> = final_active.iter().map(|c| concept_embedding_passage(c)).collect();
    let final_refs: Vec<&str> = final_passages.iter().map(String::as_str).collect();
    let final_emb = encoder.embed_slices(&final_refs, config.concept_prompt)?;
    let mut emb_rows = Vec::with_capacity(final_active.len());
    for (i, c) in final_active.iter().enumerate() {
        let vec = final_emb.row(i).map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0f32; final_emb.dim as usize]);
        emb_rows.push(ConceptEmbeddingRow { concept_iri: c.iri.clone(), vector: vec });
    }
    Ok(ConceptEmbeddingSet {
        revision_id,
        scheme_id: revision.scheme.scheme_id.clone(),
        model: encoder.model().clone(),
        dim: final_emb.dim,
        l2_normalized: encoder.info().l2,
        entries: emb_rows,
    })
}

fn build_cluster_concept(
    cluster: &CandidateCluster<'_>,
    effective_pii: &PiiFilterConfig,
    minting: &Minting<'_>,
    used_iris: &mut BTreeSet<String>,
) -> Result<OntologyConcept, TrainerError> {
    let (pref_text, pref_entry, pref_layer) = select_preferred_label(cluster);

    let mut concept_pii: Vec<PiiTag> = Vec::new();
    for m in &cluster.members {
        if let Some(resolved) = effective_pii.resolve_tags(&m.pii_tags) {
            merge_pii_tags(&mut concept_pii, &resolved);
        }
    }

    let pref_pii = effective_pii.resolve_tags(&pref_entry.pii_tags).unwrap_or_default();
    let iri = if pref_pii.is_empty() {
        mint_concept_iri(minting.namespace, &pref_text, used_iris)?
    } else {
        mint_tagged_iri(minting, used_iris)?
    };
    let pref_label = LocalizedLabel { text: pref_text.clone(), lang: cluster.language.clone(), pii_tags: pref_pii };
    let mut evidence = initial_cluster_evidence(&iri, &pref_text, pref_entry, pref_layer, cluster);
    let alt_labels = collect_cluster_alt_labels(cluster, effective_pii, &iri, &pref_text, pref_entry, &mut evidence);
    let definitions = collect_cluster_definitions(cluster, effective_pii, &iri, &mut concept_pii, &mut evidence);

    Ok(OntologyConcept {
        iri,
        status: ConceptStatus::Proposed,
        pref_labels: vec![pref_label],
        alt_labels,
        hidden_labels: Vec::new(),
        definitions,
        broader: Vec::new(),
        narrower: Vec::new(),
        related: Vec::new(),
        entity_kinds: aggregate_ranked_keys(cluster, |m| &m.entity_kinds),
        categories: aggregate_ranked_keys(cluster, |m| &m.categories),
        first_seen_epoch_day: cluster.members.iter().filter_map(|m| m.first_seen_epoch_day).min(),
        last_seen_epoch_day: cluster.members.iter().filter_map(|m| m.last_seen_epoch_day).max(),
        pii_tags: concept_pii,
        evidence,
    })
}

fn initial_cluster_evidence(
    iri: &str,
    pref_text: &str,
    pref_entry: &TermEvidenceEntry,
    pref_layer: &str,
    cluster: &CandidateCluster<'_>,
) -> Vec<DecisionEvidence> {
    vec![
        DecisionEvidence {
            decision: DecisionKind::ProposeConcept,
            subject_iri: iri.to_owned(),
            value: pref_text.to_owned(),
            source_layer: primary_candidate_layer(pref_entry).to_owned(),
            evidence_key: pref_entry.key.clone(),
            term_count: cluster.total_term_count,
            doc_frequency: cluster.pooled_doc_frequency,
            score: cluster.salience_score,
            pointers: pref_entry.pointers.clone(),
            detail: format!(
                "cluster_members={}, pooled_df={}, total_count={}",
                cluster.members.len(),
                cluster.pooled_doc_frequency,
                cluster.total_term_count
            ),
        },
        DecisionEvidence {
            decision: DecisionKind::PreferredLabel,
            subject_iri: iri.to_owned(),
            value: pref_text.to_owned(),
            source_layer: pref_layer.to_owned(),
            evidence_key: pref_entry.key.clone(),
            term_count: pref_entry.term_count,
            doc_frequency: pref_entry.doc_frequency,
            score: cluster.salience_score,
            pointers: pref_entry.pointers.clone(),
            detail: "highest_weighted_nominal_surface".to_owned(),
        },
    ]
}

fn collect_cluster_alt_labels(
    cluster: &CandidateCluster<'_>,
    effective_pii: &PiiFilterConfig,
    iri: &str,
    pref_text: &str,
    pref_entry: &TermEvidenceEntry,
    evidence: &mut Vec<DecisionEvidence>,
) -> Vec<LocalizedLabel> {
    let mut alt_labels = Vec::new();
    let mut seen_alt_folded: BTreeSet<String> = BTreeSet::from([fold_alias(pref_text)]);
    for member in &cluster.members {
        let member_pii = effective_pii.resolve_tags(&member.pii_tags).unwrap_or_default();
        for (surf, &cnt) in &member.surface_counts {
            let f = fold_alias(surf);
            if f.is_empty() || !seen_alt_folded.insert(f) {
                continue;
            }
            alt_labels.push(LocalizedLabel {
                text: surf.clone(),
                lang: cluster.language.clone(),
                pii_tags: member_pii.clone(),
            });
            evidence.push(DecisionEvidence {
                decision: DecisionKind::AlternativeLabel,
                subject_iri: iri.to_owned(),
                value: surf.clone(),
                source_layer: infer_alt_source_layer(pref_entry, member).to_owned(),
                evidence_key: member.key.clone(),
                term_count: cnt,
                doc_frequency: member.doc_frequency,
                score: cluster.salience_score,
                pointers: member.pointers.clone(),
                detail: format!("cluster_variant_surface (member={})", member.key.folded_surface),
            });
        }
    }
    alt_labels
}

fn collect_cluster_definitions(
    cluster: &CandidateCluster<'_>,
    effective_pii: &PiiFilterConfig,
    iri: &str,
    concept_pii: &mut Vec<PiiTag>,
    evidence: &mut Vec<DecisionEvidence>,
) -> Vec<ExtractiveDefinition> {
    let mut definitions = Vec::new();
    if let Some((best_ctx, ctx_owner, ctx_pii)) = cluster
        .members
        .iter()
        .filter_map(|m| {
            let ctx = m.best_context.as_ref()?;
            let pii = effective_pii.resolve_tags(&ctx.pii_tags)?;
            Some((ctx, *m, pii))
        })
        .max_by(|(ca, _, _), (cb, _, _)| ca.score.total_cmp(&cb.score))
    {
        merge_pii_tags(concept_pii, &ctx_pii);
        definitions.push(ExtractiveDefinition {
            text: best_ctx.sentence.clone(),
            lang: cluster.language.clone(),
            source_doc_id: best_ctx.doc_id.clone(),
            source_span: best_ctx.span,
            pii_tags: ctx_pii,
        });
        evidence.push(DecisionEvidence {
            decision: DecisionKind::Definition,
            subject_iri: iri.to_owned(),
            value: best_ctx.doc_id.clone(),
            source_layer: "turbo:sentences".to_owned(),
            evidence_key: ctx_owner.key.clone(),
            term_count: ctx_owner.term_count,
            doc_frequency: ctx_owner.doc_frequency,
            score: best_ctx.score,
            pointers: vec![EvidencePointer { doc_id: best_ctx.doc_id.clone(), span: best_ctx.span }],
            detail: "extractive_context_sentence".to_owned(),
        });
    }
    definitions
}

fn select_preferred_label<'a>(cluster: &CandidateCluster<'a>) -> (String, &'a TermEvidenceEntry, &'static str) {
    let has_multiword = cluster.members.iter().any(|m| m.key.folded_surface.contains(' '));
    let mut best_choice: Option<(f64, String, &'a TermEvidenceEntry, &'static str)> = None;

    for member in &cluster.members {
        let base_freq = member.term_count.max(1) as f64;
        let is_short = member.key.folded_surface.len() <= 5 && !member.key.folded_surface.contains(' ');
        let penalty = if has_multiword && is_short { 0.35 } else { 1.0 };

        if let Some(((lem, pos), &lem_cnt)) = member.lemma_pos.iter().max_by_key(|((_, _), cnt)| **cnt)
            && !lem.trim().is_empty()
        {
            let clean = canonicalize_display_casing(lem, member);
            let pos_bonus =
                if pos.ends_with("NOUN") || pos.ends_with("PROPN") || pos.ends_with("NN") || pos.ends_with("NNP") {
                    0.5
                } else {
                    0.0
                };
            let weight = (base_freq + lem_cnt as f64 * 0.75) * 1.25 * penalty + pos_bonus;
            if best_choice.as_ref().is_none_or(|(bw, _, _, _)| weight > *bw) {
                best_choice = Some((weight, clean, member, "turbo:lemmas"));
            }
        }

        let weight = base_freq * penalty;
        if best_choice.as_ref().is_none_or(|(bw, _, _, _)| weight > *bw) {
            best_choice =
                Some((weight, member.most_frequent_surface().to_owned(), member, primary_candidate_layer(member)));
        }
    }

    let (_, text, entry, layer) = best_choice.expect("cluster has at least one member");
    (text, entry, layer)
}

fn canonicalize_display_casing(lemma: &str, entry: &TermEvidenceEntry) -> String {
    let lem_folded = fold_alias(lemma);
    if let Some((exact_surf, _)) =
        entry.surface_counts.iter().filter(|(s, _)| fold_alias(s) == lem_folded).max_by_key(|(_, c)| **c)
    {
        return exact_surf.clone();
    }
    let mut chars = lemma.trim().chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

fn primary_candidate_layer(entry: &TermEvidenceEntry) -> &'static str {
    if entry.entity_mention_count > 0 {
        "turbo:entities"
    } else if entry.noun_chunk_count > 0 {
        "turbo:phrase-chunks"
    } else if entry.yake_score.is_some() || entry.textrank_score.is_some() {
        "turbo:keywords"
    } else {
        "turbo:tokens"
    }
}

fn infer_alt_source_layer(pref_entry: &TermEvidenceEntry, member: &TermEvidenceEntry) -> &'static str {
    for cue in &pref_entry.variant_cues {
        if cue.variant_folded == member.key.folded_surface {
            return match cue.cue_kind {
                VariantCueKind::Abbreviation => "turbo:abbreviations",
                VariantCueKind::Apposition => "turbo:dependencies",
                VariantCueKind::CorefChain => "turbo:mentions",
                VariantCueKind::InflectedLemma => "turbo:lemmas",
            };
        }
    }
    if !member.lemma_pos.is_empty() { "turbo:lemmas" } else { "dense-clustering" }
}

fn aggregate_ranked_keys(
    cluster: &CandidateCluster<'_>,
    map_fn: impl Fn(&TermEvidenceEntry) -> &BTreeMap<String, (f64, u64)>,
) -> Vec<String> {
    let mut agg: BTreeMap<String, (f64, u64)> = BTreeMap::new();
    for m in &cluster.members {
        for (k, &(sc, cnt)) in map_fn(m) {
            let slot = agg.entry(k.clone()).or_insert((sc, 0));
            slot.0 = slot.0.max(sc);
            slot.1 = slot.1.saturating_add(cnt);
        }
    }
    let mut vec: Vec<(String, f64, u64)> = agg.into_iter().map(|(k, (s, c))| (k, s, c)).collect();
    vec.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.total_cmp(&a.1)).then_with(|| a.0.cmp(&b.0)));
    vec.into_iter().map(|(k, _, _)| k).collect()
}

/// What new IRIs are made from besides the label.
struct Minting<'a> {
    namespace: &'a str,
    snapshot_version: u64,
}

/// An IRI for a concept whose label is personal data. Every concept that links
/// to it holds the IRI, without its tag, so it says nothing of the label. The
/// snapshot version keeps the number of a dropped concept from being given to
/// another one by a later run.
fn mint_tagged_iri(minting: &Minting<'_>, used: &mut BTreeSet<String>) -> Result<String, TrainerError> {
    let base = format!("{}{TAGGED_IRI_STEM}{}", minting.namespace, minting.snapshot_version);
    let mut number = used.len() + 1;
    let mut candidate = format!("{base}-{number}");
    while used.contains(&candidate) {
        number += 1;
        candidate = format!("{base}-{number}");
    }
    validate_absolute_iri(&candidate).map_err(TrainerError::Scheme)?;
    used.insert(candidate.clone());
    Ok(candidate)
}

fn mint_concept_iri(namespace: &str, pref_label: &str, used: &mut BTreeSet<String>) -> Result<String, TrainerError> {
    let mut slug = String::new();
    let mut cap_next = true;
    for ch in pref_label.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(if cap_next { ch.to_ascii_uppercase() } else { ch });
            cap_next = false;
        } else {
            cap_next = true;
        }
    }
    if slug.is_empty() || slug.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        slug.insert_str(0, "Concept");
    }
    let mut candidate = format!("{namespace}{slug}");
    let mut suffix = 2u32;
    while used.contains(&candidate) {
        candidate = format!("{namespace}{slug}{suffix}");
        suffix += 1;
    }
    validate_absolute_iri(&candidate).map_err(TrainerError::Scheme)?;
    used.insert(candidate.clone());
    Ok(candidate)
}

fn build_scheme_header(
    config: &TrainerConfig,
    seed: Option<&OntologyRevision>,
    concepts: &[OntologyConcept],
    namespace: &str,
) -> OntologySchemeHeader {
    let pref_labels = if let Some(lbl) = &config.scheme_label {
        vec![LocalizedLabel { text: lbl.trim().to_owned(), lang: "en".to_owned(), pii_tags: Vec::new() }]
    } else if let Some(s) = seed
        && !s.scheme.pref_labels.is_empty()
    {
        s.scheme.pref_labels.clone()
    } else {
        vec![LocalizedLabel {
            text: "Captured Ontology Scheme".to_owned(),
            lang: "en".to_owned(),
            pii_tags: Vec::new(),
        }]
    };
    let mut cat_set = BTreeSet::new();
    if let Some(s) = seed {
        cat_set.extend(s.scheme.categories.iter().cloned());
    }
    for c in concepts {
        cat_set.extend(c.categories.iter().cloned());
    }
    OntologySchemeHeader {
        scheme_id: config.scheme_id.clone(),
        namespace: namespace.to_owned(),
        pref_labels,
        categories: cat_set.into_iter().collect(),
        first_seen_epoch_day: concepts.iter().filter_map(|c| c.first_seen_epoch_day).min(),
        last_seen_epoch_day: concepts.iter().filter_map(|c| c.last_seen_epoch_day).max(),
    }
}
