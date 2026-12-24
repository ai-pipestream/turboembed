//! Linguistic variant grouping, existing-concept `altLabel` detection, and
//! dense cosine clustering of unlinked candidate terms.

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::ConceptEncoder;
use crate::similarity::fold_alias;

use super::config::TrainerConfig;
use super::error::TrainerError;
use super::pii_filter::{PiiFilterConfig, PiiTag, merge_pii_tags};
use super::revision_types::{ConceptStatus, DecisionEvidence, DecisionKind};
use super::types::{TermEvidenceEntry, TermEvidenceKey, VariantCueKind, VocabularyEvidenceSnapshot};

/// Seed concept lookup index built from an optional parent [`OntologyRevision`].
pub(super) struct SeedIndex {
    /// `(folded_label, lang)` -> `concept_iri` for active (`Accepted` or `Proposed`) concepts.
    pub(super) label_to_iri: BTreeMap<(String, String), String>,
    /// `folded_label` (any language) -> `concept_iri` fallback.
    pub(super) any_lang_to_iri: BTreeMap<String, String>,
    /// Folded labels belonging to `Rejected` concepts so they are never re-proposed.
    pub(super) rejected_folded: BTreeSet<String>,
    /// Set of active seed concept IRIs.
    pub(super) active_iris: BTreeSet<String>,
}

impl SeedIndex {
    pub(super) fn from_concepts(concepts: &[super::OntologyConcept]) -> Self {
        let mut label_to_iri = BTreeMap::new();
        let mut any_lang_to_iri = BTreeMap::new();
        let mut rejected_folded = BTreeSet::new();
        let mut active_iris = BTreeSet::new();

        for concept in concepts {
            let all_labels = concept.pref_labels.iter().chain(&concept.alt_labels).chain(&concept.hidden_labels);
            if concept.status == ConceptStatus::Rejected {
                for lbl in all_labels {
                    rejected_folded.insert(fold_alias(&lbl.text));
                }
                continue;
            }
            active_iris.insert(concept.iri.clone());
            for lbl in all_labels {
                let f = fold_alias(&lbl.text);
                if !f.is_empty() {
                    label_to_iri.entry((f.clone(), lbl.lang.clone())).or_insert_with(|| concept.iri.clone());
                    any_lang_to_iri.entry(f).or_insert_with(|| concept.iri.clone());
                }
            }
        }
        Self { label_to_iri, any_lang_to_iri, rejected_folded, active_iris }
    }

    pub(super) fn resolve_label(&self, folded: &str, lang: &str) -> Option<&str> {
        self.label_to_iri
            .get(&(folded.to_owned(), lang.to_owned()))
            .or_else(|| self.any_lang_to_iri.get(folded))
            .map(String::as_str)
    }
}

/// Proposed `skos:altLabel` addition for an existing seed concept.
pub(super) struct SeedAltLabelProposal {
    pub(super) concept_iri: String,
    pub(super) surface: String,
    pub(super) lang: String,
    pub(super) pii_tags: Vec<PiiTag>,
    pub(super) evidence: DecisionEvidence,
}

/// One clustered group of unlinked [`TermEvidenceEntry`] rows proposing a single new concept.
pub(super) struct CandidateCluster<'a> {
    pub(super) language: String,
    pub(super) members: Vec<&'a TermEvidenceEntry>,
    pub(super) total_term_count: u64,
    pub(super) pooled_doc_frequency: u64,
    pub(super) salience_score: f64,
}

/// Partitioning result over a snapshot: `altLabel` proposals on seed concepts + ranked unlinked clusters.
pub(super) fn partition_and_cluster<'a>(
    config: &TrainerConfig,
    snapshot: &'a VocabularyEvidenceSnapshot,
    effective_pii: &PiiFilterConfig,
    seed_index: &SeedIndex,
    encoder: &mut ConceptEncoder,
) -> Result<(Vec<SeedAltLabelProposal>, Vec<CandidateCluster<'a>>), TrainerError> {
    // Filter entries still allowed under effective_pii and not rejected in seed.
    let mut allowed_entries: BTreeMap<&TermEvidenceKey, &'a TermEvidenceEntry> = BTreeMap::new();
    for (key, entry) in &snapshot.entries {
        if seed_index.rejected_folded.contains(&key.folded_surface) {
            continue;
        }
        if !entry_allowed_by_pii(entry, effective_pii) {
            continue;
        }
        allowed_entries.insert(key, entry);
    }

    // Detect alternative label proposals for existing seed concepts:
    // 1. High-confidence entity/concept linker hit (`>= config.existing_link_threshold`) whose surface
    //    is not yet a known label on that seed concept.
    // 2. Linguistic variant cue (`Apposition`, `Abbreviation`, `CorefChain`, `InflectedLemma`) pointing
    //    directly to a known label of a seed concept (with at least 1 occurrence in the corpus).
    let mut seed_alt_proposals: Vec<SeedAltLabelProposal> = Vec::new();
    let mut claimed_for_seed: BTreeSet<TermEvidenceKey> = BTreeSet::new();

    for (&key, &entry) in &allowed_entries {
        if seed_index.resolve_label(&key.folded_surface, &key.language).is_some() {
            claimed_for_seed.insert(key.clone());
            continue;
        }
        if entry.term_count == 0 {
            continue;
        }
        if let Some(prop) = check_seed_link_alt_label(entry, effective_pii, config, seed_index) {
            claimed_for_seed.insert(key.clone());
            seed_alt_proposals.push(prop);
            continue;
        }
        if let Some(prop) = check_seed_variant_alt_label(entry, &allowed_entries, effective_pii, config, seed_index) {
            claimed_for_seed.insert(key.clone());
            seed_alt_proposals.push(prop);
        }
    }

    // Remaining entries are unlinked candidates. Group connected components across linguistic
    // variant cues (InflectedLemma, Apposition, Abbreviation, CorefChain) within each language first.
    let unlinked: Vec<&'a TermEvidenceEntry> =
        allowed_entries.iter().filter(|(k, _)| !claimed_for_seed.contains(*k)).map(|(_, &e)| e).collect();
    if unlinked.is_empty() {
        return Ok((seed_alt_proposals, Vec::new()));
    }

    let key_to_idx: BTreeMap<(&str, &str), usize> = unlinked
        .iter()
        .enumerate()
        .map(|(i, e)| ((e.key.folded_surface.as_str(), e.key.language.as_str()), i))
        .collect();
    let mut dsu = DisjointSet::new(unlinked.len());

    for (i, entry) in unlinked.iter().enumerate() {
        for cue in &entry.variant_cues {
            if let Some(&j) = key_to_idx.get(&(cue.variant_folded.as_str(), entry.key.language.as_str())) {
                dsu.union(i, j);
            }
        }
    }

    // Collect pre-clusters that meet `min_term_count` and `min_doc_frequency`.
    let mut pre_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..unlinked.len() {
        pre_groups.entry(dsu.find(i)).or_default().push(i);
    }

    let mut surviving_groups: Vec<Vec<&'a TermEvidenceEntry>> = Vec::new();
    for (_, idxs) in pre_groups {
        let members: Vec<&'a TermEvidenceEntry> = idxs.into_iter().map(|i| unlinked[i]).collect();
        let (tc, df) = pooled_counts(&members);
        if tc >= config.min_term_count && df >= config.min_doc_frequency {
            surviving_groups.push(members);
        }
    }

    if surviving_groups.is_empty() {
        return Ok((seed_alt_proposals, Vec::new()));
    }

    // Embed representative surface of each surviving pre-group on the device in batched passes
    // and merge groups in the same language whose cosine similarity >= cluster_similarity_threshold.
    let rep_surfaces: Vec<&str> = surviving_groups.iter().map(|g| best_group_surface(g)).collect();
    let embedded = encoder.embed_slices(&rep_surfaces, config.concept_prompt)?;

    let g_count = surviving_groups.len();
    let row_slices: Vec<Option<&[f32]>> = (0..g_count).map(|i| embedded.row(i)).collect();
    let effective_cluster_threshold = anisotropy_guarded_threshold(&row_slices, config.cluster_similarity_threshold);
    let mut cluster_dsu = DisjointSet::new(g_count);
    for i in 0..g_count {
        let Some(vi) = row_slices[i] else { continue };
        let lang_i = &surviving_groups[i][0].key.language;
        for j in (i + 1)..g_count {
            if &surviving_groups[j][0].key.language != lang_i {
                continue;
            }
            if !groups_entity_kinds_compatible(&surviving_groups[i], &surviving_groups[j]) {
                continue;
            }
            if are_structural_non_synonyms(rep_surfaces[i], rep_surfaces[j]) {
                continue;
            }
            let Some(vj) = row_slices[j] else { continue };
            if cosine_sim(vi, vj) >= effective_cluster_threshold {
                cluster_dsu.union(i, j);
            }
        }
    }

    let mut merged_map: BTreeMap<usize, Vec<&'a TermEvidenceEntry>> = BTreeMap::new();
    for (g_idx, members) in surviving_groups.into_iter().enumerate() {
        merged_map.entry(cluster_dsu.find(g_idx)).or_default().extend(members);
    }

    let mut clusters: Vec<CandidateCluster<'a>> = merged_map
        .into_values()
        .map(|mut members| {
            members.sort_by(|a, b| {
                b.term_count.cmp(&a.term_count).then_with(|| a.key.folded_surface.cmp(&b.key.folded_surface))
            });
            let (total_term_count, pooled_doc_frequency) = pooled_counts(&members);
            let salience_score = compute_cluster_salience(&members, total_term_count, pooled_doc_frequency);
            let language = members[0].key.language.clone();
            CandidateCluster { language, members, total_term_count, pooled_doc_frequency, salience_score }
        })
        .collect();

    clusters.sort_by(|a, b| {
        b.salience_score
            .total_cmp(&a.salience_score)
            .then_with(|| b.pooled_doc_frequency.cmp(&a.pooled_doc_frequency))
            .then_with(|| b.total_term_count.cmp(&a.total_term_count))
            .then_with(|| a.members[0].key.folded_surface.cmp(&b.members[0].key.folded_surface))
    });
    clusters.truncate(config.max_proposals);

    Ok((seed_alt_proposals, clusters))
}

fn entry_allowed_by_pii(entry: &TermEvidenceEntry, pii: &PiiFilterConfig) -> bool {
    pii.resolve_tags(&entry.pii_tags).is_some()
}

fn check_seed_link_alt_label(
    entry: &TermEvidenceEntry,
    effective_pii: &PiiFilterConfig,
    config: &TrainerConfig,
    seed_index: &SeedIndex,
) -> Option<SeedAltLabelProposal> {
    let pii_tags = effective_pii.resolve_tags(&entry.pii_tags)?;
    let best = entry
        .existing_links
        .iter()
        .filter(|l| seed_index.active_iris.contains(&l.concept_iri) && l.max_score >= config.existing_link_threshold)
        .max_by(|a, b| a.max_score.total_cmp(&b.max_score))?;
    let surface = entry.most_frequent_surface().to_owned();
    Some(SeedAltLabelProposal {
        concept_iri: best.concept_iri.clone(),
        surface: surface.clone(),
        lang: entry.key.language.clone(),
        pii_tags,
        evidence: DecisionEvidence {
            decision: DecisionKind::ExistingConceptAltLabel,
            subject_iri: best.concept_iri.clone(),
            value: surface,
            source_layer: "turbo:linked_entities".to_owned(),
            evidence_key: entry.key.clone(),
            term_count: entry.term_count,
            doc_frequency: entry.doc_frequency,
            score: best.max_score,
            pointers: entry.pointers.clone(),
            detail: format!("high_confidence_link_to_existing_concept={}", best.concept_iri),
        },
    })
}

fn check_seed_variant_alt_label(
    entry: &TermEvidenceEntry,
    all_entries: &BTreeMap<&TermEvidenceKey, &TermEvidenceEntry>,
    effective_pii: &PiiFilterConfig,
    config: &TrainerConfig,
    seed_index: &SeedIndex,
) -> Option<SeedAltLabelProposal> {
    let entry_pii = effective_pii.resolve_tags(&entry.pii_tags)?;
    for cue in &entry.variant_cues {
        // Inflected plurals of a known seed label do not need to be proposed as separate altLabels,
        // whereas appositions, abbreviations, and coref aliases DO add genuine new lexical synonyms!
        if cue.cue_kind == VariantCueKind::InflectedLemma {
            if seed_index.resolve_label(&cue.variant_folded, &entry.key.language).is_some() {
                return None;
            }
            continue;
        }
        let target_iri = if let Some(iri) = seed_index.resolve_label(&cue.variant_folded, &entry.key.language) {
            Some((iri.to_owned(), 0.90))
        } else {
            let probe_key = TermEvidenceKey::new(cue.variant_folded.clone(), entry.key.language.clone());
            all_entries.get(&probe_key).and_then(|target_entry| {
                target_entry
                    .existing_links
                    .iter()
                    .find(|l| {
                        seed_index.active_iris.contains(&l.concept_iri) && l.max_score >= config.existing_link_threshold
                    })
                    .map(|l| (l.concept_iri.clone(), l.max_score))
            })
        };
        if let Some((concept_iri, score)) = target_iri {
            let surface = entry.most_frequent_surface().to_owned();
            let mut pii = entry_pii;
            let probe_key = TermEvidenceKey::new(cue.variant_folded.clone(), entry.key.language.clone());
            if let Some(te) = all_entries.get(&probe_key) {
                let te_pii = effective_pii.resolve_tags(&te.pii_tags)?;
                merge_pii_tags(&mut pii, &te_pii);
            }
            let layer = match cue.cue_kind {
                VariantCueKind::Abbreviation => "turbo:abbreviations",
                VariantCueKind::Apposition => "turbo:dependencies",
                VariantCueKind::CorefChain => "turbo:mentions",
                VariantCueKind::InflectedLemma => "turbo:lemmas",
            };
            return Some(SeedAltLabelProposal {
                concept_iri: concept_iri.clone(),
                surface: surface.clone(),
                lang: entry.key.language.clone(),
                pii_tags: pii,
                evidence: DecisionEvidence {
                    decision: DecisionKind::ExistingConceptAltLabel,
                    subject_iri: concept_iri,
                    value: surface,
                    source_layer: layer.to_owned(),
                    evidence_key: entry.key.clone(),
                    term_count: entry.term_count,
                    doc_frequency: entry.doc_frequency,
                    score,
                    pointers: if entry.pointers.is_empty() {
                        vec![cue.pointer.clone()]
                    } else {
                        entry.pointers.clone()
                    },
                    detail: format!("{}: {}", cue.cue_kind.as_str(), cue.variant_surface),
                },
            });
        }
    }
    None
}

fn pooled_counts(members: &[&TermEvidenceEntry]) -> (u64, u64) {
    let mut total_tc = 0u64;
    let mut distinct_docs = BTreeSet::new();
    let mut max_df = 0u64;
    let mut sum_df = 0u64;
    for m in members {
        total_tc = total_tc.saturating_add(m.term_count);
        max_df = max_df.max(m.doc_frequency);
        sum_df = sum_df.saturating_add(m.doc_frequency);
        for p in &m.pointers {
            if !p.doc_id.is_empty() {
                distinct_docs.insert(p.doc_id.as_str());
            }
        }
    }
    let df = (distinct_docs.len() as u64).max(max_df).min(sum_df.max(max_df));
    (total_tc, df)
}

fn best_group_surface<'a>(members: &[&'a TermEvidenceEntry]) -> &'a str {
    members
        .iter()
        .max_by(|a, b| {
            a.term_count.cmp(&b.term_count).then_with(|| b.key.folded_surface.len().cmp(&a.key.folded_surface.len()))
        })
        .map_or("", |e| e.most_frequent_surface())
}

fn compute_cluster_salience(members: &[&TermEvidenceEntry], total_tc: u64, pooled_df: u64) -> f64 {
    let df_component = ((pooled_df as f64).ln_1p() / 3.0).clamp(0.0, 1.0);
    let tc_component = ((total_tc as f64).ln_1p() / 4.0).clamp(0.0, 1.0);
    let kw_max = members
        .iter()
        .filter_map(|m| match (m.yake_score, m.textrank_score) {
            (Some(y), Some(t)) => Some(y.max(t)),
            (Some(y), None) => Some(y),
            (None, Some(t)) => Some(t),
            (None, None) => None,
        })
        .fold(0.35_f64, f64::max);
    let struct_bonus =
        if members.iter().any(|m| m.entity_mention_count > 0 || m.noun_chunk_count > 0) { 0.15 } else { 0.0 };
    let miss_bonus = if members.iter().any(|m| m.glossary_miss_count > 0) { 0.05 } else { 0.0 };
    (0.35 * df_component + 0.20 * tc_component + 0.25 * kw_max + struct_bonus + miss_bonus).clamp(0.0, 1.0)
}

pub(super) fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 { 0.0 } else { (dot / denom) as f32 }
}

fn anisotropy_guarded_threshold(rows: &[Option<&[f32]>], configured: f32) -> f32 {
    let mut sum = 0.0f64;
    let mut pairs = 0usize;
    for (i, vi) in rows.iter().enumerate() {
        let Some(vi) = *vi else { continue };
        for vj in rows.iter().skip(i + 1).flatten() {
            sum += f64::from(cosine_sim(vi, vj));
            pairs += 1;
        }
    }
    if pairs < 3 {
        return configured;
    }
    let mean_cos = (sum / pairs as f64) as f32;
    configured.max(mean_cos + 0.05)
}

fn groups_entity_kinds_compatible(a: &[&TermEvidenceEntry], b: &[&TermEvidenceEntry]) -> bool {
    let kinds_a: BTreeSet<String> =
        a.iter().flat_map(|e| e.entity_kinds.keys().map(|k| k.to_ascii_lowercase())).collect();
    let kinds_b: BTreeSet<String> =
        b.iter().flat_map(|e| e.entity_kinds.keys().map(|k| k.to_ascii_lowercase())).collect();
    kinds_a.is_empty() || kinds_b.is_empty() || !kinds_a.is_disjoint(&kinds_b)
}

fn are_structural_non_synonyms(surf_a: &str, surf_b: &str) -> bool {
    let fa = fold_alias(surf_a);
    let fb = fold_alias(surf_b);
    if fa == fb {
        return false;
    }
    let words_a: BTreeSet<&str> = fa.split_whitespace().collect();
    let words_b: BTreeSet<&str> = fb.split_whitespace().collect();
    if !words_a.is_empty()
        && !words_b.is_empty()
        && words_a != words_b
        && (words_a.is_subset(&words_b) || words_b.is_subset(&words_a))
    {
        return true;
    }
    let tail_a = fa.split_whitespace().next_back().unwrap_or(&fa);
    let tail_b = fb.split_whitespace().next_back().unwrap_or(&fb);
    for head in [tail_a, tail_b] {
        if head.len() >= 5 && fa.ends_with(head) && fb.ends_with(head) {
            let mod_a = fa[..fa.len() - head.len()].trim();
            let mod_b = fb[..fb.len() - head.len()].trim();
            if !mod_a.is_empty() && !mod_b.is_empty() && mod_a != mod_b {
                return true;
            }
        }
    }
    false
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect() }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}
