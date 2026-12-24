//! Broader, narrower, and related link resolution across seed and newly
//! proposed SKOS concepts in an [`OntologyRevision`].

use std::collections::{BTreeMap, BTreeSet};

use crate::similarity::fold_alias;

use super::cluster::{CandidateCluster, cosine_sim};
use super::config::TrainerConfig;
use super::revision_types::{ConceptStatus, DecisionEvidence, DecisionKind, OntologyConcept};
use super::types::{BroaderCueKind, SyntacticBroaderCue, TermEvidenceEntry};

pub(super) fn build_revision_label_map(concepts: &[OntologyConcept]) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for (idx, c) in concepts.iter().enumerate() {
        if c.status == ConceptStatus::Rejected {
            continue;
        }
        for lbl in c.pref_labels.iter().chain(&c.alt_labels).chain(&c.hidden_labels) {
            let f = fold_alias(&lbl.text);
            if !f.is_empty() {
                out.entry(f).or_insert(idx);
            }
        }
    }
    out
}

pub(super) fn resolve_proposed_links(
    config: &TrainerConfig,
    clusters: &[CandidateCluster<'_>],
    proposed_offset: usize,
    concepts: &mut [OntologyConcept],
    label_map: &BTreeMap<String, usize>,
    vec_by_idx: &BTreeMap<usize, Vec<f32>>,
) {
    for (c_rel, cluster) in clusters.iter().enumerate() {
        let c_idx = proposed_offset + c_rel;
        let subject_iri = concepts[c_idx].iri.clone();

        // 1. Syntactic broader cues (CopulaPredicate > TaxonomicRelation > CompoundHead).
        let mut best_syntactic: Option<(u8, u64, usize, &SyntacticBroaderCue, &TermEvidenceEntry)> = None;
        for member in &cluster.members {
            for cue in &member.broader_cues {
                let Some(&target_idx) = label_map.get(&cue.target_folded) else {
                    continue;
                };
                if target_idx == c_idx || creates_broader_cycle(concepts, c_idx, target_idx) {
                    continue;
                }
                let prio = match cue.cue_kind {
                    BroaderCueKind::CopulaPredicate => 3,
                    BroaderCueKind::TaxonomicRelation => 2,
                    BroaderCueKind::CompoundHead => 1,
                };
                let replace = match &best_syntactic {
                    None => true,
                    Some((bp, bc, _, _, _)) => (prio, cue.count) > (*bp, *bc),
                };
                if replace {
                    best_syntactic = Some((prio, cue.count, target_idx, cue, member));
                }
            }
        }

        if let Some((prio, _, target_idx, cue, owner)) = best_syntactic {
            let target_iri = concepts[target_idx].iri.clone();
            let score = if prio >= 2 { 0.94 } else { 0.86 };
            let layer = if cue.cue_kind == BroaderCueKind::TaxonomicRelation {
                "turbo:relations"
            } else {
                "turbo:dependencies"
            };
            concepts[c_idx].broader.push(target_iri.clone());
            concepts[c_idx].evidence.push(DecisionEvidence {
                decision: DecisionKind::BroaderLink,
                subject_iri: subject_iri.clone(),
                value: target_iri,
                source_layer: layer.to_owned(),
                evidence_key: owner.key.clone(),
                term_count: cue.count,
                doc_frequency: owner.doc_frequency,
                score,
                pointers: vec![cue.pointer.clone()],
                detail: format!("{}: {}", cue.cue_kind.as_str(), cue.target_surface),
            });
        } else if let Some(my_vec) = vec_by_idx.get(&c_idx) {
            // 2. Dense similarity against seed concepts (< proposed_offset) + entity-kind branch alignment.
            let my_kinds = &concepts[c_idx].entity_kinds;
            let mut best_seed: Option<(f32, usize)> = None;
            for (seed_idx, seed_concept) in concepts.iter().enumerate().take(proposed_offset) {
                if seed_concept.status == ConceptStatus::Rejected {
                    continue;
                }
                let Some(seed_vec) = vec_by_idx.get(&seed_idx) else { continue };
                let raw_cos = cosine_sim(my_vec, seed_vec);
                let bonus = entity_kind_branch_bonus(my_kinds, seed_concept);
                let adj = raw_cos + bonus;
                if adj >= config.broader_similarity_threshold && best_seed.is_none_or(|(bs, _)| adj > bs) {
                    best_seed = Some((adj, seed_idx));
                }
            }
            if let Some((sim, seed_idx)) = best_seed {
                let target_iri = concepts[seed_idx].iri.clone();
                let owner = cluster.members[0];
                let layer = if my_kinds.is_empty() { "dense-embedding" } else { "turbo:entities" };
                concepts[c_idx].broader.push(target_iri.clone());
                concepts[c_idx].evidence.push(DecisionEvidence {
                    decision: DecisionKind::BroaderLink,
                    subject_iri: subject_iri.clone(),
                    value: target_iri,
                    source_layer: layer.to_owned(),
                    evidence_key: owner.key.clone(),
                    term_count: cluster.total_term_count,
                    doc_frequency: cluster.pooled_doc_frequency,
                    score: f64::from(sim.clamp(0.0, 1.0)),
                    pointers: owner.pointers.clone(),
                    detail: format!("dense_broader_similarity={sim:.3}"),
                });
            }
        }

        // 3. Associative related links from RelationEvidence.
        for member in &cluster.members {
            for rel in &member.relations {
                let Some(&target_idx) = label_map.get(&rel.target_folded) else {
                    continue;
                };
                if target_idx == c_idx {
                    continue;
                }
                let target_iri = concepts[target_idx].iri.clone();
                if concepts[c_idx].broader.contains(&target_iri) || concepts[c_idx].related.contains(&target_iri) {
                    continue;
                }
                concepts[c_idx].related.push(target_iri.clone());
                concepts[c_idx].evidence.push(DecisionEvidence {
                    decision: DecisionKind::RelatedLink,
                    subject_iri: subject_iri.clone(),
                    value: target_iri,
                    source_layer: "turbo:relations".to_owned(),
                    evidence_key: member.key.clone(),
                    term_count: rel.count,
                    doc_frequency: member.doc_frequency,
                    score: rel.max_score,
                    pointers: vec![rel.pointer.clone()],
                    detail: format!("relation({}): {}", rel.relation_kind, rel.target_surface),
                });
            }
        }
    }
}

fn creates_broader_cycle(concepts: &[OntologyConcept], child_idx: usize, candidate_parent_idx: usize) -> bool {
    let child_iri = &concepts[child_idx].iri;
    let iri_to_idx: BTreeMap<&str, usize> = concepts.iter().enumerate().map(|(i, c)| (c.iri.as_str(), i)).collect();
    let mut stack = vec![candidate_parent_idx];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        for b in &concepts[cur].broader {
            if b == child_iri {
                return true;
            }
            if let Some(&next) = iri_to_idx.get(b.as_str()) {
                stack.push(next);
            }
        }
    }
    false
}

fn entity_kind_branch_bonus(candidate_kinds: &[String], seed_concept: &OntologyConcept) -> f32 {
    if candidate_kinds.is_empty() {
        return 0.0;
    }
    let seed_text = seed_concept
        .pref_labels
        .iter()
        .chain(&seed_concept.alt_labels)
        .map(|l| l.text.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    for k in candidate_kinds {
        let kl = k.to_ascii_lowercase();
        if seed_concept.entity_kinds.iter().any(|sk| sk.eq_ignore_ascii_case(&kl)) || seed_text.contains(&kl) {
            return 0.06;
        }
    }
    0.0
}

pub(super) fn concept_embedding_passage(c: &OntologyConcept) -> String {
    let prefs: Vec<&str> = c.pref_labels.iter().map(|l| l.text.as_str()).collect();
    let alts: Vec<&str> = c.alt_labels.iter().map(|l| l.text.as_str()).collect();
    let head = if alts.is_empty() { prefs.join("; ") } else { format!("{} ({})", prefs.join("; "), alts.join(", ")) };
    if c.definitions.is_empty() {
        head
    } else {
        let defs: Vec<&str> = c.definitions.iter().map(|d| d.text.as_str()).collect();
        format!("{head}: {}", defs.join(" "))
    }
}

pub(super) fn symmetrize_revision_links(concepts: &mut [OntologyConcept]) {
    let idx_by_iri: BTreeMap<String, usize> = concepts.iter().enumerate().map(|(i, c)| (c.iri.clone(), i)).collect();
    let mut add_narrower: Vec<(usize, String)> = Vec::new();
    let mut add_related: Vec<(usize, String)> = Vec::new();
    for c in concepts.iter() {
        if c.status == ConceptStatus::Rejected {
            continue;
        }
        for b in &c.broader {
            if let Some(&b_idx) = idx_by_iri.get(b) {
                add_narrower.push((b_idx, c.iri.clone()));
            }
        }
        for r in &c.related {
            if let Some(&r_idx) = idx_by_iri.get(r) {
                add_related.push((r_idx, c.iri.clone()));
            }
        }
    }
    for (idx, iri) in add_narrower {
        if concepts[idx].iri != iri && !concepts[idx].narrower.contains(&iri) {
            concepts[idx].narrower.push(iri);
        }
    }
    for (idx, iri) in add_related {
        if concepts[idx].iri != iri && !concepts[idx].related.contains(&iri) {
            concepts[idx].related.push(iri);
        }
    }
}
