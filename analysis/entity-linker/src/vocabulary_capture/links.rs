//! Broader, narrower, and related link resolution across seed and newly
//! proposed SKOS concepts in an [`super::OntologyRevision`].

use std::collections::{BTreeMap, BTreeSet};

use crate::similarity::fold_alias;

use super::cluster::{CandidateCluster, cosine_sim};
use super::config::TrainerConfig;
use super::revision_types::{ConceptStatus, DecisionEvidence, DecisionKind, OntologyConcept};
use super::types::{BroaderCueKind, SyntacticBroaderCue, TermEvidenceEntry, VocabularyEvidenceSnapshot};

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
        if !attach_syntactic_broader(cluster, c_idx, concepts, label_map) {
            attach_dense_seed_broader(config, cluster, c_idx, proposed_offset, concepts, vec_by_idx);
        }
        attach_associative_relations(cluster, c_idx, concepts, label_map);
    }
}

fn attach_syntactic_broader(
    cluster: &CandidateCluster<'_>,
    c_idx: usize,
    concepts: &mut [OntologyConcept],
    label_map: &BTreeMap<String, usize>,
) -> bool {
    let mut best_syntactic: Option<(u8, u64, usize, &SyntacticBroaderCue, &TermEvidenceEntry)> = None;
    for member in &cluster.members {
        for cue in &member.broader_cues {
            let Some(&target_idx) = label_map.get(&cue.target_folded) else { continue };
            if target_idx == c_idx || creates_broader_cycle(concepts, c_idx, target_idx) {
                continue;
            }
            let prio = match cue.cue_kind {
                BroaderCueKind::CopulaPredicate => 3,
                BroaderCueKind::TaxonomicRelation => 2,
                BroaderCueKind::CompoundHead => 1,
            };
            if best_syntactic.as_ref().is_none_or(|(bp, bc, _, _, _)| (prio, cue.count) > (*bp, *bc)) {
                best_syntactic = Some((prio, cue.count, target_idx, cue, member));
            }
        }
    }

    let Some((prio, _, target_idx, cue, owner)) = best_syntactic else { return false };
    let subject_iri = concepts[c_idx].iri.clone();
    let target_iri = concepts[target_idx].iri.clone();
    let score = if prio >= 2 { 0.94 } else { 0.86 };
    let layer =
        if cue.cue_kind == BroaderCueKind::TaxonomicRelation { "turbo:relations" } else { "turbo:dependencies" };
    concepts[c_idx].broader.push(target_iri.clone());
    concepts[c_idx].evidence.push(DecisionEvidence {
        decision: DecisionKind::BroaderLink,
        subject_iri,
        value: target_iri,
        source_layer: layer.to_owned(),
        evidence_key: owner.key.clone(),
        term_count: cue.count,
        doc_frequency: owner.doc_frequency,
        score,
        pointers: vec![cue.pointer.clone()],
        detail: format!("{}: {}", cue.cue_kind.as_str(), cue.target_surface),
    });
    true
}

fn attach_dense_seed_broader(
    config: &TrainerConfig,
    cluster: &CandidateCluster<'_>,
    c_idx: usize,
    proposed_offset: usize,
    concepts: &mut [OntologyConcept],
    vec_by_idx: &BTreeMap<usize, Vec<f32>>,
) {
    let Some(my_vec) = vec_by_idx.get(&c_idx) else { return };
    let my_kinds = &concepts[c_idx].entity_kinds;
    let mut best_seed: Option<(f32, usize)> = None;
    for (seed_idx, seed_concept) in concepts.iter().enumerate().take(proposed_offset) {
        if seed_concept.status == ConceptStatus::Rejected {
            continue;
        }
        let Some(seed_vec) = vec_by_idx.get(&seed_idx) else { continue };
        let adj = cosine_sim(my_vec, seed_vec) + entity_kind_branch_bonus(my_kinds, seed_concept);
        if adj >= config.broader_similarity_threshold && best_seed.is_none_or(|(bs, _)| adj > bs) {
            best_seed = Some((adj, seed_idx));
        }
    }
    let Some((sim, seed_idx)) = best_seed else { return };
    let subject_iri = concepts[c_idx].iri.clone();
    let target_iri = concepts[seed_idx].iri.clone();
    let owner = cluster.members[0];
    let layer = if my_kinds.is_empty() { "dense-embedding" } else { "turbo:entities" };
    concepts[c_idx].broader.push(target_iri.clone());
    concepts[c_idx].evidence.push(DecisionEvidence {
        decision: DecisionKind::BroaderLink,
        subject_iri,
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

fn attach_associative_relations(
    cluster: &CandidateCluster<'_>,
    c_idx: usize,
    concepts: &mut [OntologyConcept],
    label_map: &BTreeMap<String, usize>,
) {
    let subject_iri = concepts[c_idx].iri.clone();
    for member in &cluster.members {
        for rel in &member.relations {
            let Some(&target_idx) = label_map.get(&rel.target_folded) else { continue };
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

/// Takes the name of a tagged concept out of the evidence of others. The tag
/// is on that concept only, so whoever redacts by a concept's own tags would
/// keep the name in the rows of a concept that links to it. The row still says
/// what kind of link it is and which concept it leads to. A seed IRI that says
/// the name itself comes out of an untagged concept's links instead. An IRI
/// minted under `namespace` for a tagged concept says nothing, and stays.
pub(super) fn withhold_tagged_names(
    concepts: &mut [OntologyConcept],
    snapshot: &VocabularyEvidenceSnapshot,
    namespace: &str,
) {
    let tagged_iris: BTreeSet<String> =
        concepts.iter().filter(|c| !c.pii_tags.is_empty()).map(|c| c.iri.clone()).collect();
    let named_iris: BTreeSet<String> = concepts
        .iter()
        .filter(|c| !c.pii_tags.is_empty() && !minted_for_a_tag(&c.iri, namespace) && iri_says_label(c))
        .map(|c| c.iri.clone())
        .collect();
    let tagged_terms: BTreeSet<&str> = snapshot
        .entries
        .values()
        .filter(|entry| !entry.pii_tags.is_empty())
        .map(|entry| entry.key.folded_surface.as_str())
        .collect();
    for concept in concepts {
        let untagged = concept.pii_tags.is_empty();
        if untagged {
            concept.broader.retain(|iri| !named_iris.contains(iri));
            concept.narrower.retain(|iri| !named_iris.contains(iri));
            concept.related.retain(|iri| !named_iris.contains(iri));
            concept.evidence.retain(|row| {
                !matches!(row.decision, DecisionKind::BroaderLink | DecisionKind::RelatedLink)
                    || !named_iris.contains(&row.value)
            });
        }
        for row in &mut concept.evidence {
            let Some((reason, surface)) = row.detail.split_once(": ") else { continue };
            let tagged_term = tagged_terms.contains(fold_alias(surface).as_str());
            let withheld = match row.decision {
                DecisionKind::BroaderLink | DecisionKind::RelatedLink => {
                    tagged_term || tagged_iris.contains(&row.value)
                }
                _ => untagged && tagged_term,
            };
            if withheld {
                row.detail = reason.to_owned();
            }
        }
    }
}

/// Start of the local name of an IRI minted for a concept whose label is
/// personal data.
pub(super) const TAGGED_IRI_STEM: &str = "PersonalConcept-";

/// Whether `iri` is one minted under `namespace` for a tagged concept: numbers
/// behind [`TAGGED_IRI_STEM`], which say nothing of a label.
fn minted_for_a_tag(iri: &str, namespace: &str) -> bool {
    let numbers = iri.strip_prefix(namespace).and_then(|rest| rest.strip_prefix(TAGGED_IRI_STEM));
    numbers.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit() || b == b'-'))
}

/// Whether the IRI of `concept` says one of its labels. A word of a label is
/// a word of the IRI (`Smith_Alice`, `A.Smith`), a word of four letters or
/// more is inside one (`asmith`), or the IRI writes a label of several words
/// as one (`alwu`). Letters that only happen to follow one another across the
/// IRI (`Leo` in `example.org`) say nothing.
fn iri_says_label(concept: &OntologyConcept) -> bool {
    let iri_words = words(&percent_decoded(&concept.iri));
    concept.pref_labels.iter().chain(&concept.alt_labels).chain(&concept.hidden_labels).any(|label| {
        let label_words = words(&label.text);
        let says = |word: &String| match word.chars().count() {
            0 | 1 => false,
            2 | 3 => iri_words.contains(word),
            _ => iri_words.iter().any(|iri_word| iri_word.contains(word.as_str())),
        };
        let glued = label_words.concat();
        label_words.iter().any(says)
            || (label_words.len() > 1 && iri_words.iter().any(|iri_word| iri_word.contains(&glued)))
    })
}

/// The words of `text` in lower case: runs of letters or of digits, cut also
/// where a capital follows a small letter (`SmithAlice`).
fn words(text: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut last = ' ';
    for c in text.chars() {
        if c.is_alphanumeric() {
            let joins = last.is_alphanumeric()
                && last.is_alphabetic() == c.is_alphabetic()
                && !(last.is_lowercase() && c.is_uppercase());
            match words.last_mut() {
                Some(word) if joins => word.extend(c.to_lowercase()),
                _ => words.push(c.to_lowercase().collect()),
            }
        }
        last = c;
    }
    words
}

fn percent_decoded(text: &str) -> String {
    let hex = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    };
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut offset = 0;
    while offset < bytes.len() {
        let escaped = if bytes[offset] == b'%' && offset + 2 < bytes.len() {
            hex(bytes[offset + 1]).zip(hex(bytes[offset + 2])).map(|(a, b)| a << 4 | b)
        } else {
            None
        };
        if let Some(byte) = escaped {
            decoded.push(byte);
            offset += 3;
        } else {
            decoded.push(bytes[offset]);
            offset += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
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
