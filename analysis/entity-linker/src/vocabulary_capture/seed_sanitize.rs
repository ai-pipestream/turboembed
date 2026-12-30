//! Sanitization of seed [`super::OntologyRevision`] concepts, labels, definitions,
//! links, [`super::DecisionEvidence`] rows, and [`super::PiiTag`]s when training
//! under a tightened or rotated [`super::PiiFilterConfig`].

use std::collections::BTreeSet;

use crate::similarity::fold_alias;

use super::pii_filter::{PiiFilterConfig, PiiTag, merge_pii_tags};
use super::revision_types::{
    ConceptStatus, DecisionEvidence, DecisionKind, ExtractiveDefinition, LocalizedLabel, OntologyConcept,
    OntologyRevision,
};
use super::types::VocabularyEvidenceSnapshot;

/// Clones `seed` concepts while removing any concept, label, extractive definition,
/// link, or [`DecisionEvidence`] row whose PII provenance or referenced surface/IRI
/// is disallowed under `effective_pii`, and recomputing surviving `pii_tags`.
pub(super) fn sanitize_seed_concepts(
    seed: Option<&OntologyRevision>,
    snapshot: &VocabularyEvidenceSnapshot,
    effective_pii: &PiiFilterConfig,
) -> Vec<OntologyConcept> {
    let Some(rev) = seed else { return Vec::new() };
    let disallowed_folded = collect_disallowed_folded(rev, snapshot, effective_pii);

    let mut kept = Vec::with_capacity(rev.concepts.len());
    let mut kept_iris = BTreeSet::new();
    for c in &rev.concepts {
        if let Some(sanitized) = sanitize_one_concept(c, effective_pii) {
            kept_iris.insert(sanitized.iri.clone());
            kept.push(sanitized);
        }
    }

    loop {
        let dropped_iris: BTreeSet<String> =
            rev.concepts.iter().map(|c| c.iri.clone()).filter(|iri| !kept_iris.contains(iri)).collect();
        prune_evidence_and_links(&mut kept, &dropped_iris, &disallowed_folded);

        let before = kept.len();
        kept.retain(|c| {
            let ok = c.status != ConceptStatus::Proposed || !c.evidence.is_empty();
            if !ok {
                kept_iris.remove(&c.iri);
            }
            ok
        });
        if kept.len() == before {
            break;
        }
    }
    kept
}

fn collect_disallowed_folded(
    rev: &OntologyRevision,
    snapshot: &VocabularyEvidenceSnapshot,
    effective_pii: &PiiFilterConfig,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for entry in snapshot.entries.values() {
        if effective_pii.resolve_tags(&entry.pii_tags).is_none() {
            out.insert(entry.key.folded_surface.clone());
            for surf in entry.surface_counts.keys() {
                let f = fold_alias(surf);
                if !f.is_empty() {
                    out.insert(f);
                }
            }
        }
    }
    for c in &rev.concepts {
        let concept_disallowed = effective_pii.resolve_tags(&intrinsic_concept_pii(c)).is_none()
            || c.pref_labels.iter().all(|l| effective_pii.resolve_tags(&l.pii_tags).is_none());
        for l in c.pref_labels.iter().chain(&c.alt_labels).chain(&c.hidden_labels) {
            if concept_disallowed || effective_pii.resolve_tags(&l.pii_tags).is_none() {
                let f = fold_alias(&l.text);
                if !f.is_empty() {
                    out.insert(f);
                }
            }
        }
    }
    out
}

fn intrinsic_concept_pii(c: &OntologyConcept) -> Vec<PiiTag> {
    let mut child_kinds = BTreeSet::new();
    for l in c.pref_labels.iter().chain(&c.alt_labels).chain(&c.hidden_labels) {
        for t in &l.pii_tags {
            child_kinds.insert(t.kind.trim().to_ascii_lowercase());
        }
    }
    for d in &c.definitions {
        for t in &d.pii_tags {
            child_kinds.insert(t.kind.trim().to_ascii_lowercase());
        }
    }
    c.pii_tags.iter().filter(|t| !child_kinds.contains(&t.kind.trim().to_ascii_lowercase())).cloned().collect()
}

fn sanitize_one_concept(c: &OntologyConcept, effective_pii: &PiiFilterConfig) -> Option<OntologyConcept> {
    let mut pii_tags = effective_pii.resolve_tags(&intrinsic_concept_pii(c))?;
    let filter_labels = |labels: &[LocalizedLabel]| -> Vec<LocalizedLabel> {
        labels
            .iter()
            .filter_map(|l| {
                let tags = effective_pii.resolve_tags(&l.pii_tags)?;
                Some(LocalizedLabel { text: l.text.clone(), lang: l.lang.clone(), pii_tags: tags })
            })
            .collect()
    };
    let pref_labels = filter_labels(&c.pref_labels);
    if pref_labels.is_empty() {
        return None;
    }
    let alt_labels = filter_labels(&c.alt_labels);
    let hidden_labels = filter_labels(&c.hidden_labels);
    let definitions: Vec<ExtractiveDefinition> = c
        .definitions
        .iter()
        .filter_map(|d| {
            let tags = effective_pii.resolve_tags(&d.pii_tags)?;
            Some(ExtractiveDefinition {
                text: d.text.clone(),
                lang: d.lang.clone(),
                source_doc_id: d.source_doc_id.clone(),
                source_span: d.source_span,
                pii_tags: tags,
            })
        })
        .collect();

    for l in pref_labels.iter().chain(&alt_labels).chain(&hidden_labels) {
        merge_pii_tags(&mut pii_tags, &l.pii_tags);
    }
    for d in &definitions {
        merge_pii_tags(&mut pii_tags, &d.pii_tags);
    }

    Some(OntologyConcept {
        iri: c.iri.clone(),
        status: c.status,
        pref_labels,
        alt_labels,
        hidden_labels,
        definitions,
        broader: c.broader.clone(),
        narrower: c.narrower.clone(),
        related: c.related.clone(),
        entity_kinds: c.entity_kinds.clone(),
        categories: c.categories.clone(),
        first_seen_epoch_day: c.first_seen_epoch_day,
        last_seen_epoch_day: c.last_seen_epoch_day,
        pii_tags,
        evidence: c.evidence.clone(),
    })
}

fn prune_evidence_and_links(
    kept: &mut [OntologyConcept],
    dropped_iris: &BTreeSet<String>,
    disallowed_folded: &BTreeSet<String>,
) {
    let mut dropped_broader_pairs: Vec<(String, String)> = Vec::new();
    let mut dropped_related_pairs: Vec<(String, String)> = Vec::new();

    for c in kept.iter_mut() {
        c.broader.retain(|iri| !dropped_iris.contains(iri));
        c.narrower.retain(|iri| !dropped_iris.contains(iri));
        c.related.retain(|iri| !dropped_iris.contains(iri));

        let evidenced_broader: BTreeSet<String> =
            c.evidence.iter().filter(|e| e.decision == DecisionKind::BroaderLink).map(|e| e.value.clone()).collect();
        let evidenced_related: BTreeSet<String> =
            c.evidence.iter().filter(|e| e.decision == DecisionKind::RelatedLink).map(|e| e.value.clone()).collect();

        let snapshot_concept = c.clone();
        c.evidence.retain(|ev| keep_decision_evidence(ev, &snapshot_concept, dropped_iris, disallowed_folded));

        for target in evidenced_broader {
            if !c.evidence.iter().any(|e| e.decision == DecisionKind::BroaderLink && e.value == target) {
                c.broader.retain(|b| b != &target);
                dropped_broader_pairs.push((target, c.iri.clone()));
            }
        }
        for target in evidenced_related {
            if !c.evidence.iter().any(|e| e.decision == DecisionKind::RelatedLink && e.value == target) {
                c.related.retain(|r| r != &target);
                dropped_related_pairs.push((target, c.iri.clone()));
            }
        }
    }

    for (parent_iri, child_iri) in dropped_broader_pairs {
        if let Some(parent) = kept.iter_mut().find(|c| c.iri == parent_iri) {
            parent.narrower.retain(|n| n != &child_iri);
        }
    }
    for (partner_iri, src_iri) in dropped_related_pairs {
        if let Some(partner) = kept.iter_mut().find(|c| c.iri == partner_iri)
            && !partner.evidence.iter().any(|e| e.decision == DecisionKind::RelatedLink && e.value == src_iri)
        {
            partner.related.retain(|r| r != &src_iri);
        }
    }
}

fn keep_decision_evidence(
    ev: &DecisionEvidence,
    c: &OntologyConcept,
    dropped_iris: &BTreeSet<String>,
    disallowed_folded: &BTreeSet<String>,
) -> bool {
    if ev.subject_iri != c.iri || dropped_iris.contains(&ev.subject_iri) || dropped_iris.contains(&ev.value) {
        return false;
    }
    if disallowed_folded.contains(&fold_alias(&ev.evidence_key.folded_surface))
        || detail_mentions_disallowed(&ev.detail, dropped_iris, disallowed_folded)
    {
        return false;
    }
    match ev.decision {
        DecisionKind::ProposeConcept => {
            let vf = fold_alias(&ev.value);
            !disallowed_folded.contains(&vf)
                && c.pref_labels.iter().chain(&c.alt_labels).any(|l| fold_alias(&l.text) == vf)
        }
        DecisionKind::PreferredLabel => {
            let vf = fold_alias(&ev.value);
            !disallowed_folded.contains(&vf) && c.pref_labels.iter().any(|l| fold_alias(&l.text) == vf)
        }
        DecisionKind::AlternativeLabel | DecisionKind::ExistingConceptAltLabel => {
            let vf = fold_alias(&ev.value);
            !disallowed_folded.contains(&vf)
                && c.alt_labels.iter().any(|l| l.text == ev.value || fold_alias(&l.text) == vf)
        }
        DecisionKind::Definition => c.definitions.iter().any(|d| {
            if !ev.pointers.is_empty() {
                ev.pointers.iter().any(|p| p.doc_id == d.source_doc_id && p.span == d.source_span)
            } else {
                d.source_doc_id == ev.value
            }
        }),
        DecisionKind::BroaderLink => c.broader.contains(&ev.value),
        DecisionKind::RelatedLink => c.related.contains(&ev.value),
    }
}

fn detail_mentions_disallowed(
    detail: &str,
    dropped_iris: &BTreeSet<String>,
    disallowed_folded: &BTreeSet<String>,
) -> bool {
    if let Some(iri) = detail.strip_prefix("high_confidence_link_to_existing_concept=") {
        return dropped_iris.contains(iri.trim());
    }
    if let Some(rest) = detail.strip_prefix("cluster_variant_surface (member=")
        && let Some(member) = rest.strip_suffix(')')
    {
        return disallowed_folded.contains(&fold_alias(member));
    }
    if let Some((_, surf)) = detail.split_once(": ") {
        return disallowed_folded.contains(&fold_alias(surf));
    }
    false
}
