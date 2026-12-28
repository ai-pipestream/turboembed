//! Protobuf (`turbo.ontology.v1`) <-> domain (`turbo_entity_linker::vocabulary_capture`)
//! conversions and RPC boundary error mapping.

use turbo_analysis::{ModelRef, Span};
use turbo_entity_linker::vocabulary_capture::{
    ConceptEmbeddingRow, ConceptEmbeddingSet, ConceptStatus, DecisionEvidence, DecisionKind, EvidencePointer,
    ExtractiveDefinition, LocalizedLabel, OntologyConcept, OntologyRevision, OntologySchemeHeader, PiiFilterConfig,
    PiiKindPolicy, PiiTag, TermEvidenceKey, TrainerConfig, TrainerError,
};

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::ontology as pb;
use crate::results::MAX_GRAPH_BYTES;

pub(super) fn map_trainer_error(err: TrainerError, field: u32) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, field, err.to_string())
}

pub(super) fn pii_filter_from_proto(raw: &pb::PiiFilterConfig, field: u32) -> Result<PiiFilterConfig, Failure> {
    let cfg = PiiFilterConfig {
        enabled: raw.enabled,
        global_permission_ref: raw.global_permission_ref.clone(),
        allowed_kinds: raw
            .allowed_kinds
            .iter()
            .map(|p| PiiKindPolicy { kind: p.kind.clone(), permission_ref: p.permission_ref.clone() })
            .collect(),
    };
    cfg.normalized().map_err(|e| map_trainer_error(e, field))
}

pub(super) fn pii_filter_to_proto(cfg: &PiiFilterConfig) -> pb::PiiFilterConfig {
    pb::PiiFilterConfig {
        enabled: cfg.enabled,
        global_permission_ref: cfg.global_permission_ref.clone(),
        allowed_kinds: cfg
            .allowed_kinds
            .iter()
            .map(|p| pb::PiiKindPolicy { kind: p.kind.clone(), permission_ref: p.permission_ref.clone() })
            .collect(),
    }
}

pub(super) fn trainer_config_from_proto(raw: &pb::OntologyTrainerConfig, field: u32) -> Result<TrainerConfig, Failure> {
    let defaults = TrainerConfig::default();
    let pii_filter_override = match &raw.pii_filter {
        Some(p) => Some(pii_filter_from_proto(p, field)?),
        None => None,
    };
    let cfg = TrainerConfig {
        scheme_id: raw.scheme_id.clone(),
        scheme_namespace: raw.scheme_namespace.clone(),
        scheme_label: raw.scheme_label.clone(),
        revision_id: raw.revision_id.clone(),
        min_term_count: if raw.min_term_count == 0 { defaults.min_term_count } else { raw.min_term_count },
        min_doc_frequency: if raw.min_doc_frequency == 0 { defaults.min_doc_frequency } else { raw.min_doc_frequency },
        max_proposals: if raw.max_proposals == 0 { defaults.max_proposals } else { raw.max_proposals as usize },
        existing_link_threshold: if raw.existing_link_threshold == 0.0 {
            defaults.existing_link_threshold
        } else {
            raw.existing_link_threshold
        },
        cluster_similarity_threshold: if raw.cluster_similarity_threshold == 0.0 {
            defaults.cluster_similarity_threshold
        } else {
            raw.cluster_similarity_threshold
        },
        broader_similarity_threshold: if raw.broader_similarity_threshold == 0.0 {
            defaults.broader_similarity_threshold
        } else {
            raw.broader_similarity_threshold
        },
        concept_prompt: defaults.concept_prompt,
        pii_filter_override,
    };
    cfg.validate().map_err(|e| map_trainer_error(e, field))?;
    Ok(cfg)
}

pub(super) fn revision_to_proto(rev: &OntologyRevision) -> pb::OntologyRevision {
    pb::OntologyRevision {
        revision_id: rev.revision_id.clone(),
        parent_revision_id: rev.parent_revision_id.clone(),
        snapshot_version: rev.snapshot_version,
        pii_filter: Some(pii_filter_to_proto(&rev.pii_filter)),
        scheme: Some(pb::OntologySchemeHeader {
            scheme_id: rev.scheme.scheme_id.clone(),
            namespace: rev.scheme.namespace.clone(),
            pref_labels: rev.scheme.pref_labels.iter().map(label_to_proto).collect(),
            categories: rev.scheme.categories.clone(),
            first_seen_epoch_day: rev.scheme.first_seen_epoch_day,
            last_seen_epoch_day: rev.scheme.last_seen_epoch_day,
        }),
        concepts: rev.concepts.iter().map(concept_to_proto).collect(),
    }
}

pub(super) fn revision_from_proto(
    raw: &pb::OntologyRevision,
    field: u32,
    root: &str,
) -> Result<OntologyRevision, Failure> {
    let pii_filter = match &raw.pii_filter {
        Some(p) => pii_filter_from_proto(p, field)?,
        None => PiiFilterConfig::default(),
    };
    let Some(header) = &raw.scheme else {
        return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, field, format!("{root}.scheme is required")));
    };
    let mut concepts = Vec::with_capacity(raw.concepts.len());
    for (ci, c) in raw.concepts.iter().enumerate() {
        concepts.push(concept_from_proto(c, field, &format!("{root}.concepts[{ci}]"))?);
    }
    let rev = OntologyRevision {
        revision_id: raw.revision_id.clone(),
        parent_revision_id: raw.parent_revision_id.clone(),
        snapshot_version: raw.snapshot_version,
        pii_filter,
        scheme: OntologySchemeHeader {
            scheme_id: header.scheme_id.clone(),
            namespace: header.namespace.clone(),
            pref_labels: header.pref_labels.iter().map(label_from_proto).collect(),
            categories: header.categories.clone(),
            first_seen_epoch_day: header.first_seen_epoch_day,
            last_seen_epoch_day: header.last_seen_epoch_day,
        },
        concepts,
    };
    rev.validate().map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, field, format!("{root}: {e}")))?;
    Ok(rev)
}

pub(super) fn embeddings_to_proto(emb: &ConceptEmbeddingSet) -> pb::ConceptEmbeddingSet {
    pb::ConceptEmbeddingSet {
        revision_id: emb.revision_id.clone(),
        scheme_id: emb.scheme_id.clone(),
        model: Some(pb::OntologyModelRef {
            id: emb.model.id.clone(),
            revision: emb.model.revision.clone(),
            sha256: emb.model.sha256.clone(),
        }),
        dim: emb.dim,
        l2_normalized: emb.l2_normalized,
        entries: emb
            .entries
            .iter()
            .map(|r| pb::ConceptEmbeddingRow { concept_iri: r.concept_iri.clone(), vector: r.vector.clone() })
            .collect(),
    }
}

pub(super) fn embeddings_from_proto(raw: &pb::ConceptEmbeddingSet) -> Result<ConceptEmbeddingSet, String> {
    let model = raw.model.as_ref().ok_or("the embeddings name no model")?;
    let mut entries = Vec::with_capacity(raw.entries.len());
    for row in &raw.entries {
        if row.vector.len() != raw.dim as usize || row.vector.iter().any(|x| !x.is_finite()) {
            return Err(format!("the embedding of {:?} is not {} finite numbers", row.concept_iri, raw.dim));
        }
        entries.push(ConceptEmbeddingRow { concept_iri: row.concept_iri.clone(), vector: row.vector.clone() });
    }
    Ok(ConceptEmbeddingSet {
        revision_id: raw.revision_id.clone(),
        scheme_id: raw.scheme_id.clone(),
        model: ModelRef { id: model.id.clone(), revision: model.revision.clone(), sha256: model.sha256.clone() },
        dim: raw.dim,
        l2_normalized: raw.l2_normalized,
        entries,
    })
}

fn checked_wire_span(start: u32, end: u32, field: u32, path: &str) -> Result<Span, Failure> {
    if start > end {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            field,
            format!("{path}: span start ({start}) exceeds end ({end})"),
        ));
    }
    if u64::from(end) > MAX_GRAPH_BYTES {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            field,
            format!("{path}: span [{start}, {end}) is out of range (max {MAX_GRAPH_BYTES})"),
        ));
    }
    Ok(Span::new(start, end))
}

fn tag_to_proto(t: &PiiTag) -> pb::PiiTag {
    pb::PiiTag { kind: t.kind.clone(), permission_ref: t.permission_ref.clone() }
}

fn tag_from_proto(t: &pb::PiiTag) -> PiiTag {
    PiiTag { kind: t.kind.clone(), permission_ref: t.permission_ref.clone() }
}

fn label_to_proto(l: &LocalizedLabel) -> pb::LocalizedLabel {
    pb::LocalizedLabel {
        text: l.text.clone(),
        lang: l.lang.clone(),
        pii_tags: l.pii_tags.iter().map(tag_to_proto).collect(),
    }
}

fn label_from_proto(l: &pb::LocalizedLabel) -> LocalizedLabel {
    LocalizedLabel {
        text: l.text.clone(),
        lang: l.lang.clone(),
        pii_tags: l.pii_tags.iter().map(tag_from_proto).collect(),
    }
}

fn def_to_proto(d: &ExtractiveDefinition) -> pb::ExtractiveDefinition {
    pb::ExtractiveDefinition {
        text: d.text.clone(),
        lang: d.lang.clone(),
        source_doc_id: d.source_doc_id.clone(),
        source_start: d.source_span.start,
        source_end: d.source_span.end,
        pii_tags: d.pii_tags.iter().map(tag_to_proto).collect(),
    }
}

fn def_from_proto(d: &pb::ExtractiveDefinition, field: u32, path: &str) -> Result<ExtractiveDefinition, Failure> {
    let source_span =
        checked_wire_span(d.source_start, d.source_end, field, &format!("{path}.source_start..source_end"))?;
    if d.source_doc_id.trim().is_empty() && !source_span.is_empty() {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            field,
            format!("{path}.source_end ({}) is out of range for empty source_doc_id", d.source_end),
        ));
    }
    Ok(ExtractiveDefinition {
        text: d.text.clone(),
        lang: d.lang.clone(),
        source_doc_id: d.source_doc_id.clone(),
        source_span,
        pii_tags: d.pii_tags.iter().map(tag_from_proto).collect(),
    })
}

fn status_to_proto(s: ConceptStatus) -> i32 {
    (match s {
        ConceptStatus::Proposed => pb::ConceptStatus::Proposed,
        ConceptStatus::Accepted => pb::ConceptStatus::Accepted,
        ConceptStatus::Rejected => pb::ConceptStatus::Rejected,
    }) as i32
}

fn status_from_proto(raw: i32, field: u32, path: &str) -> Result<ConceptStatus, Failure> {
    match pb::ConceptStatus::try_from(raw) {
        Ok(pb::ConceptStatus::Proposed) => Ok(ConceptStatus::Proposed),
        Ok(pb::ConceptStatus::Accepted) => Ok(ConceptStatus::Accepted),
        Ok(pb::ConceptStatus::Rejected) => Ok(ConceptStatus::Rejected),
        _ => Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            field,
            format!("{path}: invalid ConceptStatus value {raw} (expected PROPOSED, ACCEPTED, or REJECTED)"),
        )),
    }
}

fn decision_to_proto(d: DecisionKind) -> i32 {
    (match d {
        DecisionKind::ProposeConcept => pb::DecisionKind::ProposeConcept,
        DecisionKind::PreferredLabel => pb::DecisionKind::PreferredLabel,
        DecisionKind::AlternativeLabel => pb::DecisionKind::AlternativeLabel,
        DecisionKind::BroaderLink => pb::DecisionKind::BroaderLink,
        DecisionKind::RelatedLink => pb::DecisionKind::RelatedLink,
        DecisionKind::Definition => pb::DecisionKind::Definition,
        DecisionKind::ExistingConceptAltLabel => pb::DecisionKind::ExistingConceptAltLabel,
    }) as i32
}

fn decision_from_proto(raw: i32, field: u32, path: &str) -> Result<DecisionKind, Failure> {
    match pb::DecisionKind::try_from(raw) {
        Ok(pb::DecisionKind::ProposeConcept) => Ok(DecisionKind::ProposeConcept),
        Ok(pb::DecisionKind::PreferredLabel) => Ok(DecisionKind::PreferredLabel),
        Ok(pb::DecisionKind::AlternativeLabel) => Ok(DecisionKind::AlternativeLabel),
        Ok(pb::DecisionKind::BroaderLink) => Ok(DecisionKind::BroaderLink),
        Ok(pb::DecisionKind::RelatedLink) => Ok(DecisionKind::RelatedLink),
        Ok(pb::DecisionKind::Definition) => Ok(DecisionKind::Definition),
        Ok(pb::DecisionKind::ExistingConceptAltLabel) => Ok(DecisionKind::ExistingConceptAltLabel),
        Ok(pb::DecisionKind::Unspecified) | Err(_) => {
            Err(Failure::new(TURBO_E_INVALID_ARGUMENT, field, format!("{path}: invalid DecisionKind value {raw}")))
        }
    }
}

fn concept_to_proto(c: &OntologyConcept) -> pb::OntologyConcept {
    pb::OntologyConcept {
        iri: c.iri.clone(),
        status: status_to_proto(c.status),
        pref_labels: c.pref_labels.iter().map(label_to_proto).collect(),
        alt_labels: c.alt_labels.iter().map(label_to_proto).collect(),
        hidden_labels: c.hidden_labels.iter().map(label_to_proto).collect(),
        definitions: c.definitions.iter().map(def_to_proto).collect(),
        broader: c.broader.clone(),
        narrower: c.narrower.clone(),
        related: c.related.clone(),
        entity_kinds: c.entity_kinds.clone(),
        categories: c.categories.clone(),
        first_seen_epoch_day: c.first_seen_epoch_day,
        last_seen_epoch_day: c.last_seen_epoch_day,
        pii_tags: c.pii_tags.iter().map(tag_to_proto).collect(),
        evidence: c.evidence.iter().map(evidence_to_proto).collect(),
    }
}

fn evidence_to_proto(ev: &DecisionEvidence) -> pb::DecisionEvidence {
    pb::DecisionEvidence {
        decision: decision_to_proto(ev.decision),
        subject_iri: ev.subject_iri.clone(),
        value: ev.value.clone(),
        source_layer: ev.source_layer.clone(),
        evidence_key: Some(pb::TermEvidenceKey {
            folded_surface: ev.evidence_key.folded_surface.clone(),
            language: ev.evidence_key.language.clone(),
        }),
        term_count: ev.term_count,
        doc_frequency: ev.doc_frequency,
        score: ev.score,
        pointers: ev
            .pointers
            .iter()
            .map(|p| pb::EvidencePointer { doc_id: p.doc_id.clone(), start: p.span.start, end: p.span.end })
            .collect(),
        detail: ev.detail.clone(),
    }
}

fn concept_from_proto(c: &pb::OntologyConcept, field: u32, path: &str) -> Result<OntologyConcept, Failure> {
    let status = status_from_proto(c.status, field, &format!("{path}.status"))?;
    let mut definitions = Vec::with_capacity(c.definitions.len());
    for (di, d) in c.definitions.iter().enumerate() {
        definitions.push(def_from_proto(d, field, &format!("{path}.definitions[{di}]"))?);
    }
    let mut evidence = Vec::with_capacity(c.evidence.len());
    for (ei, ev) in c.evidence.iter().enumerate() {
        evidence.push(evidence_from_proto(ev, field, &format!("{path}.evidence[{ei}]"))?);
    }
    Ok(OntologyConcept {
        iri: c.iri.clone(),
        status,
        pref_labels: c.pref_labels.iter().map(label_from_proto).collect(),
        alt_labels: c.alt_labels.iter().map(label_from_proto).collect(),
        hidden_labels: c.hidden_labels.iter().map(label_from_proto).collect(),
        definitions,
        broader: c.broader.clone(),
        narrower: c.narrower.clone(),
        related: c.related.clone(),
        entity_kinds: c.entity_kinds.clone(),
        categories: c.categories.clone(),
        first_seen_epoch_day: c.first_seen_epoch_day,
        last_seen_epoch_day: c.last_seen_epoch_day,
        pii_tags: c.pii_tags.iter().map(tag_from_proto).collect(),
        evidence,
    })
}

fn evidence_from_proto(ev: &pb::DecisionEvidence, field: u32, path: &str) -> Result<DecisionEvidence, Failure> {
    let decision = decision_from_proto(ev.decision, field, &format!("{path}.decision"))?;
    if !ev.score.is_finite() || !(0.0..=1.0).contains(&ev.score) {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            field,
            format!("{path}.score ({}) must be finite and in [0.0, 1.0]", ev.score),
        ));
    }
    let mut pointers = Vec::with_capacity(ev.pointers.len());
    for (pi, p) in ev.pointers.iter().enumerate() {
        let span = checked_wire_span(p.start, p.end, field, &format!("{path}.pointers[{pi}].start..end"))?;
        pointers.push(EvidencePointer { doc_id: p.doc_id.clone(), span });
    }
    let evidence_key = ev
        .evidence_key
        .as_ref()
        .map_or_else(|| TermEvidenceKey::new("", "en"), |k| TermEvidenceKey::new(&k.folded_surface, &k.language));
    Ok(DecisionEvidence {
        decision,
        subject_iri: ev.subject_iri.clone(),
        value: ev.value.clone(),
        source_layer: ev.source_layer.clone(),
        evidence_key,
        term_count: ev.term_count,
        doc_frequency: ev.doc_frequency,
        score: ev.score,
        pointers,
        detail: ev.detail.clone(),
    })
}
