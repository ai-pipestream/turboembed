//! Extraction of abbreviations, coreference chains, and typed/zero-shot
//! relation edges into [`super::VocabularyEvidenceStore`].

use turbo_analysis::{Document, Edges, Groups, Ix, Key, Layer, Span, ViewId};
use turbo_analysis_layers::{
    AbbreviationForm, Abbreviations, ConsolidatedMention, DocumentEntities, DocumentEntity, Entities,
};
use turbo_coref::{MentionKind, Mentions};

use crate::ontology::occurrences::indexes_default;
use crate::similarity::fold_alias;

use super::extract_doc::DocIngestContext;
use super::pii_filter::{PiiTag, SpanPiiVerdict, merge_pii_tags};
use super::store::{
    VocabularyEvidenceStore, is_worthy_folded_term, push_broader_cue, push_relation_cue, push_variant_cue,
};
use super::types::{
    BroaderCueKind, EvidencePointer, RelationEvidence, VariantCueKind, trim_determiner_span, trim_whitespace_span,
};

/// Borrowed subject/object pair and predicate metadata for recording a relation edge.
pub(super) struct RelationObservation<'a> {
    pub(super) subj: (Span, &'a str, &'a str),
    pub(super) obj: (Span, &'a str, &'a str),
    pub(super) rel_kind: &'a str,
    pub(super) score: f64,
}

pub(super) fn extract_abbreviations(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    doc: &Document,
    view_id: ViewId,
) {
    let Some(abbrevs) = doc.get_key(&Key::<Abbreviations>::DEFAULT).filter(|a| a.spans.view() == view_id) else {
        return;
    };
    let key = Key::<Edges<Abbreviations, Abbreviations>>::DEFAULT;
    let Some(links) = doc
        .get_key(&key)
        .filter(|l| indexes_default::<Abbreviations>(doc, key.id(), &[l.from_key.id(), l.to_key.id()]))
    else {
        return;
    };
    for i in 0..abbrevs.len() {
        let ix = Ix::<Abbreviations>::new(i as u32);
        if abbrevs.form(ix) == AbbreviationForm::Long {
            continue;
        }
        let Some(long_ix) = abbrevs.long_form(links, ix) else { continue };
        let (Some(short), Some(long)) = (
            trim_whitespace_span(ctx.text, abbrevs.spans.get(ix)),
            trim_whitespace_span(ctx.text, abbrevs.spans.get(long_ix)),
        ) else {
            continue;
        };
        record_symmetric_variant(store, ctx, long, short, VariantCueKind::Abbreviation);
    }
}

pub(super) fn extract_coreference_variants(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    doc: &Document,
    view_id: ViewId,
) {
    if let (Some(mentions), Some(groups)) =
        (doc.get_key(&Key::<Mentions>::DEFAULT).filter(|m| m.spans.view() == view_id), default_groups::<Mentions>(doc))
    {
        for group_idx in 0..groups.len() {
            let mut valid: Vec<(Span, &str)> = Vec::new();
            for &m_ix in groups.get(Ix::new(group_idx as u32)) {
                if m_ix.get() >= mentions.len()
                    || matches!(mentions.kind[m_ix.get()], MentionKind::Pronominal | MentionKind::Demonstrative)
                {
                    continue;
                }
                let sp = mentions.spans.get(m_ix);
                if let Some(raw) = ctx.text.get(sp.range()).and_then(clean_coref_alias) {
                    valid.push((sp, raw));
                }
            }
            link_chain_members(store, ctx, &valid);
        }
    }

    if let (Some(entities), Some(groups)) =
        (doc.get_key(&Key::<Entities>::DEFAULT).filter(|e| e.spans.view() == view_id), default_groups::<Entities>(doc))
    {
        for group_idx in 0..groups.len() {
            let mut valid: Vec<(Span, &str)> = Vec::new();
            for &e_ix in groups.get(Ix::new(group_idx as u32)) {
                if e_ix.get() >= entities.len() {
                    continue;
                }
                let sp = entities.spans.get(e_ix);
                if let Some(raw) = ctx.text.get(sp.range()).and_then(clean_coref_alias) {
                    valid.push((sp, raw));
                }
            }
            link_chain_members(store, ctx, &valid);
        }
    }
}

/// The default chains over `L`, when they are chains over its default instance.
fn default_groups<L: Layer>(doc: &Document) -> Option<&Groups<L>> {
    let key = Key::<Groups<L>>::DEFAULT;
    doc.get_key(&key).filter(|groups| indexes_default::<L>(doc, key.id(), &[groups.of_key.id()]))
}

fn link_chain_members(store: &mut VocabularyEvidenceStore, ctx: &DocIngestContext<'_>, members: &[(Span, &str)]) {
    if members.len() < 2 {
        return;
    }
    let anchor = members[0];
    for &other in &members[1..] {
        if fold_alias(anchor.1) != fold_alias(other.1) {
            record_symmetric_variant(store, ctx, anchor, other, VariantCueKind::CorefChain);
        }
    }
}

pub(super) fn extract_relation_edges(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    doc: &Document,
    view_id: ViewId,
) {
    if let (Some(entities), Some(edges)) = (
        doc.get_key(&Key::<Entities>::DEFAULT).filter(|e| e.spans.view() == view_id),
        doc.get_key(&Key::<Edges<Entities, Entities>>::DEFAULT).filter(|e| {
            let key = Key::<Edges<Entities, Entities>>::DEFAULT.id();
            indexes_default::<Entities>(doc, key, &[e.from_key.id(), e.to_key.id()])
        }),
    ) {
        for r in 0..edges.from.len() {
            let (from, to) = (edges.from[r], edges.to[r]);
            if from.get() >= entities.len() || to.get() >= entities.len() {
                continue;
            }
            let (Some((s_sp, s_txt)), Some((o_sp, o_txt))) = (
                trim_whitespace_span(ctx.text, entities.spans.get(from)),
                trim_whitespace_span(ctx.text, entities.spans.get(to)),
            ) else {
                continue;
            };
            let obs = RelationObservation {
                subj: (s_sp, s_txt, entities.kinds.label(entities.kind[from.get()])),
                obj: (o_sp, o_txt, entities.kinds.label(entities.kind[to.get()])),
                rel_kind: edges.kinds.label(edges.kind[r]),
                score: edges.score[r],
            };
            record_relation_pair(store, ctx, &obs);
        }
    } else if let Some(doc_ents) = doc.get_key(&Key::<DocumentEntities>::DEFAULT).filter(|d| d.view == view_id) {
        extract_consolidated_relations(store, ctx, doc_ents);
    }
}

fn extract_consolidated_relations(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    doc_ents: &DocumentEntities,
) {
    if doc_ents.relations.is_empty() {
        return;
    }
    let resolved: Vec<_> = doc_ents.entities.iter().map(|ent| (ent, resolve_consolidated_entity(ent, ctx))).collect();
    for rel in &doc_ents.relations {
        let (Some((s_ent, Some((s_sp, s_surf, s_pii)))), Some((o_ent, Some((o_sp, o_surf, _))))) =
            (resolved.get(rel.subject as usize), resolved.get(rel.object as usize))
        else {
            continue;
        };
        let obs = RelationObservation {
            subj: (*s_sp, s_surf, &s_ent.kind),
            obj: (*o_sp, o_surf, &o_ent.kind),
            rel_kind: &rel.kind,
            score: f64::from(rel.score),
        };
        commit_relation_observation(store, ctx, &obs, s_pii);
    }
}

fn resolve_consolidated_entity<'a>(
    ent: &'a DocumentEntity,
    ctx: &DocIngestContext<'a>,
) -> Option<(Span, &'a str, Vec<PiiTag>)> {
    if ent.mentions.is_empty() {
        return None;
    }
    let canon_folded = fold_alias(&ent.canonical_name);
    let matches_canon = |m: &ConsolidatedMention| -> bool {
        !canon_folded.is_empty()
            && trim_determiner_span(ctx.text, m.span).is_some_and(|(_, s)| fold_alias(s) == canon_folded)
    };

    let emitted: Vec<&ConsolidatedMention> =
        ent.mentions.iter().filter(|m| m.is_representative || matches_canon(m)).collect();
    let check_set: Vec<&ConsolidatedMention> =
        if emitted.is_empty() { ent.mentions.iter().collect() } else { emitted.clone() };

    let mut pii_tags = Vec::new();
    for m in &check_set {
        match ctx.pii_guard.evaluate(m.span, ctx.filter) {
            SpanPiiVerdict::Filtered => return None,
            SpanPiiVerdict::Permitted(tags) => merge_pii_tags(&mut pii_tags, &tags),
        }
    }

    let chosen = emitted
        .iter()
        .copied()
        .find(|m| m.is_representative && matches_canon(m))
        .or_else(|| emitted.iter().copied().find(|m| matches_canon(m)))
        .or_else(|| emitted.iter().copied().find(|m| m.is_representative))
        .or_else(|| ent.mentions.iter().filter(|m| m.entity.is_some()).max_by_key(|m| m.span.len()))
        .unwrap_or(&ent.mentions[0]);

    if let Some((trimmed_sp, trimmed_surf)) = trim_determiner_span(ctx.text, chosen.span) {
        if canon_folded.is_empty() || fold_alias(trimmed_surf) == canon_folded {
            return Some((trimmed_sp, trimmed_surf, pii_tags));
        }
        let ws_sp = trim_whitespace_span(ctx.text, chosen.span).map_or(chosen.span, |(sp, _)| sp);
        return Some((ws_sp, ent.canonical_name.trim(), pii_tags));
    }
    let clean_canon = ent.canonical_name.trim();
    (!clean_canon.is_empty()).then_some((chosen.span, clean_canon, pii_tags))
}

pub(super) fn record_relation_pair(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    obs: &RelationObservation<'_>,
) {
    let (SpanPiiVerdict::Permitted(s_pii), SpanPiiVerdict::Permitted(_)) =
        (ctx.pii_guard.evaluate(obs.subj.0, ctx.filter), ctx.pii_guard.evaluate(obs.obj.0, ctx.filter))
    else {
        return;
    };
    commit_relation_observation(store, ctx, obs, &s_pii);
}

fn commit_relation_observation(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    obs: &RelationObservation<'_>,
    s_pii: &[PiiTag],
) {
    let ptr = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: obs.subj.0 };
    let Some(entry) = store.touch_term(ctx.doc_seq, obs.subj.1, ctx.lang, Some(ptr.clone()), s_pii, false) else {
        return;
    };
    let clamped = if obs.score.is_finite() { obs.score.clamp(0.0, 1.0) } else { 0.75 };
    if is_taxonomic_relation(obs.rel_kind) {
        push_broader_cue(entry, obs.obj.1, BroaderCueKind::TaxonomicRelation, ptr);
    } else {
        push_relation_cue(
            entry,
            RelationEvidence {
                relation_kind: obs.rel_kind.trim().to_owned(),
                target_folded: fold_alias(obs.obj.1),
                target_surface: obs.obj.1.trim().to_owned(),
                subject_kind: obs.subj.2.trim().to_owned(),
                object_kind: obs.obj.2.trim().to_owned(),
                max_score: clamped,
                count: 1,
                pointer: ptr,
            },
        );
    }
}

pub(super) fn record_symmetric_variant(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    a: (Span, &str),
    b: (Span, &str),
    cue_kind: VariantCueKind,
) {
    let (SpanPiiVerdict::Permitted(a_pii), SpanPiiVerdict::Permitted(b_pii)) =
        (ctx.pii_guard.evaluate(a.0, ctx.filter), ctx.pii_guard.evaluate(b.0, ctx.filter))
    else {
        return;
    };
    if !is_worthy_folded_term(&fold_alias(a.1)) || !is_worthy_folded_term(&fold_alias(b.1)) {
        return;
    }
    let mut combined_pii = a_pii;
    merge_pii_tags(&mut combined_pii, &b_pii);

    let ptr_a = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: a.0 };
    if let Some(ea) = store.touch_term(ctx.doc_seq, a.1, ctx.lang, Some(ptr_a.clone()), &combined_pii, false) {
        push_variant_cue(ea, b.1, cue_kind, ptr_a);
    }
    let ptr_b = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: b.0 };
    if let Some(eb) = store.touch_term(ctx.doc_seq, b.1, ctx.lang, Some(ptr_b.clone()), &combined_pii, false) {
        push_variant_cue(eb, a.1, cue_kind, ptr_b);
    }
}

pub(super) fn clean_coref_alias(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "it" | "its" | "they" | "them" | "their" | "this" | "that" | "these" | "those" | "which" | "who" | "he" | "she"
    ) {
        return None;
    }
    for article in ["the ", "The ", "a ", "A ", "an ", "An ", "this ", "This ", "that ", "That "] {
        if let Some(rest) = trimmed.strip_prefix(article) {
            let rest = rest.trim();
            return (rest.split_whitespace().count() >= 2).then_some(rest);
        }
    }
    Some(trimmed)
}

fn is_taxonomic_relation(rel: &str) -> bool {
    matches!(
        rel.trim().to_ascii_lowercase().as_str(),
        "is_a" | "isa" | "subclass_of" | "type_of" | "kind_of" | "broader" | "instance_of"
    )
}
