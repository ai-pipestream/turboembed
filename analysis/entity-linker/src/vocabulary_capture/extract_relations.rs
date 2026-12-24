//! Extraction of abbreviations, coreference chains, and typed/zero-shot
//! relation edges into [`super::VocabularyEvidenceStore`].

use turbo_analysis::{Document, Edges, Groups, Ix, Key, Layer, Span, ViewId};
use turbo_analysis_layers::{AbbreviationForm, Abbreviations, DocumentEntities, Entities};
use turbo_coref::{MentionKind, Mentions};

use crate::similarity::fold_alias;

use super::pii_filter::{DocumentPiiGuard, PiiFilterConfig, SpanPiiVerdict, merge_pii_tags};
use super::store::{
    VocabularyEvidenceStore, is_worthy_folded_term, push_broader_cue, push_relation_cue, push_variant_cue,
};
use super::types::{BroaderCueKind, EvidencePointer, RelationEvidence, VariantCueKind};

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_abbreviations(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    doc: &Document,
    view_id: ViewId,
    text: &str,
    lang: &str,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    let Some(abbrevs) = doc.get_key(&Key::<Abbreviations>::DEFAULT).filter(|a| a.spans.view() == view_id) else {
        return;
    };
    let Some(links) = doc.get_key(&Key::<Edges<Abbreviations, Abbreviations>>::DEFAULT) else {
        return;
    };
    for i in 0..abbrevs.len() {
        let ix = Ix::<Abbreviations>::new(i as u32);
        if abbrevs.form(ix) == AbbreviationForm::Long {
            continue;
        }
        let Some(long_ix) = abbrevs.long_form(links, ix) else { continue };
        let short_sp = abbrevs.spans.get(ix);
        let long_sp = abbrevs.spans.get(long_ix);
        let (Some(short_s), Some(long_s)) = (text.get(short_sp.range()), text.get(long_sp.range())) else {
            continue;
        };
        record_symmetric_variant(
            store,
            doc_seq,
            doc_id,
            lang,
            (long_sp, long_s.trim()),
            (short_sp, short_s.trim()),
            VariantCueKind::Abbreviation,
            pii_guard,
            filter,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_coreference_variants(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    doc: &Document,
    view_id: ViewId,
    text: &str,
    lang: &str,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    if let (Some(mentions), Some(groups)) = (
        doc.get_key(&Key::<Mentions>::DEFAULT).filter(|m| m.spans.view() == view_id),
        doc.get_key(&Key::<Groups<Mentions>>::DEFAULT),
    ) {
        for group_idx in 0..groups.len() {
            let mut valid: Vec<(Span, &str)> = Vec::new();
            for &m_ix in groups.get(Ix::new(group_idx as u32)) {
                if m_ix.get() >= mentions.len() {
                    continue;
                }
                if matches!(mentions.kind[m_ix.get()], MentionKind::Pronominal | MentionKind::Demonstrative) {
                    continue;
                }
                let sp = mentions.spans.get(m_ix);
                if let Some(raw) = text.get(sp.range()).and_then(clean_coref_alias) {
                    valid.push((sp, raw));
                }
            }
            link_chain_members(store, doc_seq, doc_id, lang, &valid, pii_guard, filter);
        }
    }

    if let (Some(entities), Some(groups)) = (
        doc.get_key(&Key::<Entities>::DEFAULT).filter(|e| e.spans.view() == view_id),
        doc.get_key(&Key::<Groups<Entities>>::DEFAULT),
    ) {
        for group_idx in 0..groups.len() {
            let mut valid: Vec<(Span, &str)> = Vec::new();
            for &e_ix in groups.get(Ix::new(group_idx as u32)) {
                if e_ix.get() >= entities.len() {
                    continue;
                }
                let sp = entities.spans.get(e_ix);
                if let Some(raw) = text.get(sp.range()).and_then(clean_coref_alias) {
                    valid.push((sp, raw));
                }
            }
            link_chain_members(store, doc_seq, doc_id, lang, &valid, pii_guard, filter);
        }
    }
}

fn link_chain_members(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    lang: &str,
    members: &[(Span, &str)],
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    if members.len() < 2 {
        return;
    }
    let anchor = members[0];
    for &other in &members[1..] {
        if fold_alias(anchor.1) != fold_alias(other.1) {
            record_symmetric_variant(
                store,
                doc_seq,
                doc_id,
                lang,
                anchor,
                other,
                VariantCueKind::CorefChain,
                pii_guard,
                filter,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_relation_edges(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    doc: &Document,
    view_id: ViewId,
    text: &str,
    lang: &str,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    if let (Some(entities), Some(edges)) = (
        doc.get_key(&Key::<Entities>::DEFAULT).filter(|e| e.spans.view() == view_id),
        doc.get_key(&Key::<Edges<Entities, Entities>>::DEFAULT),
    ) {
        for r in 0..edges.from.len() {
            let (from, to) = (edges.from[r], edges.to[r]);
            if from.get() >= entities.len() || to.get() >= entities.len() {
                continue;
            }
            let s_sp = entities.spans.get(from);
            let o_sp = entities.spans.get(to);
            let (Some(s_txt), Some(o_txt)) = (text.get(s_sp.range()), text.get(o_sp.range())) else { continue };
            let rel_kind = edges.kinds.label(edges.kind[r]);
            let s_kind = entities.kinds.label(entities.kind[from.get()]);
            let o_kind = entities.kinds.label(entities.kind[to.get()]);
            record_relation_pair(
                store,
                doc_seq,
                doc_id,
                lang,
                (s_sp, s_txt.trim(), s_kind),
                (o_sp, o_txt.trim(), o_kind),
                rel_kind,
                edges.score[r],
                pii_guard,
                filter,
            );
        }
    } else if let Some(doc_ents) = doc.get_key(&Key::<DocumentEntities>::DEFAULT).filter(|d| d.view == view_id) {
        for rel in &doc_ents.relations {
            let (Some(s_ent), Some(o_ent)) =
                (doc_ents.entities.get(rel.subject as usize), doc_ents.entities.get(rel.object as usize))
            else {
                continue;
            };
            record_relation_pair(
                store,
                doc_seq,
                doc_id,
                lang,
                (s_ent.mentions[0].span, &s_ent.canonical_name, &s_ent.kind),
                (o_ent.mentions[0].span, &o_ent.canonical_name, &o_ent.kind),
                &rel.kind,
                f64::from(rel.score),
                pii_guard,
                filter,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn record_relation_pair(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    lang: &str,
    subj: (Span, &str, &str),
    obj: (Span, &str, &str),
    rel_kind: &str,
    score: f64,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    let (SpanPiiVerdict::Permitted(s_pii), SpanPiiVerdict::Permitted(_)) =
        (pii_guard.evaluate(subj.0, filter), pii_guard.evaluate(obj.0, filter))
    else {
        return;
    };
    let ptr = EvidencePointer { doc_id: doc_id.to_owned(), span: subj.0 };
    let Some(entry) = store.touch_term(doc_seq, subj.1, lang, Some(ptr.clone()), &s_pii, false) else {
        return;
    };
    let clamped = if score.is_finite() { score.clamp(0.0, 1.0) } else { 0.75 };
    if is_taxonomic_relation(rel_kind) {
        push_broader_cue(entry, obj.1, BroaderCueKind::TaxonomicRelation, ptr);
    } else {
        push_relation_cue(
            entry,
            RelationEvidence {
                relation_kind: rel_kind.trim().to_owned(),
                target_folded: fold_alias(obj.1),
                target_surface: obj.1.trim().to_owned(),
                subject_kind: subj.2.trim().to_owned(),
                object_kind: obj.2.trim().to_owned(),
                max_score: clamped,
                count: 1,
                pointer: ptr,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn record_symmetric_variant(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    lang: &str,
    a: (Span, &str),
    b: (Span, &str),
    cue_kind: VariantCueKind,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    let (SpanPiiVerdict::Permitted(a_pii), SpanPiiVerdict::Permitted(b_pii)) =
        (pii_guard.evaluate(a.0, filter), pii_guard.evaluate(b.0, filter))
    else {
        return;
    };
    if !is_worthy_folded_term(&fold_alias(a.1)) || !is_worthy_folded_term(&fold_alias(b.1)) {
        return;
    }
    let mut combined_pii = a_pii;
    merge_pii_tags(&mut combined_pii, &b_pii);

    let ptr_a = EvidencePointer { doc_id: doc_id.to_owned(), span: a.0 };
    if let Some(ea) = store.touch_term(doc_seq, a.1, lang, Some(ptr_a.clone()), &combined_pii, false) {
        push_variant_cue(ea, b.1, cue_kind, ptr_a);
    }
    let ptr_b = EvidencePointer { doc_id: doc_id.to_owned(), span: b.0 };
    if let Some(eb) = store.touch_term(doc_seq, b.1, lang, Some(ptr_b.clone()), &combined_pii, false) {
        push_variant_cue(eb, a.1, cue_kind, ptr_b);
    }
}

pub fn clean_coref_alias(raw: &str) -> Option<&str> {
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

pub fn is_taxonomic_relation(rel: &str) -> bool {
    matches!(
        rel.trim().to_ascii_lowercase().as_str(),
        "is_a" | "isa" | "subclass_of" | "type_of" | "kind_of" | "broader" | "instance_of"
    )
}
