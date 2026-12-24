//! Vocabulary evidence ingestion from `TurboSinkService.StreamDocuments` items
//! (`TypedDocumentResult` and binary `DocumentGraph` payloads).

use turbo_analysis::Span;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{Date, PiiKind};
use turbo_entity_linker::vocabulary_capture::{
    DocumentEvidenceWriter, DocumentPiiGuard, VariantCueKind, VocabularyEvidenceStore, trim_whitespace_span,
};

use super::typed_tokens::{WireTokens, envelope_span, non_empty_fragments, wire_span_and_surface};
use crate::offsets::{OffsetMode, Offsetter};
use crate::proto::result::pii_disposition::Disposition as WireDisposition;
use crate::proto::result::pii_kind_ref::Kind as WirePiiKind;
use crate::proto::result::typed_annotation::Value as AnnValue;
use crate::proto::result::{TypedDocumentResult, TypedLayer};
use crate::proto::sink::DocumentSinkItem;
use crate::results::document::codecs;

/// Updates `store` from an accepted `DocumentSinkItem`, preferring `item.typed`
/// (`TypedDocumentResult`) when present and falling back to importing `item.graph`.
pub(super) fn ingest_sink_item(store: &mut VocabularyEvidenceStore, item: &DocumentSinkItem) {
    if let Some(typed) = &item.typed {
        ingest_typed_document_result(store, &item.doc_id, typed);
        return;
    }
    if !item.graph.is_empty()
        && let Ok(graph) = DocumentGraph::from_bytes(&item.graph)
        && let Ok(doc) = import(&graph, codecs())
    {
        let _ = store.ingest_document(&item.doc_id, &doc);
    }
}

/// Extracts multi-layer vocabulary evidence directly from a wire [`TypedDocumentResult`].
pub(super) fn ingest_typed_document_result(
    store: &mut VocabularyEvidenceStore,
    fallback_doc_id: &str,
    typed: &TypedDocumentResult,
) {
    if typed.withheld_text_len.is_some() || typed.raw_text.trim().is_empty() {
        return;
    }
    let Ok(mode) = OffsetMode::from_proto(typed.offsets) else { return };
    let text = typed.raw_text.as_str();
    let offsetter = Offsetter::new(text, mode);
    let doc_id = if typed.doc_id.is_empty() { fallback_doc_id } else { typed.doc_id.as_str() };

    let pii_guard = build_wire_pii_guard(&typed.layers, text, &offsetter);
    let lang = extract_wire_language(&typed.layers);
    let categories = extract_wire_categories(&typed.layers);
    let epoch_day = extract_wire_epoch_day(&typed.layers);
    let sentences = extract_wire_sentences(&typed.layers, text, &offsetter);
    let toks = WireTokens::from_layers(&typed.layers, text, &offsetter);
    let glossary_spans = extract_wire_glossary(&typed.layers, text, &offsetter);

    let mut writer = store.begin_document_writer(doc_id, text, lang.as_deref(), sentences, pii_guard);
    writer.set_categories(categories);
    writer.set_epoch_day(epoch_day);

    for layer in &typed.layers {
        match layer.id.as_str() {
            "turbo:keywords" => {
                for ann in &layer.annotations {
                    let Some(AnnValue::Keyword(kw)) = &ann.value else { continue };
                    let Some(frags) = non_empty_fragments(&ann.spans, text, &offsetter) else { continue };
                    let raw_env = Span::new(frags[0].start, frags[frags.len() - 1].end);
                    if !toks.is_clean_nominal(raw_env) {
                        continue;
                    }
                    let Some((sp, surf)) = wire_span_and_surface(&ann.spans, text, &offsetter, &toks) else {
                        continue;
                    };
                    let yake = kw.algorithm.eq_ignore_ascii_case("yake").then_some(kw.score);
                    let tr = kw.algorithm.eq_ignore_ascii_case("textrank").then_some(kw.score);
                    let (lp, heads) =
                        if frags.len() == 1 { toks.lemma_and_heads(text, sp) } else { (None, Vec::new()) };
                    writer.record_candidate(
                        sp,
                        &surf,
                        None,
                        false,
                        yake,
                        tr,
                        is_miss(&glossary_spans, sp),
                        lp.as_ref().map(|(l, p)| (l.as_str(), p.as_str())),
                        &heads,
                    );
                }
            }
            "turbo:entities" => {
                for ann in &layer.annotations {
                    let Some(AnnValue::Entity(ent)) = &ann.value else { continue };
                    let Some(frags) = non_empty_fragments(&ann.spans, text, &offsetter) else { continue };
                    let Some((sp, surf)) = wire_span_and_surface(&ann.spans, text, &offsetter, &toks) else {
                        continue;
                    };
                    let score = ann.probability.unwrap_or(0.85);
                    let (lp, heads) =
                        if frags.len() == 1 { toks.lemma_and_heads(text, sp) } else { (None, Vec::new()) };
                    writer.record_candidate(
                        sp,
                        &surf,
                        Some((&ent.kind, score)),
                        false,
                        None,
                        None,
                        is_miss(&glossary_spans, sp),
                        lp.as_ref().map(|(l, p)| (l.as_str(), p.as_str())),
                        &heads,
                    );
                }
            }
            "turbo:phrase-chunks" | "turbo:phrases" => {
                for ann in &layer.annotations {
                    let is_np = match &ann.value {
                        Some(AnnValue::PhraseChunk(pc)) => pc.kind == "NP",
                        Some(AnnValue::Phrase(ph)) => ph.kind == "NP",
                        _ => false,
                    };
                    if !is_np {
                        continue;
                    }
                    let Some(frags) = non_empty_fragments(&ann.spans, text, &offsetter) else { continue };
                    let raw_env = Span::new(frags[0].start, frags[frags.len() - 1].end);
                    if !toks.is_clean_nominal(raw_env) {
                        continue;
                    }
                    let Some((sp, surf)) = wire_span_and_surface(&ann.spans, text, &offsetter, &toks) else {
                        continue;
                    };
                    let (lp, heads) =
                        if frags.len() == 1 { toks.lemma_and_heads(text, sp) } else { (None, Vec::new()) };
                    writer.record_candidate(
                        sp,
                        &surf,
                        None,
                        true,
                        None,
                        None,
                        is_miss(&glossary_spans, sp),
                        lp.as_ref().map(|(l, p)| (l.as_str(), p.as_str())),
                        &heads,
                    );
                }
            }
            "turbo:concepts" => {
                for ann in &layer.annotations {
                    let Some(AnnValue::ConceptTag(ct)) = &ann.value else { continue };
                    let Some((sp, surf)) = wire_span_and_surface(&ann.spans, text, &offsetter, &toks) else {
                        continue;
                    };
                    writer.record_concept_link(sp, &surf, &ct.scheme_id, &ct.concept_iri, ct.score);
                }
            }
            _ => {}
        }
    }

    ingest_wire_links_coref_and_relations(&mut writer, &typed.layers, text, &offsetter, &toks);
    toks.emit_copulas_and_appos(&mut writer, text);
}

fn ingest_wire_links_coref_and_relations(
    writer: &mut DocumentEvidenceWriter<'_>,
    layers: &[TypedLayer],
    text: &str,
    offsetter: &Offsetter,
    toks: &WireTokens,
) {
    let ent_rows: Vec<Option<(Span, String)>> = layers
        .iter()
        .find(|l| l.id == "turbo:entities" && l.instance.is_empty())
        .map(|el| {
            el.annotations
                .iter()
                .map(|a| {
                    let sp = envelope_span(&a.spans, text, offsetter)?;
                    let kind = match &a.value {
                        Some(AnnValue::Entity(e)) => e.kind.clone(),
                        _ => String::new(),
                    };
                    Some((sp, kind))
                })
                .collect()
        })
        .unwrap_or_default();

    let abbrev_spans: Vec<Option<(Span, &str)>> = layers
        .iter()
        .find(|l| l.id == "turbo:abbreviations" && l.instance.is_empty())
        .map(|al| {
            al.annotations
                .iter()
                .map(|a| {
                    let sp = envelope_span(&a.spans, text, offsetter)?;
                    trim_whitespace_span(text, sp)
                })
                .collect()
        })
        .unwrap_or_default();

    for layer in layers {
        if !layer.instance.is_empty() {
            continue;
        }
        match layer.id.as_str() {
            "turbo:linked_entities" => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::LinkedEntity(le)) = &ann.value
                        && let Some(kb_id) = &le.kb_id
                        && let Some(Some((sp, _))) = ent_rows.get(le.entity_index as usize)
                    {
                        let (sp, surf) = toks.trim_det_span(text, *sp);
                        if !surf.is_empty() {
                            writer.record_concept_link(sp, surf, &le.provider_id, kb_id, le.score);
                        }
                    }
                }
            }
            id if id.starts_with("turbo:edges") && id.contains("turbo:abbreviations") => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Edge(ed)) = &ann.value
                        && let (Some(Some(short)), Some(Some(long))) =
                            (abbrev_spans.get(ed.from_index as usize), abbrev_spans.get(ed.to_index as usize))
                    {
                        writer.record_variant_pair(*long, *short, VariantCueKind::Abbreviation);
                    }
                }
            }
            id if id.starts_with("turbo:edges") && id.contains("turbo:entities") => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Edge(ed)) = &ann.value
                        && let (Some(Some((s_sp, s_k))), Some(Some((o_sp, o_k)))) =
                            (ent_rows.get(ed.from_index as usize), ent_rows.get(ed.to_index as usize))
                    {
                        let (s_sp, s_txt) = toks.trim_det_span(text, *s_sp);
                        let (o_sp, o_txt) = toks.trim_det_span(text, *o_sp);
                        if !s_txt.is_empty() && !o_txt.is_empty() {
                            writer.record_relation((s_sp, s_txt, s_k), (o_sp, o_txt, o_k), &ed.kind, ed.score);
                        }
                    }
                }
            }
            "turbo:relations" => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Relation(rel)) = &ann.value
                        && let (Some(Some((s_sp, s_k))), Some(Some((o_sp, o_k)))) =
                            (ent_rows.get(rel.subject_entity as usize), ent_rows.get(rel.object_entity as usize))
                    {
                        let (s_sp, s_txt) = toks.trim_det_span(text, *s_sp);
                        let (o_sp, o_txt) = toks.trim_det_span(text, *o_sp);
                        let score = ann.probability.unwrap_or(0.85);
                        if !s_txt.is_empty() && !o_txt.is_empty() {
                            writer.record_relation((s_sp, s_txt, s_k), (o_sp, o_txt, o_k), &rel.kind, score);
                        }
                    }
                }
            }
            id if id.starts_with("turbo:groups") && id.contains("turbo:mentions") => {
                let mention_spans = collect_mention_spans(layers, text, offsetter);
                for ann in &layer.annotations {
                    let indices: &[u32] = match &ann.value {
                        Some(AnnValue::Group(gr)) => &gr.members,
                        Some(AnnValue::CorefChain(cc)) => &cc.mention_indices,
                        _ => continue,
                    };
                    let valid: Vec<(Span, &str)> =
                        indices.iter().filter_map(|&m| mention_spans.get(m as usize).copied().flatten()).collect();
                    if let Some(&anchor) = valid.first() {
                        for &other in &valid[1..] {
                            writer.record_variant_pair(anchor, other, VariantCueKind::CorefChain);
                        }
                    }
                }
            }
            id if id.starts_with("turbo:groups") && id.contains("turbo:entities") => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Group(gr)) = &ann.value {
                        let valid: Vec<(Span, &str)> = gr
                            .members
                            .iter()
                            .filter_map(|&m| {
                                let (sp, _) = ent_rows.get(m as usize)?.as_ref()?;
                                trim_whitespace_span(text, *sp)
                            })
                            .collect();
                        if let Some(&anchor) = valid.first() {
                            for &other in &valid[1..] {
                                writer.record_variant_pair(anchor, other, VariantCueKind::CorefChain);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_mention_spans<'a>(
    layers: &[TypedLayer],
    text: &'a str,
    offsetter: &Offsetter,
) -> Vec<Option<(Span, &'a str)>> {
    let Some(ml) = layers.iter().find(|l| l.id == "turbo:mentions" && l.instance.is_empty()) else {
        return Vec::new();
    };
    ml.annotations
        .iter()
        .map(|ann| {
            let Some(AnnValue::CorefMention(cm)) = &ann.value else { return None };
            if matches!(cm.kind.as_str(), "pronominal" | "demonstrative") {
                return None;
            }
            let sp = envelope_span(&ann.spans, text, offsetter)?;
            trim_whitespace_span(text, sp)
        })
        .collect()
}

fn build_wire_pii_guard(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> DocumentPiiGuard {
    let mut allowed = Vec::new();
    for layer in layers.iter().filter(|l| l.id == "turbo:pii-candidates") {
        for ann in &layer.annotations {
            if let Some(AnnValue::PiiCandidate(cand)) = &ann.value
                && cand
                    .disposition
                    .as_ref()
                    .is_some_and(|d| matches!(d.disposition, Some(WireDisposition::AllowedByRule(_))))
                && let Some(sp) = envelope_span(&ann.spans, text, offsetter)
                && let Some(kname) = resolve_wire_pii_kind(cand.kind.as_ref(), &layer.custom_pii_kinds)
            {
                allowed.push((sp, kname));
            }
        }
    }
    let mut mentions = Vec::new();
    for layer in layers.iter().filter(|l| l.id == "turbo:pii") {
        for ann in &layer.annotations {
            if let Some(AnnValue::Pii(m)) = &ann.value
                && let Some(sp) = envelope_span(&ann.spans, text, offsetter)
                && let Some(kname) = resolve_wire_pii_kind(m.kind_ref.as_ref(), &layer.custom_pii_kinds)
            {
                mentions.push((sp, kname));
            }
        }
    }
    DocumentPiiGuard::from_raw_spans(&mentions, &allowed)
}

fn resolve_wire_pii_kind(kref: Option<&crate::proto::result::PiiKindRef>, custom: &[String]) -> Option<String> {
    match kref?.kind.as_ref()? {
        WirePiiKind::Builtin(id) => PiiKind::from_id(*id as u16).and_then(PiiKind::builtin_name).map(str::to_owned),
        WirePiiKind::Custom(idx) => custom.get(*idx as usize).cloned(),
    }
}

fn extract_wire_language(layers: &[TypedLayer]) -> Option<String> {
    let layer = layers.iter().find(|l| l.id == "turbo:language")?;
    layer.annotations.iter().find_map(|a| match &a.value {
        Some(AnnValue::Language(l)) => Some(l.code.clone()),
        _ => None,
    })
}

fn extract_wire_categories(layers: &[TypedLayer]) -> Vec<(String, f64)> {
    let Some(layer) = layers.iter().find(|l| l.id == "turbo:categories" && l.anchor_layer.is_none()) else {
        return Vec::new();
    };
    let Some(AnnValue::Category(cat)) = layer.annotations.first().and_then(|a| a.value.as_ref()) else {
        return Vec::new();
    };
    cat.selected
        .iter()
        .map(|sel| {
            let sc = cat.scores.iter().find(|s| &s.label == sel).map_or(1.0, |s| s.score);
            (sel.clone(), sc)
        })
        .collect()
}

fn extract_wire_epoch_day(layers: &[TypedLayer]) -> Option<i64> {
    let layer = layers.iter().find(|l| l.id == "turbo:document-date")?;
    layer.annotations.iter().find_map(|ann| match &ann.value {
        Some(AnnValue::DocumentDate(dd)) => Date::new(dd.year, dd.month as u8, dd.day as u8).map(Date::epoch_day),
        _ => None,
    })
}

fn extract_wire_sentences(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> Vec<Span> {
    let Some(layer) = layers.iter().find(|l| l.id == "turbo:sentences") else { return Vec::new() };
    layer.annotations.iter().filter_map(|a| envelope_span(&a.spans, text, offsetter)).collect()
}

fn extract_wire_glossary(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> Option<Vec<Span>> {
    let layer = layers.iter().find(|l| l.id == "turbo:glossary-terms")?;
    Some(layer.annotations.iter().filter_map(|a| envelope_span(&a.spans, text, offsetter)).collect())
}

fn is_miss(glossary: &Option<Vec<Span>>, sp: Span) -> bool {
    glossary.as_ref().is_some_and(|g| !g.iter().any(|gsp| gsp.start <= sp.start && sp.end <= gsp.end))
}
