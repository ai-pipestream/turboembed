//! Vocabulary evidence ingestion from `TurboSinkService.StreamDocuments` items
//! (`TypedDocumentResult`, binary `DocumentGraph`, and `AnalyzeStream`
//! `Outcome::DocumentGraph` payloads).

use turbo_analysis::Span;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_entity_linker::vocabulary_capture::{
    CandidateObservation, DocumentEvidenceWriter, SyntaxTable, VariantCueKind, VocabularyEvidenceStore,
    trim_whitespace_span,
};

use super::typed_tokens::{
    build_wire_pii_guard, envelope_span, extract_wire_categories, extract_wire_epoch_day, extract_wire_glossary,
    extract_wire_language, extract_wire_sentences, non_empty_fragments, trim_wire_span, wire_span_and_surface,
    wire_syntax_table,
};
use crate::offsets::{OffsetMode, Offsetter};
use crate::proto::result::analyze_stream_response::Outcome as StreamOutcome;
use crate::proto::result::typed_annotation::Value as AnnValue;
use crate::proto::result::{TypedAnnotation, TypedDocumentResult, TypedLayer};
use crate::proto::sink::DocumentSinkItem;
use crate::results::document::codecs;

struct WireDocContext<'a> {
    text: &'a str,
    offsetter: Offsetter,
    syntax: SyntaxTable<'a>,
    glossary_spans: Option<Vec<Span>>,
}

/// Updates `store` from an accepted `DocumentSinkItem`, preferring `item.typed`
/// (`TypedDocumentResult`), falling back to `item.graph`, and also ingesting
/// `item.analyzed` (`Outcome::DocumentGraph`) forwarded from `AnalyzeStream`.
pub(super) fn ingest_sink_item(store: &mut VocabularyEvidenceStore, item: &DocumentSinkItem) {
    if let Some(typed) = &item.typed {
        ingest_typed_document_result(store, &item.doc_id, typed);
        return;
    }
    if !item.graph.is_empty() {
        ingest_graph_bytes(store, &item.doc_id, &item.graph);
        return;
    }
    if let Some(analyzed) = &item.analyzed
        && let Some(StreamOutcome::DocumentGraph(dgr)) = &analyzed.outcome
    {
        let doc_id = if item.doc_id.is_empty() { analyzed.id.as_str() } else { item.doc_id.as_str() };
        if let Some(typed) = &dgr.typed {
            ingest_typed_document_result(store, doc_id, typed);
        } else if !dgr.graph.is_empty() {
            ingest_graph_bytes(store, doc_id, &dgr.graph);
        }
    }
}

fn ingest_graph_bytes(store: &mut VocabularyEvidenceStore, doc_id: &str, bytes: &[u8]) {
    if let Ok(graph) = DocumentGraph::from_bytes(bytes)
        && let Ok(doc) = import(&graph, codecs())
    {
        let _ = store.ingest_document(doc_id, &doc);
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
    let sentences = extract_wire_sentences(&typed.layers, text, &offsetter);
    let mut writer = store.begin_document_writer(doc_id, text, lang.as_deref(), sentences, pii_guard);
    writer.set_categories(extract_wire_categories(&typed.layers));
    writer.set_epoch_day(extract_wire_epoch_day(&typed.layers));

    let ctx = WireDocContext {
        text,
        syntax: wire_syntax_table(&typed.layers, text, &offsetter),
        glossary_spans: extract_wire_glossary(&typed.layers, text, &offsetter),
        offsetter,
    };

    for layer in &typed.layers {
        match layer.id.as_str() {
            "turbo:keywords" => ingest_wire_keywords(&mut writer, &ctx, &layer.annotations),
            "turbo:entities" => ingest_wire_entities(&mut writer, &ctx, &layer.annotations),
            "turbo:phrase-chunks" | "turbo:phrases" => ingest_wire_phrases(&mut writer, &ctx, &layer.annotations),
            "turbo:concepts" => ingest_wire_concept_tags(&mut writer, &ctx, &layer.annotations),
            _ => {}
        }
    }

    ingest_wire_links_coref_and_relations(&mut writer, &typed.layers, &ctx);
    ctx.syntax.emit_copulas_and_appositions(&mut writer, ctx.text);
}

fn ingest_wire_keywords(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        let Some(AnnValue::Keyword(kw)) = &ann.value else { continue };
        let Some(frags) = non_empty_fragments(&ann.spans, ctx.text, &ctx.offsetter) else { continue };
        let raw_env = Span::new(frags[0].start, frags[frags.len() - 1].end);
        if !ctx.syntax.is_clean_nominal_span(raw_env) {
            continue;
        }
        let Some((sp, surf)) = wire_span_and_surface(&ann.spans, ctx.text, &ctx.offsetter, &ctx.syntax) else {
            continue;
        };
        let (lp, heads) =
            if frags.len() == 1 { ctx.syntax.analyze_candidate_span(ctx.text, sp) } else { (None, Vec::new()) };
        writer.record_candidate(&CandidateObservation {
            span: sp,
            surface: &surf,
            entity_kind: None,
            is_noun_chunk: false,
            yake_score: kw.algorithm.eq_ignore_ascii_case("yake").then_some(kw.score),
            textrank_score: kw.algorithm.eq_ignore_ascii_case("textrank").then_some(kw.score),
            is_glossary_miss: is_miss(&ctx.glossary_spans, sp),
            lemma_pos: lp.as_ref().map(|(l, p)| (l.as_str(), p.as_str())),
            compound_heads: &heads,
        });
    }
}

fn ingest_wire_entities(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        let Some(AnnValue::Entity(ent)) = &ann.value else { continue };
        let Some(frags) = non_empty_fragments(&ann.spans, ctx.text, &ctx.offsetter) else { continue };
        let Some((sp, surf)) = wire_span_and_surface(&ann.spans, ctx.text, &ctx.offsetter, &ctx.syntax) else {
            continue;
        };
        let (lp, heads) =
            if frags.len() == 1 { ctx.syntax.analyze_candidate_span(ctx.text, sp) } else { (None, Vec::new()) };
        writer.record_candidate(&CandidateObservation {
            span: sp,
            surface: &surf,
            entity_kind: Some((&ent.kind, ann.probability.unwrap_or(0.85))),
            is_noun_chunk: false,
            yake_score: None,
            textrank_score: None,
            is_glossary_miss: is_miss(&ctx.glossary_spans, sp),
            lemma_pos: lp.as_ref().map(|(l, p)| (l.as_str(), p.as_str())),
            compound_heads: &heads,
        });
    }
}

fn ingest_wire_phrases(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        let is_np = match &ann.value {
            Some(AnnValue::PhraseChunk(pc)) => pc.kind == "NP",
            Some(AnnValue::Phrase(ph)) => ph.kind == "NP",
            _ => false,
        };
        if !is_np {
            continue;
        }
        let Some(frags) = non_empty_fragments(&ann.spans, ctx.text, &ctx.offsetter) else { continue };
        let raw_env = Span::new(frags[0].start, frags[frags.len() - 1].end);
        if !ctx.syntax.is_clean_nominal_span(raw_env) {
            continue;
        }
        let Some((sp, surf)) = wire_span_and_surface(&ann.spans, ctx.text, &ctx.offsetter, &ctx.syntax) else {
            continue;
        };
        let (lp, heads) =
            if frags.len() == 1 { ctx.syntax.analyze_candidate_span(ctx.text, sp) } else { (None, Vec::new()) };
        writer.record_candidate(&CandidateObservation {
            span: sp,
            surface: &surf,
            entity_kind: None,
            is_noun_chunk: true,
            yake_score: None,
            textrank_score: None,
            is_glossary_miss: is_miss(&ctx.glossary_spans, sp),
            lemma_pos: lp.as_ref().map(|(l, p)| (l.as_str(), p.as_str())),
            compound_heads: &heads,
        });
    }
}

fn ingest_wire_concept_tags(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        let Some(AnnValue::ConceptTag(ct)) = &ann.value else { continue };
        let Some((sp, surf)) = wire_span_and_surface(&ann.spans, ctx.text, &ctx.offsetter, &ctx.syntax) else {
            continue;
        };
        writer.record_concept_link(sp, &surf, &ct.scheme_id, &ct.concept_iri, ct.score);
    }
}

fn ingest_wire_links_coref_and_relations(
    writer: &mut DocumentEvidenceWriter<'_>,
    layers: &[TypedLayer],
    ctx: &WireDocContext<'_>,
) {
    let ent_rows = collect_entity_rows(layers, ctx.text, &ctx.offsetter);
    let abbrev_spans = collect_abbrev_spans(layers, ctx.text, &ctx.offsetter);

    for layer in layers.iter().filter(|l| l.instance.is_empty()) {
        match layer.id.as_str() {
            "turbo:linked_entities" => ingest_linked_entities(writer, ctx, &ent_rows, &layer.annotations),
            id if id.starts_with("turbo:edges") && id.contains("turbo:abbreviations") => {
                ingest_abbrev_edges(writer, &abbrev_spans, &layer.annotations);
            }
            id if id.starts_with("turbo:edges") && id.contains("turbo:entities") => {
                ingest_entity_edges(writer, ctx, &ent_rows, &layer.annotations);
            }
            "turbo:relations" => ingest_typed_relations(writer, ctx, &ent_rows, &layer.annotations),
            id if id.starts_with("turbo:groups") && id.contains("turbo:mentions") => {
                ingest_mention_groups(writer, layers, ctx, &layer.annotations);
            }
            id if id.starts_with("turbo:groups") && id.contains("turbo:entities") => {
                ingest_entity_groups(writer, ctx.text, &ent_rows, &layer.annotations);
            }
            _ => {}
        }
    }
}

fn collect_entity_rows(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> Vec<Option<(Span, String)>> {
    layers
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
        .unwrap_or_default()
}

fn collect_abbrev_spans<'a>(
    layers: &[TypedLayer],
    text: &'a str,
    offsetter: &Offsetter,
) -> Vec<Option<(Span, &'a str)>> {
    layers
        .iter()
        .find(|l| l.id == "turbo:abbreviations" && l.instance.is_empty())
        .map(|al| {
            al.annotations
                .iter()
                .map(|a| trim_whitespace_span(text, envelope_span(&a.spans, text, offsetter)?))
                .collect()
        })
        .unwrap_or_default()
}

fn ingest_linked_entities(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    ent_rows: &[Option<(Span, String)>],
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        if let Some(AnnValue::LinkedEntity(le)) = &ann.value
            && let Some(kb_id) = &le.kb_id
            && let Some(Some((sp, _))) = ent_rows.get(le.entity_index as usize)
        {
            let (sp, surf) = trim_wire_span(&ctx.syntax, ctx.text, *sp);
            if !surf.is_empty() {
                writer.record_concept_link(sp, surf, &le.provider_id, kb_id, le.score);
            }
        }
    }
}

fn ingest_abbrev_edges(
    writer: &mut DocumentEvidenceWriter<'_>,
    abbrev_spans: &[Option<(Span, &str)>],
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        if let Some(AnnValue::Edge(ed)) = &ann.value
            && let (Some(Some(short)), Some(Some(long))) =
                (abbrev_spans.get(ed.from_index as usize), abbrev_spans.get(ed.to_index as usize))
        {
            writer.record_variant_pair(*long, *short, VariantCueKind::Abbreviation);
        }
    }
}

fn ingest_entity_edges(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    ent_rows: &[Option<(Span, String)>],
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        if let Some(AnnValue::Edge(ed)) = &ann.value
            && let (Some(Some((s_sp, s_k))), Some(Some((o_sp, o_k)))) =
                (ent_rows.get(ed.from_index as usize), ent_rows.get(ed.to_index as usize))
        {
            let (s_sp, s_txt) = trim_wire_span(&ctx.syntax, ctx.text, *s_sp);
            let (o_sp, o_txt) = trim_wire_span(&ctx.syntax, ctx.text, *o_sp);
            if !s_txt.is_empty() && !o_txt.is_empty() {
                writer.record_relation((s_sp, s_txt, s_k), (o_sp, o_txt, o_k), &ed.kind, ed.score);
            }
        }
    }
}

fn ingest_typed_relations(
    writer: &mut DocumentEvidenceWriter<'_>,
    ctx: &WireDocContext<'_>,
    ent_rows: &[Option<(Span, String)>],
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
        if let Some(AnnValue::Relation(rel)) = &ann.value
            && let (Some(Some((s_sp, s_k))), Some(Some((o_sp, o_k)))) =
                (ent_rows.get(rel.subject_entity as usize), ent_rows.get(rel.object_entity as usize))
        {
            let (s_sp, s_txt) = trim_wire_span(&ctx.syntax, ctx.text, *s_sp);
            let (o_sp, o_txt) = trim_wire_span(&ctx.syntax, ctx.text, *o_sp);
            if !s_txt.is_empty() && !o_txt.is_empty() {
                writer.record_relation(
                    (s_sp, s_txt, s_k),
                    (o_sp, o_txt, o_k),
                    &rel.kind,
                    ann.probability.unwrap_or(0.85),
                );
            }
        }
    }
}

fn ingest_mention_groups(
    writer: &mut DocumentEvidenceWriter<'_>,
    layers: &[TypedLayer],
    ctx: &WireDocContext<'_>,
    annotations: &[TypedAnnotation],
) {
    let mention_spans = collect_mention_spans(layers, ctx.text, &ctx.offsetter);
    for ann in annotations {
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

fn ingest_entity_groups(
    writer: &mut DocumentEvidenceWriter<'_>,
    text: &str,
    ent_rows: &[Option<(Span, String)>],
    annotations: &[TypedAnnotation],
) {
    for ann in annotations {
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
            trim_whitespace_span(text, envelope_span(&ann.spans, text, offsetter)?)
        })
        .collect()
}

fn is_miss(glossary: &Option<Vec<Span>>, sp: Span) -> bool {
    glossary.as_ref().is_some_and(|g| !g.iter().any(|gsp| gsp.start <= sp.start && sp.end <= gsp.end))
}
