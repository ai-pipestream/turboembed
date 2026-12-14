//! The per-view quality summaries of a search projection:
//! every `turbo:noise`, `turbo:artifacts`, `turbo:text_quality` and
//! `turbo:span_quality` instance of the document, listed under the view it
//! was measured on and labelled original (the source view) or rewritten
//! (any other view).
//!
//! The measured view is the instance's own ([`Gate::measured`]), never the
//! answer's target view, so no choice of target relabels a source figure
//! as a rewrite's. An instance is answered in one of four states. Not
//! assessed: the view has no instance of the kind. Withheld: the PII
//! disclosure holds the instance back, and then it is named and nothing
//! else of it leaves, neither figure nor error nor provenance, so two
//! source values a rewrite makes alike answer alike. Failed, with its
//! sanitized error. Assessed, with its figures. A zero figure is always a
//! measured zero.
//!
//! This reads the instances the document holds. It measures nothing: the
//! figures of a view exist only when a step measured that view.
//!
//! [`Gate::measured`]: super::gate::Gate::measured

use std::any::TypeId;
use std::collections::BTreeMap;

use turbo_analysis::export::DocumentGraph;
use turbo_analysis::{Document, Key, KeyId, Layer, OffsetCursor, Status, View, ViewId};
use turbo_analysis_layers::{Sentences, SpanQuality, TextQuality};
use turbo_normalize_layers::{Artifacts, Noise};

use super::SearchProjCx;
use super::columns::noise_figures;
use crate::offsets::OffsetMode;
use crate::proto::result::{
    LayerProvenance, SearchAssessmentState, SearchQualityKind, SearchQualityMeasurement, SearchQualityViewRole,
    SearchSpanQualityRow, SearchViewQuality,
};
use crate::results::receipt::error::layer_status;
use crate::results::typed::identity::{codec_schema, layer_provenance};
use crate::results::wire_names;
use crate::results::withheld_identity::{self, WithheldLengths};

/// The label of the view `view`: original for the source, rewritten for
/// every view made from it.
pub(crate) fn role_of(view: ViewId) -> SearchQualityViewRole {
    if view == ViewId::SOURCE { SearchQualityViewRole::Original } else { SearchQualityViewRole::Rewritten }
}

/// The measurement of the instance `key`, with the view it belongs under.
/// `figures` fills an assessed measurement from the layer.
fn measurement(
    cx: &SearchProjCx<'_>,
    graph: &DocumentGraph,
    kind: SearchQualityKind,
    key: KeyId,
    figures: impl FnOnce(&mut SearchQualityMeasurement) -> bool,
    schema: impl FnOnce(&DocumentGraph, KeyId) -> u32,
) -> (ViewId, SearchQualityMeasurement) {
    let doc = cx.doc;
    let measured = cx.gate().measured(doc, key);
    let mut m = SearchQualityMeasurement { kind: kind as i32, ..Default::default() };
    if !measured.given {
        m.state = SearchAssessmentState::Withheld as i32;
        m.provenance =
            Some(LayerProvenance { layer: key.layer.to_string(), instance: key.name.to_owned(), ..Default::default() });
        return (measured.view, m);
    }
    let model_ref = doc.provenance(key).map(|p| cx.model_ref(p)).unwrap_or_default();
    let digests = cx.gate().source_shown();
    m.provenance = Some(layer_provenance(doc, key, model_ref, schema(graph, key), digests));
    m.sentences_model_ref = sentences_model_ref(cx, key);
    m.lineage_views = measured.lineage.iter().map(|v| u32::from(v.0)).collect();
    if matches!(doc.status(key), Some(Status::Complete)) && figures(&mut m) {
        m.state = SearchAssessmentState::Assessed as i32;
    } else {
        m.state = SearchAssessmentState::Failed as i32;
        m.error = layer_status(doc, key).1;
    }
    (measured.view, m)
}

/// The `models` entry of the sentences the instance `key` read, when it
/// read any: which split, and so which language's rules, its figures
/// stand on.
fn sentences_model_ref(cx: &SearchProjCx<'_>, key: KeyId) -> String {
    let doc = cx.doc;
    let reads = doc.provenance(key).map(|p| p.reads.as_slice()).unwrap_or_default();
    let sentences = reads.iter().find(|k| k.ty == TypeId::of::<Sentences>());
    sentences.and_then(|k| doc.provenance(*k)).map(|p| cx.model_ref(p)).unwrap_or_default()
}

/// Every instance of `L` on the document, each under its measured view.
fn collect<L: Layer>(
    cx: &SearchProjCx<'_>,
    graph: &DocumentGraph,
    kind: SearchQualityKind,
    figures: impl Fn(&L, &mut SearchQualityMeasurement),
    out: &mut BTreeMap<ViewId, Vec<SearchQualityMeasurement>>,
) {
    for key in cx.doc.layers().filter(|k| k.ty == TypeId::of::<L>()) {
        let fill = |m: &mut SearchQualityMeasurement| {
            cx.doc.get_key(&Key::<L>::named(key.name)).map(|layer| figures(layer, m)).is_some()
        };
        // An instance measured for this answer is in no graph: its codec
        // schema is its type's, as an export would write it.
        let schema = |graph: &DocumentGraph, key: KeyId| match codec_schema(graph, key) {
            0 if cx.doc.present(key) => u32::from(L::SCHEMA),
            written => written,
        };
        let (view, m) = measurement(cx, graph, kind, key, fill, schema);
        out.entry(view).or_default().push(m);
    }
}

/// The per-view quality summaries of `cx.doc`, by ascending view id: the
/// source view and the target view always, then every view an instance
/// was measured on. `graph` is the document's export.
pub(crate) fn project(cx: &SearchProjCx<'_>, graph: &DocumentGraph) -> Vec<SearchViewQuality> {
    let doc = cx.doc;
    let mut by_view: BTreeMap<ViewId, Vec<SearchQualityMeasurement>> = BTreeMap::new();
    by_view.entry(ViewId::SOURCE).or_default();
    by_view.entry(cx.target_view).or_default();
    collect::<Noise>(
        cx,
        graph,
        SearchQualityKind::Noise,
        |n, m| {
            let (worst, chars) = noise_figures(doc, n);
            (m.worst_noise_score, m.union_noise_chars) = (Some(worst), Some(chars));
        },
        &mut by_view,
    );
    collect::<Artifacts>(
        cx,
        graph,
        SearchQualityKind::Artifacts,
        |a, m| m.artifact_count = Some(a.len() as i64),
        &mut by_view,
    );
    collect::<TextQuality>(
        cx,
        graph,
        SearchQualityKind::TextQuality,
        |tq, m| m.metrics = Some(wire_names::quality_metrics(tq.metrics)),
        &mut by_view,
    );
    let mode = cx.offsetter.mode();
    collect::<SpanQuality>(
        cx,
        graph,
        SearchQualityKind::SpanQuality,
        |sq, m| m.spans = span_quality_rows(doc, sq, mode),
        &mut by_view,
    );

    let views: Vec<(&'static str, &View)> = doc
        .layers()
        .filter(|k| k.ty == TypeId::of::<View>())
        .filter_map(|k| doc.get_key(&Key::<View>::named(k.name)).map(|v| (k.name, v)))
        .collect();
    let mut out = Vec::with_capacity(by_view.len());
    for (view, mut measurements) in by_view {
        for kind in [
            SearchQualityKind::Noise,
            SearchQualityKind::Artifacts,
            SearchQualityKind::TextQuality,
            SearchQualityKind::SpanQuality,
        ] {
            if !measurements.iter().any(|m| m.kind == kind as i32) {
                // No instance of the kind sits on this view. Said outright,
                // and never filled in from another view's instance.
                measurements.push(SearchQualityMeasurement { kind: kind as i32, ..Default::default() });
            }
        }
        measurements.sort_by(|a, b| (a.kind, instance_of(a)).cmp(&(b.kind, instance_of(b))));
        // A measured view is one of the document's: an instance's own, one
        // its step read, or the source.
        let Some((name, v)) = views.iter().find(|(_, v)| v.id() == view) else { continue };
        let shown = cx.gate().view_text(doc, view);
        let (_, text_sha256) = withheld_identity::view(v, shown, WithheldLengths::Zeroed);
        let text_len = if shown { view_text_len(v, mode) } else { 0 };
        out.push(SearchViewQuality {
            role: role_of(view) as i32,
            view_id: u32::from(view.0),
            view_name: (*name).to_owned(),
            text_sha256,
            measurements,
            text_len,
        });
    }
    out
}

fn view_text_len(v: &View, mode: OffsetMode) -> u32 {
    match mode {
        OffsetMode::Utf8 => v.text().len() as u32,
        OffsetMode::Utf16 => v.offsets().utf16_len().0,
        OffsetMode::CodePoint => v.offsets().code_point_len().0,
    }
}

fn span_quality_rows(doc: &Document, sq: &SpanQuality, mode: OffsetMode) -> Vec<SearchSpanQualityRow> {
    let view = sq.spans.view();
    let text = doc.text(view);
    let (starts, ends) = sq.spans.columns();
    let mut rows = Vec::with_capacity(sq.len());
    match mode {
        OffsetMode::Utf8 => {
            for ((&span_start, &span_end), &metrics) in starts.iter().zip(ends).zip(&sq.metrics) {
                rows.push(SearchSpanQualityRow {
                    span_start,
                    span_end,
                    metrics: Some(wire_names::quality_metrics(metrics)),
                });
            }
        }
        OffsetMode::Utf16 => {
            let mut cursor = OffsetCursor::new(doc.offsets(view), text);
            for ((&s, &e), &metrics) in starts.iter().zip(ends).zip(&sq.metrics) {
                let (span_start, span_end) = (cursor.to_utf16(s).0, cursor.to_utf16(e).0);
                rows.push(SearchSpanQualityRow {
                    span_start,
                    span_end,
                    metrics: Some(wire_names::quality_metrics(metrics)),
                });
            }
        }
        OffsetMode::CodePoint => {
            let mut cursor = OffsetCursor::new(doc.offsets(view), text);
            for ((&s, &e), &metrics) in starts.iter().zip(ends).zip(&sq.metrics) {
                let (span_start, span_end) = (cursor.to_code_point(s).0, cursor.to_code_point(e).0);
                rows.push(SearchSpanQualityRow {
                    span_start,
                    span_end,
                    metrics: Some(wire_names::quality_metrics(metrics)),
                });
            }
        }
    }
    rows
}

fn instance_of(m: &SearchQualityMeasurement) -> &str {
    m.provenance.as_ref().map_or("", |p| p.instance.as_str())
}
