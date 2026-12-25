//! Wire [`TypedLayer`] projection into the shared [`SyntaxTable`] and span-fragment
//! helpers for `TypedDocumentResult` vocabulary evidence ingestion.

use std::borrow::Cow;

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, PiiKind};
use turbo_entity_linker::vocabulary_capture::{DocumentPiiGuard, RawSyntaxColumns, SyntaxTable, trim_whitespace_span};

use crate::offsets::Offsetter;
use crate::proto::result::pii_disposition::Disposition as WireDisposition;
use crate::proto::result::pii_kind_ref::Kind as WirePiiKind;
use crate::proto::result::typed_annotation::Value as AnnValue;
use crate::proto::result::{SpanFragment, TypedLayer};

/// Whether the default `layer` has its rows, and the indices in them, over the
/// default instance of the layer `of`. A step that read another instance
/// (`turbo:tokens@gold`) writes its layer under the default name as well.
pub(super) fn made_on_default(layer: &TypedLayer, of: &str) -> bool {
    layer.instance.is_empty()
        && layer.anchor_layer.as_deref().is_none_or(|anchor| anchor == of)
        && layer.indexes_layer.iter().filter(|index| index.layer == of).all(|index| index.instance.is_empty())
}

/// Builds a shared [`SyntaxTable`] from wire token or word layers, preserving
/// positional index mapping across any `SpanOutcome::Deleted` empty spans.
pub(super) fn wire_syntax_table<'a>(layers: &'a [TypedLayer], text: &'a str, offsetter: &Offsetter) -> SyntaxTable<'a> {
    let use_words = layers.iter().any(|l| l.id == "turbo:pos<turbo:words>" && made_on_default(l, "turbo:words"))
        && layers.iter().any(|l| l.id == "turbo:words" && l.instance.is_empty());
    let anchor_id = if use_words { "turbo:words" } else { "turbo:tokens" };
    let pos_id = if use_words { "turbo:pos<turbo:words>" } else { "turbo:pos" };
    let lemma_id = if use_words { "turbo:lemmas<turbo:words>" } else { "turbo:lemmas" };
    let dep_id = if use_words { "turbo:dependencies<turbo:words>" } else { "turbo:dependencies" };

    let (spans, forms, orig_to_compact) = extract_anchor_spans(layers, anchor_id, text, offsetter);
    let n = spans.len();
    let mut pos = vec![""; n];
    let mut lemmas: Vec<Cow<'a, str>> = vec![Cow::Borrowed(""); n];
    let mut heads = vec![None; n];
    let mut rels = vec![""; n];
    let (mut has_pos, mut has_lemmas, mut has_deps) = (false, false, false);
    let explicit_lemmas_present = layers.iter().any(|l| l.id == lemma_id && made_on_default(l, anchor_id));
    let map_idx = |orig: u32| -> Option<usize> { orig_to_compact.get(orig as usize).copied().flatten() };

    for layer in layers.iter().filter(|l| made_on_default(l, anchor_id)) {
        match layer.id.as_str() {
            id if id == pos_id => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::PosTag(pt)) = &ann.value
                        && let Some(c_idx) = map_idx(pt.target_index)
                    {
                        pos[c_idx] = pt.tag.as_str();
                        has_pos = true;
                    }
                }
            }
            id if id == lemma_id => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Lemma(lm)) = &ann.value
                        && let Some(c_idx) = map_idx(lm.target_index)
                    {
                        lemmas[c_idx] = Cow::Borrowed(lm.lemma.as_str());
                        has_lemmas = true;
                    }
                }
            }
            "turbo:terms" if !use_words && !explicit_lemmas_present => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Term(tm)) = &ann.value
                        && let Some(l) = &tm.lemma
                        && let Some(c_idx) = map_idx(tm.token_index)
                    {
                        lemmas[c_idx] = Cow::Borrowed(l.as_str());
                        has_lemmas = true;
                    }
                }
            }
            id if id == dep_id => {
                for ann in &layer.annotations {
                    if let Some(AnnValue::Dependency(dp)) = &ann.value
                        && let Some(c_idx) = map_idx(dp.target_index)
                    {
                        heads[c_idx] = dp.head_index.and_then(map_idx);
                        rels[c_idx] = dp.relation.as_str();
                        has_deps = true;
                    }
                }
            }
            _ => {}
        }
    }

    SyntaxTable::from_raw_columns(RawSyntaxColumns {
        spans,
        forms,
        pos,
        lemmas,
        heads,
        rels,
        has_pos,
        has_lemmas,
        has_deps,
        synthesize_word_lemmas: use_words,
    })
}

fn extract_anchor_spans<'a>(
    layers: &[TypedLayer],
    anchor_id: &str,
    text: &'a str,
    offsetter: &Offsetter,
) -> (Vec<Span>, Vec<&'a str>, Vec<Option<usize>>) {
    let mut spans = Vec::new();
    let mut forms = Vec::new();
    let mut orig_to_compact = Vec::new();
    if let Some(tl) = layers.iter().find(|l| l.id == anchor_id && l.instance.is_empty()) {
        orig_to_compact.reserve(tl.annotations.len());
        for ann in &tl.annotations {
            if let Some(sp) = envelope_span(&ann.spans, text, offsetter) {
                let c_idx = spans.len();
                spans.push(sp);
                forms.push(text.get(sp.range()).unwrap_or(""));
                orig_to_compact.push(Some(c_idx));
            } else {
                orig_to_compact.push(None);
            }
        }
    }
    (spans, forms, orig_to_compact)
}

pub(super) fn non_empty_fragments(frags: &[SpanFragment], text: &str, offsetter: &Offsetter) -> Option<Vec<Span>> {
    let mut out: Vec<Span> = Vec::new();
    for f in frags {
        let sp = offsetter.from_wire(text, "span", f.start, f.end).ok()?;
        if sp.is_empty() {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.end >= sp.start
        {
            last.end = last.end.max(sp.end);
        } else {
            out.push(sp);
        }
    }
    (!out.is_empty()).then_some(out)
}

pub(super) fn envelope_span(frags: &[SpanFragment], text: &str, offsetter: &Offsetter) -> Option<Span> {
    let non_empty = non_empty_fragments(frags, text, offsetter)?;
    let first = non_empty.first()?;
    let last = non_empty.last()?;
    Some(Span::new(first.start, last.end))
}

pub(super) fn trim_wire_span<'a>(syntax: &SyntaxTable<'_>, text: &'a str, sp: Span) -> (Span, &'a str) {
    if let Some(trimmed) = syntax.trim_span_determiners(text, sp) {
        return trimmed;
    }
    (sp, text.get(sp.range()).map_or("", str::trim))
}

pub(super) fn wire_span_and_surface<'a>(
    frags: &[SpanFragment],
    text: &'a str,
    offsetter: &Offsetter,
    syntax: &SyntaxTable<'_>,
) -> Option<(Span, Cow<'a, str>)> {
    let non_empty = non_empty_fragments(frags, text, offsetter)?;
    if let [single] = non_empty.as_slice() {
        let (sp, surf) = trim_wire_span(syntax, text, *single);
        return (!surf.is_empty()).then_some((sp, Cow::Borrowed(surf)));
    }
    let env = Span::new(non_empty.first()?.start, non_empty.last()?.end);
    let mut joined = String::new();
    for f in non_empty {
        if let Some((_, part)) = trim_whitespace_span(text, f) {
            if !joined.is_empty() {
                joined.push(' ');
            }
            joined.push_str(part);
        }
    }
    (!joined.is_empty()).then_some((env, Cow::Owned(joined)))
}

pub(super) fn build_wire_pii_guard(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> DocumentPiiGuard {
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

pub(super) fn extract_wire_language(layers: &[TypedLayer]) -> Option<String> {
    let layer = layers.iter().find(|l| l.id == "turbo:language")?;
    layer.annotations.iter().find_map(|a| match &a.value {
        Some(AnnValue::Language(l)) => Some(l.code.clone()),
        _ => None,
    })
}

pub(super) fn extract_wire_categories(layers: &[TypedLayer]) -> Vec<(String, f64)> {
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

pub(super) fn extract_wire_epoch_day(layers: &[TypedLayer]) -> Option<i64> {
    let layer = layers.iter().find(|l| l.id == "turbo:document-date")?;
    layer.annotations.iter().find_map(|ann| match &ann.value {
        Some(AnnValue::DocumentDate(dd)) => Date::new(dd.year, dd.month as u8, dd.day as u8).map(Date::epoch_day),
        _ => None,
    })
}

pub(super) fn extract_wire_sentences(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> Vec<Span> {
    let Some(layer) = layers.iter().find(|l| l.id == "turbo:sentences") else { return Vec::new() };
    layer.annotations.iter().filter_map(|a| envelope_span(&a.spans, text, offsetter)).collect()
}

pub(super) fn extract_wire_glossary(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> Option<Vec<Span>> {
    let layer = layers.iter().find(|l| l.id == "turbo:glossary-terms")?;
    Some(layer.annotations.iter().filter_map(|a| envelope_span(&a.spans, text, offsetter)).collect())
}
