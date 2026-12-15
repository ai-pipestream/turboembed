//! `validate_search_projection` on the per-view quality summaries (#2416,
//! #2426): the disclosure contract is checked on the message alone, so a
//! sink or a round trip refuses an answer that gives an original figure or
//! digest without the source text, relabels a measurement, or lets a zero
//! stand in for a figure that is withheld, failed or absent.

#![cfg(feature = "full")]

#[path = "search_quality/fixture.rs"]
mod fixture;

use fixture::*;
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::{
    LayerError, LayerErrorKind, QualityMetricsAnnotation, SearchDocumentProjection, SearchQualityMeasurement,
    SearchQualityViewRole, SearchSpanQualityRow, SearchViewQuality,
};
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::search_projection::{
    document_to_search_projection_bound, validate_search_projection, validate_search_projection_on_doc,
};

fn views_mut(p: &mut SearchDocumentProjection) -> &mut Vec<SearchViewQuality> {
    &mut p.quality.as_mut().unwrap().views
}

/// The measurement of `kind` on the view at index `view`.
fn at(p: &mut SearchDocumentProjection, view: usize, kind: i32) -> &mut SearchQualityMeasurement {
    views_mut(p)[view].measurements.iter_mut().find(|m| m.kind == kind).unwrap()
}

/// `base` is valid; with `tamper` applied it is refused with a message
/// holding `needle`.
fn refused(base: &SearchDocumentProjection, needle: &str, tamper: impl FnOnce(&mut SearchDocumentProjection)) {
    validate_search_projection(base).unwrap();
    let mut p = base.clone();
    tamper(&mut p);
    let err = validate_search_projection(&p).expect_err(needle);
    assert!(err.message.contains(needle), "wanted {needle:?} in {:?}", err.message);
}

fn some_metrics() -> QualityMetricsAnnotation {
    let doc = analyzed(EMAIL, Measure::Source);
    one(&projected(&doc, &Disclosure::FULL), 0, TEXT_QUALITY).metrics.unwrap()
}

/// What a rewritten-only answer may never carry of the original.
#[test]
fn an_original_figure_or_digest_without_the_source_text_is_refused() {
    let doc = analyzed(OTHER, Measure::Both);
    let full = projected(&doc, &Disclosure::FULL);
    let base = projected(&doc, &REWRITTEN);
    assert!(views(&base)[0].measurements.iter().all(|m| m.state == WITHHELD));

    // A figure riding along with a withheld measurement, zero or not.
    refused(&base, "WITHHELD and carries a figure", |p| at(p, 0, NOISE).worst_noise_score = Some(0.0));
    refused(&base, "WITHHELD and carries a figure", |p| at(p, 0, NOISE).union_noise_chars = Some(45));
    refused(&base, "WITHHELD and carries a figure", |p| at(p, 0, ARTIFACTS).artifact_count = Some(1));
    refused(&base, "WITHHELD and carries a figure", |p| at(p, 0, TEXT_QUALITY).metrics = Some(some_metrics()));
    refused(&base, "WITHHELD and carries spans", |p| {
        at(p, 0, SPAN_QUALITY).spans =
            vec![SearchSpanQualityRow { span_start: 0, span_end: 1, metrics: Some(some_metrics()) }];
    });
    refused(&base, "gives text_len 10 and carries no text_sha256", |p| views_mut(p)[0].text_len = 10);
    // Its error, its lineage, its annotator, its dependencies, its digests.
    refused(&base, "only a FAILED measurement carries an error", |p| {
        at(p, 0, NOISE).error = Some(LayerError { kind: LayerErrorKind::Annotator as i32, ..Default::default() });
    });
    refused(&base, "WITHHELD and carries lineage_views", |p| at(p, 0, NOISE).lineage_views = vec![0]);
    let split = one(&full, 0, TEXT_QUALITY).sentences_model_ref.clone();
    assert!(!split.is_empty());
    refused(&base, "WITHHELD and carries sentences_model_ref", |p| at(p, 0, TEXT_QUALITY).sentences_model_ref = split);
    for (what, original) in [("model_ref", one(&full, 0, NOISE)), ("reads", one(&full, 0, TEXT_QUALITY))] {
        let prov = original.provenance.clone().unwrap();
        let kind = original.kind;
        refused(&base, "WITHHELD and carries more than its layer and instance", |p| {
            let bare = at(p, 0, kind).provenance.as_mut().unwrap();
            match what {
                "model_ref" => bare.model_ref = prov.model_ref,
                _ => bare.reads = prov.reads,
            }
        });
    }
    refused(&base, "WITHHELD and carries more than its layer and instance", |p| {
        at(p, 0, NOISE).provenance.as_mut().unwrap().provenance_digest = vec![7; 32];
    });
    // The whole original measurement as the full answer gives it.
    for kind in KINDS {
        let original = one(&full, 0, kind).clone();
        refused(&base, "input digests are withheld", |p| *at(p, 0, kind) = original.clone());
        let mut no_digests = original;
        let prov = no_digests.provenance.as_mut().unwrap();
        prov.provenance_digest.clear();
        (prov.input_snapshot_digest, prov.content_digest) = (None, None);
        refused(&base, "was made from view 0, whose text is withheld", |p| *at(p, 0, kind) = no_digests);
    }
    // The source view's text digest.
    let digest = views(&full)[0].text_sha256.clone();
    refused(&base, "text_sha256 is not the listed view's", |p| views_mut(p)[0].text_sha256 = digest);

    // A rewrite measurement that owns up to a source dependency, or one
    // that carries a digest chained to the source text.
    refused(&base, "was made from view 0, whose text is withheld", |p| at(p, 1, NOISE).lineage_views = vec![0, 1]);
    let digest = one(&full, 1, NOISE).provenance.as_ref().unwrap().provenance_digest.clone();
    refused(&base, "input digests are withheld", |p| {
        at(p, 1, NOISE).provenance.as_mut().unwrap().provenance_digest = digest;
    });
    let digest = one(&full, 1, NOISE).provenance.as_ref().unwrap().input_snapshot_digest.clone();
    assert!(digest.is_some());
    refused(&base, "input digests are withheld", |p| {
        at(p, 1, NOISE).provenance.as_mut().unwrap().input_snapshot_digest = digest;
    });
}

/// A measurement stays under the view it was measured on.
#[test]
fn a_relabelled_or_substituted_measurement_is_refused() {
    let doc = analyzed(OTHER, Measure::Both);
    let base = projected(&doc, &Disclosure::FULL);
    let (original, rewritten) = (SearchQualityViewRole::Original as i32, SearchQualityViewRole::Rewritten as i32);

    refused(&base, "role 2 is not SEARCH_QUALITY_VIEW_ROLE_ORIGINAL for view 0", |p| views_mut(p)[0].role = rewritten);
    refused(&base, "role 1 is not SEARCH_QUALITY_VIEW_ROLE_REWRITTEN for view 1", |p| views_mut(p)[1].role = original);
    refused(&base, "role 0 is not", |p| views_mut(p)[1].role = 0);
    // The original's measurements handed out under the rewrite's label.
    refused(&base, "lineage_views does not name its own view 1", |p| {
        let source = views_mut(p)[0].measurements.clone();
        views_mut(p)[1].measurements = source;
    });
    // One layer instance under two views, its lineage edited to fit.
    refused(&base, "lists a layer instance a measurement before it lists", |p| {
        let mut copy = at(p, 0, NOISE).clone();
        copy.lineage_views = vec![1];
        views_mut(p)[1].measurements.insert(0, copy);
    });
    // The two summaries swapped whole, labels and all.
    refused(&base, "is not after the view before it", |p| views_mut(p).swap(0, 1));
    refused(&base, "view_name \"\" is not the listed view's \"redacted\"", |p| views_mut(p)[1].view_name.clear());
    refused(&base, "text_sha256 is not the listed view's", |p| {
        let digest = views_mut(p)[0].text_sha256.clone();
        views_mut(p)[1].text_sha256 = digest;
    });
    refused(&base, "names view 9, which provenance.views does not list", |p| views_mut(p)[1].view_id = 9);
    // Either side dropped: the answer says something of both.
    refused(&base, "does not list the source view", |p| drop(views_mut(p).remove(0)));
    refused(&base, "does not list the target view", |p| drop(views_mut(p).remove(1)));
    refused(&base, "says nothing of SEARCH_QUALITY_KIND_ARTIFACTS", |p| {
        views_mut(p)[1].measurements.retain(|m| m.kind != ARTIFACTS);
    });
    refused(&base, "says nothing of SEARCH_QUALITY_KIND_SPAN_QUALITY", |p| {
        views_mut(p)[1].measurements.retain(|m| m.kind != SPAN_QUALITY);
    });
    // A layer of another kind passed off as this one, and an unknown model.
    refused(&base, "SEARCH_QUALITY_KIND_NOISE and names layer \"turbo:artifacts\"", |p| {
        at(p, 0, NOISE).provenance.as_mut().unwrap().layer = "turbo:artifacts".into();
    });
    refused(&base, "references unknown model_ref \"m999\"", |p| {
        at(p, 0, NOISE).provenance.as_mut().unwrap().model_ref = "m999".into();
    });
    refused(&base, "lineage_views is not strictly ascending", |p| at(p, 1, NOISE).lineage_views = vec![1, 1]);
    refused(&base, "kind 0 is not a quality kind", |p| at(p, 1, NOISE).kind = 0);
    refused(&base, "state 9 is not a SearchAssessmentState", |p| at(p, 1, NOISE).state = 9);
}

/// Zero never stands in for a figure that is not given.
#[test]
fn a_state_carries_exactly_what_it_allows() {
    let doc = analyzed(OTHER, Measure::Source);
    let base = projected(&doc, &Disclosure::FULL);
    assert_eq!(one(&base, 1, NOISE).state, UNASSESSED);

    // Nothing is withheld from an answer that shows the source, and the
    // unlabelled summary never says withheld.
    refused(&base, "WITHHELD and the source text is shown", |p| {
        let m = at(p, 0, ARTIFACTS);
        (m.state, m.artifact_count, m.lineage_views) = (WITHHELD, None, Vec::new());
        let prov = m.provenance.as_mut().unwrap();
        *prov = turbo_kserve::proto::result::LayerProvenance {
            layer: prov.layer.clone(),
            instance: prov.instance.clone(),
            ..Default::default()
        };
    });
    refused(&base, "quality.noise_state is WITHHELD", |p| p.quality.as_mut().unwrap().noise_state = WITHHELD);
    // Not assessed: no figure, no name.
    refused(&base, "UNASSESSED and carries a figure", |p| at(p, 1, ARTIFACTS).artifact_count = Some(0));
    refused(&base, "UNASSESSED and carries a figure", |p| at(p, 1, NOISE).worst_noise_score = Some(0.0));
    refused(&base, "UNASSESSED and names a layer instance", |p| {
        let named = at(p, 0, NOISE).provenance.clone();
        at(p, 1, NOISE).provenance = named;
    });
    refused(&base, "is both UNASSESSED and measured", |p| {
        let mut named = at(p, 0, NOISE).clone();
        named.provenance.as_mut().unwrap().instance = "second".into();
        named.lineage_views = vec![1];
        views_mut(p)[1].measurements.insert(1, named);
    });
    // Assessed: every figure of its kind, and no other kind's.
    refused(&base, "does not carry exactly the figures", |p| at(p, 0, ARTIFACTS).artifact_count = None);
    refused(&base, "without both of its figures", |p| at(p, 0, NOISE).union_noise_chars = None);
    refused(&base, "does not carry exactly the figures", |p| at(p, 0, NOISE).artifact_count = Some(0));
    refused(&base, "does not carry exactly the figures", |p| at(p, 0, TEXT_QUALITY).metrics = None);
    refused(&base, "worst_noise_score 1.5 is outside", |p| at(p, 0, NOISE).worst_noise_score = Some(1.5));
    refused(&base, "union_noise_chars -1 must be >= 0", |p| at(p, 0, NOISE).union_noise_chars = Some(-1));
    refused(&base, "artifact_count must be >= 0", |p| at(p, 0, ARTIFACTS).artifact_count = Some(-1));
    refused(&base, "quality metric is missing", |p| {
        at(p, 0, TEXT_QUALITY).metrics.as_mut().unwrap().alpha_ratio = None;
    });
    refused(&base, "ASSESSED and names no layer instance", |p| at(p, 0, NOISE).provenance = None);
    refused(&base, "only a FAILED measurement carries an error", |p| {
        at(p, 0, NOISE).error = Some(LayerError { kind: LayerErrorKind::Annotator as i32, ..Default::default() });
    });
    // Failed: its error, and no figure.
    refused(&base, "FAILED and carries a figure", |p| at(p, 0, ARTIFACTS).state = FAILED);
    refused(&base, "FAILED and carries spans", |p| at(p, 0, SPAN_QUALITY).state = FAILED);
    refused(&base, "UNASSESSED and carries spans", |p| {
        at(p, 1, SPAN_QUALITY).spans =
            vec![SearchSpanQualityRow { span_start: 0, span_end: 1, metrics: Some(some_metrics()) }];
    });
    refused(&base, "does not carry exactly the figures", |p| {
        at(p, 0, NOISE).spans =
            vec![SearchSpanQualityRow { span_start: 0, span_end: 1, metrics: Some(some_metrics()) }];
    });
    refused(&base, "only a FAILED measurement carries an error", |p| {
        let m = at(p, 0, ARTIFACTS);
        (m.state, m.artifact_count) = (FAILED, None);
    });
}

/// Wire and document-backed validation of per-view `SPAN_QUALITY` rows:
/// bounds, ordering, overlap, non-empty spans, finite metrics, and
/// mid-codepoint / mid-surrogate boundaries.
#[test]
fn span_quality_wire_and_boundary_invariants_are_enforced() {
    let text = format!("Zo\u{eb} \u{1f680} Caf\u{e9} \u{6771}\u{4eac}: write to {OTHER}\n\nSecond paragraph.");
    let doc = analyzed_text(text, Measure::Both);
    let base = projected(&doc, &Disclosure::FULL);

    refused(&base, "ends before it starts", |p| {
        at(p, 0, SPAN_QUALITY).spans[0].span_start = 10;
        at(p, 0, SPAN_QUALITY).spans[0].span_end = 5;
    });
    refused(&base, "must not be empty", |p| {
        at(p, 0, SPAN_QUALITY).spans[0].span_start = 4;
        at(p, 0, SPAN_QUALITY).spans[0].span_end = 4;
    });
    refused(&base, "exceeds view text_len", |p| {
        let len = views(p)[0].text_len;
        at(p, 0, SPAN_QUALITY).spans[1].span_end = len + 1;
    });
    refused(&base, "overlaps previous span", |p| {
        let prev_end = at(p, 0, SPAN_QUALITY).spans[0].span_end;
        at(p, 0, SPAN_QUALITY).spans[1].span_start = prev_end - 1;
    });
    refused(&base, ".metrics is required", |p| {
        at(p, 0, SPAN_QUALITY).spans[0].metrics = None;
    });
    refused(&base, "must be finite and in [0, 1]", |p| {
        at(p, 0, SPAN_QUALITY).spans[0].metrics.as_mut().unwrap().alpha_ratio = Some(f32::NAN);
    });
    refused(&base, "not the listed view's utf8_bytes", |p| {
        views_mut(p)[0].text_len += 1;
    });
    refused(&base, "is not target_text_len", |p| {
        views_mut(p)[1].text_len -= 1;
    });

    // Mid-codepoint in UTF-8 ("ë" is bytes 2..4) and mid-surrogate in UTF-16
    // ("🚀" is UTF-16 units 4..6) are refused against the document.
    let mut mid_utf8 = base.clone();
    at(&mut mid_utf8, 0, SPAN_QUALITY).spans[0].span_start = 3;
    let err = validate_search_projection_on_doc(&mid_utf8, &doc).unwrap_err();
    assert!(err.message.contains("splits a code point"), "{}", err.message);

    let utf16 =
        document_to_search_projection_bound("d", &doc, REWRITE, OffsetMode::Utf16, None, &[], &Disclosure::FULL)
            .unwrap();
    validate_search_projection_on_doc(&utf16, &doc).unwrap();
    let mut mid_surrogate = utf16.clone();
    at(&mut mid_surrogate, 0, SPAN_QUALITY).spans[0].span_start = 5;
    let err = validate_search_projection_on_doc(&mid_surrogate, &doc).unwrap_err();
    assert!(err.message.contains("surrogate"), "{}", err.message);
}

/// A message made before #2416 lists no view and is still read.
#[test]
fn a_summary_without_views_is_still_valid() {
    let doc = analyzed(OTHER, Measure::Both);
    for disclosure in [Disclosure::FULL, REWRITTEN] {
        let mut p = projected(&doc, &disclosure);
        views_mut(&mut p).clear();
        validate_search_projection(&p).unwrap();
    }
}

/// The split a text or span quality measurement names is a `models` entry,
/// and no other kind names one.
#[test]
fn a_sentences_model_ref_is_known_and_only_on_text_or_span_quality() {
    let doc = analyzed(OTHER, Measure::Both);
    let base = projected(&doc, &Disclosure::FULL);
    let split = one(&base, 0, SPAN_QUALITY).sentences_model_ref.clone();
    assert!(!split.is_empty() && split == one(&base, 0, TEXT_QUALITY).sentences_model_ref);
    refused(&base, "references unknown sentences_model_ref \"m999\"", |p| {
        at(p, 0, TEXT_QUALITY).sentences_model_ref = "m999".into();
    });
    refused(&base, "NOISE and carries sentences_model_ref", |p| at(p, 0, NOISE).sentences_model_ref = split);
}
