//! Edges the acceptance file leaves open for a projection that is asked to
//! measure (#2427): an empty source, a view the document does not have,
//! placeholders and structure read only when they were made on that view,
//! a sentence split reused instead of made again, and offset conversion
//! of the rows the document already held.

#[path = "search_quality/fixture.rs"]
mod fixture;

use fixture::*;
use turbo_analysis::{
    Analyzer, Bound, CodePointOffset, Document, Key, Layer, OffsetTable, Provenance, Span, Spans, Utf16Offset, View,
    ViewId,
};
use turbo_analysis_layers::{Block, Sentences, Structure, Tokens};
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::SearchDocumentProjection;
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::search_projection::measure::{ORIGINAL, REWRITTEN as REWRITTEN_NAME};
use turbo_kserve::results::search_projection::{SearchProjectionAsk, document_to_search_projection_asked};
use turbo_normalize_layers::{PlaceholderKind, Placeholders};
use turbo_sentdetect::RuleSentenceDetector;

const KINDS: [i32; 3] = [NOISE, ARTIFACTS, TEXT_QUALITY];

fn figures(p: &SearchDocumentProjection, id: u32) -> ((Option<f64>, Option<i64>), Option<i64>, String) {
    let n = one(p, id, NOISE);
    (
        (n.worst_noise_score, n.union_noise_chars),
        one(p, id, ARTIFACTS).artifact_count,
        format!("{:?}", one(p, id, TEXT_QUALITY).metrics),
    )
}

fn states(p: &SearchDocumentProjection, id: u32) -> Vec<(i32, Option<&str>)> {
    KINDS.iter().map(|&kind| one(p, id, kind)).map(|m| (m.state, instance(m))).collect()
}

fn all(state: i32, name: Option<&'static str>) -> Vec<(i32, Option<&'static str>)> {
    vec![(state, name); 3]
}

fn reads_of(p: &turbo_kserve::proto::result::SearchDocumentProjection, view: u32, kind: i32) -> Vec<(String, String)> {
    one(p, view, kind)
        .provenance
        .as_ref()
        .unwrap()
        .reads
        .iter()
        .map(|r| (r.layer.clone(), r.instance.clone()))
        .collect()
}

fn cover(view: ViewId, len: u32) -> Placeholders {
    let mut spans = Spans::new(view);
    spans.push(Span::new(0, len));
    Placeholders { spans, kind: vec![PlaceholderKind::Email] }
}

fn paragraph(view: ViewId, len: u32) -> Structure {
    let mut spans = Spans::new(view);
    spans.push(Span::new(0, len));
    Structure { spans, kind: vec![Block::Paragraph], parent: vec![None], depth: vec![0] }
}

/// An empty source has no measurement until asked, and then each kind is
/// assessed, with a zero that is a measured zero.
#[test]
fn an_empty_document_is_measured_when_asked_and_unassessed_until_then() {
    let doc = Document::new("");
    let plain = projected_on(&doc, ViewId::SOURCE, &Disclosure::FULL);
    assert_eq!(states(&plain, 0), all(UNASSESSED, None));
    let p = asked_on(&doc, ViewId::SOURCE, &Disclosure::FULL);
    assert_eq!(views(&p).iter().map(|v| v.view_id).collect::<Vec<_>>(), [0]);
    assert_eq!(states(&p, 0), all(ASSESSED, Some(ORIGINAL)));
    assert_eq!(figures(&p, 0).0, (Some(0.0), Some(0)));
    assert_eq!(figures(&p, 0).1, Some(0));
    assert!(one(&p, 0, TEXT_QUALITY).metrics.is_some());
}

/// A view the document does not have is refused, naming the view, and
/// the caller's document is left as it was.
#[test]
fn a_document_without_the_asked_view_is_refused_and_left_unchanged() {
    let doc = Document::new("Hello.".to_owned());
    let before: Vec<String> = doc.layers().map(|k| k.to_string()).collect();
    let ask = SearchProjectionAsk {
        target_view: ViewId(4),
        offsets: OffsetMode::Utf8,
        binding: None,
        analyzer_config_digest: &[],
        disclosure: &Disclosure::FULL,
        measure_quality: true,
    };
    let err = document_to_search_projection_asked("d", &doc, &ask).unwrap_err();
    assert!(err.message.contains("no view 4"), "{}", err.message);
    assert_eq!(doc.layers().map(|k| k.to_string()).collect::<Vec<_>>(), before);
}

/// Placeholders made on a view are excluded from that view's noise, and
/// placeholders made on the other view are not. A noise instance the
/// pipeline already wrote is reused, exclusions and all, and not written again.
#[test]
fn a_views_own_placeholders_are_the_ones_its_noise_excludes() {
    let mut fresh = unmeasured(OTHER);
    let len = fresh.text(ViewId::SOURCE).len() as u32;
    let by = Provenance { reads: vec![Key::<View>::DEFAULT.id()], ..Provenance::by("test:placeholders") };
    fresh.add(&Key::named("own"), cover(ViewId::SOURCE, len), by).unwrap();
    let p = asked(&fresh, &Disclosure::FULL);
    assert_eq!(figures(&p, 0).0, (Some(0.0), Some(0)), "the source placeholder covers every noisy token");
    assert_eq!(one(&p, 0, NOISE).lineage_views, [0]);
    let reads = reads_of(&p, 0, NOISE);
    assert!(reads.iter().any(|r| r.0 == Placeholders::ID && r.1 == "own"), "{reads:?}");
    let rewrite = reads_of(&p, 1, NOISE);
    assert!(rewrite.iter().all(|r| r.1 != "own"), "{rewrite:?}");
    assert_eq!(figures(&p, 1).0, (Some(0.0), Some(0)));

    let mut held = analyzed(OTHER, Measure::Source);
    let len = held.text(ViewId::SOURCE).len() as u32;
    let by = Provenance { reads: vec![Key::<View>::DEFAULT.id()], ..Provenance::by("test:placeholders") };
    held.add(&Key::named("own"), cover(ViewId::SOURCE, len), by).unwrap();
    let p = asked(&held, &Disclosure::FULL);
    assert_eq!(states(&p, 0), all(ASSESSED, Some("")), "the held measurements are reused, not written again");
    assert_eq!(
        figures(&p, 0).0,
        (Some(0.5), Some(45)),
        "a held noise figure is not recomputed over the new exclusions"
    );
    assert_eq!(views(&p).iter().filter(|v| v.view_id == 0).count(), 1);
}

/// Structure made on a view is the structure its text quality reads.
/// Structure made on the other view is not.
#[test]
fn a_views_own_structure_is_what_its_text_quality_reads() {
    let mut doc = unmeasured(OTHER);
    let len = doc.text(ViewId::SOURCE).len() as u32;
    let by = Provenance { reads: vec![Key::<View>::DEFAULT.id()], ..Provenance::by("test:structure") };
    doc.add(&Key::named("blocks"), paragraph(ViewId::SOURCE, len), by).unwrap();
    let p = asked(&doc, &Disclosure::FULL);
    let source = reads_of(&p, 0, TEXT_QUALITY);
    assert!(source.iter().any(|r| r.0 == Structure::ID && r.1 == "blocks"), "{source:?}");
    assert_eq!(one(&p, 0, TEXT_QUALITY).lineage_views, [0]);
    let rewrite = reads_of(&p, 1, TEXT_QUALITY);
    assert!(rewrite.iter().all(|r| r.0 != Structure::ID && r.1 != "blocks"), "{rewrite:?}");
    assert_eq!(
        (one(&p, 1, TEXT_QUALITY).state, one(&p, 1, TEXT_QUALITY).lineage_views.as_slice()),
        (ASSESSED, &[1][..])
    );
}

/// Sentences the view already holds are the sentences the new tokens are
/// cut from. They are not split again.
#[test]
fn a_views_own_sentences_are_reused_when_it_has_no_tokens() {
    let steps = Analyzer::builder().step(Bound::new(RuleSentenceDetector::new("en")).write(0, "kept"));
    let mut docs = vec![unmeasured(OTHER)];
    for r in steps.build().unwrap().run(&mut docs) {
        r.unwrap();
    }
    let doc = docs.pop().unwrap();
    let p = asked(&doc, &Disclosure::FULL);
    let reads = reads_of(&p, 0, TEXT_QUALITY);
    assert!(reads.iter().any(|r| r.0 == Sentences::ID && r.1 == "kept"), "{reads:?}");
    assert!(reads.iter().any(|r| r.0 == Tokens::ID && r.1 == ORIGINAL), "{reads:?}");
    assert!(reads.iter().all(|r| !(r.0 == Sentences::ID && r.1 == ORIGINAL)), "{reads:?}");
    let rewrite = reads_of(&p, 1, TEXT_QUALITY);
    assert!(rewrite.iter().any(|r| r.0 == Sentences::ID && r.1 == REWRITTEN_NAME), "{rewrite:?}");
}

/// The sentences the document already holds keep their wire spans when
/// the projection also measures, in UTF-16 and in code points, and those
/// spans convert back to the UTF-8 spans. Token and chunk rows compare
/// equal with and without measuring, so measuring writes none of its
/// own over the document's rows.
#[test]
fn measuring_leaves_offset_conversion_of_the_documents_rows_intact() {
    let steps = Analyzer::builder().step(Bound::new(RuleSentenceDetector::new("en")));
    let mut docs = vec![unmeasured(OTHER)];
    for r in steps.build().unwrap().run(&mut docs) {
        r.unwrap();
    }
    let doc = docs.pop().unwrap();
    let project = |offsets: OffsetMode, measure_quality: bool| {
        let ask = SearchProjectionAsk {
            target_view: REWRITE,
            offsets,
            binding: None,
            analyzer_config_digest: &[],
            disclosure: &Disclosure::FULL,
            measure_quality,
        };
        document_to_search_projection_asked("d", &doc, &ask).unwrap()
    };
    let utf8 = project(OffsetMode::Utf8, true);
    let text = doc.text(REWRITE);
    let table = OffsetTable::build(text);
    assert_ne!(table.utf16_len().0, table.len(), "the rewritten text is not all ASCII");
    for (mode, wire) in [
        (OffsetMode::Utf16, project(OffsetMode::Utf16, true)),
        (OffsetMode::CodePoint, project(OffsetMode::CodePoint, true)),
    ] {
        let plain = project(mode, false);
        assert_eq!(&wire.sentences, &plain.sentences, "{mode:?}");
        assert_eq!(&wire.tokens, &plain.tokens, "{mode:?}");
        assert_eq!(&wire.chunks, &plain.chunks, "{mode:?}");
        assert_eq!(wire.target_text_len, plain.target_text_len, "{mode:?}");
        assert!(!wire.sentences.is_empty(), "{mode:?}");
        for (row, bytes) in wire.sentences.iter().zip(&utf8.sentences) {
            let (start, end) = match mode {
                OffsetMode::Utf16 => (
                    table.from_utf16(text, Utf16Offset(row.span_start)).unwrap(),
                    table.from_utf16(text, Utf16Offset(row.span_end)).unwrap(),
                ),
                OffsetMode::CodePoint => (
                    table.from_code_point(text, CodePointOffset(row.span_start)).unwrap(),
                    table.from_code_point(text, CodePointOffset(row.span_end)).unwrap(),
                ),
                OffsetMode::Utf8 => unreachable!(),
            };
            assert_eq!((start, end), (bytes.span_start, bytes.span_end), "{mode:?}");
        }
    }
}
