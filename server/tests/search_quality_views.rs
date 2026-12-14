//! Per-view quality summaries on `ProjectSearchDocument` (#2416, #2426):
//! each noise, artifact and text quality measurement is labelled with the
//! view it was measured on, original or rewritten, whichever view the
//! answer is on. The original's figures and digests leave only with the
//! source text; a rewritten-only answer names them as withheld and gives
//! nothing else of them. Not measured, withheld, failed and measured
//! clean are four different answers, and a zero is always a measured zero.

#![cfg(feature = "full")]

#[path = "search_quality/fixture.rs"]
mod fixture;

use fixture::*;
use prost::Message;
use turbo_analysis::{
    Analyzer, CodePointOffset, Document, Error, Key, Layer, OffsetTable, ProjectView, Provenance, Utf16Offset, ViewId,
};
use turbo_analysis_layers::{Sentences, SpanQuality, TextQuality, Tokens};
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::{SearchDocumentProjection, SearchQualityViewRole};
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::search_projection::{
    document_to_search_projection_bound, round_trip_search_projection, validate_search_projection,
};
use turbo_normalize_layers::{Artifacts, Noise};
use turbo_pii::rewrite::REDACTED;

const ORIGINAL: i32 = SearchQualityViewRole::Original as i32;
const REWRITTEN_ROLE: i32 = SearchQualityViewRole::Rewritten as i32;

fn holds(m: &SearchDocumentProjection, needle: &str) -> bool {
    m.encode_to_vec().windows(needle.len()).any(|w| w == needle.as_bytes())
}

#[test]
fn an_authorized_answer_gives_both_views_each_under_its_own_label() {
    let doc = analyzed(OTHER, Measure::Both);
    let p = projected(&doc, &Disclosure::FULL);
    let listed = &p.provenance.as_ref().unwrap().views;
    assert_eq!(views(&p).iter().map(|v| (v.role, v.view_id)).collect::<Vec<_>>(), [(ORIGINAL, 0), (REWRITTEN_ROLE, 1)]);
    for (id, name, instance_name) in [(0u32, "", ""), (1, REDACTED.name, RW)] {
        let v = view(&p, id);
        assert_eq!(v.view_name, name);
        let digest = doc.text_digest(ViewId(id as u16)).as_bytes().to_vec();
        assert_eq!(v.text_sha256, digest, "view {id} is linked to the text it measured");
        assert_eq!(v.text_sha256, listed.iter().find(|l| l.view_id == id).unwrap().text_sha256);
        assert_eq!(v.measurements.len(), 4, "{:?}", v.measurements);
        for (m, layer) in v.measurements.iter().zip([Noise::ID, Artifacts::ID, TextQuality::ID, SpanQuality::ID]) {
            assert_eq!((m.state, instance(m)), (ASSESSED, Some(instance_name)), "view {id}: {m:?}");
            assert_eq!(m.lineage_views, [id], "view {id} {layer}: measured on its own view alone");
            let prov = m.provenance.as_ref().unwrap();
            assert_eq!(prov.layer, layer);
            assert_eq!(prov.reads[0].instance, name, "{layer} read the view it is listed under");
            assert_eq!(prov.provenance_digest.len(), 32, "{layer}: the source is shown, so the digests are");
            let models = &p.provenance.as_ref().unwrap().models;
            let model = models.iter().find(|x| x.model_ref == prov.model_ref).expect("model_ref resolves");
            let made_by =
                doc.provenance(doc.layers().find(|k| k.layer.id == layer && k.name == instance_name).unwrap());
            let made_by = made_by.unwrap();
            assert_eq!(
                (model.annotator.as_str(), model.version.as_str(), model.config_hash),
                (made_by.annotator, made_by.version, made_by.config),
                "{layer}: the producing annotator, version and configuration are named"
            );
        }
    }
    // The fixture's two measurements differ on every kind but artifacts.
    let (original, rewritten) = (figures(&p, 0), figures(&p, 1));
    assert_eq!(original.0, (Some(0.5), Some(45)), "the upper-case address reads as noise in the source");
    assert_eq!(rewritten.0, (Some(0.0), Some(0)), "and is gone from the rewrite: a measured zero");
    assert_ne!(original.2, rewritten.2, "the text quality metrics differ");

    // The rewritten figures are those of a fresh measurement of the
    // rewritten text, from its own sentences and tokens.
    let fresh_doc = analyzed_text(doc.text(REWRITE).to_owned(), Measure::Source);
    let fresh = projected_on(&fresh_doc, ViewId::SOURCE, &Disclosure::FULL);
    assert_eq!(rewritten, figures(&fresh, 0));
}

#[test]
fn the_target_view_never_relabels_a_measurement() {
    let doc = analyzed(OTHER, Measure::Both);
    let on_source = projected_on(&doc, ViewId::SOURCE, &Disclosure::FULL);
    let on_rewrite = projected_on(&doc, REWRITE, &Disclosure::FULL);
    assert_eq!(views(&on_source), views(&on_rewrite), "the labelled summaries do not follow the target view");

    // Only the source was measured: an answer on the rewrite view says the
    // rewrite was not measured. It does not hand the source's figures over
    // under the rewrite's label, and it does not drop the source's.
    let doc = analyzed(OTHER, Measure::Source);
    let p = projected(&doc, &Disclosure::FULL);
    assert_eq!((p.target_view, views(&p).len()), (1, 2));
    for kind in KINDS {
        let m = one(&p, 1, kind);
        assert_eq!((m.state, instance(m)), (UNASSESSED, None), "{m:?}");
        assert!(
            m.worst_noise_score.is_none() && m.artifact_count.is_none() && m.metrics.is_none() && m.spans.is_empty(),
            "{m:?}"
        );
        assert_eq!(one(&p, 0, kind).state, ASSESSED);
    }
    assert_eq!(figures(&p, 0).0, (Some(0.5), Some(45)));
    // The unlabelled summary of #2345 still reads the default instances:
    // here the source's, on an answer whose target is the rewrite view.
    let q = p.quality.as_ref().unwrap();
    assert_eq!((q.noise_state, q.worst_noise_score, q.union_noise_chars), (ASSESSED, 0.5, 45));
}

#[test]
fn a_rewritten_only_answer_withholds_the_original_and_keeps_the_rewrite() {
    let doc = analyzed(OTHER, Measure::Both);
    let full = projected(&doc, &Disclosure::FULL);
    for (path, p) in [("function", projected(&doc, &REWRITTEN)), ("handler", handled(&doc))] {
        validate_search_projection(&p).unwrap();
        assert!(!holds(&p, OTHER), "{path}");
        let original = view(&p, 0);
        assert_eq!(original.role, ORIGINAL, "{path}");
        assert!(original.text_sha256.is_empty() && original.text_len == 0, "{path}: the source's digest left");
        assert_eq!(original.measurements.len(), 4, "{path}");
        for (m, layer) in original.measurements.iter().zip([Noise::ID, Artifacts::ID, TextQuality::ID, SpanQuality::ID])
        {
            assert_eq!(m.state, WITHHELD, "{path}: {m:?}");
            // Named, and nothing else of it: no figure, error, lineage,
            // annotator, dependency or digest.
            let mut bare = m.clone();
            bare.provenance = None;
            assert_eq!(bare.encode_to_vec(), [0x08, m.kind as u8, 0x10, WITHHELD as u8], "{path}: {m:?}");
            let prov = m.provenance.as_ref().unwrap();
            assert_eq!(prov.encode_to_vec(), [&[0x0a, layer.len() as u8], layer.as_bytes()].concat(), "{path}");
        }
        // The rewrite's own measurements leave whole, without the digests
        // that chain the source text digest.
        assert_eq!(figures(&p, 1), figures(&full, 1), "{path}");
        assert_eq!(view(&p, 1).text_sha256, view(&full, 1).text_sha256, "{path}: the rewrite's text leaves");
        for m in &view(&p, 1).measurements {
            assert_eq!((m.state, m.lineage_views.as_slice()), (ASSESSED, &[1u32][..]), "{path}: {m:?}");
            let prov = m.provenance.as_ref().unwrap();
            assert!(prov.provenance_digest.is_empty() && prov.input_snapshot_digest.is_none(), "{path}: {prov:?}");
            assert!(prov.content_digest.is_none(), "{path}: {prov:?}");
            assert!(!prov.model_ref.is_empty() && !prov.reads.is_empty(), "{path}: {prov:?}");
        }
    }
}

/// Two source values the rewrite makes alike answer with the same bytes,
/// though every original figure of them differs.
#[test]
fn two_values_answer_alike_when_only_the_rewrite_may_leave() {
    let (a, b) = (analyzed(EMAIL, Measure::Both), analyzed(OTHER, Measure::Both));
    assert_eq!(a.text(REWRITE), b.text(REWRITE), "the fixture redacts both alike");
    let (fa, fb) = (projected(&a, &Disclosure::FULL), projected(&b, &Disclosure::FULL));
    assert_ne!(figures(&fa, 0).0, figures(&fb, 0).0, "the fixture's original noise differs");
    assert_ne!(figures(&fa, 0).2, figures(&fb, 0).2, "the fixture's original metrics differ");
    assert_ne!(view(&fa, 0).text_sha256, view(&fb, 0).text_sha256);
    let (ra, rb) = (projected(&a, &REWRITTEN), projected(&b, &REWRITTEN));
    assert_eq!(ra.quality, rb.quality);
    assert_eq!(ra.encode_to_vec(), rb.encode_to_vec());
    assert_eq!(handled(&a).encode_to_vec(), handled(&b).encode_to_vec());
}

/// A copy of the source's text quality projected onto the rewrite view
/// sits on the rewrite view and holds the source's figures. So does a
/// measurement of the rewrite view made with the source's tokens.
fn with_source_derived_layers_on_the_rewrite_view(doc: Document) -> Document {
    let project = Analyzer::builder()
        .given(Key::<TextQuality>::DEFAULT)
        .given(REDACTED)
        .step(ProjectView::<TextQuality>::to_view(Key::DEFAULT, Key::named("copied"), REDACTED).unwrap())
        .build()
        .unwrap();
    let mut docs = vec![doc];
    for r in project.run(&mut docs) {
        r.unwrap();
    }
    let mut doc = docs.pop().unwrap();
    let metrics = doc.get::<TextQuality>().unwrap().metrics;
    let joined = TextQuality::new(REWRITE, doc.text(REWRITE).len() as u32, metrics);
    let reads = vec![REDACTED.id(), Key::<Tokens>::DEFAULT.id(), Key::<Sentences>::DEFAULT.id()];
    doc.add(&Key::named("joined"), joined, Provenance { reads, ..Provenance::by("test:joined") }).unwrap();
    doc
}

#[test]
fn a_source_measurement_on_rewritten_spans_is_withheld_and_never_passes_for_fresh() {
    let doc = with_source_derived_layers_on_the_rewrite_view(analyzed(OTHER, Measure::Both));
    let source_metrics = format!("{:?}", one(&projected(&doc, &Disclosure::FULL), 0, TEXT_QUALITY).metrics);
    let pick = |p: &SearchDocumentProjection, name: &str| {
        view(p, 1).measurements.iter().find(|m| instance(m) == Some(name)).cloned().unwrap()
    };
    // With the source shown they are listed on the view they sit on, and
    // their lineage says they are not measurements of that view's text.
    let full = projected(&doc, &Disclosure::FULL);
    for name in ["copied", "joined"] {
        let m = pick(&full, name);
        assert_eq!((m.state, m.lineage_views.as_slice()), (ASSESSED, &[0u32, 1][..]), "{name}: {m:?}");
        assert_eq!(format!("{:?}", m.metrics), source_metrics, "{name} holds the source's figures");
    }
    assert_eq!(pick(&full, RW).lineage_views, [1], "the fresh measurement names its own view alone");
    // With only the rewrite released, neither leaves; the fresh one does.
    for (path, p) in [("function", projected(&doc, &REWRITTEN)), ("handler", handled(&doc))] {
        for name in ["copied", "joined"] {
            let m = pick(&p, name);
            assert_eq!(m.state, WITHHELD, "{path} {name}: {m:?}");
            assert!(m.metrics.is_none() && m.lineage_views.is_empty(), "{path} {name}: {m:?}");
        }
        assert_eq!(pick(&p, RW).state, ASSESSED, "{path}");
    }
    let other = with_source_derived_layers_on_the_rewrite_view(analyzed(EMAIL, Measure::Both));
    assert_eq!(projected(&doc, &REWRITTEN).encode_to_vec(), projected(&other, &REWRITTEN).encode_to_vec());
}

/// One document with all four states: the source measured (noise clean,
/// since the value is lower case), the rewrite's artifacts step failed,
/// the rewrite's text quality never run, and the rewrite's noise measured.
fn four_states() -> Document {
    let mut doc = analyzed(EMAIL, Measure::Source);
    let error = Error::Annotator { annotator: "turbo:artifacts", detail: format!("could not read {EMAIL}") };
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("turbo:artifacts") };
    doc.fail(Key::<Artifacts>::named(RW).id(), error, by).unwrap();
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("turbo:noise") };
    doc.add(&Key::named(RW), Noise::new(REWRITE), by).unwrap();
    doc
}

#[test]
fn withheld_unassessed_failed_and_measured_clean_stay_apart() {
    let doc = four_states();
    let full = projected(&doc, &Disclosure::FULL);
    // Measured clean: assessed, with zeros that are figures.
    let clean = one(&full, 0, NOISE);
    assert_eq!((clean.state, clean.worst_noise_score, clean.union_noise_chars), (ASSESSED, Some(0.0), Some(0)));
    // Failed: the sanitized error, no figure, listed under the view its
    // step read though it holds no span.
    let failed = one(&full, 1, ARTIFACTS);
    assert_eq!((failed.state, instance(failed), failed.artifact_count), (FAILED, Some(RW), None), "{failed:?}");
    assert_eq!(failed.error.as_ref().unwrap().annotator, "turbo:artifacts");
    assert_eq!(failed.lineage_views, [1]);
    assert!(!holds(&full, "could not read"), "an error detail left");
    // Not assessed: no instance, no figure, no name.
    let absent = one(&full, 1, TEXT_QUALITY);
    assert_eq!((absent.state, instance(absent)), (UNASSESSED, None));
    assert!(absent.metrics.is_none() && absent.error.is_none());

    for (path, p) in [("function", projected(&doc, &REWRITTEN)), ("handler", handled(&doc))] {
        // Withheld: the clean original is not told apart from a dirty or
        // failed one, and is not taken for one that was never measured.
        let withheld = one(&p, 0, NOISE);
        assert_eq!((withheld.state, withheld.worst_noise_score), (WITHHELD, None), "{path}: {withheld:?}");
        // The rewrite's failure is the rewrite's to give, less the digests
        // that chain the source text digest.
        let kept = one(&p, 1, ARTIFACTS);
        assert_eq!((kept.state, &kept.error, &kept.lineage_views), (FAILED, &failed.error, &failed.lineage_views));
        assert!(kept.provenance.as_ref().unwrap().provenance_digest.is_empty(), "{path}: {kept:?}");
        assert_eq!(one(&p, 1, TEXT_QUALITY).state, UNASSESSED, "{path}");
        let measured = one(&p, 1, NOISE);
        assert_eq!((measured.state, measured.union_noise_chars), (ASSESSED, Some(0)), "{path}");
        let states: Vec<i32> =
            [withheld, one(&p, 1, ARTIFACTS), one(&p, 1, TEXT_QUALITY), measured].iter().map(|m| m.state).collect();
        assert_eq!(states, [WITHHELD, FAILED, UNASSESSED, ASSESSED], "{path}");
    }

    // A failed original is withheld like any other: its error stays.
    let mut doc = analyzed(EMAIL, Measure::Both);
    let error = Error::Annotator { annotator: "turbo:noise", detail: String::new() };
    doc.fail(Key::<Noise>::named("late").id(), error, Provenance::by("turbo:noise")).unwrap();
    let late = |p: &SearchDocumentProjection| {
        view(p, 0).measurements.iter().find(|m| instance(m) == Some("late")).cloned().unwrap()
    };
    assert_eq!(late(&projected(&doc, &Disclosure::FULL)).state, FAILED);
    let m = late(&projected(&doc, &REWRITTEN));
    assert_eq!((m.state, m.error), (WITHHELD, None));
}

#[test]
fn named_instances_and_several_rewrite_views_are_each_listed_once_in_every_offset_mode() {
    let text =
        format!("Caf\u{e9} \u{1f600} \u{6771}\u{4eac}: write to {EMAIL} today. Then call the caf\u{c3}\u{a9} office.");
    let doc = analyzed_text(text, Measure::Three);
    let utf8 = projected(&doc, &Disclosure::FULL);
    assert_eq!(
        views(&utf8).iter().map(|v| (v.role, v.view_id, v.view_name.as_str())).collect::<Vec<_>>(),
        [(ORIGINAL, 0, ""), (REWRITTEN_ROLE, 1, "redacted"), (REWRITTEN_ROLE, 2, "masked")]
    );
    for (id, name) in [(0, ""), (1, RW), (2, MK)] {
        for kind in KINDS {
            let m = one(&utf8, id, kind);
            assert_eq!((m.state, instance(m), m.lineage_views.as_slice()), (ASSESSED, Some(name), &[id][..]));
        }
    }
    assert_ne!(figures(&utf8, 1), figures(&utf8, 2), "two rewrites of one source are two measurements");
    assert_ne!(span_rows(&utf8, 1), span_rows(&utf8, 2));
    // Changing the target view never changes any view's quality summary in the
    // same offset unit, and across offset units whole-view figures match while
    // span-quality offsets convert in each measured view's own OffsetTable.
    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let on_source =
            document_to_search_projection_bound("d", &doc, ViewId::SOURCE, mode, None, &[], &Disclosure::FULL).unwrap();
        for target in [ViewId::SOURCE, REWRITE, ViewId(2)] {
            let p = document_to_search_projection_bound("d", &doc, target, mode, None, &[], &Disclosure::FULL).unwrap();
            assert_eq!(views(&p), views(&on_source), "{mode:?} target {}", target.0);
            let norm = |s: &[turbo_kserve::proto::result::SearchViewQuality]| {
                s.iter().map(whole_view_summary).collect::<Vec<_>>()
            };
            assert_eq!(norm(views(&p)), norm(views(&utf8)), "{mode:?} on view {}", target.0);
            for v in views(&p) {
                let vtext = doc.text(ViewId(v.view_id as u16));
                let table = OffsetTable::build(vtext);
                for (row, urow) in span_rows(&p, v.view_id).iter().zip(span_rows(&utf8, v.view_id)) {
                    let (s, e) = match mode {
                        OffsetMode::Utf8 => (row.span_start, row.span_end),
                        OffsetMode::Utf16 => (
                            table.from_utf16(vtext, Utf16Offset(row.span_start)).unwrap(),
                            table.from_utf16(vtext, Utf16Offset(row.span_end)).unwrap(),
                        ),
                        OffsetMode::CodePoint => (
                            table.from_code_point(vtext, CodePointOffset(row.span_start)).unwrap(),
                            table.from_code_point(vtext, CodePointOffset(row.span_end)).unwrap(),
                        ),
                    };
                    assert_eq!((s, e), (urow.span_start, urow.span_end));
                }
            }
            let wire = SearchDocumentProjection::decode(p.encode_to_vec().as_slice()).unwrap();
            assert_eq!(round_trip_search_projection(&wire).unwrap(), p, "{mode:?}");
        }
    }
    // Under the rewrite-only disclosure both rewrite views keep theirs.
    let p = projected(&doc, &REWRITTEN);
    assert_eq!(figures(&p, 1), figures(&utf8, 1));
    assert_eq!(figures(&p, 2), figures(&utf8, 2));
    assert!(view(&p, 0).measurements.iter().all(|m| m.state == WITHHELD));
}
