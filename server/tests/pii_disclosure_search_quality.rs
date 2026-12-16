//! The acceptance cases of #2416 for a search projection that is asked to
//! measure (`ProjectSearchDocumentRequest.measure_quality`, #2427): a
//! document no pipeline step measured answers with the quality of its
//! original and of its rewritten text, each measured from its own view,
//! under its own label, and through the same PII disclosure as any other
//! layer. The direct call and the request handler are held to each case
//! here; the served RPC and the sink are held to the same answers in
//! `pii_disclosure_search_quality_served.rs`.

#![cfg(feature = "full")]

#[path = "search_quality/fixture.rs"]
mod fixture;

use fixture::*;
use prost::Message;
use turbo_analysis::{
    Analyzer, Bound, Document, Error, Key, Layer, OffsetTable, ProjectView, Provenance, Span, Spans, Utf16Offset,
    ViewId,
};
use turbo_analysis_layers::{Sentences, SpanQuality, TextQuality, Tokens};
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::{SearchDocumentProjection, SearchQualityViewRole};
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::search_projection::measure::{ORIGINAL, REWRITTEN as REWRITTEN_NAME};
use turbo_kserve::results::search_projection::{
    SearchProjectionAsk, document_to_search_projection_asked, project_search_document_under,
    round_trip_search_projection,
};
use turbo_normalize_layers::{Artifacts, Noise, Placeholders};
use turbo_pii::rewrite::REDACTED;
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

const ORIGINAL_ROLE: i32 = SearchQualityViewRole::Original as i32;
const REWRITTEN_ROLE: i32 = SearchQualityViewRole::Rewritten as i32;

fn holds(m: &SearchDocumentProjection, needle: &str) -> bool {
    m.encode_to_vec().windows(needle.len()).any(|w| w == needle.as_bytes())
}

// Acceptance 1: one document, two independent measurements whose values
// differ, both returned to an authorized caller under their own labels
// and linked to the views they measured.
#[test]
fn an_authorized_answer_measures_the_original_and_the_rewrite_apart() {
    let doc = unmeasured(OTHER);
    let before: Vec<String> = doc.layers().map(|k| k.to_string()).collect();
    // Not asked: nothing is measured, as before #2427.
    let plain = projected(&doc, &Disclosure::FULL);
    assert_eq!((states(&plain, 0), states(&plain, 1)), (all(UNASSESSED, None), all(UNASSESSED, None)));

    let p = asked(&doc, &Disclosure::FULL);
    assert_eq!(
        views(&p).iter().map(|v| (v.role, v.view_id)).collect::<Vec<_>>(),
        [(ORIGINAL_ROLE, 0), (REWRITTEN_ROLE, 1)]
    );
    let models = &p.provenance.as_ref().unwrap().models;
    for (id, view_name, name) in [(0u32, "", ORIGINAL), (1, REDACTED.name, REWRITTEN_NAME)] {
        let v = view(&p, id);
        assert_eq!(v.view_name, view_name);
        assert_eq!(v.text_sha256, doc.text_digest(ViewId(id as u16)).as_bytes().to_vec(), "view {id}");
        assert_eq!(states(&p, id), all(ASSESSED, Some(name)), "view {id}");
        let made_by =
            ["turbo:noise", "turbo:artifacts", "turbo-normalize:text-quality", "turbo-normalize:text-quality"];
        for ((m, layer), annotator) in
            v.measurements.iter().zip([Noise::ID, Artifacts::ID, TextQuality::ID, SpanQuality::ID]).zip(made_by)
        {
            assert_eq!(m.lineage_views, [id], "view {id} {layer}: measured from its own view alone");
            let prov = m.provenance.as_ref().unwrap();
            assert_eq!((prov.layer.as_str(), prov.codec_schema > 0), (layer, true), "{prov:?}");
            assert_eq!(prov.reads[0].instance, view_name, "{layer} read the view it is listed under");
            assert_eq!(prov.provenance_digest.len(), 32, "{layer}: the source is shown, so the digests are");
            let model = models.iter().find(|x| x.model_ref == prov.model_ref).expect("model_ref resolves");
            assert_eq!(model.annotator, annotator, "view {id}: the producing annotator is named");
        }
        // The text quality of a view read that view's own sentences and
        // tokens, split for it here.
        let reads = &one(&p, id, TEXT_QUALITY).provenance.as_ref().unwrap().reads;
        let read: Vec<(&str, &str)> = reads.iter().map(|r| (r.layer.as_str(), r.instance.as_str())).collect();
        assert_eq!(read, [("turbo:view", view_name), (Tokens::ID, name), (Sentences::ID, name)], "view {id}");
    }
    let (original, rewritten) = (figures(&p, 0), figures(&p, 1));
    assert_eq!(original.0, (Some(0.5), Some(45)), "the upper-case address reads as noise in the source");
    assert_eq!(rewritten.0, (Some(0.0), Some(0)), "and is gone from the rewrite: a measured zero");
    assert_ne!(original.2, rewritten.2, "the text quality metrics differ");
    // Original and rewritten span quality differ where the texts differ,
    // and each row's coordinates belong to its own measured view.
    let (orig_spans, rw_spans) = (span_rows(&p, 0), span_rows(&p, 1));
    assert_eq!((orig_spans.len(), rw_spans.len()), (1, 1));
    assert_eq!((orig_spans[0].span_start, orig_spans[0].span_end), (0, doc.text(ViewId::SOURCE).len() as u32));
    assert_eq!((rw_spans[0].span_start, rw_spans[0].span_end), (0, doc.text(REWRITE).len() as u32));
    assert_ne!(orig_spans[0].span_end, rw_spans[0].span_end);
    assert_ne!(orig_spans[0].metrics, rw_spans[0].metrics);

    // The caller's document gained nothing, and the answer still names it:
    // the identities are those of the answer that measured nothing.
    assert_eq!(doc.layers().map(|k| k.to_string()).collect::<Vec<_>>(), before);
    let (asked_prov, plain_prov) = (p.provenance.as_ref().unwrap(), plain.provenance.as_ref().unwrap());
    assert_eq!((&asked_prov.input, &asked_prov.result), (&plain_prov.input, &plain_prov.result));
    assert_eq!(asked_prov.views, plain_prov.views);
    // Nothing else of the answer follows the measuring: the sentences and
    // tokens split for it are not the document's rows.
    assert_eq!((&p.sentences, &p.tokens, &p.chunks), (&plain.sentences, &plain.tokens, &plain.chunks));
    let (q, plain_q) = (p.quality.as_ref().unwrap(), plain.quality.as_ref().unwrap());
    assert_eq!((q.noise_state, q.artifacts_state, q.text_quality_state), (UNASSESSED, UNASSESSED, UNASSESSED));
    assert_eq!((q.worst_noise_score, q.metrics), (plain_q.worst_noise_score, plain_q.metrics));
}

// Acceptance 2: the target view relabels nothing, and no measurement
// overwrites another.
#[test]
fn the_target_view_moves_no_measurement_and_a_held_one_is_reused() {
    let doc = unmeasured(OTHER);
    let (on_source, on_rewrite) = (asked_on(&doc, ViewId::SOURCE, &Disclosure::FULL), asked(&doc, &Disclosure::FULL));
    // On the source only the source is measured: there is no rewrite in
    // the answer to label.
    assert_eq!(views(&on_source).iter().map(|v| v.view_id).collect::<Vec<_>>(), [0]);
    assert_eq!(view(&on_source, 0), view(&on_rewrite, 0), "the original's summary does not follow the target");
    assert_ne!(figures(&on_rewrite, 0), figures(&on_rewrite, 1));

    // The pipeline measured the source as default instances. Those are
    // reused and not measured again; the rewrite is measured beside them,
    // and the unlabelled summary of #2345 still reads the defaults.
    let doc = analyzed(OTHER, Measure::Source);
    let (plain, p) = (projected(&doc, &Disclosure::FULL), asked(&doc, &Disclosure::FULL));
    assert_eq!(view(&p, 0), view(&plain, 0), "the held original is the answer's original, untouched");
    assert_eq!(states(&p, 0), all(ASSESSED, Some("")));
    assert_eq!(states(&p, 1), all(ASSESSED, Some(REWRITTEN_NAME)));
    assert_eq!(figures(&p, 0).0, (Some(0.5), Some(45)));
    assert_eq!(figures(&p, 1).0, (Some(0.0), Some(0)));
    let (q, plain_q) = (p.quality.as_ref().unwrap(), plain.quality.as_ref().unwrap());
    assert_eq!((q.noise_state, q.worst_noise_score, q.union_noise_chars), (ASSESSED, 0.5, 45));
    assert_eq!((q.metrics, q.artifact_count), (plain_q.metrics, plain_q.artifact_count));

    // Both views were measured by the pipeline: asking changes no byte.
    let doc = analyzed(OTHER, Measure::Both);
    for disclosure in [Disclosure::FULL, REWRITTEN] {
        assert_eq!(asked(&doc, &disclosure), projected(&doc, &disclosure));
    }
}

// What a view already holds of its own is read, not made again, and as
// the pair it was made as; a layer of another view is never read for it.
#[test]
fn a_views_own_sentences_and_tokens_are_reused_as_the_pair_they_were_made_as() {
    // Two sentence splits of the source, and tokens that index the second.
    let steps = Analyzer::builder()
        .step(Bound::new(RuleSentenceDetector::new("en")).write(0, "first"))
        .step(Bound::new(RuleSentenceDetector::new("en")).write(0, "paired"))
        .step(Bound::new(UntypedWordTokenizer::default()).read(1, "paired").write(0, "paired"));
    let mut docs = vec![unmeasured(OTHER)];
    for r in steps.build().unwrap().run(&mut docs) {
        r.unwrap();
    }
    let mut doc = docs.pop().unwrap();
    assert!(doc.get_key(&Key::<Tokens>::named("paired")).unwrap().sentence.is_some(), "the tokens index sentences");
    // Placeholders of the source whose provenance names the rewrite view:
    // they are in another view's offsets, whatever they say they read.
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("test:misfiled") };
    doc.add(&Key::named("misfiled"), Placeholders::new(ViewId::SOURCE), by).unwrap();

    let p = asked(&doc, &Disclosure::FULL);
    let quality = one(&p, 0, TEXT_QUALITY);
    assert_eq!((quality.state, instance(quality)), (ASSESSED, Some(ORIGINAL)), "{quality:?}");
    let reads = &quality.provenance.as_ref().unwrap().reads;
    let read: Vec<(&str, &str)> = reads.iter().map(|r| (r.layer.as_str(), r.instance.as_str())).collect();
    assert_eq!(read, [("turbo:view", ""), (Tokens::ID, "paired"), (Sentences::ID, "paired")]);
    // Nothing was split for the source; the rewrite, which has neither,
    // was split for its own measurement.
    let made = |name: &str| p.provenance.as_ref().unwrap().models.iter().filter(|m| m.annotator == name).count();
    let reads = &one(&p, 1, TEXT_QUALITY).provenance.as_ref().unwrap().reads;
    assert!(reads.iter().all(|r| r.layer == "turbo:view" || r.instance == REWRITTEN_NAME), "{reads:?}");
    assert_eq!(made("turbo-sentdetect:rules"), 1, "one sentence detector configuration in the answer");
    // The same figures as a pipeline that measured the source itself.
    let pipeline = projected_on(&analyzed(OTHER, Measure::Source), ViewId::SOURCE, &Disclosure::FULL);
    assert_eq!(figures(&p, 0), figures(&pipeline, 0));
    // The misfiled placeholders did not reach the rewrite's noise step,
    // which refuses placeholders of another view.
    let noise = one(&p, 1, NOISE);
    assert_eq!((noise.state, noise.union_noise_chars), (ASSESSED, Some(0)), "{noise:?}");
    assert!(noise.provenance.as_ref().unwrap().reads.iter().all(|r| r.instance != "misfiled"));
}

/// `doc` with source-derived layers on the redacted view: a copy of the
/// source's text quality projected onto it, a text quality of it made
/// with the source's tokens, and tokens for it made from the source's.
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
    let mut spans = Spans::new(REWRITE);
    spans.push(Span::new(0, 5));
    let reads = vec![REDACTED.id(), Key::<Tokens>::DEFAULT.id()];
    let by = Provenance { reads, ..Provenance::by("test:carried") };
    doc.add(&Key::named("carried"), Tokens { spans, sentence: None }, by).unwrap();
    doc
}

// Acceptance 3: a rewritten-only answer withholds what came from the
// source, including source layers copied onto rewritten spans or joined
// in through a dependency, and measures the rewrite from its own text.
#[test]
fn a_rewritten_only_answer_measures_the_rewrite_and_withholds_what_the_source_made() {
    let doc = with_source_derived_layers_on_the_rewrite_view(analyzed(OTHER, Measure::Source));
    let pick = |p: &SearchDocumentProjection, name: &str| {
        view(p, 1).measurements.iter().find(|m| instance(m) == Some(name)).cloned().unwrap()
    };
    let full = asked(&doc, &Disclosure::FULL);
    let source_metrics = format!("{:?}", one(&full, 0, TEXT_QUALITY).metrics);
    for name in ["copied", "joined"] {
        let m = pick(&full, name);
        assert_eq!((m.state, m.lineage_views.as_slice()), (ASSESSED, &[0u32, 1][..]), "{name}: {m:?}");
        assert_eq!(format!("{:?}", m.metrics), source_metrics, "{name} holds the source's figures");
    }
    // A copy on the view is not a measurement of the view: the view is
    // measured beside it, from sentences and tokens split from its own
    // text and not from the tokens the source's were carried into.
    let fresh = pick(&full, REWRITTEN_NAME);
    assert_eq!((fresh.state, fresh.lineage_views.as_slice()), (ASSESSED, &[1u32][..]), "{fresh:?}");
    assert_ne!(format!("{:?}", fresh.metrics), source_metrics);
    let reads = &fresh.provenance.as_ref().unwrap().reads;
    assert!(reads.iter().all(|r| r.instance != "carried" && !(r.layer == Tokens::ID && r.instance.is_empty())));

    for (path, p) in [("function", asked(&doc, &REWRITTEN)), ("handler", handled_asking(&doc))] {
        assert!(!holds(&p, OTHER), "{path}");
        assert_eq!(states(&p, 0), all(WITHHELD, Some("")), "{path}: the original is named and held back");
        assert!(view(&p, 0).text_sha256.is_empty(), "{path}: the source's digest left");
        for name in ["copied", "joined"] {
            let m = pick(&p, name);
            assert_eq!(m.state, WITHHELD, "{path} {name}: {m:?}");
            assert!(m.metrics.is_none() && m.lineage_views.is_empty(), "{path} {name}: {m:?}");
        }
        for kind in KINDS {
            let m = view(&p, 1).measurements.iter().find(|m| m.kind == kind && instance(m) == Some(REWRITTEN_NAME));
            let m = m.unwrap_or_else(|| panic!("{path}: kind {kind} of the rewrite was not measured"));
            assert_eq!((m.state, m.lineage_views.as_slice()), (ASSESSED, &[1u32][..]), "{path}: {m:?}");
            // Whole, less the digests that chain the source text digest.
            let prov = m.provenance.as_ref().unwrap();
            assert!(prov.provenance_digest.is_empty() && prov.input_snapshot_digest.is_none(), "{path}: {prov:?}");
            assert!(prov.content_digest.is_none() && !prov.model_ref.is_empty(), "{path}: {prov:?}");
        }
        assert_eq!(format!("{:?}", pick(&p, REWRITTEN_NAME).metrics), format!("{:?}", fresh.metrics), "{path}");
    }

    // A source no step measured is not measured for an answer that may
    // not carry it: nothing of it is computed, named or withheld.
    let doc = unmeasured(OTHER);
    for (path, p) in [("function", asked(&doc, &REWRITTEN)), ("handler", handled_asking(&doc))] {
        assert_eq!(states(&p, 0), all(UNASSESSED, None), "{path}");
        assert_eq!(states(&p, 1), all(ASSESSED, Some(REWRITTEN_NAME)), "{path}");
        assert!(!holds(&p, ORIGINAL) && !holds(&p, OTHER), "{path}");
    }
}

// Acceptance 4: two originals that rewrite to the same text answer with
// the same bytes, whatever was measured of either.
#[test]
fn two_originals_that_rewrite_alike_answer_alike_when_asked() {
    type Make = fn(&str) -> Document;
    let makes: [(&str, Make); 3] = [
        ("no step measured", |v| unmeasured(v)),
        ("the source was measured", |v| analyzed(v, Measure::Source)),
        ("with source-derived layers", |v| {
            with_source_derived_layers_on_the_rewrite_view(analyzed(v, Measure::Source))
        }),
    ];
    for (what, make) in makes {
        let (a, b) = (make(EMAIL), make(OTHER));
        assert_eq!(a.text(REWRITE), b.text(REWRITE), "{what}: the fixture redacts both alike");
        let (fa, fb) = (asked(&a, &Disclosure::FULL), asked(&b, &Disclosure::FULL));
        assert_ne!(figures(&fa, 0).0, figures(&fb, 0).0, "{what}: the original noise differs");
        assert_ne!(figures(&fa, 0).2, figures(&fb, 0).2, "{what}: the original metrics differ");
        assert_ne!(view(&fa, 0).text_sha256, view(&fb, 0).text_sha256, "{what}");
        let (ra, rb) = (asked(&a, &REWRITTEN), asked(&b, &REWRITTEN));
        assert_eq!(ra.quality, rb.quality, "{what}");
        assert_eq!(ra.encode_to_vec(), rb.encode_to_vec(), "{what}");
        assert_eq!(handled_asking(&a).encode_to_vec(), handled_asking(&b).encode_to_vec(), "{what}");
        // The rewrite's own measurements still leave, one of each kind.
        let fresh = view(&ra, 1).measurements.iter().filter(|m| instance(m) == Some(REWRITTEN_NAME));
        assert_eq!(fresh.map(|m| (m.kind, m.state)).collect::<Vec<_>>(), KINDS.map(|k| (k, ASSESSED)), "{what}");
        // No digest of either original, in any spelling, is in the answer.
        for doc in [&a, &b] {
            let digest = doc.text_digest(ViewId::SOURCE);
            assert!(!ra.encode_to_vec().windows(32).any(|w| w == digest.as_bytes()), "{what}");
        }
    }
}

// Acceptance 5: the rewritten figures are those of a fresh measurement of
// the rewritten text with that text's own dependencies, not the source's.
#[test]
fn the_rewritten_figures_are_those_of_the_rewritten_text_measured_alone() {
    let unicode =
        format!("Caf\u{e9} \u{1f600} \u{6771}\u{4eac}: write to {OTHER} today. Then call the caf\u{c3}\u{a9} office.");
    for (value, text) in [(EMAIL, sentence(EMAIL)), (OTHER, sentence(OTHER)), ("in Unicode text", unicode)] {
        let doc = unmeasured_text(text, false);
        assert_ne!(doc.text(REWRITE), doc.text(ViewId::SOURCE), "{value}: the fixture rewrites the value");
        let p = asked(&doc, &Disclosure::FULL);
        let rewritten = figures(&p, 1);
        assert_ne!(rewritten, figures(&p, 0), "{value}: the rewrite does not hold the source's figures");
        // The rewritten text as a document of its own, measured by pipeline
        // steps over its own sentences and tokens.
        let alone = analyzed_text(doc.text(REWRITE).to_owned(), Measure::Source);
        assert_eq!(rewritten, figures(&projected_on(&alone, ViewId::SOURCE, &Disclosure::FULL), 0), "{value}");
        // And the same text measured by a projection that was asked to.
        let bare = Document::new(doc.text(REWRITE).to_owned());
        assert_eq!(rewritten, figures(&asked_on(&bare, ViewId::SOURCE, &Disclosure::FULL), 0), "{value}");
        // Only the rewrite may leave: the same figures.
        assert_eq!(rewritten, figures(&asked(&doc, &REWRITTEN), 1), "{value}");
    }
}

/// The redacted view's artifacts step failed in the pipeline; its noise
/// was measured clean by the pipeline; its text quality was never run.
/// The source was measured by the pipeline.
fn with_a_failed_and_a_clean_rewrite_step() -> Document {
    let mut doc = analyzed(EMAIL, Measure::Source);
    let error = Error::Annotator { annotator: "turbo:artifacts", detail: format!("could not read {EMAIL}") };
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("turbo:artifacts") };
    doc.fail(Key::<Artifacts>::named(RW).id(), error, by).unwrap();
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("turbo:noise") };
    doc.add(&Key::named(RW), Noise::new(REWRITE), by).unwrap();
    doc
}

// Acceptance 6: asking for the original does not get past the server's
// policy, and not measured, withheld, failed and measured clean stay four
// answers.
#[test]
fn asking_grants_nothing_and_the_four_states_stay_apart() {
    let doc = with_a_failed_and_a_clean_rewrite_step();
    // The request asks for the full text and for measuring; the server
    // allows a rewrite view's text and no more. It is refused, not served
    // with the original's figures.
    let mut ask = request(&doc, true);
    ask.pii_output = Some(Disclosure::FULL.to_options());
    let refused = project_search_document_under(&ask, REWRITE_ONLY).unwrap_err();
    assert!(refused.message.contains("full_text"), "{}", refused.message);
    assert!(!refused.message.contains(EMAIL));

    for (path, p) in [("function", asked(&doc, &REWRITTEN)), ("handler", handled_asking(&doc))] {
        assert!(!holds(&p, EMAIL) && !holds(&p, "could not read"), "{path}");
        // Withheld: the original the pipeline measured, clean or not.
        assert_eq!(states(&p, 0), all(WITHHELD, Some("")), "{path}");
        assert!(one(&p, 0, NOISE).worst_noise_score.is_none(), "{path}");
        // Measured clean, by the pipeline: reused, a zero that is a figure.
        let clean = one(&p, 1, NOISE);
        assert_eq!((clean.state, instance(clean), clean.union_noise_chars), (ASSESSED, Some(RW), Some(0)), "{path}");
        // Failed, by the pipeline: the failure is the view's answer. It is
        // not measured over.
        let failed = one(&p, 1, ARTIFACTS);
        assert_eq!((failed.state, instance(failed), failed.artifact_count), (FAILED, Some(RW), None), "{path}");
        assert_eq!(failed.error.as_ref().unwrap().annotator, "turbo:artifacts", "{path}");
        // Never run: measured for this answer.
        let fresh = one(&p, 1, TEXT_QUALITY);
        assert_eq!((fresh.state, instance(fresh)), (ASSESSED, Some(REWRITTEN_NAME)), "{path}");
        assert!(fresh.metrics.is_some(), "{path}");
    }
    // Not asked, the kind no step ran is not assessed: a fourth answer.
    let plain = handled(&doc);
    assert_eq!(
        [one(&plain, 0, NOISE), one(&plain, 1, ARTIFACTS), one(&plain, 1, TEXT_QUALITY), one(&plain, 1, NOISE)]
            .map(|m| m.state),
        [WITHHELD, FAILED, UNASSESSED, ASSESSED]
    );

    // The two instance names are reserved. A document that already holds
    // either is projected as it is: nothing is measured, and nothing is
    // written over.
    let mut taken = unmeasured(EMAIL);
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("test:taken") };
    taken.add(&Key::named(ORIGINAL), Noise::new(REWRITE), by).unwrap();
    assert_eq!(asked(&taken, &Disclosure::FULL), projected(&taken, &Disclosure::FULL));
    assert_eq!(states(&asked(&taken, &Disclosure::FULL), 0), all(UNASSESSED, None));
}

// Named instances, several rewrite views, absent measurements, Unicode,
// and the three offset units.
#[test]
fn each_rewrite_view_is_measured_as_the_target_in_every_offset_unit() {
    let text =
        format!("Caf\u{e9} \u{1f600} \u{6771}\u{4eac}: write to {OTHER} today. Then call the caf\u{c3}\u{a9} office.");
    let doc = unmeasured_text(text, true);
    let masked = ViewId(2);
    let on_redacted = asked(&doc, &Disclosure::FULL);
    let on_masked = asked_on(&doc, masked, &Disclosure::FULL);
    // The target is the rewrite that is measured; another rewrite view no
    // step measured is not in the answer.
    assert_eq!(views(&on_redacted).iter().map(|v| v.view_id).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(
        views(&on_masked).iter().map(|v| (v.role, v.view_id, v.view_name.as_str())).collect::<Vec<_>>(),
        [(ORIGINAL_ROLE, 0, ""), (REWRITTEN_ROLE, 2, "masked")]
    );
    assert_eq!(view(&on_masked, 0), view(&on_redacted, 0));
    assert_eq!(states(&on_masked, 2), all(ASSESSED, Some(REWRITTEN_NAME)));
    assert_eq!(one(&on_masked, 2, NOISE).lineage_views, [2]);
    assert_ne!(figures(&on_masked, 2), figures(&on_redacted, 1), "two rewrites of one source, two measurements");

    // A pipeline measured the redacted view under its own name: on the
    // masked view the answer holds all three, each listed once.
    let named = analyzed_text(doc.text(ViewId::SOURCE).to_owned(), Measure::Three);
    let p = asked_on(&named, masked, &Disclosure::FULL);
    assert_eq!(p, projected_on(&named, masked, &Disclosure::FULL), "every view was measured: nothing to add");
    assert_eq!((states(&p, 1), states(&p, 2)), (all(ASSESSED, Some(RW)), all(ASSESSED, Some(MK))));

    // Whole-view figures are identical across offset units, and span quality
    // offsets convert cleanly in each measured view's own OffsetTable.
    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        for (target, utf8) in [(REWRITE, &on_redacted), (masked, &on_masked)] {
            let ask = SearchProjectionAsk {
                target_view: target,
                offsets: mode,
                binding: None,
                analyzer_config_digest: &[],
                disclosure: &Disclosure::FULL,
                measure_quality: true,
                quality_language: "",
            };
            let p = document_to_search_projection_asked("d", &doc, &ask).unwrap();
            let norm = |s: &[turbo_kserve::proto::result::SearchViewQuality]| {
                s.iter().map(whole_view_summary).collect::<Vec<_>>()
            };
            assert_eq!(norm(views(&p)), norm(views(utf8)), "{mode:?} on view {}", target.0);
            for v in views(&p) {
                let vid = ViewId(v.view_id as u16);
                let vtext = doc.text(vid);
                let table = OffsetTable::build(vtext);
                let utf8_rows = span_rows(utf8, v.view_id);
                let got_rows = span_rows(&p, v.view_id);
                assert_eq!(got_rows.len(), utf8_rows.len());
                for (row, urow) in got_rows.iter().zip(utf8_rows) {
                    let (s, e) = match mode {
                        OffsetMode::Utf8 => (row.span_start, row.span_end),
                        OffsetMode::Utf16 => (
                            table.from_utf16(vtext, Utf16Offset(row.span_start)).unwrap(),
                            table.from_utf16(vtext, Utf16Offset(row.span_end)).unwrap(),
                        ),
                        OffsetMode::CodePoint => (
                            table.from_code_point(vtext, turbo_analysis::CodePointOffset(row.span_start)).unwrap(),
                            table.from_code_point(vtext, turbo_analysis::CodePointOffset(row.span_end)).unwrap(),
                        ),
                    };
                    assert_eq!((s, e), (urow.span_start, urow.span_end), "{mode:?} view {}", v.view_id);
                }
            }
            let wire = SearchDocumentProjection::decode(p.encode_to_vec().as_slice()).unwrap();
            assert_eq!(round_trip_search_projection(&wire).unwrap(), p, "{mode:?}");
        }
    }
    // Only a rewrite may leave: either rewrite view keeps its own figures.
    assert_eq!(figures(&asked(&doc, &REWRITTEN), 1), figures(&on_redacted, 1));
    assert_eq!(figures(&asked_on(&doc, masked, &REWRITTEN), 2), figures(&on_masked, 2));
}
