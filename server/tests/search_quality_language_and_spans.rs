//! Per-view `turbo:span_quality` coordinates and disclosure, plus
//! language-aware fallback sentence splitting for `SearchDocumentProjection`.

#![cfg(feature = "full")]

#[path = "search_quality/fixture.rs"]
mod fixture;

use fixture::*;
use prost::Message;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Annotator, Bound, Document, Error, Key, KeyId, Provenance, Span, Step, View, ViewId};
use turbo_analysis_layers::{Language, QualityMetrics, SpanQuality, Strs, TextQuality};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::offsets::{OffsetMode, Offsetter};
use turbo_kserve::proto::result::SearchDocumentProjection;
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::document::codecs;
use turbo_kserve::results::search_projection::measure::{ORIGINAL, REWRITTEN as REWRITTEN_NAME};
use turbo_kserve::results::search_projection::{
    SearchProjectionAsk, document_to_search_projection_asked, project_search_document_under,
    round_trip_search_projection, validate_search_projection_on_doc,
};
use turbo_normalize::artifacts::ArtifactDetector;
use turbo_normalize::noise::NoiseScorer;
use turbo_normalize_layers::TextQualityAnnotator;
use turbo_pii::rewrite::{MASKED, REDACTED};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

fn strs(items: &[&str]) -> Strs {
    let mut out = Strs::default();
    for s in items {
        out.push(s);
    }
    out
}

fn add_language_scores(
    doc: &mut Document,
    instance: &'static str,
    reads: Vec<KeyId>,
    codes: &[&str],
    scores: Vec<f64>,
) {
    doc.add(
        &Key::<Language>::named(instance),
        Language { code: strs(codes), score: scores },
        Provenance { reads, ..Provenance::by("test:lang") },
    )
    .unwrap();
}

fn add_language(doc: &mut Document, instance: &'static str, view_instance: &'static str, codes: &[&str]) {
    let reads = vec![Key::<View>::named(view_instance).id()];
    let scores = vec![0.99; codes.len()];
    add_language_scores(doc, instance, reads, codes, scores);
}

fn ask_with_lang(
    doc: &Document,
    target_view: ViewId,
    offsets: OffsetMode,
    disclosure: &Disclosure,
    quality_language: &str,
) -> SearchDocumentProjection {
    let ask = SearchProjectionAsk {
        target_view,
        offsets,
        binding: None,
        analyzer_config_digest: &[],
        disclosure,
        measure_quality: true,
        quality_language,
    };
    let p = document_to_search_projection_asked("d", doc, &ask).unwrap();
    validate_search_projection_on_doc(&p, doc).unwrap();
    p
}

/// The config hash of the split the view's text quality read, resolved
/// through the measurement's `sentences_model_ref`.
fn sentdetect_hash(p: &SearchDocumentProjection, view_id: u32) -> u64 {
    let split = &one(p, view_id, TEXT_QUALITY).sentences_model_ref;
    let models = &p.provenance.as_ref().unwrap().models;
    let m = models.iter().find(|m| &m.model_ref == split).unwrap_or_else(|| panic!("no model {split:?}"));
    assert_eq!(m.annotator, RuleSentenceDetector::ID);
    m.config_hash
}

fn standalone_measured(text: &str, lang: &str) -> SearchDocumentProjection {
    let analyzer = turbo_analysis::Analyzer::builder()
        .step(Bound::new(RuleSentenceDetector::new(lang)))
        .step(Bound::new(UntypedWordTokenizer::default()))
        .step(Bound::new(TextQualityAnnotator))
        .step(Bound::new(NoiseScorer::new()))
        .step(Bound::new(ArtifactDetector::default()))
        .build()
        .unwrap();
    let mut docs = vec![Document::new(text.to_owned())];
    for r in analyzer.run(&mut docs) {
        r.unwrap();
    }
    let doc = docs.pop().unwrap();
    projected_on(&doc, ViewId::SOURCE, &Disclosure::FULL)
}

#[test]
fn multi_script_span_quality_keeps_each_views_coordinates_and_withholds_source_identically() {
    // "Zoë 🚀 Café 東京" combines Latin with diaeresis/acute (2 UTF-8 bytes,
    // 1 UTF-16 unit), an astral emoji (4 UTF-8 bytes, 2 UTF-16 units, 1 code
    // point), and CJK ideographs (3 UTF-8 bytes, 1 UTF-16 unit).
    let prefix = "Zo\u{eb} \u{1f680} Caf\u{e9} \u{6771}\u{4eac}";
    assert_eq!(prefix.len(), 22);
    assert_eq!(prefix.encode_utf16().count(), 14);
    assert_eq!(prefix.chars().count(), 13);

    let make = |addr: &str| {
        let text = format!("{prefix}: write to {addr} today.\n\n{prefix} second paragraph stays intact.");
        unmeasured_text(text, false)
    };
    let (doc_a, doc_b) = (make(EMAIL), make(OTHER));
    assert_eq!(doc_a.text(REWRITE), doc_b.text(REWRITE));

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let full_b = ask_with_lang(&doc_b, REWRITE, mode, &Disclosure::FULL, "");
        let (orig_rows, rw_rows) = (span_rows(&full_b, 0), span_rows(&full_b, 1));
        assert_eq!((orig_rows.len(), rw_rows.len()), (2, 2), "{mode:?}");

        // Paragraph 1 changed under redaction, so its metrics and end offset
        // differ; paragraph 2 kept the same text and metrics, while its offsets
        // stay in each measured view's own coordinate system (never mapped to
        // target_view).
        assert_ne!(orig_rows[0].metrics, rw_rows[0].metrics, "{mode:?}");
        assert_eq!(orig_rows[1].metrics, rw_rows[1].metrics, "{mode:?}");
        assert_ne!(orig_rows[1].span_start, rw_rows[1].span_start, "{mode:?}: view 0 offsets stay on view 0");

        for (vid, rows) in [(ViewId::SOURCE, orig_rows), (REWRITE, rw_rows)] {
            let text = doc_b.text(vid);
            let off = Offsetter::new(text, mode);
            let (_, expected_len) = off.to_wire(text, Span::new(0, text.len() as u32));
            assert_eq!(view(&full_b, u32::from(vid.0)).text_len, expected_len, "{mode:?} view {}", vid.0);
            let p0 = off.from_wire(text, "p0", rows[0].span_start, rows[0].span_end).unwrap();
            let p1 = off.from_wire(text, "p1", rows[1].span_start, rows[1].span_end).unwrap();
            assert!(text[p0.range()].starts_with(prefix) && text[p0.range()].ends_with("today.\n"));
            assert_eq!(&text[p1.range()], &format!("{prefix} second paragraph stays intact."));
        }

        let wire = SearchDocumentProjection::decode(full_b.encode_to_vec().as_slice()).unwrap();
        assert_eq!(round_trip_search_projection(&wire).unwrap(), full_b, "{mode:?}");

        // Under REWRITTEN_ONLY:
        // 1. On an unmeasured document, view 0 is not measured (UNASSESSED, 0 spans).
        let rw_unmeasured_a = ask_with_lang(&doc_a, REWRITE, mode, &REWRITTEN, "");
        let rw_unmeasured_b = ask_with_lang(&doc_b, REWRITE, mode, &REWRITTEN, "");
        assert_eq!(one(&rw_unmeasured_a, 0, SPAN_QUALITY).state, UNASSESSED);
        assert!(span_rows(&rw_unmeasured_a, 0).is_empty());
        assert_eq!(rw_unmeasured_a.encode_to_vec(), rw_unmeasured_b.encode_to_vec(), "{mode:?}");

        // 2. When the source view already holds SpanQuality, REWRITTEN_ONLY
        //    emits it as WITHHELD with zero spans, zero text_len, and byte-equal
        //    output across distinct originals that rewrite alike.
        let src_a = analyzed_text(doc_a.text(ViewId::SOURCE).to_owned(), Measure::Source);
        let src_b = analyzed_text(doc_b.text(ViewId::SOURCE).to_owned(), Measure::Source);
        let rw_held_a = ask_with_lang(&src_a, REWRITE, mode, &REWRITTEN, "");
        let rw_held_b = ask_with_lang(&src_b, REWRITE, mode, &REWRITTEN, "");
        assert_eq!(one(&rw_held_a, 0, SPAN_QUALITY).state, WITHHELD);
        assert!(span_rows(&rw_held_a, 0).is_empty());
        assert_eq!(view(&rw_held_a, 0).text_len, 0);
        assert_eq!(span_rows(&rw_held_a, 1), rw_rows, "{mode:?}");
        assert_eq!(rw_held_a.encode_to_vec(), rw_held_b.encode_to_vec(), "{mode:?}");
    }
}

#[test]
fn partial_preexisting_text_or_span_quality_reuses_held_layer_and_measures_only_missing_kind() {
    let mut only_tq = unmeasured(OTHER);
    let src_len = only_tq.text(ViewId::SOURCE).len() as u32;
    let custom = QualityMetrics { composite_score: 0.25, ..QualityMetrics::default() };
    only_tq
        .add(
            &Key::<TextQuality>::named("held_tq"),
            TextQuality::new(ViewId::SOURCE, src_len, custom),
            Provenance { reads: vec![Key::<View>::DEFAULT.id()], ..Provenance::by("test:tq") },
        )
        .unwrap();
    let p = asked(&only_tq, &Disclosure::FULL);
    assert_eq!(instance(one(&p, 0, TEXT_QUALITY)), Some("held_tq"));
    assert_eq!(one(&p, 0, TEXT_QUALITY).metrics.as_ref().unwrap().composite_score, Some(0.25));
    assert_eq!(instance(one(&p, 0, SPAN_QUALITY)), Some(ORIGINAL));
    assert_eq!(span_rows(&p, 0).len(), 1);

    let mut only_sq = unmeasured(OTHER);
    let mut sq = SpanQuality::new(ViewId::SOURCE);
    sq.push(Span::new(0, 5), custom);
    only_sq
        .add(
            &Key::<SpanQuality>::named("held_sq"),
            sq,
            Provenance { reads: vec![Key::<View>::DEFAULT.id()], ..Provenance::by("test:sq") },
        )
        .unwrap();
    let p2 = asked(&only_sq, &Disclosure::FULL);
    assert_eq!(instance(one(&p2, 0, SPAN_QUALITY)), Some("held_sq"));
    assert_eq!(span_rows(&p2, 0).len(), 1);
    assert_eq!(span_rows(&p2, 0)[0].span_end, 5);
    assert_eq!(instance(one(&p2, 0, TEXT_QUALITY)), Some(ORIGINAL));
}

#[test]
fn fallback_sentence_split_follows_document_language_then_request_then_english() {
    // German ordinal "am 12. Juni": 2 sentences under German rules ("de"/"deu"),
    // 3 sentences under English rules ("en", which breaks after "12.").
    let de_source = format!("Wir trafen uns am 12. Juni unter {EMAIL} im B\u{fc}ro. Dann gingen wir.");
    let base_doc = unmeasured_text(de_source, false);
    let rw_text = base_doc.text(REWRITE);

    let mut de_sents = Vec::new();
    RuleSentenceDetector::new("de").splitter.split(rw_text, &mut de_sents);
    let mut en_sents = Vec::new();
    RuleSentenceDetector::new("en").splitter.split(rw_text, &mut en_sents);
    assert_eq!((de_sents.len(), en_sents.len()), (2, 3));

    let want_de = standalone_measured(rw_text, "de");
    let want_en = standalone_measured(rw_text, "en");
    assert_ne!(one(&want_de, 0, TEXT_QUALITY).metrics, one(&want_en, 0, TEXT_QUALITY).metrics);
    assert_ne!(span_rows(&want_de, 0), span_rows(&want_en, 0));

    // Default (no Language layer, empty quality_language): byte-for-byte equal
    // to explicit "en" and uses RuleSentenceDetector::new("en") provenance.
    let default_proj = ask_with_lang(&base_doc, REWRITE, OffsetMode::Utf8, &REWRITTEN, "");
    let explicit_en = ask_with_lang(&base_doc, REWRITE, OffsetMode::Utf8, &REWRITTEN, "en");
    assert_eq!(default_proj.encode_to_vec(), explicit_en.encode_to_vec());
    assert_eq!(sentdetect_hash(&default_proj, 1), RuleSentenceDetector::new("en").config_hash());
    assert_eq!(one(&default_proj, 1, TEXT_QUALITY).metrics, one(&want_en, 0, TEXT_QUALITY).metrics);

    // Request quality_language override ("de", "deu", "de-AT") when document has
    // no Language layer: readability and span quality match German rules, and
    // config_hash differs from "en".
    for tag in ["de", "deu", "de-AT"] {
        let p = ask_with_lang(&base_doc, REWRITE, OffsetMode::Utf8, &REWRITTEN, tag);
        assert_eq!(one(&p, 1, TEXT_QUALITY).metrics, one(&want_de, 0, TEXT_QUALITY).metrics, "{tag}");
        assert_eq!(span_rows(&p, 1), span_rows(&want_de, 0), "{tag}");
        assert_eq!(sentdetect_hash(&p, 1), RuleSentenceDetector::new("de").config_hash(), "{tag}");
        assert_ne!(sentdetect_hash(&p, 1), sentdetect_hash(&default_proj, 1), "{tag}");
    }

    // Priority 1 > Priority 2 when the view's text may leave: under Full
    // disclosure a source Language layer ("deu") overrides request
    // quality_language ("en") on both source and child rewrite views.
    let mut with_source_lang = base_doc.clone();
    add_language(&mut with_source_lang, "", "", &["deu", "eng"]);
    let from_full_doc_lang = ask_with_lang(&with_source_lang, REWRITE, OffsetMode::Utf8, &Disclosure::FULL, "en");
    assert_eq!(sentdetect_hash(&from_full_doc_lang, 0), RuleSentenceDetector::new("de").config_hash());
    assert_eq!(sentdetect_hash(&from_full_doc_lang, 1), RuleSentenceDetector::new("de").config_hash());
    assert_eq!(one(&from_full_doc_lang, 1, TEXT_QUALITY).metrics, one(&want_de, 0, TEXT_QUALITY).metrics);

    // Under REWRITTEN_ONLY the source view is withheld, so a source Language
    // layer must NOT shape the rewrite measurement; selection falls through to
    // request quality_language or "en".
    let rw_ignores_withheld_src = ask_with_lang(&with_source_lang, REWRITE, OffsetMode::Utf8, &REWRITTEN, "");
    assert_eq!(sentdetect_hash(&rw_ignores_withheld_src, 1), RuleSentenceDetector::new("en").config_hash());
    assert_eq!(one(&rw_ignores_withheld_src, 1, TEXT_QUALITY).metrics, one(&want_en, 0, TEXT_QUALITY).metrics);
    let rw_uses_request_over_withheld_src =
        ask_with_lang(&with_source_lang, REWRITE, OffsetMode::Utf8, &REWRITTEN, "en");
    assert_eq!(sentdetect_hash(&rw_uses_request_over_withheld_src, 1), RuleSentenceDetector::new("en").config_hash());
    let rw_uses_de_request = ask_with_lang(&with_source_lang, REWRITE, OffsetMode::Utf8, &REWRITTEN, "de");
    assert_eq!(sentdetect_hash(&rw_uses_de_request, 1), RuleSentenceDetector::new("de").config_hash());

    // View-scoped Language layer on the disclosed rewrite view overrides both
    // the source view's Language layer and request quality_language, under both
    // Full and REWRITTEN_ONLY disclosure.
    let pl_source = format!("Spotkali\u{15b}my np. Kowalskiego pod {EMAIL} dzisiaj. Potem poszli\u{15b}my.");
    let mut view_lang_doc = unmeasured_text(pl_source, false);
    add_language(&mut view_lang_doc, "", "", &["eng"]);
    add_language(&mut view_lang_doc, "rw_lang", REDACTED.name, &["pol"]);
    let want_pl = standalone_measured(view_lang_doc.text(REWRITE), "pl");
    let want_pl_as_en = standalone_measured(view_lang_doc.text(REWRITE), "en");
    assert_ne!(one(&want_pl, 0, TEXT_QUALITY).metrics, one(&want_pl_as_en, 0, TEXT_QUALITY).metrics);

    for disclosure in [Disclosure::FULL, REWRITTEN] {
        let proj = ask_with_lang(&view_lang_doc, REWRITE, OffsetMode::Utf8, &disclosure, "de");
        if disclosure == Disclosure::FULL {
            assert_eq!(sentdetect_hash(&proj, 0), RuleSentenceDetector::new("en").config_hash());
        }
        assert_eq!(sentdetect_hash(&proj, 1), RuleSentenceDetector::new("pl").config_hash());
        assert_eq!(one(&proj, 1, TEXT_QUALITY).metrics, one(&want_pl, 0, TEXT_QUALITY).metrics);
    }

    // A Language layer sitting on the rewrite view whose provenance also reads
    // a withheld source layer is withheld under REWRITTEN_ONLY and ignored.
    let mut derived_rw_lang = unmeasured_text(base_doc.text(ViewId::SOURCE).to_owned(), false);
    add_language_scores(
        &mut derived_rw_lang,
        "copied_lang",
        vec![REDACTED.id(), Key::<Language>::DEFAULT.id()],
        &["deu"],
        vec![0.99],
    );
    let rw_derived = ask_with_lang(&derived_rw_lang, REWRITE, OffsetMode::Utf8, &REWRITTEN, "en");
    assert_eq!(sentdetect_hash(&rw_derived, 1), RuleSentenceDetector::new("en").config_hash());
    assert_eq!(one(&rw_derived, 1, TEXT_QUALITY).metrics, one(&want_en, 0, TEXT_QUALITY).metrics);
}

#[test]
fn withheld_source_language_does_not_shape_rewritten_only_projection() {
    let make = |addr: &str, codes: &[&str]| {
        let text = format!("Wir trafen uns am 12. Juni unter {addr} im B\u{fc}ro. Dann gingen wir.");
        let mut doc = unmeasured_text(text, true);
        add_language(&mut doc, "", "", codes);
        doc
    };
    let doc_de = make("alice.planted@example.com", &["deu"]);
    let doc_en = make("bobby.crafted@example.com", &["eng"]);
    let doc_bad = make("carol.example@example.com", &["12345"]);
    let masked = ViewId(2);
    assert_eq!(doc_de.text(REWRITE), doc_en.text(REWRITE));
    assert_eq!(doc_de.text(masked), doc_en.text(masked));
    assert_eq!(doc_de.text(masked), doc_bad.text(masked));
    assert_eq!(doc_de.get_key(&MASKED).unwrap().id(), masked);

    let full_de = ask_with_lang(&doc_de, masked, OffsetMode::Utf8, &Disclosure::FULL, "");
    let full_en = ask_with_lang(&doc_en, masked, OffsetMode::Utf8, &Disclosure::FULL, "");
    assert_ne!(sentdetect_hash(&full_de, 2), sentdetect_hash(&full_en, 2));
    assert_ne!(one(&full_de, 2, TEXT_QUALITY).metrics, one(&full_en, 2, TEXT_QUALITY).metrics);

    for target in [REWRITE, masked] {
        for req_lang in ["", "de", "en"] {
            let expected_lang = if req_lang.is_empty() { "en" } else { req_lang };
            let expected_hash = RuleSentenceDetector::new(expected_lang).config_hash();
            let proj_de = ask_with_lang(&doc_de, target, OffsetMode::Utf8, &REWRITTEN, req_lang);
            let proj_en = ask_with_lang(&doc_en, target, OffsetMode::Utf8, &REWRITTEN, req_lang);
            let proj_bad = ask_with_lang(&doc_bad, target, OffsetMode::Utf8, &REWRITTEN, req_lang);

            assert_eq!(proj_de.encode_to_vec(), proj_en.encode_to_vec(), "view {} lang {req_lang:?}", target.0);
            assert_eq!(proj_de.encode_to_vec(), proj_bad.encode_to_vec(), "view {} lang {req_lang:?}", target.0);
            assert_eq!(sentdetect_hash(&proj_de, u32::from(target.0)), expected_hash);
            assert_eq!(one(&proj_de, u32::from(target.0), TEXT_QUALITY).lineage_views, [u32::from(target.0)]);

            let mut req = request(&doc_de, true);
            req.view = u32::from(target.0);
            req.quality_language = req_lang.to_owned();
            let rpc_de = project_search_document_under(&req, REWRITE_ONLY).unwrap();
            req.graph = export(&doc_en, codecs()).unwrap().to_bytes().unwrap();
            let rpc_en = project_search_document_under(&req, REWRITE_ONLY).unwrap();
            assert_eq!(rpc_de.encode_to_vec(), rpc_en.encode_to_vec());
            assert_eq!(rpc_de.encode_to_vec(), proj_de.encode_to_vec());
        }
    }
}

#[test]
fn fallback_sentence_split_treats_undetermined_as_absent_and_refuses_malformed_stored_tags() {
    let de_source = format!("Wir trafen uns am 12. Juni unter {EMAIL} im B\u{fc}ro. Dann gingen wir.");
    let base_doc = unmeasured_text(de_source, false);
    let rw_text = base_doc.text(REWRITE);
    let want_de = standalone_measured(rw_text, "de");
    let want_en = standalone_measured(rw_text, "en");
    let und_hash = RuleSentenceDetector::new("und").config_hash();
    let de_hash = RuleSentenceDetector::new("de").config_hash();
    let en_hash = RuleSentenceDetector::new("en").config_hash();
    assert_ne!(und_hash, de_hash);
    assert_ne!(und_hash, en_hash);

    // Undetermined (`und`, case-insensitive, at score 0.0 as written by
    // turbo-langspan's ScriptDetector) and empty best codes are treated as
    // absent, falling through to ancestor, request quality_language, then "en".
    for tag in ["und", "UND", "und-Latn", ""] {
        let mut src_und = base_doc.clone();
        add_language_scores(&mut src_und, "", vec![Key::<View>::DEFAULT.id()], &[tag], vec![0.0]);

        let with_req_de = ask_with_lang(&src_und, REWRITE, OffsetMode::Utf8, &Disclosure::FULL, "de");
        assert_eq!(sentdetect_hash(&with_req_de, 1), de_hash, "{tag:?}");
        assert_eq!(one(&with_req_de, 1, TEXT_QUALITY).metrics, one(&want_de, 0, TEXT_QUALITY).metrics, "{tag:?}");

        let without_req = ask_with_lang(&src_und, REWRITE, OffsetMode::Utf8, &Disclosure::FULL, "");
        assert_eq!(sentdetect_hash(&without_req, 1), en_hash, "{tag:?}");
        assert_eq!(one(&without_req, 1, TEXT_QUALITY).metrics, one(&want_en, 0, TEXT_QUALITY).metrics, "{tag:?}");

        // Child view with `und` falls through to disclosed ancestor language,
        // or to request quality_language / "en" under REWRITTEN_ONLY.
        let mut rw_und = base_doc.clone();
        add_language(&mut rw_und, "", "", &["deu"]);
        add_language_scores(&mut rw_und, "rw_lang", vec![REDACTED.id()], &[tag], vec![0.0]);
        let from_ancestor = ask_with_lang(&rw_und, REWRITE, OffsetMode::Utf8, &Disclosure::FULL, "en");
        assert_eq!(sentdetect_hash(&from_ancestor, 1), de_hash, "{tag:?}");

        let rw_with_req = ask_with_lang(&rw_und, REWRITE, OffsetMode::Utf8, &REWRITTEN, "de");
        assert_eq!(sentdetect_hash(&rw_with_req, 1), de_hash, "{tag:?}");
        let rw_default = ask_with_lang(&rw_und, REWRITE, OffsetMode::Utf8, &REWRITTEN, "");
        assert_eq!(sentdetect_hash(&rw_default, 1), en_hash, "{tag:?}");
    }

    // A malformed stored language tag on a consulted (disclosed) view is
    // refused with TURBO_E_INVALID_ARGUMENT naming `turbo:language`, including
    // through DocumentGraph import/projection.
    for bad_stored in ["12345", "de\0", "   ", "de/AT", " de "] {
        let mut bad_src = base_doc.clone();
        add_language_scores(&mut bad_src, "", vec![Key::<View>::DEFAULT.id()], &[bad_stored], vec![0.99]);
        let ask = SearchProjectionAsk {
            target_view: REWRITE,
            offsets: OffsetMode::Utf8,
            binding: None,
            analyzer_config_digest: &[],
            disclosure: &Disclosure::FULL,
            measure_quality: true,
            quality_language: "",
        };
        let err = document_to_search_projection_asked("d", &bad_src, &ask).unwrap_err();
        assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT, "{bad_stored:?}: {err:?}");
        assert!(err.message.contains("turbo:language"), "{bad_stored:?}: {}", err.message);

        let mut bad_rw = base_doc.clone();
        add_language_scores(&mut bad_rw, "rw_lang", vec![REDACTED.id()], &[bad_stored], vec![0.99]);
        let bytes = export(&bad_rw, codecs()).unwrap().to_bytes().unwrap();
        let imported = import(&DocumentGraph::from_bytes(&bytes).unwrap(), codecs()).unwrap();
        let mut req = request(&imported, true);
        req.graph = bytes;
        let rpc_err = project_search_document_under(&req, REWRITE_ONLY).unwrap_err();
        assert_eq!(rpc_err.code, TURBO_E_INVALID_ARGUMENT, "{bad_stored:?}: {rpc_err:?}");
        assert!(rpc_err.message.contains("turbo:language"), "{bad_stored:?}: {}", rpc_err.message);
        assert!(rpc_err.message.contains("rw_lang"), "{bad_stored:?}: {}", rpc_err.message);
    }
}

#[test]
fn fallback_sentence_split_handles_skipped_language_root_rules_bad_tags_and_failed_spans() {
    let de_source = format!("Wir trafen uns am 12. Juni unter {EMAIL} im B\u{fc}ro. Dann gingen wir.");
    let base_doc = unmeasured_text(de_source, false);

    // Skipped or empty Language layer falls through cleanly to quality_language,
    // and a valid language code with no dedicated rule set ("fi", "qaa") falls
    // back to the root rules ("und") with distinct provenance.
    let mut skipped_lang = base_doc.clone();
    skipped_lang
        .skip(Key::<Language>::DEFAULT.id(), "no language evidence".into(), Provenance::by("turbo-langdetect:maxent"))
        .unwrap();
    let after_skip = ask_with_lang(&skipped_lang, REWRITE, OffsetMode::Utf8, &REWRITTEN, "de");
    assert_eq!(sentdetect_hash(&after_skip, 1), RuleSentenceDetector::new("de").config_hash());

    for root_tag in ["fi", "qaa"] {
        let root_proj = ask_with_lang(&base_doc, REWRITE, OffsetMode::Utf8, &REWRITTEN, root_tag);
        let und_hash = RuleSentenceDetector::new("und").config_hash();
        assert_eq!(sentdetect_hash(&root_proj, 1), und_hash, "{root_tag}");
        assert_ne!(und_hash, RuleSentenceDetector::new("en").config_hash());
        assert_ne!(und_hash, RuleSentenceDetector::new("de").config_hash());
    }

    // Malformed, blank, overlong, or control-character tags are refused cleanly.
    let long_tag = "a".repeat(65);
    for bad_tag in ["   ", "de\0", "de\n", "1", "123", "-de", "de-", "de--AT", "de/AT", "d\u{e9}", long_tag.as_str()] {
        let ask = SearchProjectionAsk {
            target_view: REWRITE,
            offsets: OffsetMode::Utf8,
            binding: None,
            analyzer_config_digest: &[],
            disclosure: &REWRITTEN,
            measure_quality: true,
            quality_language: bad_tag,
        };
        let err = document_to_search_projection_asked("d", &base_doc, &ask).unwrap_err();
        assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT, "{bad_tag:?}: {err:?}");
        assert!(err.message.contains("quality_language"), "{bad_tag:?}: {}", err.message);

        let mut req = request(&base_doc, true);
        req.quality_language = bad_tag.to_owned();
        let rpc_err = project_search_document_under(&req, REWRITE_ONLY).unwrap_err();
        assert_eq!(rpc_err.code, TURBO_E_INVALID_ARGUMENT, "{bad_tag:?}: {rpc_err:?}");
    }

    // Failed SpanQuality alone stays FAILED without overwriting a clean TextQuality.
    let mut failed_sq = base_doc;
    let err = Error::Annotator { annotator: "turbo-normalize:text-quality", detail: format!("bad {EMAIL}") };
    let by = Provenance { reads: vec![REDACTED.id()], ..Provenance::by("turbo-normalize:text-quality") };
    failed_sq.fail(Key::<SpanQuality>::named(RW).id(), err, by).unwrap();
    let p_fail = ask_with_lang(&failed_sq, REWRITE, OffsetMode::Utf8, &REWRITTEN, "de");
    assert_eq!(one(&p_fail, 1, SPAN_QUALITY).state, FAILED);
    assert_eq!(instance(one(&p_fail, 1, SPAN_QUALITY)), Some(RW));
    assert_eq!(one(&p_fail, 1, TEXT_QUALITY).state, ASSESSED);
    assert_eq!(instance(one(&p_fail, 1, TEXT_QUALITY)), Some(REWRITTEN_NAME));
}

#[test]
fn the_split_a_rewrite_measurement_read_is_named_even_when_other_splits_share_its_rules() {
    // English and German splits already on the source put both rule sets'
    // hashes in `models` whatever the rewrite's fallback split uses, so only
    // the measurement's own reference can say which one it read.
    let mut doc = unmeasured_text(format!("Hello {EMAIL}. Dann gingen wir."), false);
    for (instance, lang) in [("a", "en"), ("b", "de")] {
        Bound::new(RuleSentenceDetector::new(lang)).read(0, "").write(0, instance).run_one(&mut doc).unwrap();
    }
    for lang in ["en", "de"] {
        let p = ask_with_lang(&doc, REWRITE, OffsetMode::Utf8, &REWRITTEN, lang);
        let splits = p.provenance.as_ref().unwrap().models.iter();
        assert_eq!(splits.filter(|m| m.annotator == RuleSentenceDetector::ID).count(), 2, "{lang}");
        for kind in [TEXT_QUALITY, SPAN_QUALITY] {
            let m = one(&p, 1, kind);
            let read = &m.provenance.as_ref().unwrap().reads;
            assert!(read.iter().any(|r| r.layer == "turbo:sentences" && r.instance == REWRITTEN_NAME), "{lang}");
            assert!(!m.sentences_model_ref.is_empty(), "{lang} {kind}");
        }
        assert_eq!(sentdetect_hash(&p, 1), RuleSentenceDetector::new(lang).config_hash(), "{lang}");
        assert!(one(&p, 0, TEXT_QUALITY).sentences_model_ref.is_empty(), "the withheld source names no split");
    }
}
