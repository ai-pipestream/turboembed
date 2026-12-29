//! Regression tests for post-ingestion PII tightening on extractive definitions
//! and embeddings, plus UTF-8 byte-aligned determiner trimming across multi-fragment
//! and whitespace-padded spans.

use turbo_analysis::{Document, Key, Provenance, Span, ViewId};
use turbo_entity_linker::vocabulary_capture::{
    DecisionKind, OntologyTrainer, PiiFilterConfig, PiiKindPolicy, PiiTag, TermEvidenceKey, TrainerConfig,
    VocabularyEvidenceStore, trim_determiner_span,
};
use turbo_keywords::{Keywords, YAKE};

use super::{build_pii_test_doc, open_test_encoder};

#[test]
fn post_ingestion_pii_tightening_scrubs_definitions_and_embeddings_while_opt_in_propagates_tags() {
    let opt_in_v1 = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "consent-v1")],
    };
    let mut store = VocabularyEvidenceStore::new(opt_in_v1).unwrap();

    let t1 = "A string inverter is a power converter commissioned by Alice Smith.";
    let t2 = "A string inverter is a grid converter inspected by Alice Smith.";
    let d1 =
        build_pii_test_doc(t1, &[("string inverter", "CONCEPT"), ("Alice Smith", "PERSON")], &[], Some("Alice Smith"));
    let d2 =
        build_pii_test_doc(t2, &[("string inverter", "CONCEPT"), ("Alice Smith", "PERSON")], &[], Some("Alice Smith"));
    store.ingest_document("pii-ctx-1", &d1).unwrap();
    store.ingest_document("pii-ctx-2", &d2).unwrap();

    let si_entry = store.get(&TermEvidenceKey::new("string inverter", "en")).expect("clean term ingested");
    assert!(si_entry.pii_tags.is_empty(), "clean term itself has no PII tags");
    assert_eq!(
        si_entry.best_context.as_ref().expect("opted-in context stored").pii_tags,
        vec![PiiTag::new("person", "consent-v1")]
    );

    let mut encoder = open_test_encoder();
    let opt_in_v2 = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "consent-v2")],
    };
    let cfg_opt_in = TrainerConfig {
        scheme_id: "https://vocab.example.org/grid#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 10,
        pii_filter_override: Some(opt_in_v2),
        ..TrainerConfig::default()
    };
    let (rev_opt_in, emb_opt_in) = OntologyTrainer::train(&cfg_opt_in, &store.snapshot(), None, &mut encoder).unwrap();
    let si_opt_in = rev_opt_in
        .proposed_concepts()
        .find(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("string inverter")))
        .expect("string inverter proposed");
    let rotated_tag = PiiTag::new("person", "consent-v2");
    assert!(si_opt_in.pref_labels[0].pii_tags.is_empty());
    assert_eq!(si_opt_in.definitions.len(), 1);
    assert!(si_opt_in.definitions[0].text.contains("Alice Smith"));
    assert_eq!(si_opt_in.definitions[0].pii_tags, vec![rotated_tag.clone()]);
    assert_eq!(si_opt_in.pii_tags, vec![rotated_tag], "opted-in definition PII tag must propagate onto concept");
    let opt_in_vec = emb_opt_in.entries.iter().find(|r| r.concept_iri == si_opt_in.iri).unwrap().vector.clone();

    // Tighten PII filter after ingestion so "person" is now blocked.
    store.set_pii_filter(PiiFilterConfig::default()).unwrap();
    let cfg_tight = TrainerConfig {
        scheme_id: "https://vocab.example.org/grid#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 10,
        ..TrainerConfig::default()
    };
    let (rev_tight, emb_tight) = OntologyTrainer::train(&cfg_tight, &store.snapshot(), None, &mut encoder).unwrap();
    assert!(
        !rev_tight.concepts.iter().any(|c| c.pref_labels.iter().any(|l| l.text.contains("Alice Smith"))),
        "filtered person concept must not be proposed"
    );
    let si_tight = rev_tight
        .proposed_concepts()
        .find(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("string inverter")))
        .expect("clean concept still proposed after tightening");
    assert!(si_tight.definitions.is_empty(), "filtered PII context sentence must not leak into definitions");
    assert!(si_tight.pii_tags.is_empty(), "concept without PII labels or definitions carries no PII tags");
    assert!(!si_tight.evidence.iter().any(|e| e.decision == DecisionKind::Definition));

    let label_only_passage = si_tight.pref_labels[0].text.as_str();
    let expected_clean_emb = encoder.embed_slices(&[label_only_passage], cfg_tight.concept_prompt).unwrap();
    let tight_vec = &emb_tight.entries.iter().find(|r| r.concept_iri == si_tight.iri).unwrap().vector;
    assert_eq!(
        tight_vec.as_slice(),
        expected_clean_emb.row(0).unwrap(),
        "embedding must exclude filtered PII sentence"
    );
    assert_ne!(tight_vec, &opt_in_vec, "tightened embedding must differ from PII-definition embedding");

    // Incremental run seeded from earlier opt-in revision must also scrub now-filtered PII definitions and concepts.
    let (rev_seeded, emb_seeded) =
        OntologyTrainer::train(&cfg_tight, &store.snapshot(), Some(&rev_opt_in), &mut encoder).unwrap();
    assert!(!rev_seeded.concepts.iter().any(|c| c.pref_labels.iter().any(|l| l.text.contains("Alice Smith"))));
    let si_seeded = rev_seeded.concepts.iter().find(|c| c.iri == si_opt_in.iri).expect("clean seed concept kept");
    assert!(si_seeded.definitions.is_empty());
    assert!(si_seeded.pii_tags.is_empty());
    let seeded_vec = &emb_seeded.entries.iter().find(|r| r.concept_iri == si_seeded.iri).unwrap().vector;
    assert_eq!(seeded_vec.as_slice(), expected_clean_emb.row(0).unwrap());
}

#[test]
fn determiner_trimming_preserves_utf8_boundaries_on_multifragment_and_padded_spans() {
    let padded = "  the   solar panel ";
    let (sp_pad, surf_pad) = trim_determiner_span(padded, Span::new(0, padded.len() as u32)).unwrap();
    assert_eq!((sp_pad, surf_pad), (Span::new(8, 19), "solar panel"));
    assert_eq!(&padded[sp_pad.range()], "solar panel");

    let nbsp_eclair = "  An\u{00a0}\u{00a0}\u{00c9}clair ";
    let (sp_ec, surf_ec) = trim_determiner_span(nbsp_eclair, Span::new(0, nbsp_eclair.len() as u32)).unwrap();
    assert_eq!(surf_ec, "\u{00c9}clair");
    assert_eq!(&nbsp_eclair[sp_ec.range()], "\u{00c9}clair");

    // 1. Discontinuous multi-fragment non-ASCII occurrence without SyntaxTable ("a\u{00e9} xyz \u{00c9}clair").
    let multi_text = "a\u{00e9} xyz \u{00c9}clair";
    let mut doc_multi = Document::new(multi_text);
    let mut kw_multi = Keywords::new(ViewId::SOURCE);
    let yake_tag = kw_multi.algorithms.tag(YAKE).unwrap();
    kw_multi.spans.push_fragments(&[Span::new(0, 1), Span::new(8, 15)]);
    kw_multi.phrase.push("a eclair");
    kw_multi.score.push(0.88);
    kw_multi.algorithm.push(yake_tag);
    kw_multi.terms.push(2);
    doc_multi.add(&Key::DEFAULT, kw_multi, Provenance::by("test:keywords")).unwrap();

    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    store.ingest_document("doc-multi", &doc_multi).unwrap();
    assert!(!store.is_empty());
    for entry in store.entries().values() {
        for ptr in &entry.pointers {
            assert!(multi_text.is_char_boundary(ptr.span.start as usize), "start not char boundary: {:?}", ptr.span);
            assert!(multi_text.is_char_boundary(ptr.span.end as usize), "end not char boundary: {:?}", ptr.span);
            assert_eq!(ptr.span, Span::new(0, 15));
        }
    }

    // 2. Single-fragment leading/multiple-whitespace determiner span without SyntaxTable ("  the   solar panel ").
    let mut doc_padded = Document::new(padded);
    let mut kw_pad = Keywords::new(ViewId::SOURCE);
    kw_pad.push(Span::new(0, padded.len() as u32), "the solar panel", 0.91, yake_tag, 2);
    doc_padded.add(&Key::DEFAULT, kw_pad, Provenance::by("test:keywords")).unwrap();

    let mut store_pad = VocabularyEvidenceStore::with_default_pii_filter();
    store_pad.ingest_document("doc-padded", &doc_padded).unwrap();
    let sp_entry = store_pad.get(&TermEvidenceKey::new("solar panel", "en")).expect("trimmed 'solar panel' recorded");
    assert_eq!(sp_entry.pointers.len(), 1);
    let ptr = &sp_entry.pointers[0];
    assert!(padded.is_char_boundary(ptr.span.start as usize) && padded.is_char_boundary(ptr.span.end as usize));
    assert_eq!(&padded[ptr.span.range()], "solar panel");
}
