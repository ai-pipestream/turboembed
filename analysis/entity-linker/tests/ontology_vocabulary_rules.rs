//! Unit and integration tests covering PII filtering, consent/policy permission
//! propagation, existing `PiiCandidates` allow-rule precedence, parameter-named
//! `TrainerConfig` refusals, `TEVS0002` binary snapshot persistence, and
//! incremental multi-batch training without re-reading earlier streams.

mod common;
#[path = "ontology_vocabulary_rules/documents_sent_again.rs"]
mod documents_sent_again;
#[path = "ontology_vocabulary_rules/large_documents.rs"]
mod large_documents;
#[path = "ontology_vocabulary_rules/many_terms.rs"]
mod many_terms;
#[path = "ontology_vocabulary_rules/named_layers.rs"]
mod named_layers;
#[path = "ontology_vocabulary_rules/regressions.rs"]
mod regressions;
#[path = "ontology_vocabulary_rules/round2_regressions.rs"]
mod round2_regressions;
#[path = "ontology_vocabulary_rules/snapshot_bounds.rs"]
mod snapshot_bounds;
#[path = "ontology_vocabulary_rules/tagged_names.rs"]
mod tagged_names;

use std::path::Path;

use common::TempDir;
use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{
    AllowRule, AllowScope, CustomKinds, Entities, Pii, PiiCandidate, PiiCandidates, PiiDetectors, PiiDisposition,
    PiiEvidence, PiiKind, PiiMention, Sentences, Tokens,
};
use turbo_entity_linker::ConceptEncoder;
use turbo_entity_linker::vocabulary_capture::{
    ConceptStatus, OntologyTrainer, PiiFilterConfig, PiiKindPolicy, PiiTag, TermEvidenceKey, TrainerConfig,
    TrainerError, VocabularyEvidenceStore,
};

pub(crate) fn open_test_encoder() -> ConceptEncoder {
    let dir = turbo_pins::require(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle"));
    ConceptEncoder::open(&dir, &EncoderOptions::default()).unwrap()
}

pub(crate) fn build_pii_test_doc(
    text: &str,
    entity_terms: &[(&str, &str)],
    pii_items: &[(&str, PiiKind, bool)],
    custom_person: Option<&str>,
) -> Document {
    let mut doc = Document::new(text);

    // Split sentences on '.'
    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    let mut s_start = 0usize;
    for (idx, ch) in text.char_indices() {
        if ch == '.' {
            let end = idx + 1;
            sent_spans.push(Span::new(s_start as u32, end as u32));
            s_start = end;
            while s_start < text.len() && text.as_bytes()[s_start] == b' ' {
                s_start += 1;
            }
        }
    }
    if s_start < text.len() {
        sent_spans.push(Span::new(s_start as u32, text.len() as u32));
    }
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();

    // Simple whitespace/punct tokens
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut tok_vec = Vec::new();
    let mut at = None;
    for (i, ch) in text.char_indices() {
        if ch.is_alphanumeric()
            || matches!(ch, '@' | '-' | '+')
            || (ch == '.' && at.is_some() && text[i + 1..].starts_with(|c: char| c.is_alphanumeric()))
        {
            at.get_or_insert(i);
        } else if let Some(s) = at.take() {
            let sp = Span::new(s as u32, i as u32);
            tok_spans.push(sp);
            tok_vec.push(sp);
        }
    }
    if let Some(s) = at {
        let sp = Span::new(s as u32, text.len() as u32);
        tok_spans.push(sp);
        tok_vec.push(sp);
    }
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test:tokens")).unwrap();

    // Entities
    let kinds = TagSet::new("ner", &["CONCEPT", "LOCATION", "PERSON"]);
    let mut ent_rows = Vec::new();
    for &(surf, k) in entity_terms {
        let pos = text.find(surf).unwrap() as u32;
        let sp = Span::new(pos, pos + surf.len() as u32);
        let lo = tok_vec.iter().position(|t| t.end > sp.start && t.start < sp.end).unwrap() as u32;
        let hi = tok_vec.iter().rposition(|t| t.end > sp.start && t.start < sp.end).unwrap() as u32 + 1;
        ent_rows.push((sp, IxRange::new(lo, hi), kinds.tag(k).unwrap()));
    }
    ent_rows.sort_by_key(|r| (r.0.start, r.0.end));
    let mut ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    let mut ent_toks = Vec::new();
    let mut ent_k = Vec::new();
    let mut ent_sc = Vec::new();
    for (sp, tr, kt) in ent_rows {
        ent_spans.push(sp);
        ent_toks.push(tr);
        ent_k.push(kt);
        ent_sc.push(0.92);
    }
    doc.add(
        &Key::DEFAULT,
        Entities { spans: ent_spans, tokens: ent_toks, kind: ent_k, kinds, score: ent_sc },
        Provenance::by("test:entities"),
    )
    .unwrap();

    // PII + PiiCandidates
    let mut custom_kinds = CustomKinds::new();
    let person_kind = custom_person.map(|_| custom_kinds.add("person").unwrap());
    let mut detectors = PiiDetectors::new();
    let det = detectors.add("test-pii", "1").unwrap();

    let mut raw_pii: Vec<(Span, PiiKind, &str, bool)> = Vec::new();
    for &(surf, kind, allowed_by_rule) in pii_items {
        let pos = text.find(surf).unwrap() as u32;
        raw_pii.push((Span::new(pos, pos + surf.len() as u32), kind, surf, allowed_by_rule));
    }
    if let (Some(p_surf), Some(pk)) = (custom_person, person_kind) {
        let pos = text.find(p_surf).unwrap() as u32;
        raw_pii.push((Span::new(pos, pos + p_surf.len() as u32), pk, p_surf, false));
    }
    raw_pii.sort_by(|a, b| {
        turbo_analysis_layers::mention_order(a.0.start, a.0.end, a.1)
            .cmp(&turbo_analysis_layers::mention_order(b.0.start, b.0.end, b.1))
    });

    let mut pii = Pii::with_tables(ViewId::SOURCE, custom_kinds.clone(), detectors.clone());
    let mut cands = PiiCandidates::with_tables(ViewId::SOURCE, custom_kinds, detectors);
    let ev = [PiiEvidence::Shape];

    for (sp, kind, surf, allowed_by_rule) in raw_pii {
        if allowed_by_rule {
            cands.push(PiiCandidate {
                span: sp,
                kind,
                detector: det,
                evidence: &ev,
                score: None,
                disposition: PiiDisposition::AllowedByRule { scope: AllowScope::Global, rule: AllowRule::Term(0) },
            });
        } else {
            let m_ix: Ix<Pii> =
                pii.push(PiiMention { span: sp, kind, detector: det, evidence: &ev, score: None, normalized: surf });
            cands.push(PiiCandidate {
                span: sp,
                kind,
                detector: det,
                evidence: &ev,
                score: None,
                disposition: PiiDisposition::Kept { mention: m_ix },
            });
        }
    }

    doc.add(&Key::DEFAULT, pii, Provenance::by("test:pii")).unwrap();
    doc.add(
        &Key::DEFAULT,
        cands,
        Provenance {
            annotator: "test:pii-candidates",
            version: "1",
            config: 0,
            model: None,
            execution: None,
            reads: vec![Key::<Pii>::DEFAULT.id()],
            on: vec![Key::<Pii>::DEFAULT.id()],
        },
    )
    .unwrap();
    doc
}

#[test]
fn pii_filter_enforces_defaults_allow_rules_permission_refs_and_propagates_tags() {
    // Turning off global PII filter or per-kind PII filter without permission_ref is refused by field name.
    let err_global = PiiFilterConfig { enabled: false, global_permission_ref: None, allowed_kinds: Vec::new() }
        .validate()
        .unwrap_err();
    assert_eq!(
        err_global,
        TrainerError::PiiPermissionRequired { kind: "*".into(), field: "pii_filter.global_permission_ref" }
    );

    let err_kind = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "   ")],
    }
    .validate()
    .unwrap_err();
    assert_eq!(
        err_kind,
        TrainerError::PiiPermissionRequired { kind: "person".into(), field: "pii_filter.allowed_kinds.permission_ref" }
    );

    // Sentence 1 has a clean term ("harmonic filter") and an allow-rule-exempt city ("Springfield").
    // Sentence 2 has an opted-in custom PII kind ("Nikola Tesla" -> "person") and a clean term ("harmonic filter"),
    // while Sentence 3 has blocked email + phone PII ("ops@grid.example.com", "+1-415-555-0199").
    let text1 = "A harmonic filter stabilizes substation feeders in Springfield. Nikola Tesla designed early polyphase alternators. Contact ops@grid.example.com or +1-415-555-0199 around harmonic filter bays.";
    let text2 = "Each harmonic filter attenuates inverter switching harmonics near Springfield. Nikola Tesla pioneered rotating magnetic field machines. Email ops@grid.example.com for harmonic filter logs.";

    let doc1 = build_pii_test_doc(
        text1,
        &[
            ("harmonic filter", "CONCEPT"),
            ("Springfield", "LOCATION"),
            ("Nikola Tesla", "PERSON"),
            ("ops@grid.example.com", "CONCEPT"),
        ],
        &[
            ("Springfield", PiiKind::City, true), // AllowedByRule!
            ("ops@grid.example.com", PiiKind::Email, false),
            ("+1-415-555-0199", PiiKind::Phone, false),
        ],
        Some("Nikola Tesla"),
    );
    let doc2 = build_pii_test_doc(
        text2,
        &[
            ("harmonic filter", "CONCEPT"),
            ("Springfield", "LOCATION"),
            ("Nikola Tesla", "PERSON"),
            ("ops@grid.example.com", "CONCEPT"),
        ],
        &[("Springfield", PiiKind::City, true), ("ops@grid.example.com", PiiKind::Email, false)],
        Some("Nikola Tesla"),
    );

    // 1. Default PII filter: email, phone, and person are strictly excluded; allow-rule Springfield is kept!
    let mut default_store = VocabularyEvidenceStore::with_default_pii_filter();
    default_store.ingest_document("d1", &doc1).unwrap();
    default_store.ingest_document("d2", &doc2).unwrap();

    assert!(default_store.get(&TermEvidenceKey::new("ops@grid.example.com", "en")).is_none());
    assert!(default_store.get(&TermEvidenceKey::new("nikola tesla", "en")).is_none());

    let springfield = default_store.get(&TermEvidenceKey::new("springfield", "en")).expect("AllowedByRule span kept");
    assert!(springfield.pii_tags.is_empty(), "allow-rule span carries no PiiTag");

    let hf = default_store.get(&TermEvidenceKey::new("harmonic filter", "en")).expect("clean term kept");
    let ctx_text = &hf.best_context.as_ref().expect("clean sentence kept").sentence;
    assert!(
        !ctx_text.contains("ops@grid.example.com") && !ctx_text.contains("555-0199"),
        "sentences overlapping blocked PII must never be saved as context: {ctx_text}"
    );

    // 2. Opt out `person` with explicit consent reference while keeping `email` and `phone` filtered!
    let pii_cfg = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "policy:historical-inventors-v2")],
    };
    let mut custom_store = VocabularyEvidenceStore::new(pii_cfg.clone()).unwrap();
    custom_store.ingest_document("d1", &doc1).unwrap();
    custom_store.ingest_document("d2", &doc2).unwrap();

    assert!(custom_store.get(&TermEvidenceKey::new("ops@grid.example.com", "en")).is_none(), "email still filtered");
    let tesla_entry = custom_store.get(&TermEvidenceKey::new("nikola tesla", "en")).expect("opted-in person captured");
    let expected_tag = PiiTag::new("person", "policy:historical-inventors-v2");
    assert_eq!(tesla_entry.pii_tags, vec![expected_tag.clone()]);

    let mut encoder = open_test_encoder();
    let cfg = TrainerConfig {
        scheme_id: "https://vocab.example.org/grid#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 10,
        ..TrainerConfig::default()
    };
    let (revision, _) =
        OntologyTrainer::train(&cfg, &custom_store.snapshot(), None, &mut encoder).expect("train succeeds");
    assert_eq!(revision.pii_filter, pii_cfg.normalized().unwrap(), "trainer run records PII filter settings");

    let tesla_concept = revision
        .proposed_concepts()
        .find(|c| c.pref_labels.iter().any(|l| l.text == "Nikola Tesla"))
        .expect("Nikola Tesla proposed");
    assert_eq!(tesla_concept.pii_tags, vec![expected_tag.clone()]);
    assert_eq!(tesla_concept.pref_labels[0].pii_tags, vec![expected_tag.clone()]);
    assert_eq!(tesla_concept.definitions[0].pii_tags, vec![expected_tag]);
}

#[test]
fn trainer_config_refuses_out_of_range_values_by_exact_field_name() {
    let cases: Vec<(TrainerConfig, &'static str)> = vec![
        (TrainerConfig { scheme_id: "not-an-iri".into(), ..Default::default() }, "scheme_id"),
        (TrainerConfig { scheme_namespace: Some(" bad ".into()), ..Default::default() }, "scheme_namespace"),
        (TrainerConfig { revision_id: Some("   ".into()), ..Default::default() }, "revision_id"),
        (TrainerConfig { scheme_label: Some("".into()), ..Default::default() }, "scheme_label"),
        (TrainerConfig { min_term_count: 0, ..Default::default() }, "min_term_count"),
        (TrainerConfig { min_doc_frequency: 0, ..Default::default() }, "min_doc_frequency"),
        (TrainerConfig { min_term_count: 1, min_doc_frequency: 3, ..Default::default() }, "min_term_count"),
        (TrainerConfig { max_proposals: 0, ..Default::default() }, "max_proposals"),
        (TrainerConfig { max_proposals: 99_999, ..Default::default() }, "max_proposals"),
        (TrainerConfig { existing_link_threshold: 0.0, ..Default::default() }, "existing_link_threshold"),
        (TrainerConfig { existing_link_threshold: 1.2, ..Default::default() }, "existing_link_threshold"),
        (TrainerConfig { cluster_similarity_threshold: -0.1, ..Default::default() }, "cluster_similarity_threshold"),
        (TrainerConfig { broader_similarity_threshold: 1.5, ..Default::default() }, "broader_similarity_threshold"),
    ];

    for (bad_cfg, expected_field) in cases {
        match bad_cfg.validate() {
            Err(TrainerError::InvalidConfig { field, .. }) => assert_eq!(field, expected_field),
            other => panic!("expected InvalidConfig for `{expected_field}`, got {other:?}"),
        }
    }
}

#[test]
fn binary_snapshot_round_trip_and_incremental_stream_updates_without_rereading() {
    let tmp = TempDir::new("tevs-incremental");
    let snap_path = tmp.path().join("evidence.tevs");

    // Batch 1: "synchrophasor gateway" appears in only 1 document (below min_doc_frequency = 2).
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    let d1 = Document::new("The synchrophasor gateway aggregates substation phasor packets.");
    store.ingest_document("batch1-doc1", &d1).unwrap();
    let v1 = store.snapshot_version();
    assert_eq!(v1, 1);

    store.save_to_path(&snap_path).unwrap();
    let raw_bytes = std::fs::read(&snap_path).unwrap();
    assert!(VocabularyEvidenceStore::decode_snapshot(&raw_bytes[..5]).is_err(), "truncated bytes refused");
    let mut trailing = raw_bytes.clone();
    trailing.push(0xFF);
    assert!(VocabularyEvidenceStore::decode_snapshot(&trailing).is_err(), "trailing bytes refused");

    // Reload store from disk and run trainer at snapshot v1: 0 proposals yet.
    let mut restored = VocabularyEvidenceStore::load_from_path(&snap_path).unwrap();
    assert_eq!(restored.snapshot_version(), v1);
    let mut encoder = open_test_encoder();
    let cfg = TrainerConfig {
        scheme_id: "https://vocab.example.org/grid#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 10,
        ..TrainerConfig::default()
    };
    let (rev1, _) = OntologyTrainer::train(&cfg, &restored.snapshot(), None, &mut encoder).unwrap();
    assert_eq!(rev1.snapshot_version, v1);
    assert_eq!(rev1.proposed_concepts().count(), 0);

    // Batch 2 arrives incrementally (without re-reading d1!): "synchrophasor gateway" reaches df = 2.
    let d2 = Document::new("A redundant synchrophasor gateway streams telemetry over optical fiber.");
    restored.ingest_document("batch2-doc2", &d2).unwrap();
    let v2 = restored.snapshot_version();
    assert!(v2 > v1);

    let (rev2, _) = OntologyTrainer::train(&cfg, &restored.snapshot(), Some(&rev1), &mut encoder).unwrap();
    assert_eq!(rev2.snapshot_version, v2);
    assert_eq!(rev2.parent_revision_id.as_deref(), Some(rev1.revision_id.as_str()));
    assert!(
        rev2.proposed_concepts()
            .any(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("synchrophasor gateway"))),
        "incremental batch 2 must propose 'synchrophasor gateway' once df crosses 2"
    );

    // Mark the proposed concept as Rejected in an intermediate review revision and verify a subsequent run does not re-propose it.
    let mut reviewed = rev2.clone();
    reviewed.revision_id = "rev-reviewed-v2".into();
    for c in &mut reviewed.concepts {
        if c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("synchrophasor gateway")) {
            c.status = ConceptStatus::Rejected;
        }
    }
    let (rev3, _) = OntologyTrainer::train(&cfg, &restored.snapshot(), Some(&reviewed), &mut encoder).unwrap();
    assert!(
        !rev3
            .proposed_concepts()
            .any(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("synchrophasor gateway"))),
        "rejected concept must not be re-proposed in later revisions"
    );
}
