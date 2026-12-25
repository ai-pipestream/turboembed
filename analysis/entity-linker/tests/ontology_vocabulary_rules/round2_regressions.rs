//! Round 2 regression tests for seeded PII `DecisionEvidence` and `PiiTag`
//! sanitization, `DocumentEntities` fallback PII guard and representative
//! `EvidencePointer.span` alignment, and unified adjectival-copula / interior-verb
//! syntax filtering.

use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{
    ConsolidatedMention, Dependencies, DocumentEntities, DocumentEntity, EntityRelation, PhraseChunks, PiiKind,
    PosTags, Sentences, SyntacticRoleCounts, Tokens,
};
use turbo_entity_linker::vocabulary_capture::{
    ConceptStatus, DecisionEvidence, DecisionKind, EvidencePointer, ExtractiveDefinition, LocalizedLabel,
    OntologyConcept, OntologyRevision, OntologySchemeHeader, OntologyTrainer, PiiFilterConfig, PiiKindPolicy, PiiTag,
    TermEvidenceKey, TrainerConfig, VocabularyEvidenceStore,
};

use super::{build_pii_test_doc, open_test_encoder};

fn make_evidence(
    decision: DecisionKind,
    subject_iri: &str,
    value: &str,
    folded_key: &str,
    doc_id: &str,
    span: Span,
    detail: &str,
) -> DecisionEvidence {
    DecisionEvidence {
        decision,
        subject_iri: subject_iri.to_owned(),
        value: value.to_owned(),
        source_layer: "turbo:entities".to_owned(),
        evidence_key: TermEvidenceKey::new(folded_key, "en"),
        term_count: 2,
        doc_frequency: 2,
        score: 0.88,
        pointers: vec![EvidencePointer { doc_id: doc_id.to_owned(), span }],
        detail: detail.to_owned(),
    }
}

fn build_opt_in_seed_fixture(t1: &str, snap_ver: u64, opt_in_both: PiiFilterConfig) -> OntologyRevision {
    let city_v1 = PiiTag::new("city", "consent-city-v1");
    let person_v1 = PiiTag::new("person", "consent-person-v1");
    let ns = "https://vocab.example.org/grid#";
    let (alice_iri, bob_iri) = (format!("{ns}AliceSmith"), format!("{ns}BobOperator"));
    let (solar_iri, string_iri) = (format!("{ns}SolarInverter"), format!("{ns}StringInverter"));

    let solar = OntologyConcept {
        iri: solar_iri.clone(),
        status: ConceptStatus::Accepted,
        pref_labels: vec![LocalizedLabel { text: "Solar inverter".into(), lang: "en".into(), pii_tags: Vec::new() }],
        alt_labels: vec![LocalizedLabel {
            text: "Alice unit".into(),
            lang: "en".into(),
            pii_tags: vec![person_v1.clone()],
        }],
        hidden_labels: Vec::new(),
        definitions: Vec::new(),
        broader: Vec::new(),
        narrower: vec![alice_iri.clone()],
        related: Vec::new(),
        entity_kinds: Vec::new(),
        categories: Vec::new(),
        first_seen_epoch_day: None,
        last_seen_epoch_day: None,
        pii_tags: vec![person_v1.clone()],
        evidence: vec![make_evidence(
            DecisionKind::ExistingConceptAltLabel,
            &solar_iri,
            "Alice unit",
            "alice unit",
            "doc-both-1",
            Span::new(0, 10),
            "high_confidence_link_to_existing_concept",
        )],
    };
    let string_inv = OntologyConcept {
        iri: string_iri.clone(),
        status: ConceptStatus::Proposed,
        pref_labels: vec![LocalizedLabel { text: "String inverter".into(), lang: "en".into(), pii_tags: Vec::new() }],
        alt_labels: vec![LocalizedLabel {
            text: "Alice inverter".into(),
            lang: "en".into(),
            pii_tags: vec![person_v1.clone()],
        }],
        hidden_labels: Vec::new(),
        definitions: vec![
            ExtractiveDefinition {
                text: "A string inverter converts DC solar array output into AC power.".into(),
                lang: "en".into(),
                source_doc_id: "doc-clean-0".into(),
                source_span: Span::new(0, 63),
                pii_tags: Vec::new(),
            },
            ExtractiveDefinition {
                text: t1.to_owned(),
                lang: "en".into(),
                source_doc_id: "doc-both-1".into(),
                source_span: Span::new(0, t1.len() as u32),
                pii_tags: vec![city_v1.clone(), person_v1.clone()],
            },
        ],
        broader: vec![alice_iri.clone()],
        narrower: Vec::new(),
        related: vec![bob_iri.clone()],
        entity_kinds: vec!["CONCEPT".into()],
        categories: Vec::new(),
        first_seen_epoch_day: None,
        last_seen_epoch_day: None,
        pii_tags: vec![city_v1, person_v1.clone()],
        evidence: vec![
            make_evidence(
                DecisionKind::ProposeConcept,
                &string_iri,
                "String inverter",
                "string inverter",
                "doc-both-1",
                Span::new(2, 17),
                "cluster_members=2",
            ),
            make_evidence(
                DecisionKind::PreferredLabel,
                &string_iri,
                "String inverter",
                "string inverter",
                "doc-both-1",
                Span::new(2, 17),
                "highest_weighted_nominal_surface",
            ),
            make_evidence(
                DecisionKind::AlternativeLabel,
                &string_iri,
                "Alice inverter",
                "alice inverter",
                "doc-both-1",
                Span::new(63, 74),
                "cluster_variant_surface (member=alice inverter)",
            ),
            make_evidence(
                DecisionKind::Definition,
                &string_iri,
                "doc-clean-0",
                "string inverter",
                "doc-clean-0",
                Span::new(0, 63),
                "extractive_context_sentence",
            ),
            make_evidence(
                DecisionKind::Definition,
                &string_iri,
                "doc-both-1",
                "string inverter",
                "doc-both-1",
                Span::new(0, t1.len() as u32),
                "extractive_context_sentence",
            ),
            make_evidence(
                DecisionKind::BroaderLink,
                &string_iri,
                &alice_iri,
                "string inverter",
                "doc-both-1",
                Span::new(2, 17),
                "copula_predicate: Alice Smith",
            ),
            make_evidence(
                DecisionKind::RelatedLink,
                &string_iri,
                &bob_iri,
                "string inverter",
                "doc-both-1",
                Span::new(2, 17),
                "relation(inspected_by): Bob Operator",
            ),
        ],
    };
    let alice = OntologyConcept {
        iri: alice_iri.clone(),
        status: ConceptStatus::Proposed,
        pref_labels: vec![LocalizedLabel {
            text: "Alice Smith".into(),
            lang: "en".into(),
            pii_tags: vec![person_v1.clone()],
        }],
        alt_labels: Vec::new(),
        hidden_labels: Vec::new(),
        definitions: Vec::new(),
        broader: vec![solar_iri],
        narrower: Vec::new(),
        related: Vec::new(),
        entity_kinds: vec!["PERSON".into()],
        categories: Vec::new(),
        first_seen_epoch_day: None,
        last_seen_epoch_day: None,
        pii_tags: vec![person_v1.clone()],
        evidence: vec![make_evidence(
            DecisionKind::ProposeConcept,
            &alice_iri,
            "Alice Smith",
            "alice smith",
            "doc-both-1",
            Span::new(63, 74),
            "cluster_members=1",
        )],
    };
    let bob = OntologyConcept {
        iri: bob_iri,
        status: ConceptStatus::Accepted,
        pref_labels: vec![LocalizedLabel { text: "Bob Operator".into(), lang: "en".into(), pii_tags: Vec::new() }],
        alt_labels: Vec::new(),
        hidden_labels: Vec::new(),
        definitions: Vec::new(),
        broader: Vec::new(),
        narrower: Vec::new(),
        related: Vec::new(),
        entity_kinds: Vec::new(),
        categories: Vec::new(),
        first_seen_epoch_day: None,
        last_seen_epoch_day: None,
        pii_tags: vec![person_v1],
        evidence: Vec::new(),
    };

    OntologyRevision {
        revision_id: "rev-opt-in-v1".into(),
        parent_revision_id: None,
        snapshot_version: snap_ver,
        pii_filter: opt_in_both,
        scheme: OntologySchemeHeader {
            scheme_id: "https://vocab.example.org/grid#Scheme".into(),
            namespace: ns.into(),
            pref_labels: vec![LocalizedLabel { text: "Grid Scheme".into(), lang: "en".into(), pii_tags: Vec::new() }],
            categories: Vec::new(),
            first_seen_epoch_day: None,
            last_seen_epoch_day: None,
        },
        concepts: vec![solar, string_inv, alice, bob],
    }
}

#[test]
fn sanitize_seed_concepts_scrubs_disallowed_decision_evidence_ghost_pii_tags_and_concept_only_pii() {
    let opt_in_both = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![
            PiiKindPolicy::new("city", "consent-city-v1"),
            PiiKindPolicy::new("person", "consent-person-v1"),
        ],
    };
    let mut store = VocabularyEvidenceStore::new(opt_in_both.clone()).unwrap();
    let t1 = "A string inverter in Phoenix is a power converter inspected by Alice Smith.";
    let t2 = "A string inverter in Phoenix is a grid converter reviewed by Alice Smith.";
    for (id, t) in [("doc-both-1", t1), ("doc-both-2", t2)] {
        let doc = build_pii_test_doc(
            t,
            &[("string inverter", "CONCEPT"), ("Phoenix", "LOCATION"), ("Alice Smith", "PERSON")],
            &[("Phoenix", PiiKind::City, false)],
            Some("Alice Smith"),
        );
        store.ingest_document(id, &doc).unwrap();
    }

    let seed = build_opt_in_seed_fixture(t1, store.snapshot_version(), opt_in_both);
    store
        .set_pii_filter(PiiFilterConfig {
            enabled: true,
            global_permission_ref: None,
            allowed_kinds: vec![PiiKindPolicy::new("city", "consent-city-v2")],
        })
        .unwrap();

    let mut encoder = open_test_encoder();
    let cfg = TrainerConfig {
        scheme_id: "https://vocab.example.org/grid#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 10,
        ..TrainerConfig::default()
    };
    let (rev, _) = OntologyTrainer::train(&cfg, &store.snapshot(), Some(&seed), &mut encoder).unwrap();

    assert!(!rev.concepts.iter().any(|c| c.iri.contains("Alice") || c.iri.contains("Bob")));
    let phoenix = rev
        .concepts
        .iter()
        .find(|c| c.pref_labels.iter().any(|l| l.text == "Phoenix"))
        .expect("Phoenix remains allowed");
    assert_eq!(phoenix.pii_tags, vec![PiiTag::new("city", "consent-city-v2")]);

    let solar =
        rev.concepts.iter().find(|c| c.iri == "https://vocab.example.org/grid#SolarInverter").expect("SolarInverter");
    assert!(solar.alt_labels.is_empty() && solar.pii_tags.is_empty() && solar.evidence.is_empty());

    let si =
        rev.concepts.iter().find(|c| c.iri == "https://vocab.example.org/grid#StringInverter").expect("StringInverter");
    assert!(si.alt_labels.is_empty() && si.broader.is_empty() && si.related.is_empty());
    assert_eq!(si.definitions.len(), 1);
    assert_eq!(si.definitions[0].source_doc_id, "doc-clean-0");
    assert!(si.pii_tags.is_empty(), "ghost city PiiTag from dropped [city, person] definition must not survive");
    assert_eq!(si.evidence.iter().filter(|e| e.decision == DecisionKind::Definition).count(), 1);
    for c in &rev.concepts {
        for ev in &c.evidence {
            assert!(
                !ev.value.contains("Alice")
                    && !ev.value.contains("Bob")
                    && !ev.value.contains("doc-both-1")
                    && !ev.detail.contains("Alice")
                    && !ev.detail.contains("Bob")
                    && !ev.evidence_key.folded_surface.contains("alice"),
                "disallowed PII leaked in DecisionEvidence: {ev:?}"
            );
        }
    }
}

fn consolidated_entity(name: &str, kind: &str, first: Span, rep: Span) -> DocumentEntity {
    DocumentEntity {
        canonical_name: name.into(),
        kind: kind.into(),
        kb_id: None,
        geo_coord: None,
        country_code: None,
        mentions: vec![
            ConsolidatedMention { span: first, entity: None, is_representative: false, role: None },
            ConsolidatedMention { span: rep, entity: None, is_representative: true, role: None },
        ]
        .into(),
        role_counts: SyntacticRoleCounts::default(),
        mean_sentiment: 0.0,
        sentiment_mentions: 0,
        confidence: 0.94,
    }
}

#[test]
fn document_entities_fallback_evaluates_pii_and_aligns_pointer_on_emitted_mention() {
    let text = "The engineer commissioned it at dawn. Alice Smith regulates a string inverter near the feeder. That unit stabilizes a microgrid feeder.";
    let mut doc = build_pii_test_doc(text, &[], &[], Some("Alice Smith"));
    let span_of = |needle: &str| -> Span {
        let start = text.find(needle).unwrap() as u32;
        Span::new(start, start + needle.len() as u32)
    };

    let mut doc_ents = DocumentEntities::new(ViewId::SOURCE);
    doc_ents.entities = vec![
        consolidated_entity("Alice Smith", "PERSON", span_of("The engineer"), span_of("Alice Smith")),
        consolidated_entity("string inverter", "CONCEPT", span_of("it"), span_of("a string inverter")),
        consolidated_entity("microgrid feeder", "CONCEPT", span_of("the feeder"), span_of("a microgrid feeder")),
    ];
    doc_ents.relations = vec![
        EntityRelation { subject: 0, object: 1, kind: "regulates".into(), score: 0.91, support: 1 },
        EntityRelation { subject: 1, object: 0, kind: "operated_by".into(), score: 0.89, support: 1 },
        EntityRelation { subject: 1, object: 2, kind: "stabilizes".into(), score: 0.93, support: 1 },
    ];
    doc.add(&Key::DEFAULT, doc_ents, Provenance::by("test:document-entities")).unwrap();

    let mut default_store = VocabularyEvidenceStore::with_default_pii_filter();
    default_store.ingest_document("doc-ents-pii", &doc).unwrap();
    assert!(default_store.get(&TermEvidenceKey::new("alice smith", "en")).is_none());
    let si = default_store.get(&TermEvidenceKey::new("string inverter", "en")).expect("clean relation recorded");
    assert!(!si.relations.iter().any(|r| r.target_folded.contains("alice")));
    assert_eq!(si.relations.len(), 1);
    assert_eq!(&text[si.relations[0].pointer.span.range()], "string inverter");

    let mut opt_store = VocabularyEvidenceStore::new(PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "consent:staff-2026")],
    })
    .unwrap();
    opt_store.ingest_document("doc-ents-opt", &doc).unwrap();
    let alice = opt_store.get(&TermEvidenceKey::new("alice smith", "en")).expect("opted-in Alice Smith recorded");
    assert_eq!(alice.pii_tags, vec![PiiTag::new("person", "consent:staff-2026")]);
    assert_eq!(&text[alice.relations[0].pointer.span.range()], "Alice Smith");
}

#[test]
fn adjectival_copula_emits_no_broader_cue_and_interior_verb_chunk_is_rejected_on_document_path() {
    let text = "A string inverter is modular. Busbar converts voltage.";
    let mut doc = Document::new(text);
    let mut sents = Spans::<Sentences>::new(ViewId::SOURCE);
    sents.push(Span::new(0, 29));
    sents.push(Span::new(30, text.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sents }, Provenance::by("test:sentences")).unwrap();

    let toks_spec = [
        ("A", "DET", Some(2usize), "det", 0u32),
        ("string", "NOUN", Some(2), "compound", 0),
        ("inverter", "NOUN", Some(4), "nsubj", 0),
        ("is", "AUX", Some(4), "cop", 0),
        ("modular", "ADJ", None, "root", 0),
        ("Busbar", "NOUN", Some(6), "nsubj", 1),
        ("converts", "VERB", None, "root", 1),
        ("voltage", "NOUN", Some(6), "obj", 1),
    ];
    let upos = TagSet::new("upos", &["DET", "NOUN", "AUX", "ADJ", "VERB"]);
    let ud = TagSet::new("ud", &["det", "compound", "nsubj", "cop", "root", "obj"]);
    let (mut tsp, mut tsents, mut ptags, mut heads, mut rels) =
        (Spans::<Tokens>::new(ViewId::SOURCE), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut from = 0usize;
    for (w, p, h, r, s_ix) in toks_spec {
        let s = from + text[from..].find(w).unwrap();
        let e = s + w.len();
        from = e;
        tsp.push(Span::new(s as u32, e as u32));
        tsents.push(Ix::new(s_ix));
        ptags.push(upos.tag(p).unwrap());
        heads.push(h.map(|idx| Ix::new(idx as u32)));
        rels.push(ud.tag(r).unwrap());
    }
    let tok_id = Key::<Tokens>::DEFAULT.id();
    doc.add(&Key::DEFAULT, Tokens { spans: tsp, sentence: Some(tsents) }, Provenance::by("test:tokens")).unwrap();
    let prov = |name: &'static str| Provenance {
        annotator: name,
        version: "1",
        config: 0,
        model: None,
        execution: None,
        reads: vec![tok_id],
        on: vec![tok_id],
    };
    doc.add(&Key::DEFAULT, PosTags { tagset: upos, tags: ptags, prob: None }, prov("test:pos")).unwrap();
    doc.add(&Key::DEFAULT, Dependencies::<Tokens> { head: heads, relation: rels, relations: ud }, prov("test:deps"))
        .unwrap();

    let chunk_kinds = TagSet::new("chunks", &["NP"]);
    let mut pc_spans = Spans::<PhraseChunks>::new(ViewId::SOURCE);
    pc_spans.push(Span::new(2, 17));
    pc_spans.push(Span::new(30, 53));
    doc.add(
        &Key::DEFAULT,
        PhraseChunks {
            spans: pc_spans,
            tokens: vec![IxRange::new(1, 3), IxRange::new(5, 8)],
            kind: vec![chunk_kinds.tag("NP").unwrap(); 2],
            kinds: chunk_kinds,
        },
        Provenance::by("test:chunks"),
    )
    .unwrap();

    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    store.ingest_document("adj-cop-doc", &doc).unwrap();
    let si = store.get(&TermEvidenceKey::new("string inverter", "en")).expect("string inverter recorded");
    assert!(!si.broader_cues.iter().any(|c| c.target_folded == "modular"));
    assert!(store.get(&TermEvidenceKey::new("busbar converts voltage", "en")).is_none());
}
