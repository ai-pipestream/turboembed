//! Concept IRI and scheme propagation on `TagSet`, `Entities`,
//! `Edges<Entities, Entities>`, and `Evidence<Entities>`, including canonical
//! `DocumentGraph` binary round-trips and malformed-payload rejection.

use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{
    Document, Edge, Edges, Evidence, EvidenceStep, Ix, IxRange, Key, Layer, Provenance, Span, Spans, Tag, TagConcept,
    TagSet, ViewId,
};
use turbo_analysis_layers::Entities;
use turbo_analysis_layers::export::codecs;

fn sample_concepts() -> Vec<TagConcept> {
    vec![
        TagConcept::new(Some("https://data.15926.org/rdl/RDS416834"), Some("iso-15926")),
        TagConcept::new(Some("http://example.org/iec#Pump"), Some("iec-61987")),
        TagConcept::new(Some("urn:isbn:0451450523"), None::<&str>),
        TagConcept::default(),
    ]
}

fn sample_entities() -> Entities {
    let kinds = TagSet::try_with_concepts("ner", &["Pump", "Pump", "Book", "Plain"], sample_concepts()).unwrap();
    assert!(kinds.has_concepts());
    assert_eq!(kinds.tag_with_concept("Pump", Some("http://example.org/iec#Pump"), Some("iec-61987")), Some(Tag(1)));
    assert_eq!(
        kinds.tag_with_concept("Pump", Some("https://data.15926.org/rdl/RDS416834"), Some("iso-15926")),
        Some(Tag(0))
    );
    assert_eq!(kinds.tag_with_concept("Book", Some("urn:isbn:0451450523"), None), Some(Tag(2)));
    assert_eq!(kinds.tag_with_concept("Plain", None, None), Some(Tag(3)));

    let mut spans = Spans::new(ViewId::SOURCE);
    for &(a, b) in &[(0, 4), (5, 9), (10, 14), (15, 20)] {
        spans.push(Span::new(a, b));
    }
    Entities {
        spans,
        tokens: (0..4).map(|i| IxRange::new(i, i + 1)).collect(),
        kind: vec![Tag(0), Tag(1), Tag(2), Tag(3)],
        kinds,
        score: vec![0.9, 0.8, 0.7, 0.6],
    }
}

#[test]
fn entities_edges_and_evidence_round_trip_concepts_through_document_graph() {
    let mut doc = Document::new("Pump Pump Book Plain");
    let mut tok_spans = Spans::new(ViewId::SOURCE);
    for &(a, b) in &[(0, 4), (5, 9), (10, 14), (15, 20)] {
        tok_spans.push(Span::new(a, b));
    }
    doc.add(
        &Key::DEFAULT,
        turbo_analysis_layers::Tokens { spans: tok_spans, sentence: None },
        Provenance::by("test:tokens"),
    )
    .unwrap();

    let entities = sample_entities();
    let entity_hash = entities.content_hash();
    let mut ent_p = Provenance::by("test:entities");
    ent_p.reads.push(Key::<turbo_analysis_layers::Tokens>::DEFAULT.id());
    doc.add(&Key::<Entities>::DEFAULT, entities, ent_p).unwrap();

    let ev = EvidenceStep::new(Key::<Entities>::DEFAULT).build(&doc).unwrap();
    assert_eq!(ev.iri_of(0), Some("https://data.15926.org/rdl/RDS416834"));
    assert_eq!(ev.scheme_of(0), Some("iso-15926"));
    assert_eq!(ev.iri_of(1), Some("http://example.org/iec#Pump"));
    assert_eq!(ev.scheme_of(1), Some("iec-61987"));
    assert_eq!(ev.iri_of(2), Some("urn:isbn:0451450523"));
    assert_eq!(ev.scheme_of(2), None);
    assert_eq!(ev.iri_of(3), None);
    assert_eq!(ev.scheme_of(3), None);
    ev.verify(&doc).unwrap();
    let ev_hash = ev.content_hash();
    let mut ev_p = Provenance::by(EvidenceStep::<Entities>::ID);
    ev_p.reads.push(Key::<Entities>::DEFAULT.id());
    doc.add(&Key::<Evidence<Entities>>::DEFAULT, ev, ev_p).unwrap();

    let edge_kinds = TagSet::try_with_concepts(
        "links",
        &["connected", "connected"],
        vec![
            TagConcept::new(Some("https://example.org/rel/a"), Some("s1")),
            TagConcept::new(Some("https://example.org/rel/b"), Some("s2")),
        ],
    )
    .unwrap();
    let edges = Edges::<Entities, Entities>::new(
        edge_kinds,
        [Edge::new(Ix::new(0), Ix::new(1), Tag(0), 0.95), Edge::new(Ix::new(1), Ix::new(2), Tag(1), 0.85)],
    );
    let mut edge_p = Provenance::by("test:edges");
    edge_p.reads.push(Key::<Entities>::DEFAULT.id());
    doc.add(&Key::<Edges<Entities, Entities>>::DEFAULT, edges, edge_p).unwrap();

    let mut reg = codecs();
    reg.register::<Edges<Entities, Entities>>();
    let bytes = export(&doc, &reg).unwrap().to_bytes().unwrap();
    let restored = import(&DocumentGraph::from_bytes(&bytes).unwrap(), &reg).unwrap();

    let got_ent = restored.get::<Entities>().unwrap();
    assert_eq!(got_ent.content_hash(), entity_hash);
    assert_eq!(got_ent.iri(Ix::new(0)), Some("https://data.15926.org/rdl/RDS416834"));
    assert_eq!(got_ent.scheme(Ix::new(0)), Some("iso-15926"));
    assert_eq!(got_ent.iri(Ix::new(1)), Some("http://example.org/iec#Pump"));
    assert_eq!(got_ent.scheme(Ix::new(1)), Some("iec-61987"));
    assert_eq!(got_ent.iri(Ix::new(2)), Some("urn:isbn:0451450523"));
    assert_eq!(got_ent.scheme(Ix::new(2)), None);
    assert_eq!(got_ent.iri(Ix::new(3)), None);
    assert_eq!(got_ent.scheme(Ix::new(3)), None);

    let got_ev = restored.get::<Evidence<Entities>>().unwrap();
    got_ev.verify(&restored).unwrap();
    assert_eq!(got_ev.content_hash(), ev_hash);
    assert_eq!(got_ev.iri_of(1), Some("http://example.org/iec#Pump"));
    assert_eq!(got_ev.scheme_of(1), Some("iec-61987"));

    let got_edges = restored.get::<Edges<Entities, Entities>>().unwrap();
    assert_eq!(got_edges.kinds.iri(got_edges.kind[0]), Some("https://example.org/rel/a"));
    assert_eq!(got_edges.kinds.scheme(got_edges.kind[0]), Some("s1"));
    assert_eq!(got_edges.kinds.iri(got_edges.kind[1]), Some("https://example.org/rel/b"));
    assert_eq!(got_edges.kinds.scheme(got_edges.kind[1]), Some("s2"));
}

#[test]
fn concept_free_entities_reject_noncanonical_trailers_and_invalid_iris() {
    let mut doc = Document::new("Ann");
    let mut tok_spans = Spans::new(ViewId::SOURCE);
    tok_spans.push(Span::new(0, 3));
    doc.add(
        &Key::DEFAULT,
        turbo_analysis_layers::Tokens { spans: tok_spans, sentence: None },
        Provenance::by("test:tokens"),
    )
    .unwrap();
    let mut ent_spans = Spans::new(ViewId::SOURCE);
    ent_spans.push(Span::new(0, 3));
    let plain = Entities {
        spans: ent_spans,
        tokens: vec![IxRange::new(0, 1)],
        kind: vec![Tag(0)],
        kinds: TagSet::new("ner", &["person"]),
        score: vec![1.0],
    };
    let mut ent_p = Provenance::by("test:entities");
    ent_p.reads.push(Key::<turbo_analysis_layers::Tokens>::DEFAULT.id());
    doc.add(&Key::<Entities>::DEFAULT, plain, ent_p).unwrap();

    let reg = codecs();
    let mut graph = export(&doc, &reg).unwrap();
    // Appending an all-None concept table (`iri_flag=0, scheme_flag=0`) is non-canonical and refused.
    let body = graph.layers.iter_mut().find(|l| l.layer == "turbo:entities").unwrap().body.as_mut().unwrap();
    body.extend_from_slice(&[0u8, 0u8]);
    match import(&graph, &reg) {
        Err(err) => assert!(err.to_string().contains("empty trailing concept table"), "{err:?}"),
        Ok(_) => panic!("expected import failure for non-canonical empty concept block"),
    }

    // Appending a relative IRI in the trailing concept table is refused by RFC 3987 validation on import.
    let mut bad_graph = export(&doc, &reg).unwrap();
    let mut bad_trailer = turbo_analysis::export::Writer::new();
    bad_trailer.u8(1);
    bad_trailer.str("/relative").unwrap();
    bad_trailer.u8(0);
    bad_graph
        .layers
        .iter_mut()
        .find(|l| l.layer == "turbo:entities")
        .unwrap()
        .body
        .as_mut()
        .unwrap()
        .extend_from_slice(&bad_trailer.finish());
    match import(&bad_graph, &reg) {
        Err(err) => assert!(err.to_string().contains("IRI"), "{err:?}"),
        Ok(_) => panic!("expected import failure for relative IRI in trailing concept table"),
    }

    assert!(
        TagSet::try_with_concepts("bad", &["person"], vec![TagConcept::new(Some("/relative/path"), None::<&str>)])
            .is_err()
    );
    assert!(
        TagSet::try_with_concepts(
            "bad",
            &["person"],
            vec![TagConcept::new(Some("https://example.org/p"), Some("   "))],
        )
        .is_err()
    );
}
