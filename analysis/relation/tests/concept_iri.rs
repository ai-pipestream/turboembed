//! Concept IRI and scheme validation, domain/range concept-IRI matching, and
//! `DocumentGraph` round-tripping for `ZeroShotRelationAnnotator`, `Relations`,
//! `Edges<Entities, Entities>`, and `Evidence<Relations>`.

use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{
    Analyzer, Document, Edges, Evidence, EvidenceStep, Ix, IxRange, Key, Provenance, Span, Spans, Tag, TagConcept,
    TagSet, ViewId,
};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_relation::export::codecs;
use turbo_relation::{
    LexicalRelationScorer, RelationError, RelationLabel, Relations, ZeroShotRelationAnnotator, ZeroShotRelationConfig,
};

#[test]
fn relation_labels_validate_concept_iris_and_schemes() {
    for bad_iri in ["", "relative", "/foo/bar", "http://bad host/x", "https://example.org/%ZZ", "https://ex.org/\x07"] {
        let label = RelationLabel::new("founded").with_concept(Some(bad_iri), Some("onto"));
        let err = ZeroShotRelationAnnotator::new(ZeroShotRelationConfig::new(vec![label]), LexicalRelationScorer).err();
        assert!(
            matches!(err, Some(RelationError::InvalidIri { ref label, .. }) if label == "founded"),
            "{bad_iri}: {err:?}"
        );
    }
    let bad_scheme = RelationLabel::new("founded").with_concept(Some("https://example.org/onto#founded"), Some(" \n "));
    let err =
        ZeroShotRelationAnnotator::new(ZeroShotRelationConfig::new(vec![bad_scheme]), LexicalRelationScorer).err();
    assert!(matches!(err, Some(RelationError::InvalidScheme { ref label, .. }) if label == "founded"), "{err:?}");

    // Same (name, iri, scheme) is a duplicate; distinct (iri, scheme) with same name is allowed.
    let dup = vec![
        RelationLabel::new("part of").with_concept(Some("http://purl.obolibrary.org/obo/BFO_0000050"), Some("bfo")),
        RelationLabel::new("part of").with_concept(Some("http://purl.obolibrary.org/obo/BFO_0000050"), Some("bfo")),
    ];
    assert_eq!(
        ZeroShotRelationAnnotator::new(ZeroShotRelationConfig::new(dup), LexicalRelationScorer).err(),
        Some(RelationError::DuplicateLabel("part of".into()))
    );
}

fn equipment_doc() -> Document {
    // Two entities both have surface kind "Pump" under different schemes, plus "Motor".
    // Words between entity 0 and 2 and between entity 1 and 2 carry "drives".
    let text = "Alpha drives Rotor. Beta drives Rotor.";
    let mut doc = Document::new(text);
    let tok_ranges = [(0, 5), (6, 12), (13, 18), (18, 19), (20, 24), (25, 31), (32, 37), (37, 38)];
    let mut tok_spans = Spans::new(ViewId::SOURCE);
    for &(a, b) in &tok_ranges {
        tok_spans.push(Span::new(a, b));
    }
    let mut sent_spans = Spans::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, 19));
    sent_spans.push(Span::new(20, 38));

    let ent_kinds = TagSet::try_with_concepts(
        "ner",
        &["Pump", "Pump", "Motor"],
        vec![
            TagConcept::new(Some("https://data.15926.org/rdl/RDS416834"), Some("iso-15926")),
            TagConcept::new(Some("http://example.org/iec#Pump"), Some("iec-61987")),
            TagConcept::new(Some("https://example.org/equip/Motor"), Some("equip")),
        ],
    )
    .unwrap();
    let mut ent_spans = Spans::new(ViewId::SOURCE);
    for &(a, b) in &[(0, 5), (13, 18), (20, 24), (32, 37)] {
        ent_spans.push(Span::new(a, b));
    }
    let entities = Entities {
        spans: ent_spans,
        tokens: vec![IxRange::new(0, 1), IxRange::new(2, 3), IxRange::new(4, 5), IxRange::new(6, 7)],
        kind: vec![Tag(0), Tag(2), Tag(1), Tag(2)],
        kinds: ent_kinds,
        score: vec![1.0; 4],
    };
    let mut ent_p = Provenance::by("test:entities");
    ent_p.reads.push(Key::<Tokens>::DEFAULT.id());
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test:tokens")).unwrap();
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();
    doc.add(&Key::DEFAULT, entities, ent_p).unwrap();
    doc
}

#[test]
fn zero_shot_relations_match_domain_by_entity_iri_and_propagate_concepts_across_schemes() {
    let doc = equipment_doc();

    // Two relation labels share surface name "drives", one restricted by ISO Pump IRI and one by IEC Pump IRI.
    let iso_drives = RelationLabel {
        domain: Some(vec!["https://data.15926.org/rdl/RDS416834".into()]),
        range: Some(vec!["https://example.org/equip/Motor".into()]),
        ..RelationLabel::new("drives").with_concept(Some("https://data.15926.org/rdl/drives"), Some("iso-15926"))
    };
    let iec_drives = RelationLabel {
        domain: Some(vec!["http://example.org/iec#Pump".into()]),
        range: Some(vec!["Motor".into()]),
        ..RelationLabel::new("drives").with_concept(Some("http://example.org/iec#drives"), Some("iec-61987"))
    };
    let annotator = ZeroShotRelationAnnotator::new(
        ZeroShotRelationConfig::new(vec![iso_drives, iec_drives]),
        LexicalRelationScorer,
    )
    .unwrap();
    let analyzer = Analyzer::builder()
        .given(Key::<Entities>::DEFAULT)
        .given(Key::<Sentences>::DEFAULT)
        .add(annotator)
        .step(EvidenceStep::new(Key::<Relations>::DEFAULT))
        .build()
        .unwrap();
    let mut docs = vec![doc];
    for r in analyzer.run(&mut docs) {
        r.unwrap();
    }
    let doc = docs.pop().unwrap();

    let rels = doc.get::<Relations>().unwrap();
    assert_eq!(rels.subject.len(), 2);
    assert_eq!((rels.subject[0].get(), rels.object[0].get()), (0, 1));
    assert_eq!(rels.kinds.label(rels.kind[0]), "drives");
    assert_eq!(rels.iri(Ix::new(0)), Some("https://data.15926.org/rdl/drives"));
    assert_eq!(rels.scheme(Ix::new(0)), Some("iso-15926"));

    assert_eq!((rels.subject[1].get(), rels.object[1].get()), (2, 3));
    assert_eq!(rels.kinds.label(rels.kind[1]), "drives");
    assert_eq!(rels.iri(Ix::new(1)), Some("http://example.org/iec#drives"));
    assert_eq!(rels.scheme(Ix::new(1)), Some("iec-61987"));

    let edges = doc.get::<Edges<Entities, Entities>>().unwrap();
    assert_eq!(edges.kinds.iri(edges.kind[0]), Some("https://data.15926.org/rdl/drives"));
    assert_eq!(edges.kinds.iri(edges.kind[1]), Some("http://example.org/iec#drives"));

    let ev = doc.get::<Evidence<Relations>>().unwrap();
    ev.verify(&doc).unwrap();
    assert_eq!(ev.iri_of(0), Some("https://data.15926.org/rdl/drives"));
    assert_eq!(ev.scheme_of(0), Some("iso-15926"));
    assert_eq!(ev.iri_of(1), Some("http://example.org/iec#drives"));
    assert_eq!(ev.scheme_of(1), Some("iec-61987"));

    let reg = codecs();
    let bytes = export(&doc, &reg).unwrap().to_bytes().unwrap();
    let restored = import(&DocumentGraph::from_bytes(&bytes).unwrap(), &reg).unwrap();
    let got_rels = restored.get::<Relations>().unwrap();
    assert_eq!(got_rels.iri(Ix::new(0)), Some("https://data.15926.org/rdl/drives"));
    assert_eq!(got_rels.scheme(Ix::new(0)), Some("iso-15926"));
    assert_eq!(got_rels.iri(Ix::new(1)), Some("http://example.org/iec#drives"));
    assert_eq!(got_rels.scheme(Ix::new(1)), Some("iec-61987"));
    let got_ev = restored.get::<Evidence<Relations>>().unwrap();
    got_ev.verify(&restored).unwrap();
    assert_eq!(got_ev.iri_of(0), Some("https://data.15926.org/rdl/drives"));
    assert_eq!(got_ev.iri_of(1), Some("http://example.org/iec#drives"));
}
