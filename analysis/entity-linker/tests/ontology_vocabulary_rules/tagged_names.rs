//! A person's name an operator opted in stays on the concept that carries its
//! tag. A concept without a tag may link to that one, and nothing in it, its
//! evidence and its links included, says the name.

use turbo_analysis::{Edge, Edges, Ix, Key, Provenance, TagSet};
use turbo_analysis_layers::Entities;
use turbo_entity_linker::vocabulary_capture::{
    DecisionKind, OntologyConcept, OntologyRevision, OntologyTrainer, PiiFilterConfig, PiiKindPolicy, TrainerConfig,
    VocabularyEvidenceStore,
};

use super::{build_pii_test_doc, open_test_encoder};

const TEXTS: [&str; 2] = [
    "The Harbor substation feeds the old town. Its commissioning was signed by Alice Smith.",
    "The Harbor substation serves the port. The last inspection was led by Alice Smith.",
];

/// Trains on two documents that relate the substation to the person by `relation`.
fn trained(relation: &str) -> OntologyRevision {
    let filter = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "consent-v1")],
    };
    let mut store = VocabularyEvidenceStore::new(filter).unwrap();
    for (i, text) in TEXTS.into_iter().enumerate() {
        let entities = [("Harbor substation", "CONCEPT"), ("Alice Smith", "PERSON")];
        let mut doc = build_pii_test_doc(text, &entities, &[], Some("Alice Smith"));
        let kinds = TagSet::new("relations", &[relation]);
        let row = Edge::new(Ix::new(0), Ix::new(1), kinds.tag(relation).unwrap(), 0.9);
        let edges = Edges::between(Key::<Entities>::DEFAULT, Key::<Entities>::DEFAULT, kinds, [row]);
        doc.add(&Key::DEFAULT, edges, Provenance::by("test:relations")).unwrap();
        store.ingest_document(&format!("doc-{i}"), &doc).unwrap();
    }
    let config = TrainerConfig::new("https://vocab.example.org/grid#Scheme");
    OntologyTrainer::train(&config, &store.snapshot(), None, &mut open_test_encoder()).unwrap().0
}

fn labelled<'a>(revision: &'a OntologyRevision, label: &str) -> &'a OntologyConcept {
    let concept = revision.concepts.iter().find(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case(label)));
    concept.unwrap_or_else(|| panic!("no concept {label:?} in {:?}", revision.concepts))
}

#[test]
fn a_concept_without_a_tag_never_says_the_name_of_the_person_it_links_to() {
    for (relation, decision) in [("commissioned_by", DecisionKind::RelatedLink), ("is_a", DecisionKind::BroaderLink)] {
        let revision = trained(relation);
        let person = labelled(&revision, "Alice Smith");
        assert_eq!(person.pii_tags.len(), 1, "{person:?}");
        let substation = labelled(&revision, "Harbor substation");
        assert!(substation.pii_tags.is_empty(), "{substation:?}");

        // The link and the evidence for it are kept.
        let row = substation.evidence.iter().find(|row| row.decision == decision).expect("the link has evidence");
        assert_eq!(row.value, person.iri, "{relation}");

        for concept in revision.concepts.iter().filter(|c| c.pii_tags.is_empty()) {
            let said = format!("{concept:?}").to_lowercase();
            assert!(!said.contains("alice") && !said.contains("smith"), "{relation}: {said}");
        }
    }
}
