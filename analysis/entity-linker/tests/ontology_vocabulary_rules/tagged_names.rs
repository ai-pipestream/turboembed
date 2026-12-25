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

/// Trains on two documents that relate the substation to `name` by `relation`.
fn trained_about(name: &str, relation: &str, scheme: &str) -> OntologyRevision {
    let filter = PiiFilterConfig {
        enabled: true,
        global_permission_ref: None,
        allowed_kinds: vec![PiiKindPolicy::new("person", "consent-v1")],
    };
    let texts = [
        format!("The Harbor substation feeds the old town. Its commissioning was signed by {name}."),
        format!("The Harbor substation serves the port. The last inspection was led by {name}."),
    ];
    let mut store = VocabularyEvidenceStore::new(filter).unwrap();
    for (i, text) in texts.iter().enumerate() {
        let entities = [("Harbor substation", "CONCEPT"), (name, "PERSON")];
        let mut doc = build_pii_test_doc(text, &entities, &[], Some(name));
        let kinds = TagSet::new("relations", &[relation]);
        let row = Edge::new(Ix::new(0), Ix::new(1), kinds.tag(relation).unwrap(), 0.9);
        let edges = Edges::between(Key::<Entities>::DEFAULT, Key::<Entities>::DEFAULT, kinds, [row]);
        doc.add(&Key::DEFAULT, edges, Provenance::by("test:relations")).unwrap();
        store.ingest_document(&format!("doc-{i}"), &doc).unwrap();
    }
    OntologyTrainer::train(&TrainerConfig::new(scheme), &store.snapshot(), None, &mut open_test_encoder()).unwrap().0
}

const SCHEME: &str = "https://vocab.example.org/grid#Scheme";

/// Trains on two documents that relate the substation to Alice Smith by `relation`.
fn trained(relation: &str) -> OntologyRevision {
    trained_about("Alice Smith", relation, SCHEME)
}

/// A revision trained on a seed in which the concept of `name` has the IRI `named`.
fn trained_on_a_seed(name: &str, named: &str) -> OntologyRevision {
    let mut seed = trained_about(name, "commissioned_by", SCHEME);
    let old = labelled(&seed, name).iri.clone();
    for concept in &mut seed.concepts {
        if concept.iri == old {
            concept.iri = named.to_owned();
        }
        for iri in concept.broader.iter_mut().chain(&mut concept.narrower).chain(&mut concept.related) {
            if *iri == old {
                *iri = named.to_owned();
            }
        }
        for row in &mut concept.evidence {
            if row.subject_iri == old {
                row.subject_iri = named.to_owned();
            }
            if row.value == old {
                row.value = named.to_owned();
            }
        }
    }
    let snapshot = VocabularyEvidenceStore::new(seed.pii_filter.clone()).unwrap().snapshot();
    OntologyTrainer::train(&TrainerConfig::new(SCHEME), &snapshot, Some(&seed), &mut open_test_encoder()).unwrap().0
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

/// A seed concept whose IRI says the person's name cannot lend that name to
/// an untagged concept's links, as an anonymous generated IRI can lend itself.
#[test]
fn a_tagged_seed_concept_says_no_name_through_another_concept() {
    for named in ["https://vocab.example.org/grid#AliceSmith", "https://vocab.example.org/grid#Alice%20Smith"] {
        let revision = trained_on_a_seed("Alice Smith", named);
        let substation = labelled(&revision, "Harbor substation");
        assert!(substation.related.is_empty(), "{named}: {substation:?}");
        assert!(!substation.evidence.iter().any(|row| row.decision == DecisionKind::RelatedLink));
        assert!(!format!("{substation:?}").contains(named.rsplit('#').next().unwrap()));
    }
}

/// The IRI says the name in any order, in part, with an initial, behind a
/// percent sign or beside a number, and the link to it is withheld.
#[test]
fn a_seed_iri_says_a_name_by_any_word_of_it() {
    let said = [
        ("Alice Smith", "#Smith_Alice"),
        ("Alice Smith", "#Alice"),
        ("Alice Smith", "#A.Smith"),
        ("Alice Smith", "#asmith"),
        ("Alice Smith", "#Alice_M_Smith"),
        ("Alice Smith", "#%41lice"),
        ("Alice Smith", "#PersonalConcept-AliceSmith"),
        ("Al Wu", "#Wu_Al"),
        ("Al Wu", "#WuAl"),
        ("Al Wu", "#wu1962"),
        ("Al Wu", "#alwu"),
    ];
    for (name, local) in said {
        let named = format!("https://vocab.example.org/grid{local}");
        let revision = trained_on_a_seed(name, &named);
        let substation = labelled(&revision, "Harbor substation");
        assert_eq!(substation.related, [""; 0], "{named}");
        assert!(!substation.evidence.iter().any(|row| row.decision == DecisionKind::RelatedLink), "{named}");
        for concept in revision.concepts.iter().filter(|c| c.pii_tags.is_empty()) {
            assert!(!format!("{concept:?}").contains(&named), "{named}: {concept:?}");
        }
    }
}

/// An IRI that says nothing of the name keeps the link to it: one minted here,
/// whatever letters its namespace has, and a seed IRI of other words.
#[test]
fn an_iri_that_says_no_name_keeps_its_link() {
    let acme = "https://data.acme-energy.com/ontology/Scheme";
    let minted = [(SCHEME, "Leo"), (SCHEME, "Son"), (SCHEME, "Al"), (SCHEME, "Grid"), (acme, "Ona"), (acme, "Persona")];
    for (scheme, name) in minted {
        let revision = trained_about(name, "commissioned_by", scheme);
        let person = labelled(&revision, name);
        assert_eq!(person.pii_tags.len(), 1, "{person:?}");
        let substation = labelled(&revision, "Harbor substation");
        assert_eq!(substation.related, [person.iri.as_str()], "{scheme} {name}");
        let row = substation.evidence.iter().find(|row| row.decision == DecisionKind::RelatedLink);
        assert_eq!(row.map(|row| &row.value), Some(&person.iri), "{scheme} {name}");
    }
    let seeded = [
        ("Alice Smith", "https://vocab.example.org/grid#person-7"),
        ("J Smith", "https://vocab.example.org/staff/j/7"),
        ("Son", "https://vocab.example.org/personnel#p7"),
    ];
    for (name, named) in seeded {
        let revision = trained_on_a_seed(name, named);
        let substation = labelled(&revision, "Harbor substation");
        assert_eq!(substation.related, [named], "{name}");
        assert!(substation.evidence.iter().any(|row| row.decision == DecisionKind::RelatedLink), "{name}");
    }
}
