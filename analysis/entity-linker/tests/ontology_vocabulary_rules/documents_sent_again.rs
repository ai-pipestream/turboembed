//! A document is counted once, however often it is sent.

use turbo_analysis::Document;
use turbo_analysis_layers::PiiKind;
use turbo_entity_linker::vocabulary_capture::{
    OntologyTrainer, TermEvidenceEntry, TermEvidenceKey, TrainerConfig, VocabularyEvidenceStore,
};

use super::{build_pii_test_doc, open_test_encoder};

const TERM: &str = "harmonic filter";

fn document(text: &str) -> Document {
    build_pii_test_doc(text, &[(TERM, "CONCEPT")], &[], None)
}

fn first() -> Document {
    document("The harmonic filter protects the feeder.")
}

fn second() -> Document {
    document("A harmonic filter hums beside the transformer.")
}

fn entry(store: &VocabularyEvidenceStore) -> &TermEvidenceEntry {
    store.get(&TermEvidenceKey::new(TERM, "en")).expect("the term is recorded")
}

/// Every count the trainer reads from an entry.
fn counts(store: &VocabularyEvidenceStore) -> (u64, u64, u64, u64, Vec<(String, u64)>) {
    let entry = entry(store);
    let surfaces = entry.surface_counts.iter().map(|(surface, &n)| (surface.clone(), n)).collect();
    (store.documents_ingested(), entry.doc_frequency, entry.term_count, entry.entity_mention_count, surfaces)
}

#[test]
fn a_document_sent_three_times_counts_as_one() {
    let mut once = VocabularyEvidenceStore::with_default_pii_filter();
    once.ingest_document("a", &first()).unwrap();
    let mut thrice = VocabularyEvidenceStore::with_default_pii_filter();
    for _ in 0..3 {
        thrice.ingest_document("a", &first()).unwrap();
    }
    assert_eq!(counts(&thrice), counts(&once));
    assert_eq!((thrice.documents_ingested(), entry(&thrice).doc_frequency), (1, 1));

    // One document is not the two that a proposal needs.
    let config = TrainerConfig::new("https://vocab.example.org/grid#Scheme");
    let mut encoder = open_test_encoder();
    let (revision, _) = OntologyTrainer::train(&config, &thrice.snapshot(), None, &mut encoder).unwrap();
    assert_eq!(revision.proposed_concepts().count(), 0, "{:?}", revision.concepts);

    thrice.ingest_document("b", &second()).unwrap();
    let (revision, _) = OntologyTrainer::train(&config, &thrice.snapshot(), None, &mut encoder).unwrap();
    assert!(revision.proposed_concepts().count() > 0, "two documents are enough");
}

#[test]
fn a_document_sent_again_after_others_and_after_a_restart_is_still_known() {
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    store.ingest_document("a", &first()).unwrap();
    store.ingest_document("b", &second()).unwrap();
    let expected = counts(&store);
    assert_eq!((expected.0, expected.1), (2, 2));

    store.ingest_document("a", &first()).unwrap();
    assert_eq!(counts(&store), expected);
    let mut restored = VocabularyEvidenceStore::decode_snapshot(&store.encode_snapshot()).unwrap();
    for (id, document) in [("b", second()), ("a", first())] {
        restored.ingest_document(id, &document).unwrap();
        assert_eq!(counts(&restored), expected);
    }
}

/// The same id with more in it: what is new is taken, and the document still
/// counts once for each term.
#[test]
fn a_document_sent_again_with_more_layers_adds_what_is_new() {
    let text = "The harmonic filter protects the feeder in Springfield.";
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    store.ingest_document("a", &document(text)).unwrap();
    let richer = build_pii_test_doc(
        text,
        &[(TERM, "CONCEPT"), ("Springfield", "LOCATION")],
        &[("Springfield", PiiKind::City, true)],
        None,
    );
    store.ingest_document("a", &richer).unwrap();
    assert_eq!((store.documents_ingested(), entry(&store).doc_frequency, entry(&store).term_count), (1, 1, 1));
    let place = store.get(&TermEvidenceKey::new("springfield", "en")).expect("the new entity is recorded");
    assert_eq!((place.doc_frequency, place.term_count), (1, 1));
}
