//! A document is counted once, however often it is sent.

use turbo_analysis::{Analyzer, Document, Key, Span, View};
use turbo_analysis_layers::PiiKind;
use turbo_entity_linker::vocabulary_capture::{
    EvidenceCaptureStep, OntologyTrainer, TermEvidenceEntry, TermEvidenceKey, TrainerConfig, VocabularyEvidenceHook,
    VocabularyEvidenceStore,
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

/// The capture step numbers the documents it is given. An empty document is
/// not counted, and its number once went to the next batch's first document
/// as well, which then passed for the one before it sent again.
#[test]
fn the_capture_step_gives_no_two_documents_one_id() {
    let hook = VocabularyEvidenceHook::new(VocabularyEvidenceStore::with_default_pii_filter());
    let step = EvidenceCaptureStep::new(hook.clone());
    let analyzer = Analyzer::builder().given(Key::<View>::DEFAULT).step(step).build().unwrap();
    for mut batch in [vec![Document::new(" "), first()], vec![second()]] {
        for result in analyzer.run(&mut batch) {
            result.unwrap();
        }
    }
    let store = hook.shared_store().read().unwrap();
    let ids: Vec<&str> = entry(&store).pointers.iter().map(|pointer| pointer.doc_id.as_str()).collect();
    assert_eq!(ids, ["doc-0", "doc-1"]);
    assert_eq!((store.documents_ingested(), entry(&store).doc_frequency, entry(&store).term_count), (2, 2, 2));
}

/// An observation through the hook stands alone: nothing says whether it is
/// a second occurrence or its document sent again. Each one counts, as each
/// occurrence does that a document writer records, and the document once.
#[test]
fn a_second_observation_in_a_document_counts_through_the_hook() {
    let hook = VocabularyEvidenceHook::new(VocabularyEvidenceStore::with_default_pii_filter());
    for (id, start) in [("a", 4), ("a", 40), ("b", 2)] {
        hook.record_candidate_term(id, Span::new(start, start + TERM.len() as u32), TERM, "en", None, &[]);
        hook.record_entity_kind(TERM, "en", "PART", 0.9);
    }
    let store = hook.shared_store().read().unwrap();
    assert_eq!((store.documents_ingested(), entry(&store).doc_frequency, entry(&store).term_count), (2, 2, 3));
    assert_eq!(entry(&store).entity_kinds["PART"].1, 3);
}
