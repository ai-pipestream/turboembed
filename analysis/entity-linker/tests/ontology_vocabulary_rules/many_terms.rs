//! Training over a vocabulary far larger than what it may propose.

use std::time::{Duration, Instant};

use turbo_analysis::Span;
use turbo_entity_linker::vocabulary_capture::{
    CandidateObservation, DocumentPiiGuard, OntologyTrainer, TrainerConfig, VocabularyEvidenceStore,
};

use super::open_test_encoder;

/// Every pair of candidates once built the words and kinds of both again, and
/// every pair was compared twice, so 5,000 terms took over a minute in a debug build.
#[test]
fn thousands_of_candidate_terms_are_compared_in_seconds() {
    const TERMS: usize = 5_000;
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    for document in ["a", "b"] {
        let guard = DocumentPiiGuard::from_raw_spans(&[], &[]);
        let mut writer = store.begin_document_writer(document, "", Some("en"), Vec::new(), guard);
        for i in 0..TERMS {
            let surface = format!("device{} sensor{i}", i % 71);
            writer.record_candidate(&CandidateObservation {
                span: Span::new(0, surface.len() as u32),
                surface: &surface,
                entity_kind: Some((if i % 2 == 0 { "PART" } else { "SITE" }, 0.9)),
                is_noun_chunk: false,
                yake_score: None,
                textrank_score: None,
                is_glossary_miss: false,
                lemma_pos: None,
                compound_heads: &[],
            });
        }
    }
    assert_eq!(store.len(), TERMS);
    let config = TrainerConfig::new("https://vocab.example.org/grid#Scheme");
    let mut encoder = open_test_encoder();
    let began = Instant::now();
    let (revision, _) = OntologyTrainer::train(&config, &store.snapshot(), None, &mut encoder).unwrap();
    let took = began.elapsed();
    assert!(revision.proposed_concepts().count() > 0);
    assert!(took < Duration::from_secs(40), "{TERMS} terms took {took:?}");
}
