//! What the evidence store writes, it reads back, whatever its size.

use turbo_analysis::Span;
use turbo_entity_linker::vocabulary_capture::{
    CandidateObservation, DocumentPiiGuard, TermEvidenceKey, VocabularyEvidenceStore,
};

/// The reader once refused every count over 1,000,000, be it the terms of the
/// store or the bytes of one string, though the writer has no such limit. A
/// store that grew past a million terms then wrote a snapshot that the next
/// start refused to load. One term under a document id of 1,000,001 bytes
/// meets the same bound without a store of a million terms.
#[test]
fn a_snapshot_with_a_count_past_a_million_is_read_back() {
    let doc_id = "d".repeat(1_000_001);
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    {
        let mut writer = store.begin_document_writer(
            doc_id.as_str(),
            "A string inverter feeds the busbar.",
            Some("en"),
            Vec::new(),
            DocumentPiiGuard::default(),
        );
        writer.record_candidate(&CandidateObservation {
            span: Span::new(2, 17),
            surface: "string inverter",
            entity_kind: Some(("CONCEPT", 0.9)),
            is_noun_chunk: true,
            yake_score: None,
            textrank_score: None,
            is_glossary_miss: false,
            lemma_pos: None,
            compound_heads: &[],
        });
    }

    let bytes = store.encode_snapshot();
    let back = VocabularyEvidenceStore::decode_snapshot(&bytes).expect("the store reads its own snapshot");
    let entry = back.get(&TermEvidenceKey::new("string inverter", "en")).expect("the term is kept");
    assert_eq!(entry.pointers[0].doc_id, doc_id);
    assert_eq!(back.encode_snapshot(), bytes, "a second round trip changes nothing");

    // A count that the bytes left cannot hold is still refused.
    let mut short = bytes.clone();
    short.truncate(bytes.len() - 1);
    assert!(VocabularyEvidenceStore::decode_snapshot(&short).is_err());
}
