//! A typed layer names the instance it was made on. One made on another
//! tokenization, or on other entities, adds nothing to the evidence of the
//! default ones, whose rows it does not index.

use turbo_analysis::{Document, Edge, Edges, Groups, Ix, IxRange, Key, Layer, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Entities, Lemmas, PhraseChunks, PosTags, Strs, Tokens};
use turbo_entity_linker::vocabulary_capture::{VocabularyEvidenceSnapshot, VocabularyEvidenceStore};
use turbo_entity_linker::{LinkedEntities, NilReason};

use super::ingest_typed_document_result;
use crate::offsets::OffsetMode;
use crate::results::disclosure::Disclosure;
use crate::results::typed::document_to_typed_with;

const TEXT: &str = "Busbar converts voltage.";

fn spans<L>(rows: &[(u32, u32)]) -> Spans<L> {
    let mut out = Spans::<L>::new(ViewId::SOURCE);
    for &(start, end) in rows {
        out.push(Span::new(start, end));
    }
    out
}

fn entities(rows: &[(u32, u32)]) -> Entities {
    let kinds = TagSet::new("ner", &["CONCEPT"]);
    let kind = vec![kinds.tag("CONCEPT").unwrap(); rows.len()];
    let tokens = (0..rows.len() as u32).map(|i| IxRange::new(i, i + 1)).collect();
    Entities { spans: spans(rows), tokens, kind, kinds, score: vec![0.9; rows.len()] }
}

/// Default tokens `Bus|bar|converts` and entities `Busbar`, `voltage`; under
/// `other` the tokens `Busbar|converts|voltage` and entities `Busbar`, `converts`.
fn document() -> Document {
    let mut doc = Document::new(TEXT);
    let tokens = |rows| Tokens { spans: spans(rows), sentence: None };
    doc.add(&Key::DEFAULT, tokens(&[(0, 3), (3, 6), (7, 15)]), Provenance::by("test:tokens")).unwrap();
    let other = Key::<Tokens>::named("other");
    doc.add(&other, tokens(&[(0, 6), (7, 15), (16, 23)]), Provenance::by("test:other")).unwrap();
    let kinds = TagSet::new("chunks", &["NP"]);
    let chunks = PhraseChunks {
        spans: spans(&[(0, 6), (16, 23)]),
        tokens: vec![IxRange::new(0, 2), IxRange::new(2, 3)],
        kind: vec![kinds.tag("NP").unwrap(); 2],
        kinds,
    };
    doc.add(&Key::DEFAULT, chunks, Provenance::by("test:chunks")).unwrap();
    doc.add(&Key::DEFAULT, entities(&[(0, 6), (16, 23)]), Provenance::by("test:entities")).unwrap();
    let other = Key::<Entities>::named("other");
    doc.add(&other, entities(&[(0, 6), (7, 15)]), Provenance::by("test:other")).unwrap();
    doc
}

/// What the store records from `doc` as the sink receives it.
fn recorded(doc: &Document) -> VocabularyEvidenceSnapshot {
    let typed = document_to_typed_with("doc", doc, ViewId::SOURCE, OffsetMode::Utf8, &Disclosure::FULL).unwrap();
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    ingest_typed_document_result(&mut store, "doc", &typed);
    store.snapshot()
}

/// `layer` under the default key, made on the default `On` or on `other`.
fn with<On: Layer, L: Layer>(layer: L, on: Key<On>) -> Document {
    let mut doc = document();
    let step = Provenance { reads: vec![on.id()], ..Provenance::by("test:step") };
    doc.add(&Key::DEFAULT, layer, step).unwrap();
    doc
}

/// The layer adds nothing when it was made on `other`, and something when it
/// was made on the default instance.
fn read_only_over_the_default<On: Layer, L: Layer>(name: &str, layer: impl Fn() -> L) {
    let without = recorded(&document());
    assert_eq!(recorded(&with::<On, L>(layer(), Key::named("other"))), without, "{name} made on another instance");
    assert_ne!(recorded(&with::<On, L>(layer(), Key::DEFAULT)), without, "{name} made on the default instance");
}

/// Each voter of a consensus leaves its entities under a name of its own
/// beside the merged ones. Read as well, they counted a term once a voter and
/// made terms of what the consensus refused.
#[test]
fn entities_under_another_name_are_no_terms_of_a_typed_result() {
    let wire = recorded(&document());
    let terms: Vec<&str> = wire.entries.keys().map(|key| key.folded_surface.as_str()).collect();
    assert_eq!(terms, ["busbar", "voltage"], "`converts` is an entity of `other` alone");

    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    store.ingest_document("doc", &document()).unwrap();
    let memory = store.snapshot();
    let counts = |snapshot: &VocabularyEvidenceSnapshot| -> Vec<(u64, u64)> {
        snapshot.entries.values().map(|entry| (entry.term_count, entry.entity_mention_count)).collect()
    };
    assert_eq!(counts(&wire), counts(&memory), "a document counts the same on the wire as in memory");
}

#[test]
fn a_typed_layer_made_on_another_tokenization_is_not_read_with_the_default_tokens() {
    read_only_over_the_default::<Tokens, _>("tags", || {
        let tagset = TagSet::new("upos", &["NOUN", "VERB"]);
        let tags = ["NOUN", "VERB", "NOUN"].map(|tag| tagset.tag(tag).unwrap()).to_vec();
        PosTags { tagset, tags, prob: None }
    });
    read_only_over_the_default::<Tokens, _>("lemmas", || {
        let mut lemma = Strs::default();
        for form in ["busbar", "convert", "voltage"] {
            lemma.push(form);
        }
        Lemmas { lemma }
    });
}

#[test]
fn a_typed_layer_made_on_other_entities_is_not_read_with_the_default_ones() {
    read_only_over_the_default::<Entities, _>("links", || LinkedEntities {
        kb_id: vec![None, Some("https://example.org/kb#Convert".into())],
        provider_id: vec!["kb".into(); 2],
        canonical_name: vec![String::new(), "Convert".into()],
        matched_alias: vec![String::new(), "converts".into()],
        score: vec![0.0, 0.9],
        nil_reason: vec![Some(NilReason::BelowThreshold), None],
        nil_cluster: vec![Some(0), None],
        candidates: vec![Vec::new(); 2],
    });
    read_only_over_the_default::<Entities, _>("relations", || {
        let kinds = TagSet::new("relations", &["protects"]);
        let row = Edge::new(Ix::new(0), Ix::new(1), kinds.tag("protects").unwrap(), 0.9);
        Edges::<Entities, Entities>::new(kinds, [row])
    });
    read_only_over_the_default::<Entities, _>("chains", || Groups::<Entities>::new([[Ix::new(0), Ix::new(1)]]));
}

/// The country-name step reports the names it doubts too, and the score of a
/// nationality word is no doubt.
#[test]
fn a_name_the_country_name_step_doubts_is_no_term() {
    for (kind, terms) in [("location", &["voltage"][..]), ("nationality", &["busbar", "voltage"])] {
        let mut doc = Document::new(TEXT);
        let tokens = Tokens { spans: spans(&[(0, 6), (7, 15), (16, 23)]), sentence: None };
        doc.add(&Key::DEFAULT, tokens, Provenance::by("test:tokens")).unwrap();
        let kinds = TagSet::new("turbo-geo:countries", &[kind]);
        let names = Entities { score: vec![0.62, 0.95], kinds, ..entities(&[(0, 6), (16, 23)]) };
        doc.add(&Key::DEFAULT, names, Provenance::by("turbo-geo:countries")).unwrap();
        let mut memory = VocabularyEvidenceStore::with_default_pii_filter();
        memory.ingest_document("doc", &doc).unwrap();
        for snapshot in [recorded(&doc), memory.snapshot()] {
            let found: Vec<&str> = snapshot.entries.keys().map(|key| key.folded_surface.as_str()).collect();
            assert_eq!(found, terms, "{kind}");
        }
    }
}

/// The place-name step reports the names it doubts with a low score. They
/// are no terms, on the wire as in memory; the same scores of another step
/// leave every name a term, and so does a score of 0, which is none.
#[test]
fn a_name_the_place_name_step_doubts_is_no_term() {
    for (step, terms) in [("turbo-geo:names", &["voltage"][..]), ("test:names", &["busbar", "voltage"])] {
        for score in [0.80, 0.0] {
            let mut doc = Document::new(TEXT);
            let tokens = Tokens { spans: spans(&[(0, 6), (7, 15), (16, 23)]), sentence: None };
            doc.add(&Key::DEFAULT, tokens, Provenance::by("test:tokens")).unwrap();
            let names = Entities { score: vec![0.22, score], ..entities(&[(0, 6), (16, 23)]) };
            // The names in an instance of the other step say nothing of these.
            let other = Entities { score: vec![0.22, score], ..entities(&[(0, 6), (16, 23)]) };
            let other_step = if step == "turbo-geo:names" { "test:names" } else { "turbo-geo:names" };
            doc.add(&Key::named("other"), other, Provenance::by(other_step)).unwrap();
            doc.add(&Key::DEFAULT, names, Provenance::by(step)).unwrap();
            let mut memory = VocabularyEvidenceStore::with_default_pii_filter();
            memory.ingest_document("doc", &doc).unwrap();
            for snapshot in [recorded(&doc), memory.snapshot()] {
                let found: Vec<&str> = snapshot.entries.keys().map(|key| key.folded_surface.as_str()).collect();
                assert_eq!(found, terms, "{step} {score}");
            }
        }
    }
}
