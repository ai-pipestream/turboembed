//! Rich multi-view, multi-layer [`Document`] fixture for `inspect_format` tests.

use std::sync::Arc;

use tonic::Code;
use turbo_analysis::export::{export, import};
use turbo_analysis::{
    Annotator, Document, Ix, IxRange, Key, ModelRef as CoreModelRef, Provenance, Span, Spans, Tag, TagSet, View,
    ViewBuilder, ViewId,
};
use turbo_analysis_layers::{
    Boundaries, Categories, ChecksumAlgorithm, Chunks, ConceptCandidatePath, ConceptInputSource, ConceptOccurrence,
    Concepts, Cut, Entities, Language, Lemmas, Pii, PiiEvidence, PiiKind, PiiMention, PosTags, Sentences, Strs,
    Subwords, Tokens, Vectors,
};
use turbo_chunker::terms::{TermCounter, TermIndexer, Vocabulary};
use turbo_chunker::{Budget, Chunker};
use turbo_kserve::config::{Device, ModelConfig};
use turbo_kserve::results::document::codecs;

pub(super) fn test_model_config() -> ModelConfig {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("workspace root");
    let bundle = root.join("testdata/tiny-bert-bundle");
    ModelConfig {
        bundle: bundle.to_string_lossy().into_owned(),
        name: Some("tiny".into()),
        device: Device::Index(0),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

pub(super) fn check_turbo_error(status: &tonic::Status, expected_grpc: Code, expected_turbo: i32) {
    assert_eq!(status.code(), expected_grpc, "unexpected gRPC code: {status:?}");
    let tc = status
        .metadata()
        .get("turbo-code")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<i32>().ok())
        .expect("turbo-code metadata header must be present");
    assert_eq!(tc, expected_turbo, "unexpected turbo-code on {status:?}");
}

pub(super) fn build_rich_graph_bytes() -> (Document, Vec<u8>) {
    let text = "Café 😀 contact alice@example.com in Paris. Second topic discusses retrieval engines.";
    let mut doc = Document::new(text);

    let src_view = doc.get::<View>().expect("source view").clone();
    let mut vb = ViewBuilder::new(src_view.text());
    vb.replace(0, "[NORM] ");
    vb.keep(3);
    vb.replace(5, "e");
    let (derived_text, derived_align) = vb.finish();
    let derived_view = View::derived(&src_view, derived_text, derived_align);
    doc.add(&Key::<View>::named("normalized"), derived_view, Provenance::by("test:normalizer")).unwrap();

    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, 46));
    sent_spans.push(Span::new(47, 88));
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();

    let token_ranges: &[(u32, u32, u32, &str, &str)] = &[
        (0, 5, 0, "NNP", "cafe"),
        (6, 10, 0, "SYM", "emoji"),
        (11, 18, 0, "VB", "contact"),
        (19, 36, 0, "NN", "alice@example.com"),
        (37, 39, 0, "IN", "in"),
        (40, 45, 0, "NNP", "paris"),
        (47, 53, 1, "JJ", "second"),
        (54, 59, 1, "NN", "topic"),
        (60, 69, 1, "VBZ", "discuss"),
        (70, 79, 1, "NN", "retrieval"),
        (80, 87, 1, "NNS", "engine"),
    ];
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut tok_sents = Vec::new();
    let mut sub_spans = Spans::<Subwords>::new(ViewId::SOURCE);
    let mut sub_ids = Vec::new();
    let mut sub_tokens = Vec::new();
    let mut pos_tags = Vec::new();
    let mut lemmas = Strs::default();
    let pos_tagset = TagSet::new("upos", &["NNP", "SYM", "VB", "NN", "IN", "JJ", "VBZ", "NNS"]);
    for (idx, &(s, e, sent_idx, pos, lemma)) in token_ranges.iter().enumerate() {
        tok_spans.push(Span::new(s, e));
        tok_sents.push(Ix::new(sent_idx));
        sub_spans.push(Span::new(s, e));
        sub_ids.push(idx as i32 + 1);
        sub_tokens.push(Ix::new(idx as u32));
        pos_tags.push(pos_tagset.tag(pos).unwrap());
        lemmas.push(lemma);
    }
    let model_ref = CoreModelRef { id: "test-embed".into(), revision: "r1".into(), sha256: "0123456789abcdef".into() };
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: Some(tok_sents) }, Provenance::by("test:tokens"))
        .unwrap();
    doc.add(
        &Key::DEFAULT,
        Subwords { spans: sub_spans, ids: sub_ids, token: Some(sub_tokens), model: model_ref.clone() },
        Provenance::by("test:subwords"),
    )
    .unwrap();
    doc.add(
        &Key::DEFAULT,
        PosTags { tagset: Arc::clone(&pos_tagset), tags: pos_tags, prob: Some(vec![0.95; token_ranges.len()]) },
        Provenance::by("test:pos"),
    )
    .unwrap();
    doc.add(&Key::DEFAULT, Lemmas { lemma: lemmas }, Provenance::by("test:lemmas")).unwrap();

    let ent_kinds = TagSet::new("ner", &["LOC", "MISC"]);
    let mut ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    ent_spans.push(Span::new(40, 45));
    ent_spans.push_fragments(&[Span::new(0, 5), Span::new(40, 45)]);
    doc.add(
        &Key::DEFAULT,
        Entities {
            spans: ent_spans,
            tokens: vec![IxRange::new(5, 6), IxRange::new(0, 6)],
            kind: vec![ent_kinds.tag("LOC").unwrap(), ent_kinds.tag("MISC").unwrap()],
            kinds: ent_kinds,
            score: vec![0.98, 0.87],
        },
        Provenance::by("test:entities"),
    )
    .unwrap();

    let mut concepts = Concepts::new(ViewId::SOURCE);
    concepts.push(ConceptOccurrence {
        span: Span::new(40, 45),
        scheme_id: "https://example.org/geo#Scheme",
        concept_iri: "https://example.org/geo#Paris",
        pref_label: "Paris",
        score: 0.94,
        provider_id: "https://example.org/geo#Scheme",
        candidate_path: ConceptCandidatePath::Alias,
        input_source: ConceptInputSource::Entity,
    });
    doc.add(&Key::DEFAULT, concepts, Provenance::by("test:concepts")).unwrap();

    let mut pii = Pii::new(ViewId::SOURCE);
    let detector = pii.detector("test", "1").unwrap();
    pii.push(PiiMention {
        span: Span::new(19, 36),
        kind: PiiKind::Email,
        detector,
        evidence: &[PiiEvidence::Checksum { algorithm: ChecksumAlgorithm::Luhn, passed: true }],
        score: None,
        normalized: "alice@example.com",
    });
    doc.add(&Key::DEFAULT, pii, Provenance::by("test:pii")).unwrap();

    let cat_tags = TagSet::new("sentiment", &["positive", "negative"]);
    let mut doc_cats = Categories::<View>::new(Arc::clone(&cat_tags));
    doc_cats.push(Tag(0), &[0.88, 0.12]);
    doc.add(&Key::DEFAULT, doc_cats, Provenance::by("test:doccat")).unwrap();

    let mut sent_cats = Categories::<Sentences>::new(Arc::clone(&cat_tags));
    sent_cats.push(Tag(0), &[0.85, 0.15]);
    sent_cats.push(Tag(1), &[0.20, 0.80]);
    doc.add(&Key::DEFAULT, sent_cats, Provenance::by("test:sentcat")).unwrap();

    let mut lang_codes = Strs::default();
    lang_codes.push("eng");
    doc.add(&Key::DEFAULT, Language { code: lang_codes, score: vec![0.99] }, Provenance::by("test:lang")).unwrap();

    doc.add(
        &Key::DEFAULT,
        Boundaries { cost: vec![Boundaries::UNIT, Boundaries::UNIT], reason: vec![Cut::Sentence, Cut::Sentence] },
        Provenance::by("test:bounds"),
    )
    .unwrap();

    let budget = Budget { max: 8, target: 5, size_weight: 1000, overhead: 1 };
    let chunks = Chunker { budget }
        .annotate((
            doc.get::<Sentences>().unwrap(),
            doc.get::<Subwords>().unwrap(),
            doc.get::<Boundaries>().unwrap(),
            None,
            None,
            None,
        ))
        .unwrap()
        .0;
    assert_eq!(chunks.spans.len(), 2, "budget max=8 cuts the 2 sentences into 2 chunks");
    doc.add(&Key::DEFAULT, chunks, Provenance::by("test:chunker")).unwrap();
    let mut chunk_scores = Categories::<Chunks>::new(TagSet::new("relevance", &["useful"]));
    for _ in 0..2 {
        chunk_scores.push(Tag(0), &[0.9]);
    }
    doc.add(&Key::DEFAULT, chunk_scores, Provenance::by("test:chunk-score")).unwrap();

    let (vocab, indexed) = TermIndexer.annotate((doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap())).unwrap();
    doc.add(&Key::DEFAULT, vocab, Provenance::by("test:vocab")).unwrap();
    doc.add(&Key::DEFAULT, indexed, Provenance::by("test:indexed")).unwrap();

    let chunk_stats = TermCounter::<Chunks>::new()
        .annotate((
            doc.get::<Tokens>().unwrap(),
            doc.get::<turbo_chunker::terms::IndexedTerms>().unwrap(),
            doc.get::<Vocabulary>().unwrap(),
            doc.get::<Chunks>().unwrap(),
        ))
        .unwrap()
        .0;
    doc.add(&Key::DEFAULT, chunk_stats, Provenance::by("test:chunk-terms")).unwrap();

    let doc_stats = TermCounter::<View>::new()
        .annotate((
            doc.get::<Tokens>().unwrap(),
            doc.get::<turbo_chunker::terms::IndexedTerms>().unwrap(),
            doc.get::<Vocabulary>().unwrap(),
            doc.get::<View>().unwrap(),
        ))
        .unwrap()
        .0;
    doc.add(&Key::DEFAULT, doc_stats, Provenance::by("test:doc-terms")).unwrap();

    let sent_vecs =
        Vectors::<Sentences>::new(4, vec![1.0, 0.0, 0.2, 0.1, 0.0, 1.0, -0.2, 0.3], Vec::new(), model_ref.clone());
    doc.add(&Key::DEFAULT, sent_vecs, Provenance::by("test:sent-vecs")).unwrap();

    let chunk_vecs = Vectors::<Chunks>::new(4, vec![1.0, 0.0, 0.2, 0.1, 0.0, 1.0, -0.2, 0.3], Vec::new(), model_ref);
    doc.add(&Key::DEFAULT, chunk_vecs, Provenance::by("test:chunk-vecs")).unwrap();

    let graph = export(&doc, codecs()).expect("export graph");
    let bytes = graph.to_bytes().expect("encode graph bytes");
    let _ = import(&graph, codecs()).expect("round-trip import check");
    (doc, bytes)
}
