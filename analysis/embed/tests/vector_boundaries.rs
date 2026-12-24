use std::path::Path;
use std::sync::Arc;
use turbo_analysis::{Annotator, Document, Error, IxRange, Layer, Span, Spans, TagSet, View, ViewId};
use turbo_analysis_embed::{EntityVectors, Input, SubwordAnnotator, VectorAnnotator, VectorOptions};
use turbo_analysis_layers::{Chunks, Entities, Sentences, Tokens};

fn make_entities(view: ViewId, spans: Spans<Entities>) -> Entities {
    let kinds = TagSet::new("ner", &["CONCEPT"]);
    let tag = kinds.tag("CONCEPT").unwrap();
    let n = spans.len();
    let mut s = spans;
    if s.view() != view {
        s = Spans::new(view);
    }
    Entities { spans: s, tokens: vec![IxRange::<Tokens>::new(0, 1); n], kind: vec![tag; n], kinds, score: vec![1.0; n] }
}

#[test]
fn discontinuous_pooling_is_refused_instead_of_embedding_the_gap() {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let encoder = VectorAnnotator::open(&bundle, &VectorOptions::default()).unwrap();
    let tokenizer = SubwordAnnotator::open(&bundle).unwrap();
    let doc = Document::new("the good bad text");
    let subwords = tokenizer.pieces(doc.get::<View>().unwrap()).unwrap();
    let mut spans = Spans::<Sentences>::new(ViewId::SOURCE);
    spans.try_push_fragments(&[Span::new(0, 3), Span::new(13, 17)]).unwrap();
    let mut chunks = Spans::<Chunks>::new(ViewId::SOURCE);
    chunks.try_push_fragments(&[Span::new(0, 3), Span::new(13, 17)]).unwrap();
    for input in [
        Input { subwords: &subwords, sentences: Some(&spans), chunks: None, levels: None },
        Input { subwords: &subwords, sentences: None, chunks: Some(&chunks), levels: None },
    ] {
        let result = encoder.embed("test", &[input]);
        assert!(result[0].is_err(), "a gap was silently included in pooling");
    }
}

#[test]
fn entity_vectors_refuses_discontinuous_entities_instead_of_pooling_the_gap() {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let encoder = Arc::new(VectorAnnotator::open(&bundle, &VectorOptions::default()).unwrap());
    let tokenizer = SubwordAnnotator::open(&bundle).unwrap();
    let doc = Document::new("the good bad text");
    let subwords = tokenizer.pieces(doc.get::<View>().unwrap()).unwrap();

    let mut valid_sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    valid_sent_spans.push(Span::new(0, 17));
    let valid_sents = Sentences { spans: valid_sent_spans };

    let mut disc_ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    disc_ent_spans.try_push_fragments(&[Span::new(0, 3), Span::new(13, 17)]).unwrap();
    let disc_entities = make_entities(ViewId::SOURCE, disc_ent_spans);

    let step = EntityVectors(encoder);
    for sents in [None, Some(&valid_sents)] {
        let err = step
            .annotate((&subwords, sents, &disc_entities))
            .err()
            .expect("discontinuous entity span must be refused instead of pooling gap tokens");
        match err {
            Error::Annotator { annotator, detail } => {
                assert_eq!(annotator, EntityVectors::<VectorAnnotator>::ID);
                assert!(detail.contains("discontinuous"), "unexpected detail: {detail}");
            }
            other => panic!("expected Error::Annotator, got {other:?}"),
        }
    }

    let mut ok_ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    ok_ent_spans.push(Span::new(0, 3));
    let ok_entities = make_entities(ViewId::SOURCE, ok_ent_spans);
    let batch = step.annotate_batch(vec![
        (&subwords, Some(&valid_sents), &disc_entities),
        (&subwords, Some(&valid_sents), &ok_entities),
    ]);
    assert!(batch[0].is_err(), "discontinuous document in batch must fail");
    assert_eq!(batch[1].as_ref().expect("valid document in batch still succeeds").0.len(), 1);
}

#[test]
fn entity_vectors_refuses_invalid_sentences_even_when_entities_are_empty_or_disjoint() {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let encoder = Arc::new(VectorAnnotator::open(&bundle, &VectorOptions::default()).unwrap());
    let tokenizer = SubwordAnnotator::open(&bundle).unwrap();
    let doc = Document::new("the good bad text");
    let subwords = tokenizer.pieces(doc.get::<View>().unwrap()).unwrap();

    let empty_entities = make_entities(ViewId::SOURCE, Spans::new(ViewId::SOURCE));
    let mut first_word_spans = Spans::<Entities>::new(ViewId::SOURCE);
    first_word_spans.push(Span::new(0, 3));
    let first_word_entities = make_entities(ViewId::SOURCE, first_word_spans);
    let mut gap_word_spans = Spans::<Entities>::new(ViewId::SOURCE);
    gap_word_spans.push(Span::new(4, 8));
    let gap_word_entities = make_entities(ViewId::SOURCE, gap_word_spans);

    let mut disc_sents = Spans::<Sentences>::new(ViewId::SOURCE);
    disc_sents.try_push_fragments(&[Span::new(0, 3), Span::new(13, 17)]).unwrap();
    let disc_sents = Sentences { spans: disc_sents };

    let mut inverted_sents = Spans::<Sentences>::new(ViewId::SOURCE);
    inverted_sents.push(Span { start: 15, end: 9 });
    let inverted_sents = Sentences { spans: inverted_sents };

    let mut overlapping_sents = Spans::<Sentences>::new(ViewId::SOURCE);
    overlapping_sents.push(Span::new(0, 8));
    overlapping_sents.push(Span::new(4, 17));
    let overlapping_sents = Sentences { spans: overlapping_sents };

    let mut unordered_sents = Spans::<Sentences>::new(ViewId::SOURCE);
    unordered_sents.push(Span::new(9, 17));
    unordered_sents.push(Span::new(0, 3));
    let unordered_sents = Sentences { spans: unordered_sents };

    let mut wrong_view_sents = Spans::<Sentences>::new(ViewId(7));
    wrong_view_sents.push(Span::new(0, 17));
    let wrong_view_sents = Sentences { spans: wrong_view_sents };

    let step = EntityVectors(encoder);
    for (label, sents, ents) in [
        ("discontinuous sentences with empty entities", &disc_sents, &empty_entities),
        ("discontinuous sentences with non-overlapping entity", &disc_sents, &gap_word_entities),
        ("inverted sentence with empty entities", &inverted_sents, &empty_entities),
        ("inverted sentence with non-overlapping entity", &inverted_sents, &first_word_entities),
        ("overlapping sentences with empty entities", &overlapping_sents, &empty_entities),
        ("overlapping sentences with entity", &overlapping_sents, &first_word_entities),
        ("unordered sentences with empty entities", &unordered_sents, &empty_entities),
        ("wrong-view sentences with empty entities", &wrong_view_sents, &empty_entities),
    ] {
        assert!(
            step.annotate((&subwords, Some(sents), ents)).is_err(),
            "{label} must be refused instead of silently dropped"
        );
    }

    let mut bad_ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    bad_ent_spans.push(Span { start: 12, end: 4 });
    let inverted_entities = make_entities(ViewId::SOURCE, bad_ent_spans);
    assert!(step.annotate((&subwords, None, &inverted_entities)).is_err(), "inverted entity span must be refused");

    let mut nan_entities = first_word_entities.clone_with_nan();
    assert!(step.annotate((&subwords, None, &nan_entities)).is_err(), "NaN entity score must be refused");
    nan_entities.score[0] = 1.0;
    nan_entities.tokens.clear();
    assert!(step.annotate((&subwords, None, &nan_entities)).is_err(), "short entity tokens column must be refused");
}

trait EntitiesTestExt {
    fn clone_with_nan(&self) -> Entities;
}

impl EntitiesTestExt for Entities {
    fn clone_with_nan(&self) -> Entities {
        Entities {
            spans: self.spans.clone(),
            tokens: self.tokens.clone(),
            kind: self.kind.clone(),
            kinds: Arc::clone(&self.kinds),
            score: vec![f64::NAN; self.score.len()],
        }
    }
}
